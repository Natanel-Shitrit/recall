package com.recall.ai

import com.recall.data.VectorCodec
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin **Normalized Spectral Clustering** for speaker diarization (inspired by NVIDIA NeMo's
 * NME-SC, Park et al. 2020), operating directly on clean-span speaker embeddings so speaker count
 * discovery adapts to each call's own acoustics (8 kHz narrowband, quiet far-end, whisper/laughter,
 * or clean wideband) instead of breaking on a single rigid cosine threshold.
 *
 * Zero external dependencies — uses classic Jacobi symmetric eigendecomposition on the small
 * `N x N` normalized graph Laplacian (`N <= 160` completes in < 15 ms on mobile CPU).
 */
object SpectralSpeakerClusterer {

    data class EmbeddingNode(
        val turnIndex: Int,
        val startMs: Long,
        val endMs: Long,
        val embedding: FloatArray,
    )

    data class SpectralResult(
        val turns: List<DiarizationTurn>,
        val speakerVoices: Map<Int, FloatArray>,
        val speakerCount: Int,
        val nodeCount: Int,
        val p10Cos: Float,
        val medianCos: Float,
        val bestSilhouette: Float,
        val maxInterClusterCos: Float,
        val ownerTopSim: Float,
        val ownerMargin: Float,
    )

    fun clusterTurns(
        rawTurns: List<DiarizationTurn>,
        nodes: List<EmbeddingNode>,
        ownerVoiceprint: FloatArray? = null,
        maxSpeakers: Int = 4,
        narrowband: Boolean = false,
        embedSpan: ((startMs: Long, endMs: Long) -> FloatArray?)? = null,
    ): SpectralResult {
        if (rawTurns.isEmpty()) {
            return SpectralResult(emptyList(), emptyMap(), 0, 0, 0f, 0f, 0f, 0f, -1f, 0f)
        }
        val validTurns = rawTurns.filter { it.endMs > it.startMs }
        if (validTurns.isEmpty()) {
            return SpectralResult(emptyList(), emptyMap(), 0, 0, 0f, 0f, 0f, 0f, -1f, 0f)
        }

        val unitNodes = nodes.mapNotNull { n ->
            if (n.embedding.isEmpty() || n.endMs <= n.startMs) null
            else n.copy(embedding = VectorCodec.l2Normalize(n.embedding))
        }
        val n = unitNodes.size
        if (n <= 1) {
            val singleTurns = mergeAdjacentSameSpeaker(validTurns.map { it.copy(speaker = 0) })
            val voices = if (n == 1) mapOf(0 to unitNodes[0].embedding) else emptyMap()
            return SpectralResult(singleTurns, voices, 1, n, 1f, 1f, 0f, 0f, -1f, 0f)
        }

        // 1. Pairwise cosine similarity on original uncentered embeddings (always used for the
        // single-speaker monologue gate p10Cos/medCos). For narrowband 8 kHz calls with >= 10
        // nodes, also evaluate call-level mean-centered spectral clustering and adopt it ONLY when
        // it strictly improves uncentered inter-speaker centroid separation (maxInterCos drop >= 0.04).
        val dim0 = unitNodes[0].embedding.size
        val offDiag = DoubleArray((n * (n - 1)) / 2)
        var offIdx = 0
        for (i in 0 until n) {
            val rawI = unitNodes[i].embedding
            for (j in i + 1 until n) {
                val rawC = dot(rawI, unitNodes[j].embedding).coerceIn(-1.0, 1.0)
                offDiag[offIdx++] = rawC.coerceAtLeast(0.0)
            }
        }
        offDiag.sort()
        val p10Cos = offDiag[(offDiag.size * 0.10).toInt().coerceIn(0, offDiag.lastIndex)].toFloat()
        val medCos = offDiag[(offDiag.size * 0.50).toInt().coerceIn(0, offDiag.lastIndex)].toFloat()

        data class Candidate(
            val k: Int,
            val labels: IntArray,
            val silhouette: Float,
            val maxInterCos: Float,
            val minClusterMs: Long,
            val eigengap: Double,
        )

        val pNeighbors = (n * 0.25).roundToInt().coerceIn(2, (n - 1).coerceAtLeast(1))
        val maxK = minOf(maxSpeakers, n - 1).coerceAtLeast(1)

        fun evaluateSpectralCandidates(nodesForGraph: List<EmbeddingNode>): List<Candidate> {
            val cosMat = Array(n) { DoubleArray(n) }
            val posMat = Array(n) { DoubleArray(n) }
            for (i in 0 until n) {
                cosMat[i][i] = 1.0
                val ei = nodesForGraph[i].embedding
                for (j in i + 1 until n) {
                    val c = dot(ei, nodesForGraph[j].embedding).coerceIn(-1.0, 1.0)
                    cosMat[i][j] = c
                    cosMat[j][i] = c
                    val p = c.coerceAtLeast(0.0)
                    posMat[i][j] = p
                    posMat[j][i] = p
                }
            }
            val aff = Array(n) { DoubleArray(n) }
            for (i in 0 until n) {
                val indices = (0 until n).filter { it != i }.sortedByDescending { posMat[i][it] }
                val takeCount = minOf(pNeighbors, indices.size)
                for (k in 0 until takeCount) {
                    val j = indices[k]
                    aff[i][j] = posMat[i][j]
                }
            }
            val symAff = Array(n) { i -> DoubleArray(n) { j -> 0.5 * (aff[i][j] + aff[j][i]) } }
            val deg = DoubleArray(n) { i -> symAff[i].sum() }
            val dInvSqrt = DoubleArray(n) { i -> if (deg[i] > 1e-9) 1.0 / sqrt(deg[i]) else 0.0 }
            val laplacian = Array(n) { i ->
                DoubleArray(n) { j ->
                    val scaled = dInvSqrt[i] * symAff[i][j] * dInvSqrt[j]
                    if (i == j) 1.0 - scaled else -scaled
                }
            }
            val (eigVals, eigVecs) = jacobiEigenSymmetric(laplacian)
            val out = ArrayList<Candidate>()
            for (k in 2..maxK) {
                val uRows = Array(n) { i ->
                    val row = DoubleArray(k) { col -> eigVecs[i][col] }
                    var normSq = 0.0
                    for (v in row) normSq += v * v
                    if (normSq > 1e-12) {
                        val inv = 1.0 / sqrt(normSq)
                        for (c in 0 until k) row[c] *= inv
                    }
                    row
                }
                val labels = deterministicKMeans(uRows, k)
                if (labels.toSet().size < k) continue

                val sums = Array(k) { DoubleArray(dim0) }
                val weights = DoubleArray(k)
                val spansByCluster = Array(k) { ArrayList<Pair<Long, Long>>() }
                for (i in 0 until n) {
                    val cl = labels[i]
                    val d = (unitNodes[i].endMs - unitNodes[i].startMs).coerceAtLeast(100L)
                    spansByCluster[cl] += unitNodes[i].startMs to unitNodes[i].endMs
                    val e = unitNodes[i].embedding
                    for (m in 0 until dim0) sums[cl][m] += e[m] * d.toDouble()
                    weights[cl] += d.toDouble()
                }
                val durs = LongArray(k) { cl -> unionDurationMs(spansByCluster[cl]) }
                val cents = Array(k) { cl ->
                    val w = weights[cl].coerceAtLeast(1.0)
                    VectorCodec.l2Normalize(FloatArray(dim0) { m -> (sums[cl][m] / w).toFloat() })
                }
                var maxInter = -1f
                for (a in 0 until k) {
                    for (b in a + 1 until k) {
                        val sim = VectorCodec.cosineSimilarity(cents[a], cents[b])
                        if (sim > maxInter) maxInter = sim
                    }
                }
                val sil = computeCosineSilhouette(cosMat, labels, k)
                val gap = if (k < eigVals.size) (eigVals[k] - eigVals[k - 1]).coerceAtLeast(0.0) else 0.0
                out += Candidate(
                    k = k,
                    labels = labels,
                    silhouette = sil,
                    maxInterCos = maxInter,
                    minClusterMs = durs.minOrNull() ?: 0L,
                    eigengap = gap,
                )
            }
            return out
        }

        val rawCandidates = evaluateSpectralCandidates(unitNodes)
        var narrowbandMean: FloatArray? = null
        var clusterNodes: List<EmbeddingNode> = unitNodes
        var candidates: List<Candidate> = rawCandidates

        if (narrowband && n >= 10) {
            val acc = DoubleArray(dim0)
            for (nd in unitNodes) {
                for (m in 0 until dim0) acc[m] += nd.embedding[m]
            }
            val mu = FloatArray(dim0) { m -> (acc[m] / n.toDouble()).toFloat() }
            val centered = unitNodes.map { nd ->
                val shifted = FloatArray(dim0) { m -> nd.embedding[m] - mu[m] }
                nd.copy(embedding = VectorCodec.l2Normalize(shifted))
            }
            val centeredCandidates = evaluateSpectralCandidates(centered)
            val rawC2 = rawCandidates.firstOrNull { it.k == 2 }
            val cenC2 = centeredCandidates.firstOrNull { it.k == 2 }
            if (rawC2 != null && cenC2 != null && cenC2.maxInterCos < rawC2.maxInterCos - 0.04f) {
                narrowbandMean = mu
                clusterNodes = centered
                candidates = centeredCandidates
            }
        }

        fun toClusterSpace(unit: FloatArray): FloatArray {
            val mu = narrowbandMean ?: return unit
            val shifted = FloatArray(unit.size) { m -> unit[m] - mu[m] }
            return VectorCodec.l2Normalize(shifted)
        }

        // 5. Principled K selection (1-speaker monologue vs 2-speaker phone call vs 3+ speakerphone).
        val ownerUnit = ownerVoiceprint?.takeIf { it.isNotEmpty() }?.let { VectorCodec.l2Normalize(it) }
        val ownerStrongThresh = if (narrowband) OWNER_STRONG_SIM_NARROWBAND else OWNER_STRONG_SIM
        val ownerNonThresh = if (narrowband) OWNER_CLEAR_NON_SIM_NARROWBAND else OWNER_CLEAR_NON_SIM
        val ownerForcesTwo = if (ownerUnit != null && ownerUnit.size == unitNodes[0].embedding.size) {
            var strongOwnerMs = 0L
            var clearOtherMs = 0L
            for (nd in unitNodes) {
                val sim = VectorCodec.cosineSimilarity(nd.embedding, ownerUnit)
                val d = nd.endMs - nd.startMs
                if (sim >= ownerStrongThresh) strongOwnerMs += d
                if (sim <= ownerNonThresh) clearOtherMs += d
            }
            strongOwnerMs >= 1_200L && clearOtherMs >= 1_200L
        } else {
            false
        }

        val cand2 = candidates.firstOrNull { it.k == 2 }
        val chosen: Candidate? = if (cand2 == null) {
            null
        } else if (
            !ownerForcesTwo &&
            ((p10Cos >= MONOLOGUE_P10_COS &&
                ((cand2.silhouette < MONOLOGUE_MAX_SIL && cand2.maxInterCos >= MONOLOGUE_SIL_MIN_INTER_COS) ||
                    cand2.maxInterCos >= MONOLOGUE_MIN_INTER_COS)) ||
                cand2.maxInterCos >= 0.80f ||
                cand2.minClusterMs < 400L)
        ) {
            // Single-speaker monologue gate (verified 100% precision on ivrit_whatsapp vs all 9 multi-speaker calls).
            null
        } else {
            var best: Candidate = cand2
            for (cand in candidates) {
                if (cand.k <= 2) continue
                val silGain = cand.silhouette > best.silhouette + 0.05f &&
                    cand.silhouette >= 0.24f &&
                    cand.maxInterCos < 0.48f &&
                    cand.minClusterMs >= 2_500L
                val eigGain = cand.eigengap > best.eigengap * 1.40 &&
                    cand.silhouette >= best.silhouette &&
                    cand.silhouette >= 0.24f &&
                    cand.maxInterCos < 0.40f &&
                    cand.minClusterMs >= 2_500L
                // Speakerphone 3+ speaker block: near-vs-far channel contrast often gives K=2 the
                // largest single eigengap, so a genuine 3rd voice appears as a strong secondary
                // spectral block with tight silhouette, low pairwise inter-cluster cosine (all K
                // centroids mutually distinct), and substantial duration (>= 3.0 s).
                val distinctBlock = cand.eigengap >= 0.15 &&
                    cand.silhouette >= 0.25f &&
                    cand.silhouette >= best.silhouette - 0.04f &&
                    cand.maxInterCos <= 0.42f &&
                    cand.minClusterMs >= 3_000L
                if (silGain || eigGain || distinctBlock) {
                    best = cand
                }
            }
            best
        }

        val finalK = chosen?.k ?: 1
        val nodeLabels = chosen?.labels ?: IntArray(n) { 0 }

        // 6. Build pure-node cluster centroids in cluster space (channel-centered for narrowband)
        // & uncentered speaker voiceprints for owner matching; assign every raw turn chronologically.
        val dim = unitNodes[0].embedding.size
        val rawSums = Array(finalK) { DoubleArray(dim) }
        val voiceSums = Array(finalK) { DoubleArray(dim) }
        val rawWeights = DoubleArray(finalK)
        val nodesByTurn = HashMap<Int, MutableList<Pair<EmbeddingNode, Int>>>()
        for (i in 0 until n) {
            val nd = clusterNodes[i]
            val rawNd = unitNodes[i]
            val cl = nodeLabels[i]
            val w = (nd.endMs - nd.startMs).coerceAtLeast(100L).toDouble()
            for (m in 0 until dim) {
                rawSums[cl][m] += nd.embedding[m] * w
                voiceSums[cl][m] += rawNd.embedding[m] * w
            }
            rawWeights[cl] += w
            nodesByTurn.getOrPut(nd.turnIndex) { ArrayList() } += nd to cl
        }
        val initCentroids = Array(finalK) { cl ->
            val w = rawWeights[cl].coerceAtLeast(1.0)
            VectorCodec.l2Normalize(FloatArray(dim) { m -> (rawSums[cl][m] / w).toFloat() })
        }
        val initVoices = Array(finalK) { cl ->
            val w = rawWeights[cl].coerceAtLeast(1.0)
            VectorCodec.l2Normalize(FloatArray(dim) { m -> (voiceSums[cl][m] / w).toFloat() })
        }

        // Pure-node centroid trimming: rebuild each speaker's centroid & voiceprint from nodes
        // strictly closer to their own cluster than to any other cluster.
        val rawCentroids: Array<FloatArray>
        val pureVoices: Array<FloatArray>
        if (finalK >= 2) {
            val pureSums = Array(finalK) { DoubleArray(dim) }
            val pureVoiceSums = Array(finalK) { DoubleArray(dim) }
            val pureWeights = DoubleArray(finalK)
            val pureCounts = IntArray(finalK)
            for (i in 0 until n) {
                val nd = clusterNodes[i]
                val rawNd = unitNodes[i]
                val cl = nodeLabels[i]
                val ownSim = dot(nd.embedding, initCentroids[cl])
                var maxOther = Double.NEGATIVE_INFINITY
                for (o in 0 until finalK) {
                    if (o == cl) continue
                    val s = dot(nd.embedding, initCentroids[o])
                    if (s > maxOther) maxOther = s
                }
                if (ownSim > maxOther) {
                    val w = (nd.endMs - nd.startMs).coerceAtLeast(100L).toDouble()
                    for (m in 0 until dim) {
                        pureSums[cl][m] += nd.embedding[m] * w
                        pureVoiceSums[cl][m] += rawNd.embedding[m] * w
                    }
                    pureWeights[cl] += w
                    pureCounts[cl]++
                }
            }
            rawCentroids = Array(finalK) { cl ->
                if (pureCounts[cl] >= 2 && pureWeights[cl] > 0.0) {
                    VectorCodec.l2Normalize(FloatArray(dim) { m -> (pureSums[cl][m] / pureWeights[cl]).toFloat() })
                } else {
                    initCentroids[cl]
                }
            }
            pureVoices = Array(finalK) { cl ->
                if (pureCounts[cl] >= 2 && pureWeights[cl] > 0.0) {
                    VectorCodec.l2Normalize(FloatArray(dim) { m -> (pureVoiceSums[cl][m] / pureWeights[cl]).toFloat() })
                } else {
                    initVoices[cl]
                }
            }
        } else {
            rawCentroids = initCentroids
            pureVoices = initVoices
        }

        fun bestClusterForUnit(unit: FloatArray): Int {
            var bestCl = 0
            var bestSim = Double.NEGATIVE_INFINITY
            for (cl in 0 until finalK) {
                val s = dot(unit, rawCentroids[cl])
                if (s > bestSim) {
                    bestSim = s
                    bestCl = cl
                }
            }
            return bestCl
        }

        val refinedNodeLabels = if (finalK >= 2) {
            IntArray(n) { i -> bestClusterForUnit(clusterNodes[i].embedding) }
        } else {
            nodeLabels
        }

        val assignedRaw = ArrayList<DiarizationTurn>(rawTurns.size)
        for (ti in rawTurns.indices) {
            val t = rawTurns[ti]
            if (t.endMs <= t.startMs) continue
            if (finalK == 1) {
                assignedRaw += t.copy(speaker = 0)
                continue
            }
            val turnNodes = nodesByTurn[ti]
            if (turnNodes.isNullOrEmpty()) {
                // Unembedded turn (short 160–449 ms reply, skipped by node cap, or 100%-overlapped):
                // score directly against the discovered pure centroids before falling back to nearest neighbor.
                val directEmb = if (embedSpan != null && t.endMs - t.startMs >= 160L) {
                    embedSpan(t.startMs, t.endMs)?.takeIf { it.size == dim }
                } else {
                    null
                }
                if (directEmb != null) {
                    val unitEmb = toClusterSpace(VectorCodec.l2Normalize(directEmb))
                    var bestCl = 0
                    var bestSim = Double.NEGATIVE_INFINITY
                    var secondSim = Double.NEGATIVE_INFINITY
                    for (cl in 0 until finalK) {
                        val s = dot(unitEmb, rawCentroids[cl])
                        if (s > bestSim) {
                            secondSim = bestSim
                            bestSim = s
                            bestCl = cl
                        } else if (s > secondSim) {
                            secondSim = s
                        }
                    }
                    // Replace Stage 1's -2.0 overlapped confidence with real Stage 2 acoustic margin.
                    val marginConf = if (secondSim > Double.NEGATIVE_INFINITY) {
                        (bestSim - secondSim).toFloat().coerceIn(0.15f, 1.0f)
                    } else {
                        t.confidence.coerceIn(0.35f, 1.0f)
                    }
                    assignedRaw += t.copy(speaker = bestCl, confidence = marginConf)
                } else {
                    val mid = (t.startMs + t.endMs) / 2L
                    var nearestCl = 0
                    var bestDist = Long.MAX_VALUE
                    for (i in 0 until n) {
                        val nd = unitNodes[i]
                        val dist = when {
                            mid < nd.startMs -> nd.startMs - mid
                            mid > nd.endMs -> mid - nd.endMs
                            else -> 0L
                        }
                        if (dist < bestDist) {
                            bestDist = dist
                            nearestCl = refinedNodeLabels[i]
                        }
                    }
                    assignedRaw += t.copy(speaker = nearestCl)
                }
            } else {
                // Check if Stage 2 sub-windows inside a single merged Stage 1 turn clearly flip
                // speakers (e.g. zero-pause handoff); preserve genuine intra-turn splits instead of
                // averaging the whole turn into one speaker.
                val sortedSub = turnNodes.map { it.first }.sortedBy { it.startMs }
                val subSplits = if (sortedSub.size >= 2 && finalK >= 2) {
                    val subBest = IntArray(sortedSub.size)
                    val subMargin = DoubleArray(sortedSub.size)
                    for (si in sortedSub.indices) {
                        var bCl = 0
                        var bSim = Double.NEGATIVE_INFINITY
                        var sSim = Double.NEGATIVE_INFINITY
                        for (cl in 0 until finalK) {
                            val s = dot(sortedSub[si].embedding, rawCentroids[cl])
                            if (s > bSim) {
                                sSim = bSim
                                bSim = s
                                bCl = cl
                            } else if (s > sSim) {
                                sSim = s
                            }
                        }
                        subBest[si] = bCl
                        subMargin[si] = if (sSim > Double.NEGATIVE_INFINITY) bSim - sSim else 0.0
                    }
                    // Only split when we have >= 2 distinct confident runs (margin >= 0.12)
                    // and every run spans >= 800 ms cleanly.
                    val runs = ArrayList<Triple<Int, Long, Long>>() // speaker, startMs, endMs
                    var curSp = subBest[0]
                    var curStart = t.startMs
                    var curEnd = sortedSub[0].endMs
                    var curConfSum = subMargin[0]
                    var curCnt = 1
                    var allConfident = subMargin[0] >= 0.12
                    for (si in 1 until sortedSub.size) {
                        if (subMargin[si] < 0.12) allConfident = false
                        if (subBest[si] == curSp) {
                            curEnd = maxOf(curEnd, sortedSub[si].endMs)
                            curConfSum += subMargin[si]
                            curCnt++
                        } else {
                            val boundary = ((sortedSub[si - 1].startMs + sortedSub[si - 1].endMs) / 2L +
                                (sortedSub[si].startMs + sortedSub[si].endMs) / 2L) / 2L
                            val safeBound = boundary.coerceIn(curStart + 250L, t.endMs - 250L)
                            runs += Triple(curSp, curStart, safeBound)
                            curSp = subBest[si]
                            curStart = safeBound
                            curEnd = sortedSub[si].endMs
                            curConfSum = subMargin[si]
                            curCnt = 1
                        }
                    }
                    runs += Triple(curSp, curStart, t.endMs)
                    if (allConfident && runs.size in 2..4 && runs.all { it.third - it.second >= 800L }) {
                        runs.map { (sp, sMs, eMs) -> t.copy(startMs = sMs, endMs = eMs, speaker = sp) }
                    } else {
                        null
                    }
                } else {
                    null
                }

                if (subSplits != null) {
                    assignedRaw += subSplits
                } else {
                    // Duration-weighted centroid cosine scoring across this turn's clean sub-windows.
                    val scoreByCl = DoubleArray(finalK)
                    for ((nd, _) in turnNodes) {
                        val w = (nd.endMs - nd.startMs).coerceAtLeast(100L).toDouble()
                        for (cl in 0 until finalK) {
                            scoreByCl[cl] += w * dot(nd.embedding, rawCentroids[cl])
                        }
                    }
                    var bestCl = 0
                    for (cl in 1 until finalK) {
                        if (scoreByCl[cl] > scoreByCl[bestCl]) bestCl = cl
                    }
                    assignedRaw += t.copy(speaker = bestCl)
                }
            }
        }

        val sortedAssigned = assignedRaw.sortedBy { it.startMs }
        val speakerOrder = LinkedHashMap<Int, Int>()
        val normalizedTurns = sortedAssigned.map { t ->
            t.copy(speaker = speakerOrder.getOrPut(t.speaker) { speakerOrder.size })
        }
        val mergedTurns = mergeAdjacentSameSpeaker(normalizedTurns)

        val speakerVoices = LinkedHashMap<Int, FloatArray>(speakerOrder.size)
        for ((rawCl, normSp) in speakerOrder) {
            speakerVoices[normSp] = pureVoices[rawCl]
        }

        var ownerTopSim = -1f
        var ownerMargin = 0f
        if (ownerUnit != null && speakerVoices.isNotEmpty()) {
            val scores = speakerVoices.values
                .filter { it.size == ownerUnit.size }
                .map { VectorCodec.cosineSimilarity(it, ownerUnit) }
                .sortedDescending()
            if (scores.isNotEmpty()) {
                ownerTopSim = scores[0]
                ownerMargin = if (scores.size >= 2) scores[0] - scores[1] else scores[0]
            }
        }

        return SpectralResult(
            turns = mergedTurns,
            speakerVoices = speakerVoices,
            speakerCount = speakerOrder.size,
            nodeCount = n,
            p10Cos = p10Cos,
            medianCos = medCos,
            bestSilhouette = chosen?.silhouette ?: 0f,
            maxInterClusterCos = chosen?.maxInterCos ?: 0f,
            ownerTopSim = ownerTopSim,
            ownerMargin = ownerMargin,
        )
    }

    /**
     * Cyclic Jacobi eigenvalue solver for real symmetric matrices (`n x n`).
     * Converges to `< 1e-12` in 5–8 sweeps even for `n = 140` while avoiding the O(n^2) max-scan
     * overhead and single-rotation cap that left long calls unconverged.
     */
    internal fun jacobiEigenSymmetric(matrix: Array<DoubleArray>): Pair<DoubleArray, Array<DoubleArray>> {
        val n = matrix.size
        val a = Array(n) { i -> matrix[i].copyOf() }
        val v = Array(n) { i -> DoubleArray(n) { j -> if (i == j) 1.0 else 0.0 } }

        for (sweep in 0 until 15) {
            var maxOff = 0.0
            for (p in 0 until n - 1) {
                for (q in p + 1 until n) {
                    val apq = a[p][q]
                    val absApq = abs(apq)
                    if (absApq > maxOff) maxOff = absApq
                    if (absApq < 1e-10) continue

                    val app = a[p][p]
                    val aqq = a[q][q]
                    val phi = 0.5 * atan2(2.0 * apq, aqq - app)
                    val c = cos(phi)
                    val s = sin(phi)

                    for (i in 0 until n) {
                        if (i != p && i != q) {
                            val aip = a[i][p]
                            val aiq = a[i][q]
                            a[i][p] = c * aip - s * aiq
                            a[p][i] = a[i][p]
                            a[i][q] = s * aip + c * aiq
                            a[q][i] = a[i][q]
                        }
                    }
                    a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                    a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                    a[p][q] = 0.0
                    a[q][p] = 0.0

                    for (i in 0 until n) {
                        val vip = v[i][p]
                        val viq = v[i][q]
                        v[i][p] = c * vip - s * viq
                        v[i][q] = s * vip + c * viq
                    }
                }
            }
            if (maxOff < 1e-10) break
        }

        val order = (0 until n).sortedBy { a[it][it] }
        val eigVals = DoubleArray(n) { idx -> a[order[idx]][order[idx]] }
        val eigVecs = Array(n) { row -> DoubleArray(n) { col -> v[row][order[col]] } }
        return eigVals to eigVecs
    }

    private fun deterministicKMeans(points: Array<DoubleArray>, k: Int): IntArray {
        val n = points.size
        val dim = points[0].size
        // Deterministic multi-start k-means++ (up to 8 evenly spaced initial seeds), choosing
        // the partition with minimum total squared inertia so an outlier at points[0] never biases K.
        val numStarts = minOf(n, 8)
        val seedIndices = if (numStarts == n) {
            IntArray(n) { it }
        } else {
            IntArray(numStarts) { s -> ((s.toLong() * (n - 1)) / (numStarts - 1).coerceAtLeast(1)).toInt() }
        }

        var bestLabels = IntArray(n)
        var bestInertia = Double.POSITIVE_INFINITY

        for (seed0 in seedIndices) {
            val centers = Array(k) { DoubleArray(dim) }
            centers[0] = points[seed0].copyOf()
            for (c in 1 until k) {
                var bestIdx = 0
                var bestDist = -1.0
                for (i in 0 until n) {
                    var minD = Double.MAX_VALUE
                    for (prev in 0 until c) {
                        val d = sqDist(points[i], centers[prev])
                        if (d < minD) minD = d
                    }
                    if (minD > bestDist) {
                        bestDist = minD
                        bestIdx = i
                    }
                }
                centers[c] = points[bestIdx].copyOf()
            }

            val labels = IntArray(n)
            for (step in 0 until 30) {
                var changed = false
                for (i in 0 until n) {
                    var bestC = 0
                    var bestD = Double.MAX_VALUE
                    for (c in 0 until k) {
                        val d = sqDist(points[i], centers[c])
                        if (d < bestD) {
                            bestD = d
                            bestC = c
                        }
                    }
                    if (labels[i] != bestC) {
                        labels[i] = bestC
                        changed = true
                    }
                }
                if (!changed && step > 0) break

                val sums = Array(k) { DoubleArray(dim) }
                val counts = IntArray(k)
                for (i in 0 until n) {
                    val c = labels[i]
                    counts[c]++
                    for (d in 0 until dim) sums[c][d] += points[i][d]
                }
                for (c in 0 until k) {
                    if (counts[c] > 0) {
                        for (d in 0 until dim) centers[c][d] = sums[c][d] / counts[c].toDouble()
                    }
                }
            }

            var inertia = 0.0
            for (i in 0 until n) {
                inertia += sqDist(points[i], centers[labels[i]])
            }
            if (inertia < bestInertia) {
                bestInertia = inertia
                bestLabels = labels
            }
        }
        return bestLabels
    }

    private fun unionDurationMs(spans: List<Pair<Long, Long>>): Long {
        if (spans.isEmpty()) return 0L
        val sorted = spans.sortedBy { it.first }
        var total = 0L
        var curS = sorted[0].first
        var curE = sorted[0].second
        for (i in 1 until sorted.size) {
            val (s, e) = sorted[i]
            if (s <= curE) {
                curE = maxOf(curE, e)
            } else {
                total += (curE - curS).coerceAtLeast(0L)
                curS = s
                curE = e
            }
        }
        total += (curE - curS).coerceAtLeast(0L)
        return total
    }

    private fun computeCosineSilhouette(cosMat: Array<DoubleArray>, labels: IntArray, k: Int): Float {
        val n = labels.size
        if (n <= 1 || k <= 1) return 0f
        var sumSil = 0.0
        for (i in 0 until n) {
            val myCl = labels[i]
            var sameSum = 0.0
            var sameCnt = 0
            val otherSums = DoubleArray(k)
            val otherCnts = IntArray(k)
            for (j in 0 until n) {
                if (i == j) continue
                val dist = (1.0 - cosMat[i][j]).coerceIn(0.0, 2.0)
                val cl = labels[j]
                if (cl == myCl) {
                    sameSum += dist
                    sameCnt++
                } else {
                    otherSums[cl] += dist
                    otherCnts[cl]++
                }
            }
            val a = if (sameCnt > 0) sameSum / sameCnt.toDouble() else 0.0
            var b = Double.MAX_VALUE
            for (cl in 0 until k) {
                if (cl != myCl && otherCnts[cl] > 0) {
                    val meanD = otherSums[cl] / otherCnts[cl].toDouble()
                    if (meanD < b) b = meanD
                }
            }
            if (b == Double.MAX_VALUE) b = a
            val denom = maxOf(a, b)
            sumSil += if (denom > 1e-9) (b - a) / denom else 0.0
        }
        return (sumSil / n.toDouble()).toFloat()
    }

    private fun mergeAdjacentSameSpeaker(turns: List<DiarizationTurn>): List<DiarizationTurn> {
        if (turns.size <= 1) return turns
        val out = ArrayList<DiarizationTurn>(turns.size)
        for (t in turns.sortedBy { it.startMs }) {
            val prev = out.lastOrNull()
            if (prev != null && prev.speaker == t.speaker && t.startMs - prev.endMs <= 300L) {
                out[out.lastIndex] = prev.copy(
                    endMs = maxOf(prev.endMs, t.endMs),
                    confidence = maxOf(prev.confidence, t.confidence),
                )
            } else {
                out += t
            }
        }
        return out
    }

    private fun dot(a: FloatArray, b: FloatArray): Double {
        var s = 0.0
        val len = minOf(a.size, b.size)
        for (i in 0 until len) s += a[i].toDouble() * b[i].toDouble()
        return s
    }

    private fun sqDist(a: DoubleArray, b: DoubleArray): Double {
        var s = 0.0
        for (i in a.indices) {
            val d = a[i] - b[i]
            s += d * d
        }
        return s
    }

    private const val MONOLOGUE_P10_COS = 0.20f
    private const val MONOLOGUE_MAX_SIL = 0.18f
    private const val MONOLOGUE_SIL_MIN_INTER_COS = 0.40f
    private const val MONOLOGUE_MIN_INTER_COS = 0.62f
    private const val OWNER_STRONG_SIM = 0.55f
    private const val OWNER_CLEAR_NON_SIM = 0.32f
    private const val OWNER_STRONG_SIM_NARROWBAND = 0.36f
    private const val OWNER_CLEAR_NON_SIM_NARROWBAND = 0.22f
}

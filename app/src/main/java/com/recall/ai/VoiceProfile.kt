package com.recall.ai

import android.content.Context
import com.recall.data.VectorCodec
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.ceil
import kotlin.math.roundToInt

/**
 * Pure-Kotlin voiceprint math for matching the phone owner ("Me" -> "You") and
 * detecting mid-turn speaker takeovers ([VoiceSplitter]).
 */
object VoiceMatcher {
    const val OWNER_MIN_SIMILARITY = 0.50f
    const val OWNER_MIN_MARGIN = 0.15f
    // Controlled codec tests proved 8 kHz 12 kbps AAC drops wideband->AAC CAM++-EN cosine by
    // -0.25..-0.32 while preserving inter-speaker margin; gate narrowband calls on margin >= 0.16.
    const val OWNER_MIN_SIMILARITY_NARROWBAND = 0.36f
    const val OWNER_MIN_MARGIN_NARROWBAND = 0.16f

    /**
     * Picks the speaker ID matching [ownerProfile] among [speakerVoices], requiring
     * cosine similarity >= [minSimilarity] and a margin >= [minMargin] over the runner-up.
     * When [narrowband] is true and caller did not override thresholds, uses narrowband-calibrated
     * thresholds so 8 kHz low-bitrate `.m4a`/`.amr` calls still identify "You".
     */
    fun pickOwner(
        ownerProfile: FloatArray,
        speakerVoices: Map<Int, FloatArray>,
        minSimilarity: Float = OWNER_MIN_SIMILARITY,
        minMargin: Float = OWNER_MIN_MARGIN,
        narrowband: Boolean = false,
    ): Int? {
        val effMinSim = if (narrowband && minSimilarity == OWNER_MIN_SIMILARITY) OWNER_MIN_SIMILARITY_NARROWBAND else minSimilarity
        val effMinMargin = if (narrowband && minMargin == OWNER_MIN_MARGIN) OWNER_MIN_MARGIN_NARROWBAND else minMargin
        if (ownerProfile.isEmpty() || speakerVoices.isEmpty()) return null
        val ownerUnit = VectorCodec.l2Normalize(ownerProfile)
        var bestId: Int? = null
        var bestSim = -2f
        var secondSim = -2f
        for ((sp, vec) in speakerVoices) {
            if (vec.size != ownerUnit.size) continue
            val sim = VectorCodec.cosineSimilarity(ownerUnit, vec)
            if (sim > bestSim) {
                secondSim = bestSim
                bestSim = sim
                bestId = sp
            } else if (sim > secondSim) {
                secondSim = sim
            }
        }
        val winner = bestId ?: return null
        if (bestSim < effMinSim) return null
        if (speakerVoices.size >= 2 && secondSim > -1.5f && (bestSim - secondSim) < effMinMargin) {
            return null
        }
        return winner
    }

    /** Computes duration-weighted L2-normalized per-speaker voiceprints from consolidated turns & turn embeddings. */
    fun buildSpeakerVoiceprints(
        turns: List<DiarizationTurn>,
        turnEmbeddings: Map<Int, FloatArray>,
    ): Map<Int, FloatArray> {
        if (turns.isEmpty() || turnEmbeddings.isEmpty()) return emptyMap()
        val acc = LinkedHashMap<Int, Pair<DoubleArray, Double>>()
        for (i in turns.indices) {
            val emb = turnEmbeddings[i] ?: continue
            if (emb.isEmpty()) continue
            val t = turns[i]
            val durMs = (t.endMs - t.startMs).coerceAtLeast(100L).toDouble()
            val unit = VectorCodec.l2Normalize(emb)
            val existing = acc[t.speaker]
            if (existing == null) {
                val sum = DoubleArray(unit.size) { unit[it].toDouble() * durMs }
                acc[t.speaker] = sum to durMs
            } else if (existing.first.size == unit.size) {
                val sum = existing.first
                for (d in unit.indices) sum[d] += unit[d].toDouble() * durMs
                acc[t.speaker] = sum to (existing.second + durMs)
            }
        }
        val out = LinkedHashMap<Int, FloatArray>(acc.size)
        for ((sp, pair) in acc) {
            val (sum, totalWeight) = pair
            if (totalWeight <= 0.0) continue
            val mean = FloatArray(sum.size) { (sum[it] / totalWeight).toFloat() }
            out[sp] = VectorCodec.l2Normalize(mean)
        }
        return out
    }
}

/**
 * Splits long diarization turns (>= 3.0 s) where another speaker's voice takes over mid-turn
 * by scoring overlapping 1.5 s windows against each speaker's voiceprint.
 */
object VoiceSplitter {
    const val MIN_TURN_MS = 3_000L
    const val WINDOW_MS = 1_500L
    const val HOP_MS = 750L
    const val CELL_MS = 250L
    const val SCORE_MARGIN = 0.10f
    const val MIN_RUN_MS = 1_000L
    const val MIN_PIECE_MS = 250L
    const val PAUSE_SNAP_RADIUS_MS = 450L
    const val OWNER_RESCUE_MIN_CALL_MS = 6_000L
    const val OWNER_RESCUE_STRONG_SIM = 0.55f
    const val OWNER_RESCUE_OTHER_MAX_SIM = 0.32f
    const val OWNER_RESCUE_MIN_EACH_MS = 1_500L

    /** Returns sliding window start timestamps (ms) covering [turnStartMs, turnEndMs]. */
    fun windowStartsMs(turnStartMs: Long, turnEndMs: Long): List<Long> {
        if (turnEndMs - turnStartMs < MIN_TURN_MS) return emptyList()
        val out = ArrayList<Long>()
        var s = turnStartMs
        while (s + WINDOW_MS <= turnEndMs) {
            out += s
            s += HOP_MS
        }
        val tailStart = turnEndMs - WINDOW_MS
        if (out.isNotEmpty() && tailStart > out.last()) {
            out += tailStart
        }
        return out
    }

    /**
     * Re-splits exclusive (non-overlapping) turns using [scoreWindow], which returns cosine scores
     * aligned with [speakers] for `[winStartMs, winEndMs]`, or null if no embedding could be
     * extracted. When [pauseTimestampsMs] is provided, split boundaries snap to the nearest real
     * acoustic pause within ±[PAUSE_SNAP_RADIUS_MS].
     */
    fun resplit(
        turns: List<DiarizationTurn>,
        speakers: List<Int>,
        pauseTimestampsMs: List<Long> = emptyList(),
        scoreWindow: (winStartMs: Long, winEndMs: Long) -> FloatArray?,
    ): List<DiarizationTurn> {
        if (turns.isEmpty() || speakers.size < 2) return turns
        val sortedSpeakers = speakers.sorted()
        val speakerIndex = HashMap<Int, Int>(sortedSpeakers.size)
        sortedSpeakers.forEachIndexed { idx, sp -> speakerIndex[sp] = idx }

        val out = ArrayList<DiarizationTurn>(turns.size)
        for (turn in turns) {
            val ownIdx = speakerIndex[turn.speaker]
            val starts = if (ownIdx != null) windowStartsMs(turn.startMs, turn.endMs) else emptyList()
            if (ownIdx == null || starts.isEmpty()) {
                out += turn
                continue
            }
            val scores = starts.map { s -> scoreWindow(s, (s + WINDOW_MS).coerceAtMost(turn.endMs)) }
            val pieces = splitSingleTurn(turn, sortedSpeakers, ownIdx, starts, scores)
            out += snapSplitBoundariesToPauses(pieces, pauseTimestampsMs)
        }
        return mergeAdjacentSameSpeaker(out)
    }

    /**
     * Rescues a call that Stage 1+2 collapsed to a single speaker when the user's enrolled `"Me"`
     * voiceprint is available: slides 1.5 s windows across active turns and splits the call into
     * `"Me"` vs `"Other"` if BOTH >= [OWNER_RESCUE_MIN_EACH_MS] of strong owner speech
     * (`sim >= 0.55`) AND >= [OWNER_RESCUE_MIN_EACH_MS] of clear non-owner speech (`sim <= 0.32`)
     * are found. Returns null if the call appears to truly be a 1-speaker monologue.
     */
    fun rescueCollapsedOwnerCall(
        turns: List<DiarizationTurn>,
        pauseTimestampsMs: List<Long> = emptyList(),
        scoreOwnerWindow: (winStartMs: Long, winEndMs: Long) -> Float?,
    ): List<DiarizationTurn>? {
        if (turns.isEmpty()) return null
        val totalSpeechMs = turns.sumOf { (it.endMs - it.startMs).coerceAtLeast(0L) }
        if (totalSpeechMs < OWNER_RESCUE_MIN_CALL_MS) return null

        val rawPieces = ArrayList<DiarizationTurn>()
        var strongOwnerMs = 0L
        var strongOtherMs = 0L
        val midThreshold = (OWNER_RESCUE_STRONG_SIM + OWNER_RESCUE_OTHER_MAX_SIM) * 0.5f

        for (turn in turns.sortedBy { it.startMs }) {
            val dur = turn.endMs - turn.startMs
            if (dur < WINDOW_MS) {
                val sc = scoreOwnerWindow(turn.startMs, turn.endMs)
                val sp = when {
                    sc != null && sc >= midThreshold -> 0
                    sc != null -> 1
                    else -> rawPieces.lastOrNull()?.speaker ?: 0
                }
                if (sc != null && sc >= OWNER_RESCUE_STRONG_SIM) strongOwnerMs += dur
                if (sc != null && sc <= OWNER_RESCUE_OTHER_MAX_SIM) strongOtherMs += dur
                rawPieces += turn.copy(speaker = sp)
                continue
            }

            val starts = ArrayList<Long>()
            var s = turn.startMs
            while (s + WINDOW_MS <= turn.endMs) {
                starts += s
                s += HOP_MS
            }
            val tail = turn.endMs - WINDOW_MS
            if (starts.isNotEmpty() && tail > starts.last()) starts += tail

            val cellCount = ceil(dur.toDouble() / CELL_MS.toDouble()).toInt().coerceAtLeast(1)
            val sumSim = FloatArray(cellCount)
            val counts = IntArray(cellCount)
            for (ws in starts) {
                val sim = scoreOwnerWindow(ws, (ws + WINDOW_MS).coerceAtMost(turn.endMs)) ?: continue
                val rel = (ws - turn.startMs).toDouble()
                val c0 = (rel / CELL_MS).roundToInt().coerceIn(0, cellCount - 1)
                val c1 = ((rel + WINDOW_MS) / CELL_MS).roundToInt().coerceIn(c0 + 1, cellCount)
                for (c in c0 until c1) {
                    sumSim[c] += sim
                    counts[c]++
                }
            }
            val firstCovered = (0 until cellCount).firstOrNull { counts[it] > 0 }
            if (firstCovered == null) {
                rawPieces += turn.copy(speaker = rawPieces.lastOrNull()?.speaker ?: 0)
                continue
            }
            val lastCovered = (cellCount - 1 downTo 0).first { counts[it] > 0 }
            val labels = IntArray(cellCount)
            for (c in firstCovered..lastCovered) {
                val avg = if (counts[c] > 0) sumSim[c] / counts[c] else midThreshold
                val cellDur = minOf(turn.endMs, turn.startMs + (c + 1) * CELL_MS) - (turn.startMs + c * CELL_MS)
                if (avg >= OWNER_RESCUE_STRONG_SIM) strongOwnerMs += cellDur
                if (avg <= OWNER_RESCUE_OTHER_MAX_SIM) strongOtherMs += cellDur
                labels[c] = if (avg >= midThreshold) 0 else 1
            }
            for (c in 0 until firstCovered) labels[c] = labels[firstCovered]
            for (c in (lastCovered + 1) until cellCount) labels[c] = labels[lastCovered]

            // Group runs and suppress tiny < MIN_RUN_MS flickers
            data class Run(val c0: Int, val c1: Int, var sp: Int)
            val runs = ArrayList<Run>()
            var c = 0
            while (c < cellCount) {
                var end = c
                while (end + 1 < cellCount && labels[end + 1] == labels[c]) end++
                runs += Run(c, end, labels[c])
                c = end + 1
            }
            for (i in runs.indices) {
                val r = runs[i]
                val rDur = minOf(turn.endMs, turn.startMs + (r.c1 + 1) * CELL_MS) - (turn.startMs + r.c0 * CELL_MS)
                if (rDur < MIN_RUN_MS && runs.size > 1) {
                    val prevSp = runs.getOrNull(i - 1)?.sp
                    val nextSp = runs.getOrNull(i + 1)?.sp
                    if (prevSp != null && prevSp == nextSp) r.sp = prevSp
                }
            }
            val turnPieces = ArrayList<DiarizationTurn>()
            for (r in runs) {
                val t0 = turn.startMs + r.c0 * CELL_MS
                val t1 = minOf(turn.endMs, turn.startMs + (r.c1 + 1) * CELL_MS)
                if (turnPieces.isNotEmpty() && turnPieces.last().speaker == r.sp) {
                    val prev = turnPieces.removeAt(turnPieces.lastIndex)
                    turnPieces += prev.copy(endMs = t1)
                } else {
                    turnPieces += DiarizationTurn(startMs = t0, endMs = t1, speaker = r.sp, confidence = turn.confidence)
                }
            }
            rawPieces += snapSplitBoundariesToPauses(turnPieces, pauseTimestampsMs)
        }

        if (strongOwnerMs < OWNER_RESCUE_MIN_EACH_MS || strongOtherMs < OWNER_RESCUE_MIN_EACH_MS) {
            return null
        }

        // Normalize speaker IDs in order of first appearance (0, 1).
        val merged = mergeAdjacentSameSpeaker(rawPieces)
        if (merged.map { it.speaker }.distinct().size < 2) return null
        val order = LinkedHashMap<Int, Int>()
        return merged.map { t -> t.copy(speaker = order.getOrPut(t.speaker) { order.size }) }
    }

    internal fun snapSplitBoundariesToPauses(
        pieces: List<DiarizationTurn>,
        pauseTimestampsMs: List<Long>,
    ): List<DiarizationTurn> {
        if (pieces.size <= 1 || pauseTimestampsMs.isEmpty()) return pieces
        val mutable = pieces.toMutableList()
        for (i in 0 until mutable.size - 1) {
            val left = mutable[i]
            val right = mutable[i + 1]
            if (left.speaker == right.speaker || left.endMs != right.startMs) continue
            val boundary = left.endMs
            val bestPause = pauseTimestampsMs
                .filter { p -> kotlin.math.abs(p - boundary) <= PAUSE_SNAP_RADIUS_MS }
                .minByOrNull { p -> kotlin.math.abs(p - boundary) }
                ?: continue
            if (bestPause - left.startMs >= MIN_PIECE_MS && right.endMs - bestPause >= MIN_PIECE_MS) {
                mutable[i] = left.copy(endMs = bestPause)
                mutable[i + 1] = right.copy(startMs = bestPause)
            }
        }
        return mutable
    }

    internal fun splitSingleTurn(
        turn: DiarizationTurn,
        speakers: List<Int>,
        ownIdx: Int,
        windowStarts: List<Long>,
        windowScores: List<FloatArray?>,
    ): List<DiarizationTurn> {
        val durMs = (turn.endMs - turn.startMs).coerceAtLeast(1L)
        val cellCount = ceil(durMs.toDouble() / CELL_MS.toDouble()).toInt().coerceAtLeast(1)
        val sums = Array(cellCount) { FloatArray(speakers.size) }
        val counts = IntArray(cellCount)

        for (wIdx in windowStarts.indices) {
            val row = windowScores.getOrNull(wIdx) ?: continue
            if (row.size != speakers.size) continue
            val relStart = (windowStarts[wIdx] - turn.startMs).toDouble()
            val c0 = (relStart / CELL_MS).roundToInt().coerceIn(0, cellCount - 1)
            val c1 = ((relStart + WINDOW_MS) / CELL_MS).roundToInt().coerceIn(c0 + 1, cellCount)
            for (c in c0 until c1) {
                for (k in speakers.indices) sums[c][k] += row[k]
                counts[c]++
            }
        }

        val firstCovered = (0 until cellCount).firstOrNull { counts[it] > 0 } ?: return listOf(turn)
        val lastCovered = (cellCount - 1 downTo 0).first { counts[it] > 0 }

        val labels = IntArray(cellCount) { ownIdx }
        for (c in firstCovered..lastCovered) {
            val cnt = counts[c]
            if (cnt <= 0) continue
            val ownScore = sums[c][ownIdx] / cnt
            var bestOther = -1
            var bestOtherScore = Float.NEGATIVE_INFINITY
            for (k in speakers.indices) {
                if (k == ownIdx) continue
                val sc = sums[c][k] / cnt
                if (sc > bestOtherScore) {
                    bestOtherScore = sc
                    bestOther = k
                }
            }
            if (bestOther >= 0 && bestOtherScore - ownScore >= SCORE_MARGIN) {
                labels[c] = bestOther
            }
        }
        for (c in 0 until firstCovered) labels[c] = labels[firstCovered]
        for (c in (lastCovered + 1) until cellCount) labels[c] = labels[lastCovered]

        // Group contiguous runs and revert short non-owner blips (< MIN_RUN_MS) back to ownIdx.
        data class Run(val c0: Int, val c1: Int, var spIdx: Int)
        val runs = ArrayList<Run>()
        var c = 0
        while (c < cellCount) {
            var end = c
            while (end + 1 < cellCount && labels[end + 1] == labels[c]) end++
            runs += Run(c, end, labels[c])
            c = end + 1
        }
        for (r in runs) {
            if (r.spIdx != ownIdx) {
                val rStart = turn.startMs + r.c0 * CELL_MS
                val rEnd = minOf(turn.endMs, turn.startMs + (r.c1 + 1) * CELL_MS)
                if (rEnd - rStart < MIN_RUN_MS) r.spIdx = ownIdx
            }
        }

        val pieces = ArrayList<DiarizationTurn>()
        for (r in runs) {
            val t0 = turn.startMs + r.c0 * CELL_MS
            val t1 = minOf(turn.endMs, turn.startMs + (r.c1 + 1) * CELL_MS)
            val sp = speakers[r.spIdx]
            if (pieces.isNotEmpty() && pieces.last().speaker == sp) {
                val prev = pieces.removeAt(pieces.lastIndex)
                pieces += prev.copy(endMs = t1)
            } else {
                pieces += DiarizationTurn(startMs = t0, endMs = t1, speaker = sp, confidence = turn.confidence)
            }
        }

        // Fold trailing/leading slivers shorter than MIN_PIECE_MS into their neighbour.
        var idx = 0
        while (pieces.size > 1 && idx < pieces.size) {
            val p = pieces[idx]
            if (p.endMs - p.startMs >= MIN_PIECE_MS) {
                idx++
                continue
            }
            if (idx > 0) {
                val prev = pieces[idx - 1]
                pieces[idx - 1] = prev.copy(endMs = p.endMs)
            } else {
                val next = pieces[1]
                pieces[1] = next.copy(startMs = p.startMs)
            }
            pieces.removeAt(idx)
        }
        return pieces
    }

    private fun mergeAdjacentSameSpeaker(turns: List<DiarizationTurn>): List<DiarizationTurn> {
        if (turns.size <= 1) return turns
        val out = ArrayList<DiarizationTurn>(turns.size)
        for (t in turns.sortedBy { it.startMs }) {
            val prev = out.lastOrNull()
            if (prev != null && prev.speaker == t.speaker && t.startMs - prev.endMs <= 600L) {
                out[out.lastIndex] = prev.copy(endMs = maxOf(prev.endMs, t.endMs))
            } else {
                out += t
            }
        }
        return out
    }
}

/**
 * Stores the phone owner's local averaged 192-dim voiceprint (`filesDir/my_voiceprint.bin`)
 * so Recall can automatically label the user as "You" across calls. 100% local, never uploaded.
 */
class VoiceProfileStore(context: Context) {
    private val file = File(context.applicationContext.filesDir, FILE_NAME)
    private val _sampleCount = MutableStateFlow(readSampleCount())
    val sampleCount: StateFlow<Int> = _sampleCount

    @Synchronized
    fun load(): FloatArray? {
        if (!file.exists()) return null
        return runCatching {
            val bytes = file.readBytes()
            if (bytes.size < 8 || (bytes.size - 4) % 4 != 0) return null
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val count = bb.int
            if (count <= 0) return null
            val dim = (bytes.size - 4) / 4
            val vec = FloatArray(dim) { bb.float }
            VectorCodec.l2Normalize(vec)
        }.getOrNull()
    }

    @Synchronized
    fun addSample(embedding: FloatArray): FloatArray {
        val unit = VectorCodec.l2Normalize(embedding)
        val existing = load()
        val oldCount = if (existing != null && existing.size == unit.size) readSampleCount() else 0
        val newCount = oldCount + 1
        val merged = if (existing != null && oldCount > 0 && existing.size == unit.size) {
            val raw = FloatArray(unit.size) { idx ->
                (existing[idx] * oldCount + unit[idx]) / newCount.toFloat()
            }
            VectorCodec.l2Normalize(raw)
        } else {
            unit
        }
        val bb = ByteBuffer.allocate(4 + merged.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        bb.putInt(newCount)
        for (v in merged) bb.putFloat(v)
        file.writeBytes(bb.array())
        _sampleCount.value = newCount
        return merged
    }

    @Synchronized
    fun clear() {
        file.delete()
        _sampleCount.value = 0
    }

    private fun readSampleCount(): Int {
        if (!file.exists()) return 0
        return runCatching {
            val bytes = file.readBytes()
            if (bytes.size < 8) return 0
            ByteBuffer.wrap(bytes, 0, 4).order(ByteOrder.LITTLE_ENDIAN).int.coerceAtLeast(0)
        }.getOrDefault(0)
    }

    private companion object {
        const val FILE_NAME = "my_voiceprint.bin"
    }
}

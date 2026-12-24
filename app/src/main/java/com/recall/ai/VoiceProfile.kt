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

    /**
     * Picks the speaker ID matching [ownerProfile] among [speakerVoices], requiring
     * cosine similarity >= [minSimilarity] and a margin >= [minMargin] over the runner-up.
     */
    fun pickOwner(
        ownerProfile: FloatArray,
        speakerVoices: Map<Int, FloatArray>,
        minSimilarity: Float = OWNER_MIN_SIMILARITY,
        minMargin: Float = OWNER_MIN_MARGIN,
    ): Int? {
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
        if (bestSim < minSimilarity) return null
        if (speakerVoices.size >= 2 && secondSim > -1.5f && (bestSim - secondSim) < minMargin) {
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
     * Re-splits turns using [scoreWindow], which returns cosine scores aligned with [speakers]
     * for `[winStartMs, winEndMs]`, or null if no embedding could be extracted.
     */
    fun resplit(
        turns: List<DiarizationTurn>,
        speakers: List<Int>,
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
            out += splitSingleTurn(turn, sortedSpeakers, ownIdx, starts, scores)
        }
        return mergeAdjacentSameSpeaker(out)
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

package io.github.joroizin.callrecorder.ai

import io.github.joroizin.callrecorder.data.TranscriptChunk
import io.github.joroizin.callrecorder.data.TranscriptSegment
import org.json.JSONObject

data class TranscriptOutput(
    val language: String?,
    val fullText: String,
    val segments: List<TranscriptSegment>,
)

/**
 * Parses JSON output from Llamatik's `WhisperBridge.transcribeWavSegments`:
 * `{"language":"he","segments":[{"text":"...","t0":0,"t1":1200,"speaker_turn_next":false}]}`
 */
object WhisperOutputParser {
    fun parse(rawJson: String): TranscriptOutput {
        val trimmed = rawJson.trim()
        if (trimmed.isEmpty()) return TranscriptOutput(null, "", emptyList())

        val obj = runCatching { JSONObject(trimmed) }.getOrNull()
        if (obj == null) {
            return TranscriptOutput(
                language = null,
                fullText = trimmed,
                segments = listOf(TranscriptSegment(trimmed, 0L, 0L)),
            )
        }

        if (obj.has("error")) {
            error("Whisper error: ${obj.optString("error")}")
        }

        val language = obj.optString("language", "").trim().takeIf { it.isNotEmpty() }
        val arr = obj.optJSONArray("segments")
        val segments = ArrayList<TranscriptSegment>()
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val item = arr.optJSONObject(i) ?: continue
                val text = item.optString("text", "").replace(Regex("""\s+"""), " ").trim()
                if (text.isNotEmpty()) {
                    val t0 = item.optLong("t0", 0L).coerceAtLeast(0L)
                    val t1 = item.optLong("t1", t0).coerceAtLeast(t0)
                    segments += TranscriptSegment(text = text, startMs = t0, endMs = t1)
                }
            }
        }
        val fullText = segments.joinToString(" ") { it.text }.trim()
        return TranscriptOutput(language = language, fullText = fullText, segments = segments)
    }
}

/**
 * Converts `sherpa-onnx` token-level output (`tokens` + per-token `timestamps` in seconds,
 * e.g. from NVIDIA Parakeet TDT) into clean sentence/phrase [TranscriptSegment]s for tap-to-seek
 * playback and timestamped Smart Search.
 */
object SherpaTokenSegmenter {
    private val SENTENCE_END = setOf('.', '?', '!')

    fun toSegments(
        fullText: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        maxSegmentMs: Long = 8_000L,
        pauseSplitMs: Long = 1_400L,
    ): List<TranscriptSegment> {
        val cleanFull = fullText.replace(Regex("""\s+"""), " ").trim()
        if (cleanFull.isEmpty()) return emptyList()
        if (tokens.isEmpty() || timestampsSec.isEmpty()) {
            return listOf(TranscriptSegment(text = cleanFull, startMs = 0L, endMs = 0L))
        }

        val count = minOf(tokens.size, timestampsSec.size)
        val segments = ArrayList<TranscriptSegment>()
        val sb = StringBuilder()
        var segStartMs = -1L
        var lastTokenMs = 0L

        fun flush(endMs: Long) {
            val text = sb.toString().replace(Regex("""\s+"""), " ").trim()
            if (text.isNotEmpty()) {
                val start = segStartMs.coerceAtLeast(0L)
                segments += TranscriptSegment(text = text, startMs = start, endMs = endMs.coerceAtLeast(start))
            }
            sb.clear()
            segStartMs = -1L
        }

        for (i in 0 until count) {
            val rawTok = tokens[i]
            val tokMs = (timestampsSec[i] * 1000f).toLong().coerceAtLeast(0L)
            if (segStartMs < 0L) {
                segStartMs = tokMs
            } else if (tokMs - lastTokenMs >= pauseSplitMs && sb.isNotEmpty()) {
                flush(lastTokenMs)
                segStartMs = tokMs
            }

            // SentencePiece tokens often prefix word starts with U+2581 ('▁').
            val normalized = rawTok.replace('\u2581', ' ')
            sb.append(normalized)
            lastTokenMs = tokMs

            val trimmedTail = normalized.trimEnd()
            val endsSentence = trimmedTail.isNotEmpty() && trimmedTail.last() in SENTENCE_END
            val hitDurationLimit = tokMs - segStartMs >= maxSegmentMs && (normalized.startsWith(' ') || normalized.endsWith(' '))
            if (endsSentence || hitDurationLimit) {
                val nextMs = if (i + 1 < count) {
                    (timestampsSec[i + 1] * 1000f).toLong().coerceAtLeast(tokMs)
                } else {
                    tokMs + 400L
                }
                flush(nextMs)
            }
        }
        flush(lastTokenMs + 400L)
        return segments.ifEmpty { listOf(TranscriptSegment(cleanFull, 0L, 0L)) }
    }
}

/**
 * Splits timestamped transcript segments into overlapping retrieval chunks so semantic search
 * can point directly to the exact moment in a call where a topic was discussed.
 */
object TranscriptChunker {
    fun chunk(
        recordingId: Long,
        segments: List<TranscriptSegment>,
        fallbackTranscript: String? = null,
        maxChars: Int = 420,
        overlapSegments: Int = 1,
    ): List<TranscriptChunk> {
        val cleanSegments = segments.filter { it.text.isNotBlank() }
        if (cleanSegments.isEmpty()) {
            val plain = fallbackTranscript?.trim().orEmpty()
            if (plain.isEmpty()) return emptyList()
            return chunkPlainText(recordingId, plain, maxChars)
        }

        val chunks = ArrayList<TranscriptChunk>()
        var startIdx = 0
        var chunkIdx = 0

        while (startIdx < cleanSegments.size) {
            val sb = StringBuilder()
            var endIdx = startIdx
            while (endIdx < cleanSegments.size) {
                val segText = cleanSegments[endIdx].text.trim()
                if (sb.isNotEmpty() && sb.length + 1 + segText.length > maxChars) break
                if (sb.isNotEmpty()) sb.append(' ')
                sb.append(segText)
                endIdx++
            }
            if (endIdx == startIdx) {
                sb.append(cleanSegments[startIdx].text.trim())
                endIdx = startIdx + 1
            }

            chunks += TranscriptChunk(
                recordingId = recordingId,
                chunkIndex = chunkIdx++,
                startMs = cleanSegments[startIdx].startMs,
                endMs = cleanSegments[endIdx - 1].endMs,
                text = sb.toString(),
            )

            if (endIdx >= cleanSegments.size) break
            val nextStart = (endIdx - overlapSegments).coerceAtLeast(startIdx + 1)
            startIdx = nextStart
        }

        return chunks
    }

    private fun chunkPlainText(recordingId: Long, text: String, maxChars: Int): List<TranscriptChunk> {
        val words = text.split(Regex("""\s+""")).filter { it.isNotEmpty() }
        val chunks = ArrayList<TranscriptChunk>()
        val sb = StringBuilder()
        var idx = 0
        for (w in words) {
            if (sb.isNotEmpty() && sb.length + 1 + w.length > maxChars) {
                chunks += TranscriptChunk(
                    recordingId = recordingId,
                    chunkIndex = idx++,
                    startMs = 0L,
                    endMs = 0L,
                    text = sb.toString(),
                )
                sb.clear()
            }
            if (sb.isNotEmpty()) sb.append(' ')
            sb.append(w)
        }
        if (sb.isNotEmpty()) {
            chunks += TranscriptChunk(
                recordingId = recordingId,
                chunkIndex = idx,
                startMs = 0L,
                endMs = 0L,
                text = sb.toString(),
            )
        }
        return chunks
    }
}

data class AudioWindow(
    val startSample: Int,
    val endSample: Int,
    val startMs: Long,
    val endMs: Long,
    val speaker: Int? = null,
)

data class DiarizationTurn(
    val startMs: Long,
    val endMs: Long,
    val speaker: Int,
)

/**
 * Splits long 16 kHz mono float audio into pause-aligned windows under Whisper's 30 s encoder limit,
 * choosing the lowest-energy pause in the search zone so words aren't cut in half.
 */
object AudioWindowSplitter {
    fun split(
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minWindowSec: Int = 22,
        maxWindowSec: Int = 29,
        silenceRmsThreshold: Float = 0.002f,
    ): List<AudioWindow> = splitRange(
        samples = samples,
        rangeStart = 0,
        rangeEnd = samples.size,
        sampleRate = sampleRate,
        minWindowSec = minWindowSec,
        maxWindowSec = maxWindowSec,
        silenceRmsThreshold = silenceRmsThreshold,
        speaker = null,
    )

    internal fun splitRange(
        samples: FloatArray,
        rangeStart: Int,
        rangeEnd: Int,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minWindowSec: Int = 18,
        maxWindowSec: Int = 28,
        silenceRmsThreshold: Float = 0.002f,
        speaker: Int? = null,
    ): List<AudioWindow> {
        val startBound = rangeStart.coerceIn(0, samples.size)
        val endBound = rangeEnd.coerceIn(startBound, samples.size)
        if (endBound <= startBound || sampleRate <= 0) return emptyList()

        val maxSamples = maxWindowSec * sampleRate
        val minSamples = minWindowSec * sampleRate
        val frameSamples = (sampleRate / 10).coerceAtLeast(1) // 100 ms frames

        val windows = ArrayList<AudioWindow>()
        var cursor = startBound
        while (cursor < endBound) {
            val remaining = endBound - cursor
            val end = if (remaining <= maxSamples) {
                endBound
            } else {
                val searchStart = (cursor + minSamples).coerceAtMost(endBound)
                val searchEnd = (cursor + maxSamples).coerceAtMost(endBound)
                findQuietestBoundary(samples, searchStart, searchEnd, frameSamples)
            }

            if (!isNearSilence(samples, cursor, end, silenceRmsThreshold)) {
                windows += AudioWindow(
                    startSample = cursor,
                    endSample = end,
                    startMs = (cursor.toLong() * 1000L) / sampleRate,
                    endMs = (end.toLong() * 1000L) / sampleRate,
                    speaker = speaker,
                )
            }
            if (end <= cursor) break
            cursor = end
        }
        return windows
    }

    /**
     * Detects midpoints (in ms, absolute to the recording) of quiet pauses (`>= minPauseMs`) inside
     * `[startSample, endSample)` using an adaptive noise floor, so sentence splits snap to real
     * speech pauses without requiring extra Whisper encoder passes.
     */
    fun findPauseTimestampsMs(
        samples: FloatArray,
        startSample: Int,
        endSample: Int,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minPauseMs: Int = 250,
        minSilenceRms: Float = 0.002f,
    ): List<Long> {
        val s0 = startSample.coerceIn(0, samples.size)
        val s1 = endSample.coerceIn(s0, samples.size)
        val frameSamples = (sampleRate / 20).coerceAtLeast(1) // 50 ms frames
        val frameCount = (s1 - s0) / frameSamples
        if (frameCount < 6) return emptyList()

        val rmsValues = FloatArray(frameCount)
        for (f in 0 until frameCount) {
            val fStart = s0 + f * frameSamples
            var sumSq = 0.0
            var i = fStart
            var n = 0
            while (i < fStart + frameSamples) {
                val v = samples[i].toDouble()
                sumSq += v * v
                n++
                i += 4
            }
            rmsValues[f] = kotlin.math.sqrt(sumSq / n.coerceAtLeast(1)).toFloat()
        }

        val sorted = rmsValues.copyOf().apply { sort() }
        val p15 = sorted[(frameCount * 0.15f).toInt().coerceIn(0, frameCount - 1)]
        val p85 = sorted[(frameCount * 0.85f).toInt().coerceIn(0, frameCount - 1)]
        if (p85 < minSilenceRms) return emptyList()
        val threshold = maxOf(minSilenceRms, minOf(p15 * 2.2f, p85 * 0.30f))

        val minQuietFrames = (minPauseMs / 50).coerceAtLeast(2)
        val pauses = ArrayList<Long>()
        var quietStart = -1
        for (f in 0 until frameCount) {
            if (rmsValues[f] <= threshold) {
                if (quietStart < 0) quietStart = f
            } else {
                if (quietStart >= 0) {
                    val runLen = f - quietStart
                    if (runLen >= minQuietFrames && quietStart > 0) {
                        val midSample = s0 + ((quietStart + f) * frameSamples) / 2
                        pauses += (midSample.toLong() * 1000L) / sampleRate
                    }
                    quietStart = -1
                }
            }
        }
        return pauses
    }

    internal fun isNearSilence(samples: FloatArray, start: Int, end: Int, threshold: Float): Boolean {
        val len = end - start
        if (len <= 0) return true
        // Stride by 8 samples for fast silence check without touching every sample.
        var sumSq = 0.0
        var count = 0
        var i = start
        while (i < end) {
            val v = samples[i].toDouble()
            sumSq += v * v
            count++
            i += 8
        }
        val rms = kotlin.math.sqrt(sumSq / count.coerceAtLeast(1))
        return rms < threshold.toDouble()
    }

    private fun findQuietestBoundary(
        samples: FloatArray,
        searchStart: Int,
        searchEnd: Int,
        frameSamples: Int,
    ): Int {
        var bestPos = searchEnd
        var bestEnergy = Double.MAX_VALUE
        var pos = searchStart
        while (pos + frameSamples <= searchEnd) {
            var sumSq = 0.0
            for (i in pos until pos + frameSamples) {
                val v = samples[i].toDouble()
                sumSq += v * v
            }
            if (sumSq < bestEnergy) {
                bestEnergy = sumSq
                bestPos = pos + frameSamples / 2
            }
            pos += frameSamples
        }
        return bestPos
    }
}

/**
 * Merges raw `sherpa-onnx` diarization turns into clean speaker-attributed [AudioWindow]s:
 * - Normalizes speaker IDs (`0`, `1`, ...) in order of first appearance in the call.
 * - Merges consecutive same-speaker turns separated by a short pause (`<= mergeGapMs`) up to `maxTurnSec`.
 * - Drops very short noise blips (`< minTurnMs`) and silent slices.
 * - Splits long single-speaker monologues (`> maxTurnSec`) at quietest pauses while preserving the speaker ID.
 */
object DiarizationTurnMerger {
    fun buildWindows(
        rawTurns: List<DiarizationTurn>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        mergeGapMs: Long = 1_200L,
        minTurnMs: Long = 350L,
        maxTurnSec: Int = 24,
        padMs: Long = 100L,
        silenceRmsThreshold: Float = 0.002f,
    ): List<AudioWindow> {
        if (rawTurns.isEmpty() || samples.isEmpty() || sampleRate <= 0) return emptyList()
        val totalMs = (samples.size.toLong() * 1000L) / sampleRate
        val sorted = rawTurns
            .filter { it.endMs > it.startMs }
            .sortedBy { it.startMs }
        if (sorted.isEmpty()) return emptyList()

        // Step 1: Merge consecutive turns from the same speaker when the pause is short.
        val maxTurnMs = maxTurnSec * 1000L
        val merged = ArrayList<DiarizationTurn>()
        for (turn in sorted) {
            val prev = merged.lastOrNull()
            if (
                prev != null &&
                prev.speaker == turn.speaker &&
                turn.startMs - prev.endMs <= mergeGapMs &&
                turn.endMs - prev.startMs <= maxTurnMs
            ) {
                merged[merged.lastIndex] = prev.copy(endMs = maxOf(prev.endMs, turn.endMs))
            } else {
                merged += turn
            }
        }

        // Step 2: Filter tiny blips & normalize speaker indices in order of appearance.
        val filtered = merged.filter { (it.endMs - it.startMs) >= minTurnMs }
        if (filtered.isEmpty()) return emptyList()

        val speakerMap = LinkedHashMap<Int, Int>()
        val normalized = filtered.map { turn ->
            val sp = speakerMap.getOrPut(turn.speaker) { speakerMap.size }
            turn.copy(speaker = sp)
        }

        // Step 3: Convert to AudioWindows with gentle edge padding (never crossing neighbor midpoints).
        val windows = ArrayList<AudioWindow>()
        for (i in normalized.indices) {
            val cur = normalized[i]
            val prevEnd = if (i > 0) normalized[i - 1].endMs else 0L
            val nextStart = if (i + 1 < normalized.size) normalized[i + 1].startMs else totalMs

            val paddedStartMs = maxOf(
                0L,
                cur.startMs - padMs,
                if (i > 0) (prevEnd + cur.startMs) / 2L else 0L,
            ).coerceAtMost(cur.startMs)
            val paddedEndMs = minOf(
                totalMs,
                cur.endMs + padMs,
                if (i + 1 < normalized.size) (cur.endMs + nextStart) / 2L else totalMs,
            ).coerceAtLeast(cur.endMs)

            val startSample = ((paddedStartMs * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
            val endSample = ((paddedEndMs * sampleRate) / 1000L).toInt().coerceIn(startSample, samples.size)
            if (endSample <= startSample) continue

            if (endSample - startSample > maxTurnSec * sampleRate) {
                windows += AudioWindowSplitter.splitRange(
                    samples = samples,
                    rangeStart = startSample,
                    rangeEnd = endSample,
                    sampleRate = sampleRate,
                    minWindowSec = (maxTurnSec - 6).coerceAtLeast(8),
                    maxWindowSec = maxTurnSec,
                    silenceRmsThreshold = silenceRmsThreshold,
                    speaker = cur.speaker,
                )
            } else if (!AudioWindowSplitter.isNearSilence(samples, startSample, endSample, silenceRmsThreshold)) {
                windows += AudioWindow(
                    startSample = startSample,
                    endSample = endSample,
                    startMs = paddedStartMs,
                    endMs = paddedEndMs,
                    speaker = cur.speaker,
                )
            }
        }
        return windows
    }

    /**
     * Assigns the best-overlapping normalized speaker ID from [rawTurns] to each existing
     * timestamped [TranscriptSegment] (used for Parakeet / whisper.cpp engines that decode full audio).
     */
    fun assignSpeakersToSegments(
        segments: List<TranscriptSegment>,
        rawTurns: List<DiarizationTurn>,
    ): List<TranscriptSegment> {
        if (segments.isEmpty() || rawTurns.isEmpty()) return segments
        val sortedTurns = rawTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        if (sortedTurns.isEmpty()) return segments

        val speakerMap = LinkedHashMap<Int, Int>()
        return segments.map { seg ->
            val segStart = seg.startMs
            val segEnd = seg.endMs.coerceAtLeast(segStart + 1L)
            val overlapBySpeaker = HashMap<Int, Long>()
            for (t in sortedTurns) {
                if (t.endMs <= segStart) continue
                if (t.startMs >= segEnd) break
                val ov = minOf(segEnd, t.endMs) - maxOf(segStart, t.startMs)
                if (ov > 0L) {
                    overlapBySpeaker[t.speaker] = (overlapBySpeaker[t.speaker] ?: 0L) + ov
                }
            }
            val bestRaw = overlapBySpeaker.maxByOrNull { it.value }?.key
                ?: sortedTurns.minByOrNull { t ->
                    val mid = (segStart + segEnd) / 2L
                    when {
                        mid < t.startMs -> t.startMs - mid
                        mid > t.endMs -> mid - t.endMs
                        else -> 0L
                    }
                }?.speaker
            val mapped = bestRaw?.let { raw -> speakerMap.getOrPut(raw) { speakerMap.size } }
            seg.copy(speaker = mapped)
        }
    }
}

/**
 * Splits a multi-sentence Whisper window transcript into fine-grained, pause-aligned
 * [TranscriptSegment]s so users can jump straight to individual sentences without extra STT passes.
 */
object SentenceSegmentSplitter {
    private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[.?!\n])\s+""")

    fun splitWindowText(
        text: String,
        startMs: Long,
        endMs: Long,
        speaker: Int? = null,
        pauseTimestampsMs: List<Long> = emptyList(),
        longClauseThresholdChars: Int = 110,
    ): List<TranscriptSegment> {
        val clean = text.replace(Regex("""\s+"""), " ").trim()
        if (clean.isEmpty()) return emptyList()
        val safeEnd = endMs.coerceAtLeast(startMs)
        val duration = safeEnd - startMs

        val rawParts = clean.split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        val expanded = ArrayList<String>()
        for (part in rawParts) {
            if (part.length > longClauseThresholdChars) {
                expanded += splitLongClause(part, longClauseThresholdChars)
            } else {
                expanded += part
            }
        }

        // Merge tiny fragments (e.g. "כן.") into the previous sentence if very short.
        val mergedParts = ArrayList<String>()
        for (part in expanded) {
            if (part.length < 6 && mergedParts.isNotEmpty() && mergedParts.last().length < 70) {
                mergedParts[mergedParts.lastIndex] = "${mergedParts.last()} $part"
            } else {
                mergedParts += part
            }
        }

        if (mergedParts.size <= 1 || duration <= 1_000L) {
            return listOf(TranscriptSegment(text = clean, startMs = startMs, endMs = safeEnd, speaker = speaker))
        }

        val weights = mergedParts.map { p -> p.count { !it.isWhitespace() }.coerceAtLeast(1) }
        val totalWeight = weights.sum().coerceAtLeast(1)
        val usablePauses = pauseTimestampsMs.filter { it > startMs + 300L && it < safeEnd - 300L }.sorted()

        val boundaries = LongArray(mergedParts.size + 1)
        boundaries[0] = startMs
        boundaries[mergedParts.size] = safeEnd

        var cumWeight = 0
        for (i in 0 until mergedParts.size - 1) {
            cumWeight += weights[i]
            val idealMs = startMs + (duration * cumWeight) / totalWeight
            val prevBound = boundaries[i] + 250L
            val maxBound = safeEnd - 250L * (mergedParts.size - 1 - i)
            val snapped = usablePauses
                .filter { it in prevBound..maxBound && kotlin.math.abs(it - idealMs) <= 1_800L }
                .minByOrNull { kotlin.math.abs(it - idealMs) }
                ?: idealMs.coerceIn(prevBound.coerceAtMost(safeEnd), maxBound.coerceAtLeast(prevBound.coerceAtMost(safeEnd)))
            boundaries[i + 1] = snapped
        }

        return mergedParts.indices.map { i ->
            val segStart = boundaries[i]
            val segEnd = boundaries[i + 1].coerceAtLeast(segStart)
            TranscriptSegment(
                text = mergedParts[i],
                startMs = segStart,
                endMs = segEnd,
                speaker = speaker,
            )
        }
    }

    private fun splitLongClause(sentence: String, maxChars: Int): List<String> {
        val out = ArrayList<String>()
        var remaining = sentence.trim()
        while (remaining.length > maxChars) {
            val target = remaining.length / 2
            var splitIdx = -1
            var bestDist = Int.MAX_VALUE
            for (i in 20 until remaining.length - 15) {
                val ch = remaining[i]
                if ((ch == ',' || ch == ';' || ch == ':' || ch == '–' || ch == '—') &&
                    i + 1 < remaining.length && remaining[i + 1].isWhitespace()
                ) {
                    val d = kotlin.math.abs(i - target)
                    if (d < bestDist) {
                        bestDist = d
                        splitIdx = i + 1
                    }
                }
            }
            if (splitIdx < 0) {
                // Fall back to the space closest to the midpoint.
                val spaceIdx = remaining.indexOf(' ', startIndex = target.coerceAtMost(remaining.length - 1))
                val prevSpaceIdx = remaining.lastIndexOf(' ', startIndex = target.coerceAtMost(remaining.length - 1))
                splitIdx = when {
                    spaceIdx > 0 && prevSpaceIdx > 0 ->
                        if (spaceIdx - target < target - prevSpaceIdx) spaceIdx else prevSpaceIdx
                    spaceIdx > 0 -> spaceIdx
                    prevSpaceIdx > 0 -> prevSpaceIdx
                    else -> -1
                }
            }
            if (splitIdx <= 0 || splitIdx >= remaining.length - 1) break
            out += remaining.substring(0, splitIdx).trim()
            remaining = remaining.substring(splitIdx).trim()
        }
        if (remaining.isNotEmpty()) out += remaining
        return out
    }
}

/**
 * Estimates an intra-segment audio seek position when the user taps a specific word inside a
 * transcript bubble (works seamlessly for both RTL Hebrew and LTR English text).
 */
object WordSeekEstimator {
    data class WordTarget(
        val wordStartChar: Int,
        val wordEndChar: Int,
        val seekMs: Long,
    )

    fun estimateForCharOffset(
        text: String,
        charOffset: Int,
        startMs: Long,
        endMs: Long,
    ): WordTarget {
        if (text.isEmpty()) return WordTarget(0, 0, startMs)
        val clamped = charOffset.coerceIn(0, text.length - 1)

        // Expand to enclosing non-whitespace word (if user tapped whitespace, snap to nearest word).
        var idx = clamped
        if (text[idx].isWhitespace()) {
            var right = idx
            while (right < text.length && text[right].isWhitespace()) right++
            idx = if (right < text.length) right else {
                var left = idx
                while (left > 0 && text[left].isWhitespace()) left--
                left
            }
        }
        var wordStart = idx
        while (wordStart > 0 && !text[wordStart - 1].isWhitespace()) wordStart--
        var wordEnd = idx + 1
        while (wordEnd < text.length && !text[wordEnd].isWhitespace()) wordEnd++

        val safeEnd = endMs.coerceAtLeast(startMs)
        val duration = safeEnd - startMs
        if (duration <= 0L) return WordTarget(wordStart, wordEnd, startMs)

        var nonWsBefore = 0
        var totalNonWs = 0
        for (i in text.indices) {
            if (!text[i].isWhitespace()) {
                if (i < wordStart) nonWsBefore++
                totalNonWs++
            }
        }
        val fraction = if (totalNonWs <= 1) 0.0 else nonWsBefore.toDouble() / totalNonWs.toDouble()
        val seekMs = (startMs + (duration * fraction).toLong()).coerceIn(startMs, safeEnd)
        return WordTarget(wordStartChar = wordStart, wordEndChar = wordEnd, seekMs = seekMs)
    }
}

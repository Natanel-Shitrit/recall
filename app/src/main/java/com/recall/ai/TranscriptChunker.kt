package com.recall.ai

import com.recall.data.TranscriptChunk
import com.recall.data.TranscriptSegment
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
    private val CLAUSE_END = setOf(',', ';', ':', '–', '—')

    private data class TimedWord(
        val text: String,
        val startMs: Long,
        val endMs: Long,
        var speaker: Int = -1,
    )

    /**
     * Aligns clean words from [cleanFull] onto token-level timestamps from `sherpa-onnx`.
     *
     * Important for Whisper + Hebrew: `sherpa-onnx` passes individual byte-level BPE tokens across
     * JNI, so a 2-byte UTF-8 Hebrew letter split across two tokens can produce invalid UTF-8 /
     * replacement chars in `tokens[i]`, whereas `result.text` (`cleanFull`) is concatenated in C++
     * before UTF-8 conversion and is always intact. Extracting word-start timestamps from `tokens`
     * (ASCII `' '` / SentencePiece `'▁'` prefixes are never split) and attaching them to the clean
     * words from `cleanFull` keeps Hebrew text 100% lossless AND preserves any post-processing
     * (`stripRepetitionLoops` / overlap dedup).
     *
     * Also caps each token's effective duration (`<= 450 ms`) and never stretches a word's `endMs`
     * across an inter-turn silence gap to the next word's `startMs`, preventing the last word before
     * a pause from drifting into the next speaker's diarization turn.
     */
    private fun alignWordsToTokenTimestamps(
        cleanFull: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        durationsSec: FloatArray,
        windowOffsetMs: Long,
    ): List<TimedWord> {
        val cleanWords = cleanFull.split(' ').filter { it.isNotEmpty() }
        if (cleanWords.isEmpty()) return emptyList()
        val count = minOf(tokens.size, timestampsSec.size)
        if (count == 0) return emptyList()

        // Group tokens into word-level [startMs, endMs] spans using space / '▁' boundaries.
        val tokenSpans = ArrayList<Pair<Long, Long>>()
        var spanStartMs = -1L
        var spanEndMs = 0L

        fun flushSpan(nextStartMs: Long?) {
            if (spanStartMs >= 0L) {
                val naturalEnd = spanEndMs.coerceAtLeast(spanStartMs + 120L)
                // Never stretch a word across a silence gap to nextStartMs — only tighten if nextStartMs is earlier.
                val end = if (nextStartMs != null) {
                    minOf(naturalEnd, nextStartMs).coerceAtLeast(spanStartMs + 40L)
                } else {
                    naturalEnd
                }
                tokenSpans += (windowOffsetMs + spanStartMs) to (windowOffsetMs + end)
            }
            spanStartMs = -1L
            spanEndMs = 0L
        }

        for (i in 0 until count) {
            val raw = tokens[i]
            val tokMs = (timestampsSec[i] * 1000f).toLong().coerceAtLeast(0L)
            // Cap single-token DTW duration at 450 ms because Whisper DTW assigns any inter-word
            // silence gap to the preceding token's duration.
            val durMs = if (i < durationsSec.size && durationsSec[i] > 0f) {
                (durationsSec[i] * 1000f).toLong().coerceIn(60L, 450L)
            } else {
                120L
            }
            val startsNewWord = raw.startsWith('\u2581') || raw.startsWith(' ')
            if (startsNewWord && spanStartMs >= 0L) {
                flushSpan(tokMs)
            }
            // Note: even if a partial-byte UTF-8 token became empty or '\uFFFD' after JNI conversion,
            // it still belongs to the current word and contributes its timestamp/duration.
            val normalized = raw.replace('\u2581', ' ')
            if (normalized.isBlank() && raw.isNotEmpty()) {
                // Pure whitespace token: ends previous word without starting a new one.
                if (spanStartMs >= 0L) flushSpan(tokMs)
                continue
            }
            if (spanStartMs < 0L) spanStartMs = tokMs
            spanEndMs = maxOf(spanEndMs, tokMs + durMs)
        }
        flushSpan(null)

        if (tokenSpans.isEmpty()) {
            val firstMs = windowOffsetMs + (timestampsSec[0] * 1000f).toLong().coerceAtLeast(0L)
            val lastMs = windowOffsetMs + (timestampsSec[count - 1] * 1000f).toLong().coerceAtLeast(0L) + 250L
            tokenSpans += firstMs to lastMs.coerceAtLeast(firstMs)
        }

        if (tokenSpans.size == cleanWords.size) {
            return cleanWords.indices.map { i ->
                val (s, e) = tokenSpans[i]
                TimedWord(cleanWords[i], s, e)
            }
        }

        // Counts differ slightly (e.g. multi-space token, punctuation, or repetition-loop trim):
        // map monotonically onto the exact token-span timeline by proportional word index.
        val out = ArrayList<TimedWord>(cleanWords.size)
        val nWords = cleanWords.size
        val nSpans = tokenSpans.size
        for (i in 0 until nWords) {
            val sIdx = ((i * nSpans) / nWords).coerceIn(0, nSpans - 1)
            val eIdx = ((((i + 1) * nSpans) - 1) / nWords).coerceIn(sIdx, nSpans - 1)
            val s = tokenSpans[sIdx].first
            val e = tokenSpans[eIdx].second.coerceAtLeast(s)
            out += TimedWord(cleanWords[i], s, e)
        }
        return out
    }

    fun toSegments(
        fullText: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        durationsSec: FloatArray = FloatArray(0),
        maxSegmentMs: Long = 8_000L,
        pauseSplitMs: Long = 1_400L,
    ): List<TranscriptSegment> {
        val cleanFull = fullText.replace(Regex("""\s+"""), " ").trim()
        if (cleanFull.isEmpty()) return emptyList()
        if (tokens.isEmpty() || timestampsSec.isEmpty()) {
            return listOf(TranscriptSegment(text = cleanFull, startMs = 0L, endMs = 0L))
        }

        val words = alignWordsToTokenTimestamps(cleanFull, tokens, timestampsSec, durationsSec, windowOffsetMs = 0L)
        if (words.isEmpty()) return listOf(TranscriptSegment(cleanFull, 0L, 0L))

        val segments = ArrayList<TranscriptSegment>()
        val sb = StringBuilder()
        var segStart = words[0].startMs
        var segEnd = words[0].endMs

        fun flush() {
            val t = sb.toString().trim()
            if (t.isNotEmpty()) {
                segments += TranscriptSegment(text = t, startMs = segStart, endMs = segEnd.coerceAtLeast(segStart))
            }
            sb.clear()
        }

        for (i in words.indices) {
            val w = words[i]
            val longPause = sb.isNotEmpty() && (w.startMs - segEnd >= pauseSplitMs)
            val hitDuration = sb.isNotEmpty() && (w.startMs - segStart >= maxSegmentMs)
            if (longPause || hitDuration) {
                flush()
                segStart = w.startMs
            }
            if (sb.isNotEmpty()) sb.append(' ')
            sb.append(w.text)
            segEnd = w.endMs
            if (w.text.lastOrNull() in SENTENCE_END) {
                flush()
                if (i + 1 < words.size) segStart = words[i + 1].startMs
            }
        }
        flush()
        return segments.ifEmpty { listOf(TranscriptSegment(cleanFull, 0L, 0L)) }
    }

    /**
     * Word-level speaker alignment for token-timestamped ASR outputs (e.g. cross-attention DTW
     * Whisper or Parakeet TDT). Aligns clean words from [fullText] onto exact token timestamps,
     * tags each word with the active [DiarizationTurn] at its midpoint, applies 1-word mid-sentence
     * hysteresis so boundary jitter never splits a phrase, and groups consecutive same-speaker
     * words into clean bubbles.
     */
    fun toSpeakerAttributedSegments(
        fullText: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        diarizationTurns: List<DiarizationTurn>,
        windowOffsetMs: Long = 0L,
        durationsSec: FloatArray = FloatArray(0),
        maxSegmentMs: Long = 8_000L,
        pauseSplitMs: Long = 1_200L,
    ): List<TranscriptSegment> {
        if (diarizationTurns.isEmpty()) {
            return toSegments(fullText, tokens, timestampsSec, durationsSec, maxSegmentMs, pauseSplitMs).map { seg ->
                seg.copy(startMs = windowOffsetMs + seg.startMs, endMs = windowOffsetMs + seg.endMs)
            }
        }
        val cleanFull = fullText.replace(Regex("""\s+"""), " ").trim()
        if (cleanFull.isEmpty()) return emptyList()
        if (tokens.isEmpty() || timestampsSec.isEmpty()) {
            val base = listOf(TranscriptSegment(cleanFull, windowOffsetMs, windowOffsetMs))
            return DiarizationTurnMerger.assignSpeakersToSegments(base, diarizationTurns)
        }

        // Step 1: Align clean words from fullText onto exact [startMs, endMs] token timestamps.
        val words = alignWordsToTokenTimestamps(cleanFull, tokens, timestampsSec, durationsSec, windowOffsetMs)
        if (words.isEmpty()) {
            val base = listOf(TranscriptSegment(cleanFull, windowOffsetMs, windowOffsetMs))
            return DiarizationTurnMerger.assignSpeakersToSegments(base, diarizationTurns)
        }

        // Step 2: Assign speaker to each word via overlap-weighted diarization turns (never firstOrNull,
        // which biased toward the earlier speaker whenever adjacent turns touch or overlap slightly).
        // Build speakerMap from global sortedTurns order (NOT per-window word order!) so speaker IDs
        // never flip between Window 1 and Window 2 when a different speaker starts the next window.
        val sortedTurns = diarizationTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        val speakerMap = LinkedHashMap<Int, Int>()
        for (t in sortedTurns) {
            speakerMap.getOrPut(t.speaker) { speakerMap.size }
        }
        for (w in words) {
            val wStart = w.startMs
            val wEnd = w.endMs.coerceAtLeast(wStart + 40L)
            val mid = (wStart + wEnd) / 2L
            val overlapByRaw = HashMap<Int, Long>()
            for (t in sortedTurns) {
                if (t.endMs <= wStart) continue
                if (t.startMs >= wEnd) break
                val ov = minOf(wEnd, t.endMs) - maxOf(wStart, t.startMs)
                if (ov > 0L) {
                    overlapByRaw[t.speaker] = (overlapByRaw[t.speaker] ?: 0L) + ov
                }
            }
            val rawSp = if (overlapByRaw.isNotEmpty()) {
                overlapByRaw.maxByOrNull { (sp, dur) ->
                    // Tie-break equal overlap by turn whose interior is closer to word midpoint.
                    val interiorBonus = sortedTurns
                        .filter { it.speaker == sp && mid in it.startMs..it.endMs }
                        .maxOfOrNull { minOf(mid - it.startMs, it.endMs - mid) }
                        ?: 0L
                    dur * 1_000L + interiorBonus.coerceAtMost(999L)
                }?.key ?: 0
            } else {
                sortedTurns.minByOrNull { t ->
                    when {
                        mid < t.startMs -> t.startMs - mid
                        mid > t.endMs -> mid - t.endMs
                        else -> 0L
                    }
                }?.speaker ?: 0
            }
            w.speaker = speakerMap.getOrPut(rawSp) { speakerMap.size }
        }

        // Step 3: 1-word mid-sentence hysteresis (avoid a single boundary word flipping speakers).
        for (i in 1 until words.size - 1) {
            val prev = words[i - 1]
            val cur = words[i]
            val next = words[i + 1]
            if (prev.speaker == next.speaker && cur.speaker != prev.speaker) {
                val prevEndedSentence = prev.text.lastOrNull() in SENTENCE_END
                val curEndedSentence = cur.text.lastOrNull() in SENTENCE_END
                val gapBefore = cur.startMs - prev.endMs
                val gapAfter = next.startMs - cur.endMs
                if (!prevEndedSentence && !curEndedSentence && gapBefore < 350L && gapAfter < 350L) {
                    cur.speaker = prev.speaker
                }
            }
        }

        // Step 3.5: Snap speaker transitions to nearby sentence/clause/pause boundaries (within
        // +/- 2 words and +/- 700 ms) to absorb Whisper DTW + diarization edge jitter so neither
        // the start nor the end of an adjacent speaker's sentence bleeds into the other speaker.
        snapSpeakerTransitionsToBoundaries(words)

        // Step 4: Group consecutive same-speaker words into clean sentence/phrase segments,
        // and detect simultaneous overlapping speakers from powerset diarization turns.
        val segments = ArrayList<TranscriptSegment>()
        val segText = StringBuilder()
        var segStart = words[0].startMs
        var segEnd = words[0].endMs
        var segSpeaker = words[0].speaker

        fun findOverlapSpeakers(startMs: Long, endMs: Long, primarySpeaker: Int): List<Int> {
            val safeEnd = endMs.coerceAtLeast(startMs + 1L)
            val overlapDur = HashMap<Int, Long>()
            for (t in sortedTurns) {
                if (t.endMs <= startMs) continue
                if (t.startMs >= safeEnd) break
                val mapped = speakerMap[t.speaker] ?: continue
                if (mapped == primarySpeaker) continue
                val ov = minOf(safeEnd, t.endMs) - maxOf(startMs, t.startMs)
                if (ov > 0L) {
                    overlapDur[mapped] = (overlapDur[mapped] ?: 0L) + ov
                }
            }
            return overlapDur.entries
                .filter { it.value >= 350L }
                .sortedByDescending { it.value }
                .map { it.key }
        }

        fun flushSeg() {
            val t = segText.toString().replace(Regex("""\s+"""), " ").trim()
            if (t.isNotEmpty()) {
                val finalEnd = segEnd.coerceAtLeast(segStart)
                segments += TranscriptSegment(
                    text = t,
                    startMs = segStart,
                    endMs = finalEnd,
                    speaker = segSpeaker,
                    overlapSpeakers = findOverlapSpeakers(segStart, finalEnd, segSpeaker),
                )
            }
            segText.clear()
        }

        for (i in words.indices) {
            val w = words[i]
            val speakerChanged = segText.isNotEmpty() && w.speaker != segSpeaker
            val longPause = segText.isNotEmpty() && (w.startMs - segEnd >= pauseSplitMs)
            val hitDuration = segText.isNotEmpty() && (w.startMs - segStart >= maxSegmentMs)
            if (speakerChanged || longPause || hitDuration) {
                flushSeg()
                segStart = w.startMs
                segSpeaker = w.speaker
            }
            if (segText.isNotEmpty()) segText.append(' ')
            segText.append(w.text)
            segEnd = w.endMs
            if (w.text.lastOrNull() in SENTENCE_END) {
                flushSeg()
                if (i + 1 < words.size) {
                    segStart = words[i + 1].startMs
                    segSpeaker = words[i + 1].speaker
                }
            }
        }
        flushSeg()
        return segments
    }

    /**
     * Adjusts each speaker-change boundary `k` (between `words[k - 1]` and `words[k]`) by at most
     * ±2 words (and ±700 ms) onto a much stronger natural boundary (sentence end `.?!`, clause
     * punctuation `,;:`, or an inter-word pause `>= 180 ms`), without crossing adjacent transitions
     * or collapsing an entire turn. Fixes boundary word bleeding in both directions when two
     * speakers talk closely back-to-back.
     */
    private fun snapSpeakerTransitionsToBoundaries(words: List<TimedWord>) {
        if (words.size < 3) return
        val maxShiftWords = 2
        val maxShiftMs = 700L

        // Find current transition indices (where words[k - 1].speaker != words[k].speaker).
        val transitions = ArrayList<Int>()
        for (k in 1 until words.size) {
            if (words[k].speaker != words[k - 1].speaker) transitions += k
        }
        if (transitions.isEmpty()) return

        fun boundaryScore(splitIdx: Int): Double {
            val left = words[splitIdx - 1]
            val right = words[splitIdx]
            val lastChar = left.text.lastOrNull()
            var score = when {
                lastChar in SENTENCE_END -> 100.0
                lastChar in CLAUSE_END -> 35.0
                else -> 0.0
            }
            val gapMs = (right.startMs - left.endMs).coerceAtLeast(0L)
            if (gapMs >= 180L) {
                score += minOf(45.0, (gapMs - 100L) / 10.0)
            }
            return score
        }

        // Snapshot original run boundaries so each transition stays strictly inside its own two runs.
        for (tIdx in transitions.indices) {
            val k = transitions[tIdx]
            val prevRunStart = if (tIdx > 0) transitions[tIdx - 1] else 0
            val nextRunEnd = if (tIdx + 1 < transitions.size) transitions[tIdx + 1] else words.size
            val prevSpeaker = words[k - 1].speaker
            val nextSpeaker = words[k].speaker
            if (prevSpeaker == nextSpeaker) continue

            // If k is already right on a sentence boundary, leave it untouched.
            if (words[k - 1].text.lastOrNull() in SENTENCE_END) continue

            val kTimeMs = words[k].startMs
            val curScore = boundaryScore(k)
            val lo = maxOf(prevRunStart + 1, k - maxShiftWords)
            val hi = minOf(nextRunEnd - 1, k + maxShiftWords)

            var bestIdx = k
            var bestEffective = curScore
            for (cand in lo..hi) {
                if (cand == k) continue
                val timeDelta = kotlin.math.abs(words[cand].startMs - kTimeMs)
                if (timeDelta > maxShiftMs) continue
                // Never jump past an intermediate sentence end between k and cand.
                val crossesSentence = if (cand < k) {
                    (cand until k - 1).any { words[it].text.lastOrNull() in SENTENCE_END }
                } else {
                    (k until cand - 1).any { words[it].text.lastOrNull() in SENTENCE_END }
                }
                if (crossesSentence) continue

                val wordPenalty = kotlin.math.abs(cand - k) * 6.0
                val effective = boundaryScore(cand) - wordPenalty
                if (effective > bestEffective + 15.0) {
                    bestEffective = effective
                    bestIdx = cand
                }
            }

            if (bestIdx < k) {
                // Earlier speaker bled onto the start of next speaker's sentence -> shift [bestIdx..k-1] to nextSpeaker.
                for (i in bestIdx until k) words[i].speaker = nextSpeaker
                transitions[tIdx] = bestIdx
            } else if (bestIdx > k) {
                // Next speaker stole the end of previous speaker's sentence -> shift [k..bestIdx-1] to prevSpeaker.
                for (i in k until bestIdx) words[i].speaker = prevSpeaker
                transitions[tIdx] = bestIdx
            } else {
                // Window-edge guard: if a single dangling word at the very start or end of a window
                // was split off mid-sentence with no pause, attach it to the continuing sentence.
                val gapAtK = (words[k].startMs - words[k - 1].endMs).coerceAtLeast(0L)
                if (tIdx == 0 && k == 1 && nextRunEnd >= 3 && gapAtK < 250L && words[0].text.lastOrNull() !in CLAUSE_END) {
                    words[0].speaker = nextSpeaker
                    transitions[tIdx] = 0
                } else if (tIdx == transitions.lastIndex && k == words.size - 1 && (k - prevRunStart) >= 2 && gapAtK < 250L) {
                    words[k].speaker = prevSpeaker
                    transitions[tIdx] = words.size
                }
            }
        }
    }
}

/**
 * Pure-Kotlin post-processing helpers for transcripts:
 * - [stripRepetitionLoops]: collapses Whisper hallucination loops (>= 3 consecutive identical 1..6-word n-grams).
 * - [mergeOverlappingText]: deduplicates boundary words when a long unbroken monologue is decoded with overlap.
 */
object TranscriptPostProcessor {
    fun stripRepetitionLoops(text: String): String {
        val clean = text.replace(Regex("""\s+"""), " ").trim()
        if (clean.isEmpty()) return ""
        val words = clean.split(' ').toMutableList()
        if (words.size < 3) return clean

        var changed = true
        while (changed) {
            changed = false
            outer@ for (n in 1..6) {
                if (words.size < n * 3) continue
                var i = 0
                while (i + n * 3 <= words.size) {
                    var repeats = 1
                    while (i + (repeats + 1) * n <= words.size && slicesEqual(words, i, i + repeats * n, n)) {
                        repeats++
                    }
                    if (repeats >= 3) {
                        // Keep a single occurrence of the repeated phrase and remove the hallucinated copies.
                        val removeStart = i + n
                        val removeEnd = i + repeats * n
                        words.subList(removeStart, removeEnd).clear()
                        changed = true
                        break@outer
                    }
                    i++
                }
            }
        }
        return words.joinToString(" ").trim()
    }

    /**
     * Merges [nextText] onto [prevText] when decoded from overlapping audio windows, stripping up
     * to 12 overlapping boundary words via case/punctuation-insensitive suffix-prefix matching.
     */
    fun mergeOverlappingText(prevText: String, nextText: String): String {
        val a = prevText.trim()
        val b = nextText.trim()
        if (a.isEmpty()) return b
        if (b.isEmpty()) return a

        val aWords = a.split(Regex("""\s+"""))
        val bWords = b.split(Regex("""\s+"""))
        val maxOverlap = minOf(12, aWords.size, bWords.size)
        for (len in maxOverlap downTo 1) {
            var match = true
            for (k in 0 until len) {
                val wa = normalizeWord(aWords[aWords.size - len + k])
                val wb = normalizeWord(bWords[k])
                if (wa.isEmpty() || wa != wb) {
                    match = false
                    break
                }
            }
            if (match) {
                val tail = bWords.drop(len).joinToString(" ")
                return if (tail.isEmpty()) a else "$a $tail"
            }
        }
        return "$a $b"
    }

    private fun slicesEqual(words: List<String>, aStart: Int, bStart: Int, len: Int): Boolean {
        for (k in 0 until len) {
            if (normalizeWord(words[aStart + k]) != normalizeWord(words[bStart + k])) return false
        }
        return true
    }

    private fun normalizeWord(word: String): String =
        word.trim('.', ',', '?', '!', ':', ';', '"', '\'', '(', ')', '-', '–', '—').lowercase()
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
    val confidence: Float = 1.0f,
)

/**
 * Groups neural Silero VAD speech intervals (`Pair(startMs, endMs)`) into clean ASR decoding
 * windows, stripping ringtones/dial tones/dead air before STT. Uses a gentle overlap ONLY if a
 * single unbroken speech segment exceeds [maxWindowSec].
 */
object VadWindowBuilder {
    fun buildWindows(
        speechSpansMs: List<Pair<Long, Long>>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minWindowSec: Int = 14,
        maxWindowSec: Int = 22,
        longSilenceBreakMs: Long = 2_000L,
        padMs: Long = 140L,
        overlapOnLongMonologueMs: Long = 2_000L,
    ): List<AudioWindow> {
        if (speechSpansMs.isEmpty() || samples.isEmpty() || sampleRate <= 0) return emptyList()
        val totalMs = (samples.size.toLong() * 1000L) / sampleRate
        val sorted = speechSpansMs
            .mapNotNull { (s, e) ->
                val cs = s.coerceIn(0L, totalMs)
                val ce = e.coerceIn(cs, totalMs)
                if (ce - cs >= 150L) cs to ce else null
            }
            .sortedBy { it.first }
        if (sorted.isEmpty()) return emptyList()

        val minWinMs = minWindowSec * 1000L
        val maxWinMs = maxWindowSec * 1000L
        val grouped = ArrayList<Pair<Long, Long>>()
        var curStart = sorted[0].first
        var curEnd = sorted[0].second

        for (i in 1 until sorted.size) {
            val (s, e) = sorted[i]
            val gap = s - curEnd
            val proposed = maxOf(curEnd, e) - curStart
            val currentSpan = curEnd - curStart
            if (proposed > maxWinMs || (gap >= longSilenceBreakMs && currentSpan >= 4_000L) || (currentSpan >= minWinMs && gap >= 450L)) {
                grouped += curStart to curEnd
                curStart = s
                curEnd = e
            } else {
                curEnd = maxOf(curEnd, e)
            }
        }
        grouped += curStart to curEnd

        val windows = ArrayList<AudioWindow>(grouped.size)
        for (i in grouped.indices) {
            val (gStart, gEnd) = grouped[i]
            val prevEnd = if (i > 0) grouped[i - 1].second else 0L
            val nextStart = if (i + 1 < grouped.size) grouped[i + 1].first else totalMs

            val paddedStart = maxOf(0L, gStart - padMs, if (i > 0) (prevEnd + gStart) / 2L else 0L).coerceAtMost(gStart)
            val paddedEnd = minOf(totalMs, gEnd + padMs, if (i + 1 < grouped.size) (gEnd + nextStart) / 2L else totalMs).coerceAtLeast(gEnd)

            if (paddedEnd - paddedStart <= maxWinMs) {
                val s0 = ((paddedStart * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                val s1 = ((paddedEnd * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
                if (s1 > s0) {
                    windows += AudioWindow(s0, s1, paddedStart, paddedEnd, speaker = null)
                }
            } else {
                // Unbroken monologue longer than maxWinMs: slice with gentle overlap so boundary words aren't lost.
                val stepMs = (maxWinMs - overlapOnLongMonologueMs).coerceAtLeast(maxWinMs / 2L)
                var pos = paddedStart
                while (pos < paddedEnd) {
                    val end = minOf(paddedEnd, pos + maxWinMs)
                    val s0 = ((pos * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((end * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
                    if (s1 > s0) {
                        windows += AudioWindow(s0, s1, pos, end, speaker = null)
                    }
                    if (end >= paddedEnd) break
                    pos += stepMs
                }
            }
        }
        return windows
    }

    /**
     * Builds coverage-safe STT windows from the **union** of Silero VAD spans, diarization turns,
     * and a low-threshold residual energy scan (`energyRmsThreshold = 0.0010f`).
     *
     * This guarantees that neither a missed quiet speaker nor a quiet/short trailing phrase at the
     * end of a call is EVER excluded from transcription just because diarization or VAD missed it,
     * while still skipping long dead-air/ringtone stretches and snapping cuts near speaker pauses.
     */
    fun buildCoverageSafeWindows(
        vadSpansMs: List<Pair<Long, Long>>,
        diarizationTurns: List<DiarizationTurn>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minWindowSec: Int = 10,
        maxWindowSec: Int = 16,
        padMs: Long = 220L,
        overlapOnLongMonologueMs: Long = 2_000L,
        energyRmsThreshold: Float = 0.0010f,
    ): List<AudioWindow> {
        if (samples.isEmpty() || sampleRate <= 0) return emptyList()
        val totalMs = (samples.size.toLong() * 1000L) / sampleRate
        if (totalMs <= 0L) return emptyList()

        // 1. Collect all candidate active spans: Silero VAD U diarization turns U residual energy frames.
        val raw = ArrayList<Pair<Long, Long>>(vadSpansMs.size + diarizationTurns.size + 16)
        for ((s, e) in vadSpansMs) {
            val cs = s.coerceIn(0L, totalMs)
            val ce = e.coerceIn(cs, totalMs)
            if (ce > cs) raw += cs to ce
        }
        for (t in diarizationTurns) {
            val cs = t.startMs.coerceIn(0L, totalMs)
            val ce = t.endMs.coerceIn(cs, totalMs)
            if (ce > cs) raw += cs to ce
        }

        // Low-threshold 200 ms RMS scan rescues quiet voices & trailing call endings missed by both VAD & diarization.
        val frameSamples = (sampleRate / 5).coerceAtLeast(1) // 200 ms
        var runStartMs = -1L
        var pos = 0
        while (pos < samples.size) {
            val end = minOf(samples.size, pos + frameSamples)
            var sumSq = 0.0
            var i = pos
            var n = 0
            while (i < end) {
                val v = samples[i].toDouble()
                sumSq += v * v
                n++
                i += 4
            }
            val rms = kotlin.math.sqrt(sumSq / n.coerceAtLeast(1))
            val fStartMs = (pos.toLong() * 1000L) / sampleRate
            val fEndMs = (end.toLong() * 1000L) / sampleRate
            if (rms >= energyRmsThreshold.toDouble()) {
                if (runStartMs < 0L) runStartMs = fStartMs
            } else if (runStartMs >= 0L) {
                raw += runStartMs to fStartMs
                runStartMs = -1L
            }
            if (end >= samples.size && runStartMs >= 0L) {
                raw += runStartMs to fEndMs
            }
            pos = end
        }

        if (raw.isEmpty()) {
            return AudioWindowSplitter.split(
                samples = samples,
                sampleRate = sampleRate,
                minWindowSec = minWindowSec,
                maxWindowSec = maxWindowSec,
                silenceRmsThreshold = 0.0005f,
            )
        }

        // 2. Merge overlapping or tightly adjacent spans (gap <= 350 ms).
        raw.sortBy { it.first }
        val merged = ArrayList<Pair<Long, Long>>(raw.size)
        for (span in raw) {
            val prev = merged.lastOrNull()
            if (prev != null && span.first <= prev.second + 350L) {
                merged[merged.lastIndex] = prev.first to maxOf(prev.second, span.second)
            } else {
                merged += span
            }
        }

        return buildWindows(
            speechSpansMs = merged,
            samples = samples,
            sampleRate = sampleRate,
            minWindowSec = minWindowSec,
            maxWindowSec = maxWindowSec,
            longSilenceBreakMs = 1_800L,
            padMs = padMs,
            overlapOnLongMonologueMs = overlapOnLongMonologueMs,
        )
    }
}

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
        silenceRmsThreshold: Float = 0.0008f,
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
        silenceRmsThreshold: Float = 0.0008f,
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
 * Two-stage automatic speaker consolidator (pure Kotlin, zero artificial speaker count cap):
 * 1. Consolidates over-split raw clusters from `sherpa-onnx` via cosine Average-Linkage AHC on
 *    duration-weighted L2 centroids extracted from clean spans.
 * 2. Applies pyannote-style `min_cluster_size` outlier absorption so short echo/codec blips are
 *    absorbed into the nearest major speaker, while genuinely distinct additional voices (e.g. a
 *    3rd/4th person on speakerphone with >= 1.0 s clean speech and cosine sim < 0.30) keep their
 *    own independent speaker identity.
 * 3. Refines short/low-confidence turns and smooths isolated < 350 ms sandwich blips.
 */
object SpeakerClusterConsolidator {

    fun consolidate(
        rawTurns: List<DiarizationTurn>,
        turnEmbeddings: Map<Int, FloatArray>,
        mergeSimThreshold: Float = 0.56f,
        majorMinCleanMs: Long = 2_000L,
        distinctMicroMinCleanMs: Long = 1_000L,
        distinctMicroMaxSim: Float = 0.30f,
        absorbMinSim: Float = 0.35f,
    ): List<DiarizationTurn> {
        if (rawTurns.isEmpty()) return emptyList()
        val indexed = rawTurns.mapIndexedNotNull { idx, turn ->
            if (turn.endMs > turn.startMs) IndexedTurn(idx, turn, turnEmbeddings[idx]?.let { l2Normalize(it) }) else null
        }.sortedBy { it.turn.startMs }
        if (indexed.isEmpty()) return emptyList()

        // Mark turns that overlap significantly with another speaker turn so we prefer clean anchor embeddings.
        val isCleanAnchor = BooleanArray(indexed.size) { i ->
            val cur = indexed[i].turn
            val dur = cur.endMs - cur.startMs
            if (dur < 600L) return@BooleanArray false
            var overlapMs = 0L
            for (j in indexed.indices) {
                if (i == j) continue
                val other = indexed[j].turn
                if (other.speaker == cur.speaker) continue
                if (other.endMs <= cur.startMs) continue
                if (other.startMs >= cur.endMs) break
                overlapMs += (minOf(cur.endMs, other.endMs) - maxOf(cur.startMs, other.startMs)).coerceAtLeast(0L)
            }
            overlapMs.toFloat() / dur.toFloat() < 0.25f
        }

        // Build initial clusters keyed by raw speaker ID.
        class MutableCluster(
            var id: Int,
            val memberIndices: MutableList<Int> = ArrayList(),
        ) {
            var cleanMs: Long = 0L
            var totalMs: Long = 0L
            var anchorEmbCount: Int = 0
            var centroid: FloatArray? = null

            fun recompute() {
                cleanMs = 0L
                totalMs = 0L
                anchorEmbCount = 0
                var dim = 0
                for (mIdx in memberIndices) {
                    val item = indexed[mIdx]
                    val dur = (item.turn.endMs - item.turn.startMs).coerceAtLeast(1L)
                    totalMs += dur
                    if (isCleanAnchor[mIdx]) cleanMs += dur
                    val emb = item.embedding
                    if (emb != null && emb.isNotEmpty()) dim = emb.size
                }
                if (dim == 0) {
                    centroid = null
                    return
                }
                // Prefer clean anchor embeddings; fall back to any available embedding in the cluster.
                val acc = DoubleArray(dim)
                var weightSum = 0.0
                for (pass in 0..1) {
                    for (mIdx in memberIndices) {
                        val item = indexed[mIdx]
                        val emb = item.embedding ?: continue
                        if (emb.size != dim) continue
                        if (pass == 0 && !isCleanAnchor[mIdx]) continue
                        val dur = (item.turn.endMs - item.turn.startMs).coerceIn(500L, 4_000L).toDouble()
                        val conf = item.turn.confidence.coerceIn(0.25f, 1.0f).toDouble()
                        val w = dur * conf
                        for (d in 0 until dim) acc[d] += emb[d] * w
                        weightSum += w
                        if (pass == 0) anchorEmbCount++
                    }
                    if (weightSum > 0.0) break
                }
                centroid = if (weightSum > 0.0) {
                    l2Normalize(FloatArray(dim) { (acc[it] / weightSum).toFloat() })
                } else {
                    null
                }
            }
        }

        val byRaw = LinkedHashMap<Int, MutableCluster>()
        for (i in indexed.indices) {
            val sp = indexed[i].turn.speaker
            byRaw.getOrPut(sp) { MutableCluster(sp) }.memberIndices += i
        }
        val clusters = byRaw.values.toMutableList()
        clusters.forEach { it.recompute() }

        // Stage 1: Cosine Average/Centroid-Linkage AHC consolidation across clusters with centroids.
        while (clusters.size > 1) {
            var bestI = -1
            var bestJ = -1
            var bestSim = -1f
            for (i in 0 until clusters.size) {
                val ci = clusters[i].centroid ?: continue
                for (j in i + 1 until clusters.size) {
                    val cj = clusters[j].centroid ?: continue
                    val sim = cosine(ci, cj)
                    if (sim > bestSim) {
                        bestSim = sim
                        bestI = i
                        bestJ = j
                    }
                }
            }
            if (bestI < 0 || bestSim < mergeSimThreshold) break
            val target = clusters[bestI]
            val merged = clusters.removeAt(bestJ)
            target.memberIndices += merged.memberIndices
            target.recompute()
        }

        // Stage 2: Pyannote-style min_cluster_size absorption (eliminates phantom echo/backchannel speakers
        // while keeping genuinely distinct additional speakers on speakerphone).
        val major = clusters.filter { it.cleanMs >= majorMinCleanMs || it.anchorEmbCount >= 2 }.toMutableList()
        if (major.isNotEmpty()) {
            val micro = clusters.filter { it !in major }
            for (m in micro) {
                val mc = m.centroid
                val bestMajor = if (mc != null) {
                    major.mapNotNull { maj -> maj.centroid?.let { maj to cosine(mc, it) } }
                        .maxByOrNull { it.second }
                } else {
                    null
                }
                val isDistinctRealSpeaker =
                    m.cleanMs >= distinctMicroMinCleanMs &&
                        bestMajor != null &&
                        bestMajor.second < distinctMicroMaxSim
                if (isDistinctRealSpeaker) {
                    major += m
                } else {
                    val absorbTarget = when {
                        bestMajor != null && bestMajor.second >= absorbMinSim -> bestMajor.first
                        bestMajor != null -> bestMajor.first
                        else -> major.maxByOrNull { it.totalMs }!!
                    }
                    absorbTarget.memberIndices += m.memberIndices
                    absorbTarget.recompute()
                }
            }
            clusters.clear()
            clusters.addAll(major)
        }

        // Map every turn index to its consolidated cluster index.
        val assignedCluster = IntArray(indexed.size)
        for (cIdx in clusters.indices) {
            for (mIdx in clusters[cIdx].memberIndices) {
                assignedCluster[mIdx] = cIdx
            }
        }

        // Stage 3: Short/low-confidence turn refinement against final centroids with continuity prior.
        if (clusters.size > 1) {
            val centroids = clusters.map { it.centroid }
            for (i in indexed.indices) {
                val item = indexed[i]
                val dur = item.turn.endMs - item.turn.startMs
                val emb = item.embedding ?: continue
                if (dur >= 1_200L && item.turn.confidence >= 0.25f) continue
                val prevCluster = if (i > 0) assignedCluster[i - 1] else -1
                val nextCluster = if (i + 1 < indexed.size) assignedCluster[i + 1] else -1
                var bestC = assignedCluster[i]
                var bestScore = -2f
                for (cIdx in centroids.indices) {
                    val c = centroids[cIdx] ?: continue
                    val continuityBonus = if (cIdx == prevCluster || cIdx == nextCluster) 0.05f else 0f
                    val score = cosine(emb, c) + continuityBonus
                    if (score > bestScore) {
                        bestScore = score
                        bestC = cIdx
                    }
                }
                assignedCluster[i] = bestC
            }
        }

        // Smooth isolated < 350ms sandwich blips between two nearby turns of the same speaker.
        for (i in 1 until indexed.size - 1) {
            val cur = indexed[i].turn
            if (cur.endMs - cur.startMs >= 350L) continue
            val prevSp = assignedCluster[i - 1]
            val nextSp = assignedCluster[i + 1]
            if (prevSp == nextSp &&
                assignedCluster[i] != prevSp &&
                cur.startMs - indexed[i - 1].turn.endMs <= 500L &&
                indexed[i + 1].turn.startMs - cur.endMs <= 500L
            ) {
                assignedCluster[i] = prevSp
            }
        }

        // Stage 4: Merge adjacent same-speaker turns (gap <= 300ms) and normalize speaker IDs 0, 1, 2...
        val speakerOrder = LinkedHashMap<Int, Int>()
        val result = ArrayList<DiarizationTurn>(indexed.size)
        for (i in indexed.indices) {
            val t = indexed[i].turn
            val normSp = speakerOrder.getOrPut(assignedCluster[i]) { speakerOrder.size }
            val prev = result.lastOrNull()
            if (prev != null && prev.speaker == normSp && t.startMs - prev.endMs <= 300L) {
                result[result.lastIndex] = prev.copy(
                    endMs = maxOf(prev.endMs, t.endMs),
                    confidence = maxOf(prev.confidence, t.confidence),
                )
            } else {
                result += t.copy(speaker = normSp)
            }
        }
        return result
    }

    private data class IndexedTurn(
        val originalIndex: Int,
        val turn: DiarizationTurn,
        val embedding: FloatArray?,
    )

    private fun l2Normalize(v: FloatArray): FloatArray {
        var sumSq = 0.0
        for (x in v) sumSq += x * x
        if (sumSq <= 1e-12) return v.copyOf()
        val inv = (1.0 / kotlin.math.sqrt(sumSq)).toFloat()
        return FloatArray(v.size) { v[it] * inv }
    }

    private fun cosine(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size || a.isEmpty()) return 0f
        var dot = 0.0
        for (i in a.indices) dot += a[i] * b[i]
        return dot.toFloat()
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
    /**
     * Groups consecutive diarization turns into speaker-boundary-aligned 14–22 s super-windows for
     * Whisper ONNX so Whisper stays fast (3–4 passes/min) with full conversational context while
     * trimming dead silence and snapping window edges to real speaker transitions.
     */
    fun buildSuperWindows(
        turns: List<DiarizationTurn>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        minWindowSec: Int = 14,
        maxWindowSec: Int = 22,
        longSilenceBreakMs: Long = 2_000L,
        padMs: Long = 120L,
        silenceRmsThreshold: Float = 0.002f,
    ): List<AudioWindow> {
        if (turns.isEmpty() || samples.isEmpty() || sampleRate <= 0) return emptyList()
        val sorted = turns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        if (sorted.isEmpty()) return emptyList()

        val totalMs = (samples.size.toLong() * 1000L) / sampleRate
        val minWindowMs = minWindowSec * 1000L
        val maxWindowMs = maxWindowSec * 1000L
        val rawRanges = ArrayList<Pair<Long, Long>>()

        var winStart = sorted.first().startMs
        var winEnd = sorted.first().endMs

        for (i in 1 until sorted.size) {
            val t = sorted[i]
            val gap = t.startMs - winEnd
            val proposedSpan = maxOf(winEnd, t.endMs) - winStart
            val currentSpan = winEnd - winStart
            val shouldSplit = when {
                proposedSpan > maxWindowMs -> true
                gap >= longSilenceBreakMs && currentSpan >= 4_000L -> true
                currentSpan >= minWindowMs && t.speaker != sorted[i - 1].speaker && gap >= 200L -> true
                else -> false
            }
            if (shouldSplit) {
                rawRanges += winStart to winEnd
                winStart = t.startMs
                winEnd = t.endMs
            } else {
                winEnd = maxOf(winEnd, t.endMs)
            }
        }
        rawRanges += winStart to winEnd

        val windows = ArrayList<AudioWindow>(rawRanges.size)
        for (i in rawRanges.indices) {
            val (rStart, rEnd) = rawRanges[i]
            val prevEnd = if (i > 0) rawRanges[i - 1].second else 0L
            val nextStart = if (i + 1 < rawRanges.size) rawRanges[i + 1].first else totalMs

            val paddedStartMs = maxOf(
                0L,
                rStart - padMs,
                if (i > 0) (prevEnd + rStart) / 2L else 0L,
            ).coerceAtMost(rStart)
            val paddedEndMs = minOf(
                totalMs,
                rEnd + padMs,
                if (i + 1 < rawRanges.size) (rEnd + nextStart) / 2L else totalMs,
            ).coerceAtLeast(rEnd)

            val startSample = ((paddedStartMs * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
            val endSample = ((paddedEndMs * sampleRate) / 1000L).toInt().coerceIn(startSample, samples.size)
            if (endSample <= startSample) continue

            if (endSample - startSample > maxWindowSec * sampleRate) {
                windows += AudioWindowSplitter.splitRange(
                    samples = samples,
                    rangeStart = startSample,
                    rangeEnd = endSample,
                    sampleRate = sampleRate,
                    minWindowSec = minWindowSec,
                    maxWindowSec = maxWindowSec,
                    silenceRmsThreshold = silenceRmsThreshold,
                    speaker = null,
                )
            } else if (!AudioWindowSplitter.isNearSilence(samples, startSample, endSample, silenceRmsThreshold)) {
                windows += AudioWindow(
                    startSample = startSample,
                    endSample = endSample,
                    startMs = paddedStartMs,
                    endMs = paddedEndMs,
                    speaker = null,
                )
            }
        }
        return windows
    }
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
     * Assigns normalized speaker IDs from [rawTurns] to each timestamped [TranscriptSegment].
     * When a segment spans >= 2 distinct speakers (with each speaker holding >= 400 ms and >= 20%
     * of active speech inside the segment), splits the segment text at the nearest punctuation or
     * word boundary matching the cumulative active-speech fraction so speaker turns don't bleed together.
     */
    fun assignSpeakersToSegments(
        segments: List<TranscriptSegment>,
        rawTurns: List<DiarizationTurn>,
    ): List<TranscriptSegment> {
        if (segments.isEmpty() || rawTurns.isEmpty()) return segments
        val sortedTurns = rawTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        if (sortedTurns.isEmpty()) return segments

        val speakerMap = LinkedHashMap<Int, Int>()
        val out = ArrayList<TranscriptSegment>(segments.size)

        for (seg in segments) {
            val segStart = seg.startMs
            val segEnd = seg.endMs.coerceAtLeast(segStart + 1L)

            // Collect ordered non-empty overlapping speaker spans inside [segStart, segEnd].
            val clipped = ArrayList<DiarizationTurn>()
            for (t in sortedTurns) {
                if (t.endMs <= segStart) continue
                if (t.startMs >= segEnd) break
                val s = maxOf(segStart, t.startMs)
                val e = minOf(segEnd, t.endMs)
                if (e > s) {
                    val prev = clipped.lastOrNull()
                    if (prev != null && prev.speaker == t.speaker) {
                        clipped[clipped.lastIndex] = prev.copy(endMs = maxOf(prev.endMs, e))
                    } else {
                        clipped += DiarizationTurn(startMs = s, endMs = e, speaker = t.speaker)
                    }
                }
            }

            if (clipped.isEmpty()) {
                val nearest = sortedTurns.minByOrNull { t ->
                    val mid = (segStart + segEnd) / 2L
                    when {
                        mid < t.startMs -> t.startMs - mid
                        mid > t.endMs -> mid - t.endMs
                        else -> 0L
                    }
                }?.speaker
                val mapped = nearest?.let { raw -> speakerMap.getOrPut(raw) { speakerMap.size } }
                out += seg.copy(speaker = mapped)
                continue
            }

            val totalActive = clipped.sumOf { it.endMs - it.startMs }.coerceAtLeast(1L)
            val significantSpans = clipped.filter { span ->
                val dur = span.endMs - span.startMs
                dur >= 400L && dur.toFloat() / totalActive.toFloat() >= 0.20f
            }
            // Merge adjacent same-speaker spans after filtering tiny overlaps.
            val mergedSpans = ArrayList<DiarizationTurn>()
            for (sp in significantSpans) {
                val prev = mergedSpans.lastOrNull()
                if (prev != null && prev.speaker == sp.speaker) {
                    mergedSpans[mergedSpans.lastIndex] = prev.copy(endMs = maxOf(prev.endMs, sp.endMs))
                } else {
                    mergedSpans += sp
                }
            }

            val words = seg.text.trim().split(Regex("""\s+""")).filter { it.isNotEmpty() }
            if (mergedSpans.size >= 2 && words.size >= mergedSpans.size * 2) {
                val spanTotal = mergedSpans.sumOf { it.endMs - it.startMs }.coerceAtLeast(1L)
                val splitTexts = splitTextByFractions(seg.text.trim(), mergedSpans.map { (it.endMs - it.startMs).toDouble() / spanTotal.toDouble() })
                if (splitTexts.size == mergedSpans.size && splitTexts.all { it.isNotBlank() }) {
                    for (i in mergedSpans.indices) {
                        val sp = mergedSpans[i]
                        val mapped = speakerMap.getOrPut(sp.speaker) { speakerMap.size }
                        out += TranscriptSegment(
                            text = splitTexts[i],
                            startMs = sp.startMs,
                            endMs = sp.endMs,
                            speaker = mapped,
                        )
                    }
                    continue
                }
            }

            val overlapBySpeaker = HashMap<Int, Long>()
            for (sp in clipped) {
                overlapBySpeaker[sp.speaker] = (overlapBySpeaker[sp.speaker] ?: 0L) + (sp.endMs - sp.startMs)
            }
            val bestRaw = overlapBySpeaker.maxByOrNull { it.value }?.key
            val mapped = bestRaw?.let { raw -> speakerMap.getOrPut(raw) { speakerMap.size } }
            val simultaneousOthers = overlapBySpeaker.entries
                .filter { (raw, dur) -> raw != bestRaw && dur >= 350L }
                .sortedByDescending { it.value }
                .map { (raw, _) -> speakerMap.getOrPut(raw) { speakerMap.size } }
            out += seg.copy(speaker = mapped, overlapSpeakers = simultaneousOthers)
        }
        return out
    }

    /** Splits [text] into `fractions.size` parts at punctuation/word boundaries closest to cumulative fractions. */
    private fun splitTextByFractions(text: String, fractions: List<Double>): List<String> {
        if (fractions.size <= 1 || text.isBlank()) return listOf(text)
        val out = ArrayList<String>(fractions.size)
        var startIdx = 0
        var cumFrac = 0.0
        for (i in 0 until fractions.size - 1) {
            cumFrac += fractions[i]
            val targetChar = (text.length * cumFrac).toInt().coerceIn(startIdx + 1, (text.length - 1).coerceAtLeast(startIdx + 1))
            val splitIdx = findBestSplitCharIndex(text, targetChar, minIdx = startIdx + 1, maxIdx = text.length - 1)
            if (splitIdx <= startIdx || splitIdx >= text.length) break
            out += text.substring(startIdx, splitIdx).trim()
            startIdx = splitIdx
            while (startIdx < text.length && text[startIdx].isWhitespace()) startIdx++
        }
        if (startIdx < text.length) {
            out += text.substring(startIdx).trim()
        }
        return out
    }

    private fun findBestSplitCharIndex(text: String, target: Int, minIdx: Int, maxIdx: Int): Int {
        // First prefer sentence/clause punctuation within +/- 25 chars of target.
        val windowLo = maxOf(minIdx, target - 25)
        val windowHi = minOf(maxIdx, target + 25)
        var bestPunct = -1
        var bestPunctDist = Int.MAX_VALUE
        for (i in windowLo until windowHi) {
            val ch = text[i]
            if ((ch == '.' || ch == '?' || ch == '!' || ch == ',' || ch == ';' || ch == ':') &&
                i + 1 < text.length && text[i + 1].isWhitespace()
            ) {
                val dist = kotlin.math.abs(i + 1 - target)
                if (dist < bestPunctDist) {
                    bestPunctDist = dist
                    bestPunct = i + 1
                }
            }
        }
        if (bestPunct > 0) return bestPunct

        // Fall back to nearest word boundary (whitespace).
        var bestSpace = -1
        var bestSpaceDist = Int.MAX_VALUE
        for (i in minIdx..maxIdx) {
            if (text[i].isWhitespace()) {
                val dist = kotlin.math.abs(i - target)
                if (dist < bestSpaceDist) {
                    bestSpaceDist = dist
                    bestSpace = i
                }
            }
        }
        return if (bestSpace > 0) bestSpace else target
    }
}

/**
 * Splits a multi-sentence Whisper window transcript into fine-grained, pause-aligned
 * [TranscriptSegment]s mapped over active speech time so leading/internal silences don't shift
 * timestamps onto the wrong speaker turn.
 */
object SentenceSegmentSplitter {
    private val SENTENCE_SPLIT_REGEX = Regex("""(?<=[.?!\n])\s+""")

    fun splitWindowText(
        text: String,
        startMs: Long,
        endMs: Long,
        speaker: Int? = null,
        pauseTimestampsMs: List<Long> = emptyList(),
        activeSpans: List<Pair<Long, Long>> = emptyList(),
        longClauseThresholdChars: Int = 110,
    ): List<TranscriptSegment> {
        val clean = text.replace(Regex("""\s+"""), " ").trim()
        if (clean.isEmpty()) return emptyList()
        val safeEnd = endMs.coerceAtLeast(startMs)
        val duration = safeEnd - startMs

        val rawParts = clean.split(SENTENCE_SPLIT_REGEX).map { it.trim() }.filter { it.isNotEmpty() }
        val parts = ArrayList<String>(rawParts.size)
        for (part in rawParts) {
            if (part.length > longClauseThresholdChars) {
                parts += splitLongClause(part, longClauseThresholdChars)
            } else {
                parts += part
            }
        }

        // Preserve short replies (e.g. "כן.", "לא.", "טוב.", "רגע.") as independent utterances
        // so they can be attributed to the actual responding speaker instead of swallowed by the prior speaker.
        val mergedSpans = mergeActiveSpans(activeSpans, startMs, safeEnd)
        val effectiveStart = mergedSpans.firstOrNull()?.first ?: startMs
        val effectiveEnd = mergedSpans.lastOrNull()?.second ?: safeEnd

        if (parts.size <= 1 || duration <= 800L) {
            return listOf(TranscriptSegment(text = clean, startMs = effectiveStart, endMs = effectiveEnd.coerceAtLeast(effectiveStart), speaker = speaker))
        }

        val weights = parts.map { p -> p.count { !it.isWhitespace() }.coerceAtLeast(1) }
        val totalWeight = weights.sum().coerceAtLeast(1)
        val usablePauses = pauseTimestampsMs.filter { it > effectiveStart + 200L && it < effectiveEnd - 200L }.sorted()

        val boundaries = LongArray(parts.size + 1)
        boundaries[0] = effectiveStart
        boundaries[parts.size] = effectiveEnd

        var cumWeight = 0
        for (i in 0 until parts.size - 1) {
            cumWeight += weights[i]
            val fraction = cumWeight.toDouble() / totalWeight.toDouble()
            val idealMs = if (mergedSpans.isNotEmpty()) {
                mapFractionToActiveTime(mergedSpans, fraction)
            } else {
                effectiveStart + ((effectiveEnd - effectiveStart) * fraction).toLong()
            }
            val prevBound = boundaries[i] + 200L
            val maxBound = effectiveEnd - 200L * (parts.size - 1 - i)
            val safeLo = prevBound.coerceAtMost(effectiveEnd)
            val safeHi = maxBound.coerceAtLeast(safeLo)
            val snapped = usablePauses
                .filter { it in safeLo..safeHi && kotlin.math.abs(it - idealMs) <= 1_800L }
                .minByOrNull { kotlin.math.abs(it - idealMs) }
                ?: idealMs.coerceIn(safeLo, safeHi)
            boundaries[i + 1] = snapped
        }

        return parts.indices.map { i ->
            val segStart = boundaries[i]
            val segEnd = boundaries[i + 1].coerceAtLeast(segStart)
            TranscriptSegment(
                text = parts[i],
                startMs = segStart,
                endMs = segEnd,
                speaker = speaker,
            )
        }
    }

    private fun mergeActiveSpans(
        spans: List<Pair<Long, Long>>,
        winStart: Long,
        winEnd: Long,
    ): List<Pair<Long, Long>> {
        if (spans.isEmpty()) return emptyList()
        val clipped = spans.mapNotNull { (s, e) ->
            val cs = maxOf(winStart, s)
            val ce = minOf(winEnd, e)
            if (ce > cs) cs to ce else null
        }.sortedBy { it.first }
        if (clipped.isEmpty()) return emptyList()
        val merged = ArrayList<Pair<Long, Long>>(clipped.size)
        for (span in clipped) {
            val prev = merged.lastOrNull()
            if (prev != null && span.first <= prev.second) {
                merged[merged.lastIndex] = prev.first to maxOf(prev.second, span.second)
            } else {
                merged += span
            }
        }
        return merged
    }

    private fun mapFractionToActiveTime(spans: List<Pair<Long, Long>>, fraction: Double): Long {
        val totalActive = spans.sumOf { it.second - it.first }.coerceAtLeast(1L)
        val targetActive = (totalActive * fraction.coerceIn(0.0, 1.0)).toLong()
        var acc = 0L
        for ((s, e) in spans) {
            val len = e - s
            if (acc + len >= targetActive) {
                return s + (targetActive - acc)
            }
            acc += len
        }
        return spans.last().second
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

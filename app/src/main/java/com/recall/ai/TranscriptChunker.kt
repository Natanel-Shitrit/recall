package com.recall.ai

import com.recall.data.TranscriptChunk
import com.recall.data.TranscriptSegment
import org.json.JSONObject

data class TranscriptOutput(
    val language: String?,
    val fullText: String,
    val segments: List<TranscriptSegment>,
    val speakerVoices: Map<Int, FloatArray> = emptyMap(),
    val isNarrowband: Boolean = false,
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
    private val SHORT_BACKCHANNELS = setOf(
        "כן", "לא", "אוקיי", "אוקי", "נכון", "בסדר", "רגע", "טוב", "תודה", "סבבה", "מעולה", "ביי", "הלו",
        "אה", "יאללה", "יופי", "בטח", "אחלה", "בדיוק", "ברור", "הבנתי", "סגור", "שנייה", "שניה", "וואלה", "היי", "הי", "שלום",
        "yes", "no", "yeah", "yep", "ok", "okay", "right", "sure", "thanks", "bye", "hello", "uh-huh",
    )

    data class TimedWord(
        val text: String,
        val startMs: Long,
        val endMs: Long,
        var speaker: Int = -1,
    )

    data class WindowWordExtraction(
        val words: List<TimedWord>,
        val usedProportionalFallback: Boolean,
        val tokenSpanCount: Int = words.size,
    )

    data class GlobalAlignmentResult(
        val segments: List<TranscriptSegment>,
        val viterbiSwitches: Int,
    )

    /**
     * Extracts [TimedWord]s for a single ASR window BEFORE overlap deduplication so leading-word
     * trimming can drop exact [TimedWord] entries without ever shifting remaining timestamps.
     */
    fun extractWindowWords(
        fullText: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        durationsSec: FloatArray = FloatArray(0),
        windowOffsetMs: Long = 0L,
        rawFullText: String = fullText,
    ): WindowWordExtraction {
        val cleanFull = fullText.replace(Regex("""\s+"""), " ").trim()
        if (cleanFull.isEmpty() || tokens.isEmpty() || timestampsSec.isEmpty()) {
            return WindowWordExtraction(emptyList(), usedProportionalFallback = false)
        }
        val cleanRaw = rawFullText.replace(Regex("""\s+"""), " ").trim()
        return alignWordsToTokenTimestampsDetailed(cleanFull, tokens, timestampsSec, durationsSec, windowOffsetMs, cleanRaw)
    }

    /**
     * Groups a call's global [TimedWord] stream into speaker-candidate phrase spans split at
     * sentence-ending punctuation (`.?!`) or inter-word pauses (`>= pauseSplitMs`). Used by
     * post-STT ASR-phrase re-diarization when Stage 1 segmentation missed zero-pause speaker switches.
     */
    fun buildAsrPhraseTurns(
        words: List<TimedWord>,
        pauseSplitMs: Long = 340L,
        maxPhraseMs: Long = 3_800L,
    ): List<DiarizationTurn> {
        if (words.isEmpty()) return emptyList()
        val out = ArrayList<DiarizationTurn>()
        var pStart = words[0].startMs
        var pEnd = words[0].endMs.coerceAtLeast(pStart + 80L)
        for (i in 1 until words.size) {
            val prev = words[i - 1]
            val cur = words[i]
            val gapMs = (cur.startMs - prev.endMs).coerceAtLeast(0L)
            val prevSentenceEnd = prev.text.lastOrNull() in SENTENCE_END
            val durSoFar = pEnd - pStart
            if (prevSentenceEnd || gapMs >= pauseSplitMs || durSoFar >= maxPhraseMs) {
                out += DiarizationTurn(startMs = pStart, endMs = pEnd.coerceAtLeast(pStart + 80L), speaker = 0)
                pStart = cur.startMs
                pEnd = cur.endMs.coerceAtLeast(pStart + 80L)
            } else {
                pEnd = maxOf(pEnd, cur.endMs)
            }
        }
        out += DiarizationTurn(startMs = pStart, endMs = pEnd.coerceAtLeast(pStart + 80L), speaker = 0)
        return out
    }

    /**
     * Aligns clean words from [cleanFull] onto token-level timestamps from `sherpa-onnx`.
     *
     * Important for Whisper + Hebrew: `sherpa-onnx` passes individual byte-level BPE tokens across
     * JNI, so a 2-byte UTF-8 Hebrew letter split across two tokens can produce invalid UTF-8 /
     * replacement chars in `tokens[i]`, whereas `result.text` (`cleanFull`) is concatenated in C++
     * before UTF-8 conversion and is always intact. Extracting word-start timestamps from `tokens`
     * (ASCII `' '` / SentencePiece `'▁'` prefixes are never split) and attaching them to the clean
     * words from `cleanFull` keeps Hebrew text 100% lossless AND preserves any post-processing.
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
    ): List<TimedWord> = alignWordsToTokenTimestampsDetailed(
        cleanFull = cleanFull,
        tokens = tokens,
        timestampsSec = timestampsSec,
        durationsSec = durationsSec,
        windowOffsetMs = windowOffsetMs,
    ).words

    private fun alignWordsToTokenTimestampsDetailed(
        cleanFull: String,
        tokens: Array<String>,
        timestampsSec: FloatArray,
        durationsSec: FloatArray,
        windowOffsetMs: Long,
        rawFull: String = cleanFull,
    ): WindowWordExtraction {
        val cleanWords = cleanFull.split(' ').filter { it.isNotEmpty() }
        if (cleanWords.isEmpty()) return WindowWordExtraction(emptyList(), usedProportionalFallback = false)
        val rawWords = rawFull.split(' ').filter { it.isNotEmpty() }
        val count = minOf(tokens.size, timestampsSec.size)
        if (count == 0) return WindowWordExtraction(emptyList(), usedProportionalFallback = false)

        // Group tokens into word-level [startMs, endMs] spans using space / '▁' boundaries.
        val tokenSpans = ArrayList<Pair<Long, Long>>()
        val tokenTimes = ArrayList<Pair<Long, Long>>(count)
        var spanStartMs = -1L
        var spanEndMs = 0L
        var spanLexTokens = 0
        var lastFlushEndMs = 0L
        var pendingSpaceStartMs = -1L

        fun flushSpan(nextStartMs: Long?) {
            if (spanStartMs >= 0L) {
                val naturalEnd = spanEndMs.coerceAtLeast(spanStartMs + 120L)
                // Never stretch a word across a silence gap to nextStartMs — only tighten if nextStartMs is earlier.
                // Preserve strict monotonicity when nextStartMs > spanStartMs (avoid -20/-40 ms overlaps).
                val end = when {
                    nextStartMs != null && nextStartMs > spanStartMs -> minOf(naturalEnd, nextStartMs)
                    nextStartMs != null -> minOf(naturalEnd, spanStartMs + 40L)
                    else -> naturalEnd
                }
                tokenSpans += (windowOffsetMs + spanStartMs) to (windowOffsetMs + end)
                lastFlushEndMs = maxOf(lastFlushEndMs, end)
            }
            spanStartMs = -1L
            spanEndMs = 0L
            spanLexTokens = 0
        }

        for (i in 0 until count) {
            val raw = tokens[i]
            val tokMs = (timestampsSec[i] * 1000f).toLong().coerceAtLeast(0L)
            // Cap single-token DTW duration at 250 ms because Whisper DTW assigns the entire
            // following inter-turn silence gap to the last sub-token's duration (e.g. 0.7-1.0 s).
            val durMs = if (i < durationsSec.size && durationsSec[i] > 0f) {
                (durationsSec[i] * 1000f).toLong().coerceIn(60L, 250L)
            } else {
                120L
            }
            tokenTimes += tokMs to (tokMs + durMs)

            val normalized = raw.replace('\u2581', ' ')
            val trimmedNorm = normalized.trim()
            val isPurePunct = trimmedNorm.isNotEmpty() && trimmedNorm.all { it in ".,?!:;…\"'()-–—״׳“”’" }
            val startsNewWord = (raw.startsWith('\u2581') || raw.startsWith(' ')) && !isPurePunct
            if (startsNewWord && spanStartMs >= 0L) {
                flushSpan(tokMs)
            }
            // Space-only OR space + partial UTF-8 '\uFFFD' token (often `b" \xd7"` after JNI strips
            // invalid UTF-8): flushes previous word and remembers this onset for the next sub-token
            // so the < 350 ms guard prevents anchoring spanStartMs inside a preceding silence gap.
            val isSpaceOrPartialUtf8Only = raw.isNotEmpty() &&
                (raw.startsWith('\u2581') || raw.startsWith(' ')) &&
                normalized.replace('\uFFFD', ' ').isBlank()
            if ((normalized.isBlank() && raw.isNotEmpty()) || isSpaceOrPartialUtf8Only) {
                if (spanStartMs >= 0L) flushSpan(tokMs)
                pendingSpaceStartMs = tokMs
                continue
            }
            if (spanStartMs < 0L) {
                spanStartMs = if (pendingSpaceStartMs >= 0L && tokMs - pendingSpaceStartMs < 350L) {
                    pendingSpaceStartMs
                } else {
                    tokMs
                }
                pendingSpaceStartMs = -1L
            } else if (!isPurePunct && spanLexTokens == 1 && tokMs - spanStartMs >= 350L) {
                // Whisper cross-attention DTW pins a word's leading sub-token at the start of a
                // silence gap (0.00 s at window start OR immediately after a mid-window pause)
                // while continuation sub-tokens land at true speech onset 350-4000 ms later.
                val snapped = (tokMs - 140L).coerceAtLeast(lastFlushEndMs)
                if (snapped > spanStartMs) spanStartMs = snapped
            }
            // Do not let a delayed pure-punctuation token emitted after an inter-turn pause
            // stretch spanEndMs by 350-900 ms across the silence gap.
            if (!isPurePunct || spanEndMs == 0L || tokMs - spanEndMs < 180L) {
                spanEndMs = maxOf(spanEndMs, tokMs + durMs)
            }
            if (!isPurePunct) spanLexTokens++
        }
        flushSpan(null)

        if (tokenSpans.isEmpty()) {
            val firstMs = windowOffsetMs + (timestampsSec[0] * 1000f).toLong().coerceAtLeast(0L)
            val lastMs = windowOffsetMs + (timestampsSec[count - 1] * 1000f).toLong().coerceAtLeast(0L) + 250L
            tokenSpans += firstMs to lastMs.coerceAtLeast(firstMs)
        }

        // Exact 1:1 match OR monotone subsequence match after stripRepetitionLoops trimmed any
        // start/mid/tail loop words (avoids proportional fallback distorting non-loop timestamps).
        val matchedSpans: List<Pair<Long, Long>>? = when {
            tokenSpans.size == cleanWords.size -> tokenSpans
            rawWords.size > cleanWords.size && tokenSpans.size == rawWords.size -> {
                matchCleanToRawSpans(cleanWords, rawWords, tokenSpans)
            }
            else -> null
        }
        if (matchedSpans != null) {
            val adjusted = matchedSpans.toMutableList()
            // Window-start single-token pinning: if word #0 is pinned at 0..40 ms with <= 260 ms
            // duration, does not end a sentence, and sits >= 350 ms before word #1, snap it forward.
            if (adjusted.size >= 2 && cleanWords[0].lastOrNull() !in SENTENCE_END) {
                val (s0, e0) = adjusted[0]
                val (s1, _) = adjusted[1]
                if (s0 <= windowOffsetMs + 40L && e0 - s0 <= 260L && s1 - e0 >= 350L) {
                    val newS0 = maxOf(windowOffsetMs, s1 - (e0 - s0).coerceIn(120L, 240L))
                    if (newS0 > s0 && s1 > newS0) {
                        adjusted[0] = newS0 to s1
                    }
                }
            }
            return WindowWordExtraction(
                words = cleanWords.indices.map { i ->
                    val (s, e) = adjusted[i]
                    TimedWord(cleanWords[i], s, e)
                },
                usedProportionalFallback = false,
                tokenSpanCount = tokenSpans.size,
            )
        }

        // Counts differ (e.g. Hebrew BPE space-split stripped by JNI or repetition-loop trim):
        // map words monotonically by cumulative character weight directly onto the non-stripped
        // prefix of the fine-grained DTW token timeline (`tokenTimes`).
        val out = ArrayList<TimedWord>(cleanWords.size)
        val nWords = cleanWords.size
        val effectiveToks = if (rawWords.size > cleanWords.size && tokenTimes.size >= rawWords.size) {
            ((tokenTimes.size.toLong() * cleanWords.size) / rawWords.size).toInt().coerceIn(1, tokenTimes.size)
        } else {
            tokenTimes.size
        }
        val weights = IntArray(nWords) { cleanWords[it].length.coerceAtLeast(1) }
        val totalWeight = weights.sum().coerceAtLeast(1)
        var cumWeight = 0
        for (i in 0 until nWords) {
            val wStartFrac = cumWeight.toDouble() / totalWeight.toDouble()
            cumWeight += weights[i]
            val wEndFrac = cumWeight.toDouble() / totalWeight.toDouble()
            val sIdx = (wStartFrac * effectiveToks).toInt().coerceIn(0, effectiveToks - 1)
            val eIdx = ((wEndFrac * effectiveToks).toInt() - 1).coerceIn(sIdx, effectiveToks - 1)
            var s = tokenTimes[sIdx].first
            if (s <= 40L && sIdx + 1 <= eIdx && tokenTimes[sIdx + 1].first - s >= 350L) {
                s = (tokenTimes[sIdx + 1].first - 140L).coerceAtLeast(0L)
            }
            val nextTokStart = if (eIdx + 1 < effectiveToks) tokenTimes[eIdx + 1].first else null
            val rawEnd = tokenTimes[eIdx].second.coerceAtLeast(s + 80L)
            val e = if (nextTokStart != null && nextTokStart > s + 40L) {
                minOf(rawEnd, nextTokStart)
            } else {
                rawEnd
            }
            out += TimedWord(cleanWords[i], windowOffsetMs + s, windowOffsetMs + e.coerceAtLeast(s + 40L))
        }
        return WindowWordExtraction(words = out, usedProportionalFallback = true, tokenSpanCount = tokenSpans.size)
    }

    private fun matchCleanToRawSpans(
        cleanWords: List<String>,
        rawWords: List<String>,
        rawSpans: List<Pair<Long, Long>>,
    ): List<Pair<Long, Long>>? {
        val result = ArrayList<Pair<Long, Long>>(cleanWords.size)
        var rIdx = 0
        for (cw in cleanWords) {
            while (rIdx < rawWords.size && rawWords[rIdx] != cw) {
                rIdx++
            }
            if (rIdx >= rawWords.size) return null
            result += rawSpans[rIdx]
            rIdx++
        }
        return result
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

        return groupUntaggedWords(words, maxSegmentMs, pauseSplitMs)
    }

    /**
     * Acoustic silence-drift correction for Whisper DTW single-token words (`dur <= 255 ms`) that
     * cross-attention pinned at the start of an inter-turn silence gap (`0 ms` after the previous
     * speaker) while the actual spoken energy sits right before the next word (or as a speech
     * island inside the gap). Unlike punctuation-gated snapping, this works on 100% unpunctuated
     * informal speech in any language and runs BEFORE ASR-phrase diarization refinement so phrase
     * boundaries are not poisoned by drifted words.
     */
    fun snapAcousticSilenceDriftedWords(
        words: List<TimedWord>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
    ): List<TimedWord> {
        if (words.size < 2 || samples.isEmpty() || sampleRate <= 0) return words
        val out = words.toMutableList()

        fun rmsDb(startMs: Long, endMs: Long): Double {
            val i0 = ((startMs * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
            val i1 = ((endMs * sampleRate) / 1000L).toInt().coerceIn(i0, samples.size)
            if (i1 <= i0) return -96.0
            var sq = 0.0
            var n = 0
            var idx = i0
            while (idx < i1) {
                val v = samples[idx].toDouble()
                sq += v * v
                n++
                idx += 2
            }
            val rms = kotlin.math.sqrt(sq / n.coerceAtLeast(1))
            return 20.0 * kotlin.math.log10(rms.coerceAtLeast(1e-5))
        }

        // Right-to-left pass so adjacent drifted single-token words chain cleanly forward.
        for (i in out.lastIndex - 1 downTo 0) {
            val w = out[i]
            val endsSentence = w.text.lastOrNull() in SENTENCE_END
            val dur = w.endMs - w.startMs
            if (dur !in 1L..255L) continue
            val nextStart = out[i + 1].startMs
            val gapAfter = nextStart - w.endMs
            if (gapAfter < 220L) continue

            val wDb = rmsDb(w.startMs, w.endMs)
            val lateDb = rmsDb(w.startMs + dur / 2L, w.endMs)
            val preStart = maxOf(w.endMs, nextStart - 250L)
            val preNextDb = rmsDb(preStart, nextStart)

            // Case A: Non-sentence-ending word's trailing half plunged into silence while loud
            // speech onset sits immediately before words[i + 1]. Trim leading dead silence so the
            // snapped word lands right on true acoustic speech onset.
            if (!endsSentence && preNextDb >= lateDb + 8.0 && preNextDb >= -48.0) {
                var newStart = maxOf(w.endMs, nextStart - dur)
                val onsetFloorDb = preNextDb - 18.0
                val maxTrimStart = nextStart - 60L
                while (newStart + 20L <= maxTrimStart && rmsDb(newStart, newStart + 20L) < onsetFloorDb) {
                    newStart += 20L
                }
                if (newStart > w.startMs && nextStart > newStart) {
                    out[i] = w.copy(startMs = newStart, endMs = nextStart)
                }
                continue
            }

            // Case B: Word sits in dead silence (<= -52 dBFS) while a clear speech island sits
            // inside the gap [w.endMs + 40ms .. nextStart - 100ms]. Runs BOTH for non-sentence
            // words AND for standalone 1-word replies ending in '.?!' (e.g. "כן." after Speaker A's
            // '?' pinned at 1 ms onto Speaker A's tail in -75 dB silence while Speaker B spoke
            // inside the gap), preventing A -> B -> A 3-turn merges!
            val prevEndedSentenceOrPause = i == 0 ||
                out[i - 1].text.lastOrNull() in SENTENCE_END ||
                (w.startMs - out[i - 1].endMs) >= 200L
            if (wDb <= -52.0 && gapAfter >= 300L && (!endsSentence || prevEndedSentenceOrPause)) {
                var bestDb = -96.0
                var bestStart = -1L
                var tMs = w.endMs + 40L
                val scanLimit = nextStart - 100L
                while (tMs <= scanLimit) {
                    val winEnd = minOf(nextStart, tMs + 120L)
                    val d = rmsDb(tMs, winEnd)
                    if (d > bestDb) {
                        bestDb = d
                        bestStart = tMs
                    }
                    tMs += 40L
                }
                if (bestStart > w.startMs && bestDb >= wDb + 15.0 && bestDb >= -42.0) {
                    // Snap onto the start of the speech island (walk slightly back up to 80 ms if active).
                    var islandStart = bestStart
                    val islandFloor = bestDb - 14.0
                    val minIsland = maxOf(w.endMs + 20L, bestStart - 80L)
                    while (islandStart - 20L >= minIsland && rmsDb(islandStart - 20L, islandStart) >= islandFloor) {
                        islandStart -= 20L
                    }
                    val newEnd = minOf(nextStart, islandStart + dur)
                    if (newEnd > islandStart) {
                        out[i] = w.copy(startMs = islandStart, endMs = newEnd)
                    }
                }
            }
        }
        return out
    }

    /**
     * Inserts a clean localized placeholder (`[לא ברור]` for Hebrew, `[unintelligible]` otherwise)
     * ONLY for speech windows where greedy Whisper entered an unrecoverable loop (`>= 4 s` with 0
     * surviving words even after split-half retry). Attaches the dominant diarized speaker covering
     * the span when available, never duplicating spans that already contain decoded segments.
     */
    fun insertUnintelligibleMarkers(
        segments: List<TranscriptSegment>,
        unintelligibleSpans: List<Pair<Long, Long>>,
        diarizationTurns: List<DiarizationTurn>,
        languageCode: String?,
    ): List<TranscriptSegment> {
        if (unintelligibleSpans.isEmpty()) return segments
        val isHebrew = languageCode.equals("he", ignoreCase = true) ||
            languageCode.equals("iw", ignoreCase = true) ||
            segments.any { seg -> seg.text.any { ch -> ch in '\u0590'..'\u05FF' } }
        val marker = if (isHebrew) "[לא ברור]" else "[unintelligible]"
        val extras = ArrayList<TranscriptSegment>()
        for ((s, e) in unintelligibleSpans) {
            if (e <= s) continue
            val alreadyCovered = segments.any { seg ->
                val ov = minOf(seg.endMs, e) - maxOf(seg.startMs, s)
                ov >= 800L
            }
            if (alreadyCovered) continue
            val bestSpk = diarizationTurns
                .groupBy { it.speaker }
                .mapValues { (_, ts) -> ts.sumOf { (minOf(it.endMs, e) - maxOf(it.startMs, s)).coerceAtLeast(0L) } }
                .maxByOrNull { it.value }
                ?.takeIf { it.value >= 400L }
                ?.key
            extras += TranscriptSegment(text = marker, startMs = s, endMs = e, speaker = bestSpk)
        }
        return if (extras.isEmpty()) segments else (segments + extras).sortedBy { it.startMs }
    }

    /**
     * Global full-call Viterbi (HMM) word-speaker alignment over the complete call's [TimedWord]
     * timeline. Models acoustic turn-edge uncertainty (±350 ms clock jitter between neural
     * diarization and Whisper DTW), pause/punctuation-weighted switch penalties, and short Hebrew/
     * English standalone backchannel preservation, eliminating window-seam blindness and ad-hoc
     * greedy boundary snapping.
     */
    fun alignGlobalWordsToSegments(
        words: List<TimedWord>,
        diarizationTurns: List<DiarizationTurn>,
        overlapTurns: List<DiarizationTurn> = diarizationTurns,
        maxSegmentMs: Long = 8_000L,
        pauseSplitMs: Long = 1_200L,
    ): GlobalAlignmentResult {
        if (words.isEmpty()) return GlobalAlignmentResult(emptyList(), viterbiSwitches = 0)
        val sortedTurns = diarizationTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        if (sortedTurns.isEmpty()) {
            return GlobalAlignmentResult(groupUntaggedWords(words, maxSegmentMs, pauseSplitMs), viterbiSwitches = 0)
        }
        val sortedOverlapTurns = overlapTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }

        // Global speaker map ordered by first appearance across the entire call.
        val speakerMap = LinkedHashMap<Int, Int>()
        for (t in sortedTurns) {
            speakerMap.getOrPut(t.speaker) { speakerMap.size }
        }
        val numSpeakers = speakerMap.size
        val mappedTurns = sortedTurns.map { t -> t.copy(speaker = speakerMap.getValue(t.speaker)) }
        val mappedOverlapTurns = sortedOverlapTurns.mapNotNull { t ->
            speakerMap[t.speaker]?.let { mapped -> t.copy(speaker = mapped) }
        }

        // Snap Whisper DTW silence-drifted onset words forward onto the true speech turn onset:
        // Whisper cross-attention DTW often pins a short 1-token sentence-initial word right after
        // the previous sentence's punctuation (inside dead silence, 350–2000 ms before the speaker
        // actually begins). When a word has <25% overlap with any diarization turn, follows a
        // completed sentence ('.?!'), does not itself end a sentence, and sits >=250 ms before the
        // next word inside a subsequent turn, move it to the actual turn onset before Viterbi.
        val aligned = snapSilenceDriftedOnsetWords(words, mappedTurns).map { it.copy(speaker = 0) }
        var switches = 0

        if (numSpeakers == 1) {
            for (w in aligned) w.speaker = 0
        } else {
            val n = aligned.size
            val dp = Array(n) { DoubleArray(numSpeakers) }
            val back = Array(n) { IntArray(numSpeakers) }

            // Precompute emission scores E(w_i, s) with turn-edge uncertainty modeling.
            val emissions = Array(n) { i ->
                val postSentence = i == 0 || aligned[i - 1].text.lastOrNull() in SENTENCE_END
                computeWordEmissions(aligned[i], mappedTurns, numSpeakers, postSentence = postSentence)
            }

            for (s in 0 until numSpeakers) {
                dp[0][s] = emissions[0][s]
            }

            for (i in 1 until n) {
                val switchPenalty = computeSwitchPenalty(aligned, i)
                for (cur in 0 until numSpeakers) {
                    var bestPrev = 0
                    var bestScore = Double.NEGATIVE_INFINITY
                    for (prev in 0 until numSpeakers) {
                        val trans = if (prev == cur) 0.0 else -switchPenalty
                        val score = dp[i - 1][prev] + trans + emissions[i][cur]
                        if (score > bestScore) {
                            bestScore = score
                            bestPrev = prev
                        }
                    }
                    dp[i][cur] = bestScore
                    back[i][cur] = bestPrev
                }
            }

            var bestLast = 0
            for (s in 1 until numSpeakers) {
                if (dp[n - 1][s] > dp[n - 1][bestLast]) bestLast = s
            }
            aligned[n - 1].speaker = bestLast
            for (i in n - 2 downTo 0) {
                aligned[i].speaker = back[i + 1][aligned[i + 1].speaker]
            }
            for (i in 1 until n) {
                if (aligned[i].speaker != aligned[i - 1].speaker) switches++
            }
        }

        // Group consecutive same-speaker words into clean bubbles and annotate simultaneous overlaps.
        val segments = ArrayList<TranscriptSegment>()
        val segText = StringBuilder()
        var segStart = aligned[0].startMs
        var segEnd = aligned[0].endMs
        var segSpeaker = aligned[0].speaker

        fun flushSeg() {
            val t = segText.toString().replace(Regex("""\s+"""), " ").trim()
            if (t.isNotEmpty()) {
                val finalEnd = segEnd.coerceAtLeast(segStart)
                segments += TranscriptSegment(
                    text = t,
                    startMs = segStart,
                    endMs = finalEnd,
                    speaker = segSpeaker,
                    overlapSpeakers = findTrueSimultaneousOverlaps(segStart, finalEnd, segSpeaker, mappedOverlapTurns),
                )
            }
            segText.clear()
        }

        for (i in aligned.indices) {
            val w = aligned[i]
            val speakerChanged = segText.isNotEmpty() && w.speaker != segSpeaker
            val longPause = segText.isNotEmpty() && (w.startMs - segEnd >= pauseSplitMs)
            val hitDuration = segText.isNotEmpty() && (w.startMs - segStart >= maxSegmentMs)
            if (speakerChanged || longPause || hitDuration) {
                flushSeg()
                segStart = maxOf(w.startMs, segments.lastOrNull()?.endMs ?: 0L).coerceAtMost(w.endMs.coerceAtLeast(w.startMs))
                segEnd = segStart
                segSpeaker = w.speaker
            }
            if (segText.isNotEmpty()) segText.append(' ')
            segText.append(w.text)
            segEnd = maxOf(segEnd, w.endMs)
            if (w.text.lastOrNull() in SENTENCE_END) {
                flushSeg()
                if (i + 1 < aligned.size) {
                    segStart = maxOf(aligned[i + 1].startMs, segments.lastOrNull()?.endMs ?: 0L)
                        .coerceAtMost(aligned[i + 1].endMs.coerceAtLeast(aligned[i + 1].startMs))
                    segEnd = segStart
                    segSpeaker = aligned[i + 1].speaker
                }
            }
        }
        flushSeg()
        return GlobalAlignmentResult(segments = segments, viterbiSwitches = switches)
    }

    private fun snapSilenceDriftedOnsetWords(
        words: List<TimedWord>,
        mappedTurns: List<DiarizationTurn>,
    ): List<TimedWord> {
        if (words.size < 2 || mappedTurns.isEmpty()) return words
        val out = words.toMutableList()
        var i = 0
        while (i < out.size - 1) {
            val prevEndedSentence = i == 0 || out[i - 1].text.lastOrNull() in SENTENCE_END
            if (!prevEndedSentence) {
                i++
                continue
            }
            // Detect a 1-word OR 2-word sentence-initial cluster drifted into an inter-turn gap
            // (neither word ends a sentence, and the cluster ends >= 250 ms before the anchor word).
            var clusterEndIdx = -1
            for (k in 0..1) {
                val idx = i + k
                if (idx >= out.size - 1) break
                val wk = out[idx]
                if (wk.text.lastOrNull() in SENTENCE_END) break
                val wkEnd = wk.endMs.coerceAtLeast(wk.startMs + 40L)
                val next = out[idx + 1]
                val gapToNext = next.startMs - wkEnd
                if (gapToNext >= 250L) {
                    clusterEndIdx = idx
                    break
                }
                // Only chain a 2nd word if the first word is short (<= 300 ms) and tight (< 120 ms gap).
                if (wkEnd - wk.startMs > 300L || gapToNext > 120L) break
            }
            if (clusterEndIdx < 0) {
                i++
                continue
            }

            val anchor = out[clusterEndIdx + 1]
            val cStart = out[i].startMs
            val cEnd = out[clusterEndIdx].endMs.coerceAtLeast(cStart + 40L)
            val cDur = (cEnd - cStart).coerceAtLeast(40L)
            val gapToAnchor = anchor.startMs - cEnd

            // Verify cluster sits in acoustic silence (< 25% turn overlap), OR for a short single-token
            // word (<= 260 ms, gap >= 320 ms) only brushes the final <= 200 ms hangover tail of an ending turn.
            var cOverlap = 0L
            var onlyEndingTailHangover = true
            for (t in mappedTurns) {
                if (t.endMs <= cStart || t.startMs >= cEnd) continue
                val ov = (minOf(cEnd, t.endMs) - maxOf(cStart, t.startMs)).coerceAtLeast(0L)
                cOverlap += ov
                val tailFromStart = t.endMs - cStart
                if (tailFromStart > 200L || t.endMs > anchor.startMs - 200L) {
                    onlyEndingTailHangover = false
                }
            }
            val isSilenceOrHangover = (cOverlap * 4L < cDur) ||
                (clusterEndIdx == i && cDur <= 260L && gapToAnchor >= 320L && onlyEndingTailHangover)
            if (!isSilenceOrHangover) {
                i++
                continue
            }

            // Find the diarization turn starting after the drifted cluster that contains `anchor`.
            val anchorEnd = anchor.endMs.coerceAtLeast(anchor.startMs + 40L)
            val targetTurn = mappedTurns.firstOrNull { t ->
                t.startMs >= cStart + 150L &&
                    t.startMs <= anchorEnd &&
                    t.endMs > anchor.startMs - 150L
            }
            if (targetTurn == null) {
                i++
                continue
            }

            val clusterCount = clusterEndIdx - i + 1
            val totalSnapDur = (cDur.coerceIn(120L, 320L * clusterCount))
            val snappedClusterEnd = maxOf(targetTurn.startMs + 80L * clusterCount, anchor.startMs)
            val snappedClusterStart = maxOf(targetTurn.startMs, anchor.startMs - totalSnapDur)
                .coerceAtMost((snappedClusterEnd - 40L * clusterCount).coerceAtLeast(targetTurn.startMs))
            if (snappedClusterStart > cStart && snappedClusterEnd > snappedClusterStart) {
                val perWordDur = ((snappedClusterEnd - snappedClusterStart) / clusterCount).coerceAtLeast(40L)
                for (k in 0 until clusterCount) {
                    val ws = snappedClusterStart + k * perWordDur
                    val we = if (k == clusterCount - 1) snappedClusterEnd else minOf(snappedClusterEnd, ws + perWordDur)
                    out[i + k] = out[i + k].copy(startMs = ws, endMs = we)
                }
                i = clusterEndIdx + 1
            } else {
                i++
            }
        }
        return out
    }

    private fun computeWordEmissions(
        word: TimedWord,
        mappedTurns: List<DiarizationTurn>,
        numSpeakers: Int,
        postSentence: Boolean = false,
    ): DoubleArray {
        val wStart = word.startMs
        val wEnd = word.endMs.coerceAtLeast(wStart + 40L)
        val wDur = (wEnd - wStart).toDouble()
        val mid = (wStart + wEnd) / 2L

        val overlapMs = LongArray(numSpeakers)
        val confWeightedOverlap = DoubleArray(numSpeakers)
        val maxInteriorMs = LongArray(numSpeakers)
        var totalOverlap = 0L

        // Track nearest turn distance (and separate backward vs forward distance for silence gaps).
        val minDistToSpeaker = LongArray(numSpeakers) { Long.MAX_VALUE }
        val minEffSilenceDist = LongArray(numSpeakers) { Long.MAX_VALUE }

        for (t in mappedTurns) {
            val sp = t.speaker
            val dist = when {
                mid < t.startMs -> t.startMs - mid
                mid > t.endMs -> mid - t.endMs
                else -> 0L
            }
            if (dist < minDistToSpeaker[sp]) minDistToSpeaker[sp] = dist
            // After a completed sentence ('.?!'), Whisper DTW silence-drift pulls words backward into
            // the start of the gap; down-weight backward distance (2x) relative to forward onset.
            val effSilenceDist = if (postSentence && mid > t.endMs) dist * 2L else dist
            if (effSilenceDist < minEffSilenceDist[sp]) minEffSilenceDist[sp] = effSilenceDist

            if (t.endMs <= wStart || t.startMs >= wEnd) continue
            val ov = minOf(wEnd, t.endMs) - maxOf(wStart, t.startMs)
            if (ov > 0L) {
                overlapMs[sp] += ov
                confWeightedOverlap[sp] += ov.toDouble() * t.confidence.coerceIn(0.35f, 1.0f).toDouble()
                totalOverlap += ov
                if (mid in t.startMs..t.endMs) {
                    val interior = minOf(mid - t.startMs, t.endMs - mid)
                    if (interior > maxInteriorMs[sp]) maxInteriorMs[sp] = interior
                }
            }
        }

        val scores = DoubleArray(numSpeakers)
        if (totalOverlap > 0L) {
            // Find dominant overlapping speaker to see how close an *opposing* speaker turn is.
            var domSp = 0
            for (s in 1 until numSpeakers) {
                if (confWeightedOverlap[s] > confWeightedOverlap[domSp]) domSp = s
            }
            var nearestOtherDist = Long.MAX_VALUE
            var otherOverlap = 0L
            for (s in 0 until numSpeakers) {
                if (s != domSp) {
                    if (minDistToSpeaker[s] < nearestOtherDist) nearestOtherDist = minDistToSpeaker[s]
                    otherOverlap += overlapMs[s]
                }
            }
            // Scale certainty smoothly near speaker handoffs, keeping floor = 0.50 (ΔE = 2.00):
            // high enough that tight 1-word turns (switch_in + switch_out = 1.10) survive Viterbi,
            // yet below fluent mid-sentence penalties (2.45–2.75) so ±300 ms edge jitter still snaps
            // cleanly to sentence boundaries.
            val edgeCertainty = if (nearestOtherDist >= 480L) {
                1.0
            } else {
                (nearestOtherDist.toDouble() / 480.0).coerceIn(0.50, 1.0)
            }

            for (s in 0 until numSpeakers) {
                val frac = (overlapMs[s].toDouble() / wDur).coerceIn(0.0, 1.0)
                val interiorBonus = 0.04 * (maxInteriorMs[s].toDouble() / 300.0).coerceIn(0.0, 1.0)
                scores[s] = (3.2 * edgeCertainty * frac) - (0.8 * edgeCertainty * (1.0 - frac)) + interiorBonus
            }
        } else {
            // Word falls in a short gap between turns: smooth exponential decay toward nearest turn
            // (with 2x backward penalty after completed sentences to counter Whisper DTW early drift).
            for (s in 0 until numSpeakers) {
                val d = minEffSilenceDist[s]
                val decay = if (d == Long.MAX_VALUE) 0.0 else kotlin.math.exp(-d.toDouble() / 500.0)
                scores[s] = 2.0 * decay - 0.8
            }
        }
        return scores
    }

    private fun computeSwitchPenalty(words: List<TimedWord>, idx: Int): Double {
        val left = words[idx - 1]
        val right = words[idx]
        val gapMs = (right.startMs - left.endMs).coerceAtLeast(0L)
        val gapBeforeLeft = if (idx >= 2) {
            (left.startMs - words[idx - 2].endMs).coerceAtLeast(0L)
        } else {
            1_000L
        }
        val gapAfterRight = if (idx + 1 < words.size) {
            (words[idx + 1].startMs - right.endMs).coerceAtLeast(0L)
        } else {
            1_000L
        }
        val leftEndChar = left.text.lastOrNull()
        val rightEndChar = right.text.lastOrNull()
        val rightNorm = right.text.trim('.', ',', '?', '!', ':', ';', '"', '\'', '(', ')', '-', '–', '—').lowercase()
        val leftNorm = left.text.trim('.', ',', '?', '!', ':', ';', '"', '\'', '(', ')', '-', '–', '—').lowercase()

        // Bidirectional standalone backchannel check: a pause on EITHER side (or sentence punctuation)
        // allows switching both into and out of a short conversational reply cleanly.
        val rightIsStandaloneBackchannel =
            rightNorm in SHORT_BACKCHANNELS && (gapMs >= 140L || gapAfterRight >= 140L || rightEndChar in SENTENCE_END)
        val leftIsStandaloneBackchannel =
            leftNorm in SHORT_BACKCHANNELS && (gapMs >= 140L || gapBeforeLeft >= 140L || leftEndChar in SENTENCE_END)

        // A word bracketed by >= 400 ms silence on BOTH sides (or at the very end after >= 400 ms)
        // is an isolated short reply/question, not a dangling trailing word of the previous sentence.
        val rightIsIsolatedUtterance = gapMs >= 400L && gapAfterRight >= 400L

        // Cutting off the final word of an unfinished declarative sentence (e.g. "אז ניפגש | מחר.")
        // is penalized during fluent speech (< 260 ms gap) or tight period-bleed right before the
        // next speaker (<= 300 ms gap after '.'), NEVER on '?'/'!' or isolated utterances.
        val cutsSentenceFinalWord =
            leftEndChar !in SENTENCE_END &&
                rightEndChar == '.' &&
                !rightIsStandaloneBackchannel &&
                !rightIsIsolatedUtterance &&
                (gapMs < 260L || (gapAfterRight <= 300L && gapMs < 1_000L))

        var penalty = when {
            leftEndChar in SENTENCE_END && gapMs >= 80L -> 0.30
            leftEndChar in SENTENCE_END -> 0.55
            cutsSentenceFinalWord -> 2.45
            gapMs >= 260L -> 0.55
            leftEndChar in CLAUSE_END -> 1.35
            gapMs >= 180L -> 1.85
            else -> 2.75
        }
        if (rightIsStandaloneBackchannel || leftIsStandaloneBackchannel) {
            penalty = minOf(penalty, 0.70)
        }
        return penalty
    }

    private fun groupUntaggedWords(
        words: List<TimedWord>,
        maxSegmentMs: Long,
        pauseSplitMs: Long,
    ): List<TranscriptSegment> {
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
        return segments
    }

    /**
     * Word-level speaker alignment for token-timestamped ASR outputs (e.g. cross-attention DTW
     * Whisper or Parakeet TDT). Delegates to the unified [alignGlobalWordsToSegments] Viterbi HMM
     * decoder.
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

        val extraction = extractWindowWords(cleanFull, tokens, timestampsSec, durationsSec, windowOffsetMs)
        if (extraction.words.isEmpty()) {
            val base = listOf(TranscriptSegment(cleanFull, windowOffsetMs, windowOffsetMs))
            return DiarizationTurnMerger.assignSpeakersToSegments(base, diarizationTurns)
        }
        return alignGlobalWordsToSegments(
            words = extraction.words,
            diarizationTurns = diarizationTurns,
            overlapTurns = diarizationTurns,
            maxSegmentMs = maxSegmentMs,
            pauseSplitMs = pauseSplitMs,
        ).segments
    }

    /**
     * Returns speakers who genuinely talked **simultaneously** with [primarySpeaker] inside
     * `[startMs, endMs]` for at least [minSimultaneousMs] (true powerset crosstalk), never
     * flagging sequential adjacent turns as overlap.
     */
    fun findTrueSimultaneousOverlaps(
        startMs: Long,
        endMs: Long,
        primarySpeaker: Int,
        overlapTurns: List<DiarizationTurn>,
        minSimultaneousMs: Long = 350L,
    ): List<Int> {
        if (overlapTurns.isEmpty()) return emptyList()
        val safeEnd = endMs.coerceAtLeast(startMs + 1L)
        val sorted = overlapTurns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        val primaryTurns = sorted.filter {
            it.speaker == primarySpeaker && it.endMs > startMs && it.startMs < safeEnd
        }
        if (primaryTurns.isEmpty()) return emptyList()
        val maxContiguousOv = HashMap<Int, Long>()
        for (other in sorted) {
            if (other.endMs <= startMs) continue
            if (other.startMs >= safeEnd) break
            if (other.speaker == primarySpeaker) continue
            val oStart = maxOf(startMs, other.startMs)
            val oEnd = minOf(safeEnd, other.endMs)
            if (oEnd <= oStart) continue
            for (p in primaryTurns) {
                val simOv = minOf(oEnd, p.endMs) - maxOf(oStart, p.startMs)
                if (simOv > 0L) {
                    val prevBest = maxContiguousOv[other.speaker] ?: 0L
                    if (simOv > prevBest) maxContiguousOv[other.speaker] = simOv
                }
            }
        }
        return maxContiguousOv.entries
            .filter { it.value >= minSimultaneousMs }
            .sortedByDescending { it.value }
            .map { it.key }
    }

    /**
     * Groups [TimedWord]s decoded from a single speaker-attributed turn window into sentence/pause
     * [TranscriptSegment]s (for accurate tap-to-seek and Smart Search) while clamping timestamps
     * inside `[turnStartMs, turnEndMs]` and annotating true simultaneous crosstalk from [overlapTurns].
     */
    fun groupTurnWordsToSegments(
        words: List<TimedWord>,
        speaker: Int,
        turnStartMs: Long,
        turnEndMs: Long,
        overlapTurns: List<DiarizationTurn> = emptyList(),
        maxSegmentMs: Long = 8_000L,
        pauseSplitMs: Long = 1_400L,
    ): List<TranscriptSegment> {
        if (words.isEmpty()) return emptyList()
        val safeTurnEnd = turnEndMs.coerceAtLeast(turnStartMs)
        val clamped = words.map { w ->
            val s = w.startMs.coerceIn(turnStartMs, safeTurnEnd)
            val e = w.endMs.coerceIn(s, safeTurnEnd)
            w.copy(startMs = s, endMs = e, speaker = speaker)
        }
        val segments = ArrayList<TranscriptSegment>()
        val sb = StringBuilder()
        var segStart = clamped[0].startMs
        var segEnd = clamped[0].endMs

        fun flush() {
            val t = sb.toString().replace(Regex("""\s+"""), " ").trim()
            if (t.isNotEmpty()) {
                val finalEnd = segEnd.coerceAtLeast(segStart)
                segments += TranscriptSegment(
                    text = t,
                    startMs = segStart,
                    endMs = finalEnd,
                    speaker = speaker,
                    overlapSpeakers = findTrueSimultaneousOverlaps(segStart, finalEnd, speaker, overlapTurns),
                )
            }
            sb.clear()
        }

        for (i in clamped.indices) {
            val w = clamped[i]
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
                if (i + 1 < clamped.size) segStart = clamped[i + 1].startMs
            }
        }
        flush()
        return segments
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
                // Legitimate conversational Hebrew often repeats 1-word goodbyes/backchannels 3x
                // ("ביי ביי ביי", "כן כן כן", "טוב טוב טוב"), whereas true Whisper hallucination
                // loops repeat >= 5x for unigrams and >= 4x for bigrams.
                val minRepeats = when (n) {
                    1 -> 5
                    2 -> 4
                    else -> 3
                }
                if (words.size < n * minRepeats) continue
                var i = 0
                while (i + n * minRepeats <= words.size) {
                    var repeats = 1
                    while (i + (repeats + 1) * n <= words.size && slicesEqual(words, i, i + repeats * n, n)) {
                        repeats++
                    }
                    if (repeats >= minRepeats) {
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

    /**
     * Deduplicates leading words of [nextWords] that overlap the trailing suffix of [prevWords]
     * when two ASR windows overlap on a long monologue — dropping exact leading [TimedWord]s
     * **after** timestamp alignment so remaining word timestamps are never shifted backward.
     */
    fun deduplicateOverlapWords(
        prevWords: List<SherpaTokenSegmenter.TimedWord>,
        nextWords: List<SherpaTokenSegmenter.TimedWord>,
    ): List<SherpaTokenSegmenter.TimedWord> {
        if (prevWords.isEmpty() || nextWords.isEmpty()) return nextWords
        val prevEndMs = prevWords.last().endMs

        fun enforceSeamMonotonic(kept: List<SherpaTokenSegmenter.TimedWord>): List<SherpaTokenSegmenter.TimedWord> {
            if (kept.isEmpty()) return emptyList()
            // Drop any leading word whose entire span already ended well behind prevEndMs,
            // and clamp slight DTW seam jitter so timestamps never go backward across window seams.
            val firstIdx = kept.indexOfFirst { it.endMs > prevEndMs - 120L }
            if (firstIdx < 0) return emptyList()
            val trimmed = if (firstIdx > 0) kept.drop(firstIdx) else kept
            val first = trimmed[0]
            if (first.startMs >= prevEndMs) return trimmed
            val clampedStart = prevEndMs.coerceAtMost(first.endMs.coerceAtLeast(prevEndMs))
            val clampedEnd = first.endMs.coerceAtLeast(clampedStart + 40L)
            return listOf(first.copy(startMs = clampedStart, endMs = clampedEnd)) + trimmed.drop(1)
        }

        // 1. Exact suffix-prefix match (length >= 2) first.
        val maxOverlap = minOf(16, prevWords.size, nextWords.size)
        for (len in maxOverlap downTo 2) {
            var match = true
            for (k in 0 until len) {
                val wa = normalizeWord(prevWords[prevWords.size - len + k].text)
                val wb = normalizeWord(nextWords[k].text)
                if (wa.isEmpty() || wa != wb) {
                    match = false
                    break
                }
            }
            if (match) {
                return enforceSeamMonotonic(nextWords.drop(len))
            }
        }

        // 2. Fuzzy tail-prefix match: Whisper often cuts the final word of window N ("אבל אני...")
        //    or starts window N+1 1-3 words before the tail of window N. Search the last 16 words of
        //    prevWords against the first 16 overlap-region words of nextWords for the longest >= 2-word
        //    overlap whose matched suffix ends within 2 words of prevWords.last().
        val prevTailStart = (prevWords.size - 16).coerceAtLeast(0)
        val prevTail = prevWords.subList(prevTailStart, prevWords.size)
        val nextHeadLen = minOf(16, nextWords.size)
        var bestMatchLen = 0
        var bestDropCount = 0
        for (pStart in prevTail.indices) {
            for (nStart in 0 until nextHeadLen) {
                if (nextWords[nStart].startMs > prevEndMs + 1_200L) break
                var k = 0
                while (pStart + k < prevTail.size && nStart + k < nextHeadLen) {
                    val wa = normalizeWord(prevTail[pStart + k].text)
                    val wb = normalizeWord(nextWords[nStart + k].text)
                    if (wa.isEmpty() || wa != wb) break
                    k++
                }
                val tailRemaining = prevTail.size - (pStart + k)
                if (k >= 2 && tailRemaining <= 2 && k > bestMatchLen) {
                    bestMatchLen = k
                    bestDropCount = nStart + k
                }
            }
        }
        if (bestMatchLen >= 2 && bestDropCount > 0) {
            return enforceSeamMonotonic(nextWords.drop(bestDropCount))
        }

        // 3. Single-word suffix-prefix match ONLY if it sits right at the boundary timestamp
        //    (prevents a common Hebrew word like "אני" at the start of a 2 s overlap from
        //    short-circuiting and leaving 8 duplicated words behind!).
        if (normalizeWord(prevWords.last().text).let { it.isNotEmpty() && it == normalizeWord(nextWords.first().text) } &&
            nextWords.first().startMs >= prevEndMs - 450L
        ) {
            return enforceSeamMonotonic(nextWords.drop(1))
        }

        // 4. Timestamp fallback: drop leading words whose midpoint falls before prevEndMs.
        //    When ALL words fall before prevEndMs (firstNonOverlap < 0, e.g. stub overlap window),
        //    return emptyList() instead of duplicating the entire stub!
        val firstNonOverlap = nextWords.indexOfFirst { w ->
            val mid = (w.startMs + w.endMs) / 2L
            mid >= prevEndMs - 150L
        }
        return when {
            firstNonOverlap < 0 -> emptyList()
            firstNonOverlap > 0 -> enforceSeamMonotonic(nextWords.drop(firstNonOverlap))
            else -> enforceSeamMonotonic(nextWords)
        }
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

            // Allow up to 1.0 s padding grace so ±220 ms padding never spawns tiny 20-500 ms stub windows.
            val graceMaxMs = maxWinMs + 1_000L
            if (paddedEnd - paddedStart <= graceMaxMs) {
                val s0 = ((paddedStart * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                val s1 = ((paddedEnd * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
                if (s1 > s0) {
                    windows += AudioWindow(s0, s1, paddedStart, paddedEnd, speaker = null)
                }
            } else {
                // Long unbroken span > maxWinMs: search for the quietest acoustic pause inside
                // [pos + minWinMs, pos + maxWinMs] instead of blind fixed-stride mid-word slicing,
                // absorbing tiny trailing tails <= 2.5 s into the current window.
                val frameSamples = (sampleRate / 25).coerceAtLeast(1) // 40 ms RMS frames
                var pos = paddedStart
                while (pos < paddedEnd) {
                    val remaining = paddedEnd - pos
                    val end = if (remaining <= maxWinMs + 2_500L) {
                        paddedEnd
                    } else {
                        val searchStartMs = (pos + minWinMs.coerceAtMost((maxWinMs * 3L) / 4L)).coerceAtMost(paddedEnd)
                        val searchEndMs = (pos + maxWinMs).coerceAtMost(paddedEnd)
                        val ss = ((searchStartMs * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                        val se = ((searchEndMs * sampleRate) / 1000L).toInt().coerceIn(ss, samples.size)
                        val bestSample = if (se - ss >= frameSamples * 2) {
                            AudioWindowSplitter.findQuietestBoundary(samples, ss, se, frameSamples)
                        } else {
                            se
                        }
                        ((bestSample.toLong() * 1000L) / sampleRate).coerceIn(pos + 2_000L, paddedEnd)
                    }
                    val s0 = ((pos * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((end * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
                    if (s1 > s0) {
                        windows += AudioWindow(s0, s1, pos, end, speaker = null)
                    }
                    if (end >= paddedEnd) break
                    // Add gentle overlap on long continuous speech so cut syllables are never lost.
                    val nextPos = (end - overlapOnLongMonologueMs).coerceAtLeast(pos + 2_000L)
                    pos = nextPos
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
        longSilenceBreakMs: Long = 1_800L,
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

        // Noise-floor-adaptive 200 ms RMS scan: rescues genuinely quiet voices & trailing call
        // endings missed by BOTH VAD and diarization WITHOUT letting room tone / comfort noise
        // (-55..-40 dBFS) bridge across real inter-sentence pauses!
        val frameSamples = (sampleRate / 5).coerceAtLeast(1) // 200 ms
        val frameCount = (samples.size + frameSamples - 1) / frameSamples
        val frameRms = DoubleArray(frameCount)
        var pos = 0
        var fIdx = 0
        while (pos < samples.size && fIdx < frameCount) {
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
            frameRms[fIdx++] = kotlin.math.sqrt(sumSq / n.coerceAtLeast(1))
            pos = end
        }
        val adaptiveRmsThreshold = if (fIdx >= 8) {
            val sortedRms = frameRms.copyOf(fIdx).also { it.sort() }
            val p15Rms = sortedRms[(fIdx * 15) / 100]
            maxOf(energyRmsThreshold.toDouble(), p15Rms * 2.5)
        } else {
            energyRmsThreshold.toDouble()
        }

        // Build existing VAD U diarization coverage intervals (padded ±250 ms) so the residual
        // energy rescue ONLY adds spans outside already-detected speech and never erases pauses.
        val known = ArrayList<Pair<Long, Long>>(raw.size)
        for ((s, e) in raw.sortedBy { it.first }) {
            val ps = (s - 250L).coerceAtLeast(0L)
            val pe = (e + 250L).coerceAtMost(totalMs)
            val prev = known.lastOrNull()
            if (prev != null && ps <= prev.second) {
                known[known.lastIndex] = prev.first to maxOf(prev.second, pe)
            } else {
                known += ps to pe
            }
        }
        fun isCoveredByKnown(startMs: Long, endMs: Long): Boolean {
            for ((ks, ke) in known) {
                if (ke <= startMs) continue
                if (ks >= endMs) break
                if (ks <= startMs && ke >= endMs) return true
            }
            return false
        }

        var runStartMs = -1L
        for (k in 0 until fIdx) {
            val fStartMs = (k.toLong() * frameSamples * 1000L) / sampleRate
            val fEndMs = minOf(totalMs, ((k.toLong() + 1L) * frameSamples * 1000L) / sampleRate)
            val activeUncovered = frameRms[k] >= adaptiveRmsThreshold && !isCoveredByKnown(fStartMs, fEndMs)
            if (activeUncovered) {
                if (runStartMs < 0L) runStartMs = fStartMs
            } else if (runStartMs >= 0L) {
                if (fStartMs - runStartMs >= 400L) raw += runStartMs to fStartMs
                runStartMs = -1L
            }
            if (k == fIdx - 1 && runStartMs >= 0L) {
                if (fEndMs - runStartMs >= 400L) raw += runStartMs to fEndMs
            }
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
            longSilenceBreakMs = longSilenceBreakMs,
            padMs = padMs,
            overlapOnLongMonologueMs = overlapOnLongMonologueMs,
        )
    }

    /**
     * Builds **coverage-safe per-turn** speaker-attributed [AudioWindow]s directly from consolidated
     * exclusive [diarizationTurns], eliminating cross-speaker word bleeding by construction:
     *
     * 1. Rescues any active speech spans (`>= minUncoveredSpanMs`) found by Silero VAD or the
     *    low-threshold residual RMS scan that diarization missed (e.g., quiet call endings),
     *    assigning each rescued span to the nearest diarization turn's speaker so zero speech is
     *    ever dropped.
     * 2. Merges consecutive turns by the **same speaker** across pauses `<= sameSpeakerMergeGapMs`
     *    (capped at `maxWindowSec`) so a continuous thought stays in one STT context window.
     * 3. Applies **midpoint-safe** `±padMs` padding so a turn window never crosses the midpoint into
     *    the neighboring speaker's turn.
     * 4. Splits any single-speaker monologue longer than `maxWindowSec` at the quietest pause via
     *    [AudioWindowSplitter.splitRange] while preserving `speaker`.
     */
    fun buildCoverageSafeTurnWindows(
        diarizationTurns: List<DiarizationTurn>,
        vadSpansMs: List<Pair<Long, Long>>,
        samples: FloatArray,
        sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
        maxWindowSec: Int = 15,
        sameSpeakerMergeGapMs: Long = 1_400L,
        padMs: Long = 120L,
        minTurnMs: Long = 200L,
        minUncoveredSpanMs: Long = 350L,
        energyRmsThreshold: Float = 0.0010f,
    ): List<AudioWindow> {
        if (samples.isEmpty() || sampleRate <= 0) return emptyList()
        val totalMs = (samples.size.toLong() * 1000L) / sampleRate
        if (totalMs <= 0L) return emptyList()

        val sortedTurns = diarizationTurns
            .mapNotNull { t ->
                val s = t.startMs.coerceIn(0L, totalMs)
                val e = t.endMs.coerceIn(s, totalMs)
                if (e - s >= minTurnMs) t.copy(startMs = s, endMs = e) else null
            }
            .sortedBy { it.startMs }
        if (sortedTurns.isEmpty()) {
            return buildCoverageSafeWindows(
                vadSpansMs = vadSpansMs,
                diarizationTurns = emptyList(),
                samples = samples,
                sampleRate = sampleRate,
                minWindowSec = (maxWindowSec - 5).coerceAtLeast(8),
                maxWindowSec = maxWindowSec,
                energyRmsThreshold = energyRmsThreshold,
            )
        }

        // Normalize speaker IDs in order of first appearance (preserves already-normalized 0, 1, ...).
        val speakerMap = LinkedHashMap<Int, Int>()
        val normalized = sortedTurns.map { t ->
            t.copy(speaker = speakerMap.getOrPut(t.speaker) { speakerMap.size })
        }

        // 1. Coverage-safety net: collect Silero VAD U residual RMS active spans, subtract all
        //    diarization turns (±150 ms), and rescue any uncovered >= minUncoveredSpanMs active speech.
        val activeRaw = ArrayList<Pair<Long, Long>>(vadSpansMs.size + 16)
        for ((s, e) in vadSpansMs) {
            val cs = s.coerceIn(0L, totalMs)
            val ce = e.coerceIn(cs, totalMs)
            if (ce > cs) activeRaw += cs to ce
        }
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
                activeRaw += runStartMs to fStartMs
                runStartMs = -1L
            }
            if (end >= samples.size && runStartMs >= 0L) {
                activeRaw += runStartMs to fEndMs
            }
            pos = end
        }

        val rescued = ArrayList<DiarizationTurn>()
        if (activeRaw.isNotEmpty()) {
            activeRaw.sortBy { it.first }
            val activeMerged = ArrayList<Pair<Long, Long>>(activeRaw.size)
            for (sp in activeRaw) {
                val prev = activeMerged.lastOrNull()
                if (prev != null && sp.first <= prev.second + 350L) {
                    activeMerged[activeMerged.lastIndex] = prev.first to maxOf(prev.second, sp.second)
                } else {
                    activeMerged += sp
                }
            }
            val coverMarginMs = 150L
            for ((aStart, aEnd) in activeMerged) {
                var pieces = listOf(aStart to aEnd)
                for (t in normalized) {
                    val tStart = (t.startMs - coverMarginMs).coerceAtLeast(0L)
                    val tEnd = (t.endMs + coverMarginMs).coerceAtMost(totalMs)
                    if (tEnd <= aStart) continue
                    if (tStart >= aEnd) break
                    val next = ArrayList<Pair<Long, Long>>(pieces.size + 1)
                    for ((ps, pe) in pieces) {
                        if (tEnd <= ps || tStart >= pe) {
                            next += ps to pe
                        } else {
                            if (tStart > ps) next += ps to tStart
                            if (tEnd < pe) next += tEnd to pe
                        }
                    }
                    pieces = next
                    if (pieces.isEmpty()) break
                }
                for ((ps, pe) in pieces) {
                    if (pe - ps < minUncoveredSpanMs) continue
                    val s0 = ((ps * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((pe * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
                    if (s1 <= s0 || AudioWindowSplitter.isNearSilence(samples, s0, s1, energyRmsThreshold)) continue
                    val mid = (ps + pe) / 2L
                    val nearestSpeaker = normalized.minByOrNull { t ->
                        when {
                            mid < t.startMs -> t.startMs - mid
                            mid > t.endMs -> mid - t.endMs
                            else -> 0L
                        }
                    }?.speaker ?: 0
                    rescued += DiarizationTurn(startMs = ps, endMs = pe, speaker = nearestSpeaker, confidence = 0.5f)
                }
            }
        }

        val combined = (normalized + rescued).sortedBy { it.startMs }

        // 2. Merge consecutive same-speaker turns across pauses <= sameSpeakerMergeGapMs (up to maxWinMs).
        val maxWinMs = maxWindowSec * 1000L
        val merged = ArrayList<DiarizationTurn>(combined.size)
        for (turn in combined) {
            val prev = merged.lastOrNull()
            if (prev != null &&
                prev.speaker == turn.speaker &&
                turn.startMs - prev.endMs <= sameSpeakerMergeGapMs &&
                maxOf(prev.endMs, turn.endMs) - prev.startMs <= maxWinMs
            ) {
                merged[merged.lastIndex] = prev.copy(
                    endMs = maxOf(prev.endMs, turn.endMs),
                    confidence = maxOf(prev.confidence, turn.confidence),
                )
            } else {
                merged += turn
            }
        }

        // 3. Midpoint-safe ±padMs padding and pause-aligned splitting of long monologues (> maxWindowSec).
        val windows = ArrayList<AudioWindow>(merged.size)
        for (i in merged.indices) {
            val cur = merged[i]
            val prevEnd = if (i > 0) merged[i - 1].endMs else 0L
            val nextStart = if (i + 1 < merged.size) merged[i + 1].startMs else totalMs

            val paddedStart = maxOf(
                0L,
                cur.startMs - padMs,
                if (i > 0) (prevEnd + cur.startMs) / 2L else 0L,
            ).coerceAtMost(cur.startMs)
            val paddedEnd = minOf(
                totalMs,
                cur.endMs + padMs,
                if (i + 1 < merged.size) (cur.endMs + nextStart) / 2L else totalMs,
            ).coerceAtLeast(cur.endMs)

            val s0 = ((paddedStart * sampleRate) / 1000L).toInt().coerceIn(0, samples.size)
            val s1 = ((paddedEnd * sampleRate) / 1000L).toInt().coerceIn(s0, samples.size)
            if (s1 <= s0) continue

            if (s1 - s0 > maxWindowSec * sampleRate) {
                windows += AudioWindowSplitter.splitRange(
                    samples = samples,
                    rangeStart = s0,
                    rangeEnd = s1,
                    sampleRate = sampleRate,
                    minWindowSec = (maxWindowSec - 5).coerceAtLeast(8),
                    maxWindowSec = maxWindowSec,
                    silenceRmsThreshold = 0.0005f,
                    speaker = cur.speaker,
                )
            } else {
                windows += AudioWindow(
                    startSample = s0,
                    endSample = s1,
                    startMs = paddedStart,
                    endMs = paddedEnd,
                    speaker = cur.speaker,
                )
            }
        }
        return windows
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

    internal fun findQuietestBoundary(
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
 * 1. Geometrically excises overlapping speech ([extractCleanSpans]) so cluster centroids and
 *    exported speaker voiceprints are never contaminated by simultaneous crosstalk.
 * 2. Consolidates over-split raw clusters via **true average-linkage AHC** (unnormalized mean of
 *    L2-normalized embeddings, whose dot product equals exact weighted average pairwise cosine),
 *    honoring cannot-link constraints when an enrolled `"Me"` [ownerVoiceprint] is present.
 * 3. Protects owner-matching clusters down to 500 ms clean speech and applies calibrated
 *    `min_cluster_size` outlier absorption without blindly swallowing distinct short-call speakers.
 * 4. Builds clean per-speaker voiceprints directly from the final clusters (fixing merged-turn
 *    embedding loss) and provides [toExclusiveTurns] for overlap-free splitting & alignment.
 */
object SpeakerClusterConsolidator {

    data class ConsolidationStats(
        val rawSpeakerCount: Int,
        val finalSpeakerCount: Int,
        val cleanMsBySpeaker: List<Long>,
        val maxInterClusterCos: Float,
        val rawMaxInterClusterCos: Float,
        val rawClusterSummary: String,
        val ownerAnchored: Boolean,
        val ownerTopSim: Float,
        val ownerMargin: Float,
        val overlapMsTotal: Long,
    )

    data class ConsolidationResult(
        val turns: List<DiarizationTurn>,
        val speakerVoices: Map<Int, FloatArray>,
        val stats: ConsolidationStats,
    )

    /**
     * Subtracts every overlapping interval from other speakers out of `rawTurns[targetIndex]`,
     * returning clean non-overlapping `(startMs, endMs)` spans >= [minSpanMs] sorted longest-first.
     */
    fun extractCleanSpans(
        rawTurns: List<DiarizationTurn>,
        targetIndex: Int,
        minSpanMs: Long = 500L,
    ): List<Pair<Long, Long>> {
        val target = rawTurns.getOrNull(targetIndex) ?: return emptyList()
        if (target.endMs <= target.startMs) return emptyList()
        var pieces = listOf(target.startMs to target.endMs)
        for (j in rawTurns.indices) {
            if (j == targetIndex) continue
            val other = rawTurns[j]
            if (other.speaker == target.speaker) continue
            if (other.endMs <= target.startMs || other.startMs >= target.endMs) continue
            val next = ArrayList<Pair<Long, Long>>(pieces.size + 1)
            for ((s, e) in pieces) {
                if (other.endMs <= s || other.startMs >= e) {
                    next += s to e
                } else {
                    if (other.startMs > s) next += s to other.startMs
                    if (other.endMs < e) next += other.endMs to e
                }
            }
            pieces = next
            if (pieces.isEmpty()) break
        }
        return pieces
            .filter { (s, e) -> e - s >= minSpanMs }
            .sortedByDescending { (s, e) -> e - s }
    }

    /**
     * Converts powerset diarization turns (which may contain simultaneous overlapping speakers)
     * into a clean, non-overlapping exclusive timeline (mirroring `pyannote community-1`'s
     * `exclusive_speaker_diarization`) so [VoiceSplitter] never creates duplicate concurrent turns.
     * The original powerset turns should still be kept separately for overlap badges.
     */
    fun toExclusiveTurns(turns: List<DiarizationTurn>): List<DiarizationTurn> {
        val valid = turns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        if (valid.size <= 1) return valid

        // Collect all unique boundary timestamps.
        val points = valid.flatMap { listOf(it.startMs, it.endMs) }.distinct().sorted()
        val out = ArrayList<DiarizationTurn>(valid.size)
        var prevSp = -1

        for (i in 0 until points.size - 1) {
            val s = points[i]
            val e = points[i + 1]
            if (e <= s) continue
            val active = valid.filter { it.startMs <= s && it.endMs >= e }
            if (active.isEmpty()) continue
            val chosen = if (active.size == 1) {
                active[0]
            } else {
                // During simultaneous overlap, prefer the speaker already holding the floor
                // (continuity), tie-broken by higher confidence and longer total turn duration.
                active.maxByOrNull { t ->
                    val contBonus = if (t.speaker == prevSp) 10_000_000L else 0L
                    val confScore = (t.confidence.coerceIn(0f, 1f) * 1_000_000f).toLong()
                    val durScore = (t.endMs - t.startMs).coerceAtMost(999_999L)
                    contBonus + confScore + durScore
                }!!
            }
            prevSp = chosen.speaker
            val last = out.lastOrNull()
            if (last != null && last.speaker == chosen.speaker && s <= last.endMs) {
                out[out.lastIndex] = last.copy(
                    endMs = maxOf(last.endMs, e),
                    confidence = maxOf(last.confidence, chosen.confidence),
                )
            } else {
                out += DiarizationTurn(startMs = s, endMs = e, speaker = chosen.speaker, confidence = chosen.confidence)
            }
        }
        return out
    }

    fun consolidate(
        rawTurns: List<DiarizationTurn>,
        turnEmbeddings: Map<Int, FloatArray>,
        mergeSimThreshold: Float = 0.56f,
        majorMinCleanMs: Long = 2_000L,
        distinctMicroMinCleanMs: Long = 800L,
        distinctMicroMaxSim: Float = 0.42f,
        absorbMinSim: Float = 0.38f,
        ownerVoiceprint: FloatArray? = null,
        cleanTurnDurationMs: Map<Int, Long> = emptyMap(),
    ): List<DiarizationTurn> = consolidateDetailed(
        rawTurns = rawTurns,
        turnEmbeddings = turnEmbeddings,
        mergeSimThreshold = mergeSimThreshold,
        majorMinCleanMs = majorMinCleanMs,
        distinctMicroMinCleanMs = distinctMicroMinCleanMs,
        distinctMicroMaxSim = distinctMicroMaxSim,
        absorbMinSim = absorbMinSim,
        ownerVoiceprint = ownerVoiceprint,
        cleanTurnDurationMs = cleanTurnDurationMs,
    ).turns

    fun consolidateDetailed(
        rawTurns: List<DiarizationTurn>,
        turnEmbeddings: Map<Int, FloatArray>,
        mergeSimThreshold: Float = 0.56f,
        majorMinCleanMs: Long = 2_000L,
        distinctMicroMinCleanMs: Long = 800L,
        distinctMicroMaxSim: Float = 0.42f,
        absorbMinSim: Float = 0.38f,
        ownerVoiceprint: FloatArray? = null,
        cleanTurnDurationMs: Map<Int, Long> = emptyMap(),
    ): ConsolidationResult {
        if (rawTurns.isEmpty()) {
            return ConsolidationResult(
                turns = emptyList(),
                speakerVoices = emptyMap(),
                stats = ConsolidationStats(0, 0, emptyList(), 0f, 0f, "", false, -1f, 0f, 0L),
            )
        }
        val indexed = rawTurns.mapIndexedNotNull { idx, turn ->
            if (turn.endMs > turn.startMs) {
                val explicitClean = cleanTurnDurationMs[idx]
                IndexedTurn(
                    originalIndex = idx,
                    turn = turn,
                    embedding = turnEmbeddings[idx]?.takeIf { it.isNotEmpty() }?.let { l2Normalize(it) },
                    explicitCleanMs = explicitClean,
                )
            } else {
                null
            }
        }.sortedBy { it.turn.startMs }
        if (indexed.isEmpty()) {
            return ConsolidationResult(
                turns = emptyList(),
                speakerVoices = emptyMap(),
                stats = ConsolidationStats(0, 0, emptyList(), 0f, 0f, "", false, -1f, 0f, 0L),
            )
        }

        val rawSpeakerCount = indexed.map { it.turn.speaker }.distinct().size
        val ownerUnit = ownerVoiceprint?.takeIf { it.isNotEmpty() }?.let { l2Normalize(it) }

        // Measure overlap per turn and total call overlap.
        var overlapMsTotal = 0L
        val cleanMsPerTurn = LongArray(indexed.size)
        val isCleanAnchor = BooleanArray(indexed.size) { i ->
            val cur = indexed[i].turn
            val dur = cur.endMs - cur.startMs
            var overlapMs = 0L
            for (j in indexed.indices) {
                if (i == j) continue
                val other = indexed[j].turn
                if (other.speaker == cur.speaker) continue
                if (other.endMs <= cur.startMs) continue
                if (other.startMs >= cur.endMs) break
                val ov = (minOf(cur.endMs, other.endMs) - maxOf(cur.startMs, other.startMs)).coerceAtLeast(0L)
                overlapMs += ov
                if (j > i) overlapMsTotal += ov
            }
            val cleanMs = indexed[i].explicitCleanMs ?: (dur - overlapMs).coerceAtLeast(0L)
            cleanMsPerTurn[i] = cleanMs
            cleanMs >= MIN_DISTINCT_FLOOR_MS && (indexed[i].explicitCleanMs != null || overlapMs.toFloat() / dur.toFloat() < 0.25f)
        }

        // Build initial clusters keyed by raw speaker ID.
        class MutableCluster(
            var id: Int,
            val memberIndices: MutableList<Int> = ArrayList(),
        ) {
            var cleanMs: Long = 0L
            var totalMs: Long = 0L
            var anchorEmbCount: Int = 0
            /** Unnormalized weighted average of unit turn embeddings: dot(uA, uB) = exact average linkage cosine. */
            var unitMean: FloatArray? = null
            /** L2-normalized centroid for single-vector queries (turn refinement, owner matching, saved voiceprint). */
            var centroid: FloatArray? = null
            var ownerSim: Float = -1f

            fun recompute() {
                cleanMs = 0L
                totalMs = 0L
                anchorEmbCount = 0
                var dim = 0
                for (mIdx in memberIndices) {
                    val item = indexed[mIdx]
                    val dur = (item.turn.endMs - item.turn.startMs).coerceAtLeast(1L)
                    totalMs += dur
                    if (isCleanAnchor[mIdx]) cleanMs += cleanMsPerTurn[mIdx]
                    val emb = item.embedding
                    if (emb != null && emb.isNotEmpty()) dim = emb.size
                }
                if (dim == 0) {
                    unitMean = null
                    centroid = null
                    ownerSim = -1f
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
                        val baseDur = if (pass == 0) cleanMsPerTurn[mIdx] else (item.turn.endMs - item.turn.startMs)
                        val dur = baseDur.coerceIn(500L, 4_000L).toDouble()
                        val conf = item.turn.confidence.coerceIn(0.25f, 1.0f).toDouble()
                        val w = dur * conf
                        for (d in 0 until dim) acc[d] += emb[d] * w
                        weightSum += w
                        if (pass == 0) anchorEmbCount++
                    }
                    if (weightSum > 0.0) break
                }
                if (weightSum > 0.0) {
                    val rawMean = FloatArray(dim) { (acc[it] / weightSum).toFloat() }
                    unitMean = rawMean
                    centroid = l2Normalize(rawMean)
                    ownerSim = if (ownerUnit != null && ownerUnit.size == dim) cosine(centroid!!, ownerUnit) else -1f
                } else {
                    unitMean = null
                    centroid = null
                    ownerSim = -1f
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

        // Snapshot zero-PII pre-consolidation raw cluster metrics for calibration diagnostics.
        var rawMaxInterCos = 0f
        for (i in clusters.indices) {
            val ci = clusters[i].centroid ?: continue
            for (j in i + 1 until clusters.size) {
                val cj = clusters[j].centroid ?: continue
                val sim = cosine(ci, cj)
                if (sim > rawMaxInterCos) rawMaxInterCos = sim
            }
        }
        val rawClusterSummary = clusters.take(6).joinToString(",") { cl ->
            val tSec = String.format(java.util.Locale.US, "%.1f", cl.totalMs / 1000f)
            val cSec = String.format(java.util.Locale.US, "%.1f", cl.cleanMs / 1000f)
            val oStr = if (cl.ownerSim > -0.99f) String.format(java.util.Locale.US, "/o%.2f", cl.ownerSim) else ""
            val eFlag = if (cl.centroid != null) "" else "/noEmb"
            "${cl.id}:${tSec}s(c${cSec}s$oStr$eFlag)"
        }

        // Stage 1: Scale-invariant L2-normalized Centroid AHC (immune to multi-turn unitMean norm
        // shrinkage on long 5+ min 8 kHz phone calls!), respecting owner cannot-link constraints.
        while (clusters.size > 1) {
            var bestI = -1
            var bestJ = -1
            var bestSim = -1f
            for (i in 0 until clusters.size) {
                val ci = clusters[i].centroid ?: continue
                for (j in i + 1 until clusters.size) {
                    val cj = clusters[j].centroid ?: continue
                    if (ownerUnit != null) {
                        val oi = clusters[i].ownerSim
                        val oj = clusters[j].ownerSim
                        val isCannotLink =
                            (oi >= OWNER_STRONG_SIM && oj in -0.99f..OWNER_CLEAR_NON_SIM) ||
                                (oj >= OWNER_STRONG_SIM && oi in -0.99f..OWNER_CLEAR_NON_SIM)
                        if (isCannotLink) continue
                    }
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

        // Identify owner-protected cluster (if enrolled) before Stage 2 major/micro absorption.
        var ownerProtectedCluster: MutableCluster? = null
        var ownerTopSim = -1f
        var ownerMargin = 0f
        if (ownerUnit != null) {
            val scored = clusters
                .filter { it.centroid != null && it.cleanMs >= OWNER_ANCHOR_MIN_CLEAN_MS }
                .sortedByDescending { it.ownerSim }
            if (scored.isNotEmpty()) {
                val top = scored[0]
                ownerTopSim = top.ownerSim
                val second = scored.getOrNull(1)?.ownerSim ?: -1f
                ownerMargin = if (second > -0.99f) ownerTopSim - second else ownerTopSim
                if (ownerTopSim >= VoiceMatcher.OWNER_MIN_SIMILARITY &&
                    (scored.size == 1 || ownerMargin >= VoiceMatcher.OWNER_MIN_MARGIN)
                ) {
                    ownerProtectedCluster = top
                }
            }
        }

        // Stage 2: Phone-call-aware min_cluster_size absorption:
        // - When only 1 major cluster exists (short 2-person calls), be generous about preserving
        //   the 2nd distinct caller (>= 600 ms clean speech & sim < 0.48) so 2-party calls never collapse 2->1.
        // - When >= 2 major clusters already exist, be strict about spawning a 3rd+ speaker
        //   (>= 1.8 s clean speech & sim < 0.30, OR >= distinctMicroMinCleanMs with near-orthogonal sim < 0.25)
        //   so echo/codec fragments on 2-person calls never spawn phantom 3rd speakers.
        val major = clusters.filter {
            it.cleanMs >= majorMinCleanMs ||
                it === ownerProtectedCluster
        }.toMutableList()
        if (major.isNotEmpty()) {
            val micro = clusters.filter { it !in major }.sortedByDescending { it.cleanMs }
            for (m in micro) {
                val mc = m.centroid
                val bestMajor = if (mc != null) {
                    major.mapNotNull { maj ->
                        maj.centroid?.let { maj to cosine(mc, it) }
                    }.maxByOrNull { it.second }
                } else {
                    null
                }
                val isDistinctRealSpeaker = if (major.size == 1) {
                    // Protect the 2nd caller on short/asymmetric 2-person calls (>= 450 ms clean speech)!
                    m.cleanMs >= MIN_DISTINCT_FLOOR_MS &&
                        m.centroid != null &&
                        bestMajor != null &&
                        bestMajor.second < mergeSimThreshold
                } else {
                    // Already have >= 2 major speakers: require strong evidence for a 3rd+ speakerphone voice.
                    m.centroid != null && bestMajor != null && (
                        (m.cleanMs >= THIRD_SPEAKER_MIN_CLEAN_MS && bestMajor.second < THIRD_SPEAKER_MAX_SIM) ||
                            (m.cleanMs >= distinctMicroMinCleanMs && bestMajor.second < ORTHOGONAL_THIRD_MAX_SIM)
                        )
                }

                if (isDistinctRealSpeaker) {
                    major += m
                } else {
                    // Absorb tiny/similar micro-cluster into the closest major speaker by voice (or largest if unfingerprinted).
                    val absorbTarget = when {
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

        // Recompute owner stats on final clusters for zero-PII diagnostics.
        if (ownerUnit != null && clusters.isNotEmpty()) {
            val finalScored = clusters.mapNotNull { it.centroid?.let { c -> cosine(c, ownerUnit) } }.sortedDescending()
            if (finalScored.isNotEmpty()) {
                ownerTopSim = finalScored[0]
                ownerMargin = if (finalScored.size >= 2) finalScored[0] - finalScored[1] else finalScored[0]
            }
        }

        // Compute max inter-cluster cosine on final clusters for zero-PII calibration telemetry.
        var maxInterCos = 0f
        for (i in clusters.indices) {
            val ci = clusters[i].centroid ?: continue
            for (j in i + 1 until clusters.size) {
                val cj = clusters[j].centroid ?: continue
                val sim = cosine(ci, cj)
                if (sim > maxInterCos) maxInterCos = sim
            }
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

        // Stage 4: Merge adjacent same-speaker turns (gap <= 300ms), normalize speaker IDs 0, 1, 2...,
        // and build clean per-speaker voiceprints directly from the final turn-to-speaker assignments.
        val speakerOrder = LinkedHashMap<Int, Int>()
        val result = ArrayList<DiarizationTurn>(indexed.size)
        val voiceAcc = LinkedHashMap<Int, Pair<DoubleArray, Double>>()
        val cleanByNormSpeaker = LinkedHashMap<Int, Long>()

        for (i in indexed.indices) {
            val item = indexed[i]
            val t = item.turn
            val normSp = speakerOrder.getOrPut(assignedCluster[i]) { speakerOrder.size }
            cleanByNormSpeaker[normSp] = (cleanByNormSpeaker[normSp] ?: 0L) + cleanMsPerTurn[i]

            // Accumulate speaker voiceprint from every turn embedding (weighted toward clean speech).
            val emb = item.embedding
            if (emb != null && emb.isNotEmpty()) {
                val weight = if (isCleanAnchor[i]) {
                    cleanMsPerTurn[i].coerceAtLeast(300L).toDouble()
                } else {
                    (t.endMs - t.startMs).coerceAtLeast(100L).toDouble() * 0.25
                }
                val existing = voiceAcc[normSp]
                if (existing == null) {
                    voiceAcc[normSp] = DoubleArray(emb.size) { emb[it].toDouble() * weight } to weight
                } else if (existing.first.size == emb.size) {
                    val sum = existing.first
                    for (d in emb.indices) sum[d] += emb[d].toDouble() * weight
                    voiceAcc[normSp] = sum to (existing.second + weight)
                }
            }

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

        val speakerVoices = LinkedHashMap<Int, FloatArray>(voiceAcc.size)
        for ((sp, pair) in voiceAcc) {
            val (sum, totalW) = pair
            if (totalW <= 0.0) continue
            speakerVoices[sp] = l2Normalize(FloatArray(sum.size) { (sum[it] / totalW).toFloat() })
        }

        val finalSpeakerCount = speakerOrder.size
        val cleanMsOrdered = (0 until finalSpeakerCount).map { cleanByNormSpeaker[it] ?: 0L }
        return ConsolidationResult(
            turns = result,
            speakerVoices = speakerVoices,
            stats = ConsolidationStats(
                rawSpeakerCount = rawSpeakerCount,
                finalSpeakerCount = finalSpeakerCount,
                cleanMsBySpeaker = cleanMsOrdered,
                maxInterClusterCos = maxInterCos,
                rawMaxInterClusterCos = rawMaxInterCos,
                rawClusterSummary = rawClusterSummary,
                ownerAnchored = ownerProtectedCluster != null,
                ownerTopSim = ownerTopSim,
                ownerMargin = ownerMargin,
                overlapMsTotal = overlapMsTotal,
            ),
        )
    }

    private const val OWNER_ANCHOR_MIN_CLEAN_MS = 500L
    private const val OWNER_STRONG_SIM = 0.55f
    private const val OWNER_CLEAR_NON_SIM = 0.32f
    private const val MIN_DISTINCT_FLOOR_MS = 450L
    private const val THIRD_SPEAKER_MIN_CLEAN_MS = 1_800L
    private const val THIRD_SPEAKER_MAX_SIM = 0.28f
    private const val ORTHOGONAL_THIRD_MAX_SIM = 0.20f

    private data class IndexedTurn(
        val originalIndex: Int,
        val turn: DiarizationTurn,
        val embedding: FloatArray?,
        val explicitCleanMs: Long?,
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

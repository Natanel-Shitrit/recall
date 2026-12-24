package com.recall.ai

import com.recall.data.SegmentJson
import com.recall.data.TranscriptSegment
import com.recall.data.VectorCodec
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

class AiPipelineParsersTest {

    @Test
    fun pcmResamplerDownmixesResamplesAndDecodesFloatWav() {
        val stereo = shortArrayOf(1000, -1000, 2000, 4000)
        val mono = PcmResampler.toMono(stereo, channels = 2)
        assertEquals(2, mono.size)
        assertEquals(0.toShort(), mono[0])
        assertEquals(3000.toShort(), mono[1])

        // 48 kHz -> 16 kHz reduces sample count by 3x.
        val input48k = ShortArray(480) { 1234 }
        val resampled = PcmResampler.resampleTo16k(input48k, sourceSampleRate = 48_000)
        assertEquals(160, resampled.size)
        assertEquals(1234.toShort(), resampled[80])

        val header = PcmResampler.buildWavHeader(pcmDataBytes = 4L)
        assertEquals(44, header.size)
        assertEquals("RIFF", String(header, 0, 4, Charsets.US_ASCII))
        assertEquals("WAVE", String(header, 8, 4, Charsets.US_ASCII))
        val sr = ByteBuffer.wrap(header, 24, 4).order(ByteOrder.LITTLE_ENDIAN).int
        assertEquals(16_000, sr)

        val wav = ByteArrayOutputStream().apply {
            write(header)
            PcmResampler.writePcm16(this, shortArrayOf(16384, -16384))
        }.toByteArray()
        val floats = PcmResampler.decodeWavBytesToFloat(wav)
        assertEquals(2, floats.size)
        assertEquals(0.5f, floats[0], 1e-4f)
        assertEquals(-0.5f, floats[1], 1e-4f)
    }

    @Test
    fun parsesWhisperSegmentsJsonWithTimestampsAndLanguage() {
        val raw = """
            {
              "language": "he",
              "segments": [
                {"text": " שלום, מדבר דני. ", "t0": 0, "t1": 2100, "speaker_turn_next": false},
                {"text": "נתאם למחר בעשר.", "t0": 2100, "t1": 4500, "speaker_turn_next": true}
              ]
            }
        """.trimIndent()
        val parsed = WhisperOutputParser.parse(raw)
        assertEquals("he", parsed.language)
        assertEquals(2, parsed.segments.size)
        assertEquals(2100L, parsed.segments[1].startMs)
        assertEquals("שלום, מדבר דני. נתאם למחר בעשר.", parsed.fullText)
    }

    @Test
    fun sherpaTokenSegmenterGroupsSentencePieceTokensIntoTimestampedSegments() {
        val tokens = arrayOf("▁Hello", "▁Sarah.", "▁The", "▁rent", "▁is", "▁due", "▁Friday.")
        val timestamps = floatArrayOf(0.2f, 0.8f, 2.5f, 2.9f, 3.1f, 3.4f, 3.9f)
        val segments = SherpaTokenSegmenter.toSegments(
            fullText = "Hello Sarah. The rent is due Friday.",
            tokens = tokens,
            timestampsSec = timestamps,
        )
        assertEquals(2, segments.size)
        assertEquals("Hello Sarah.", segments[0].text)
        assertEquals(200L, segments[0].startMs)
        assertEquals("The rent is due Friday.", segments[1].text)
        assertEquals(2500L, segments[1].startMs)
    }

    @Test
    fun chunksSegmentsWithOverlapAndPreservesTimestamps() {
        val segments = listOf(
            TranscriptSegment("First sentence about the car service.", 0L, 4_000L),
            TranscriptSegment("Second sentence about brake pads replacement.", 4_000L, 9_000L),
            TranscriptSegment("Third sentence confirming Thursday at 9am.", 9_000L, 14_000L),
        )
        val chunks = TranscriptChunker.chunk(recordingId = 7L, segments = segments, maxChars = 70, overlapSegments = 1)
        assertTrue(chunks.size >= 2)
        assertEquals(0L, chunks.first().startMs)
        assertEquals(14_000L, chunks.last().endMs)
        assertTrue(chunks.all { it.recordingId == 7L })
    }

    @Test
    fun parsesStructuredSummaryAndStripsThinkBlocks() {
        val raw = """
            <think>Let me summarize this call.</think>
            SUMMARY: Confirmed car brake inspection with the garage for Thursday morning.
            KEY_POINTS:
            - Drop off car at 9:00 AM on Thursday
            - Estimated cost is 650 NIS
        """.trimIndent()
        val result = SummaryParser.parse(raw)
        assertEquals("Confirmed car brake inspection with the garage for Thursday morning.", result.summary)
        assertEquals(2, result.keyPoints.size)
        assertEquals("Drop off car at 9:00 AM on Thursday", result.keyPoints[0])
    }

    @Test
    fun parsesMarkdownBoldSummaryAndKeyPointsHeadersCleanly() {
        // Regression test from real Qwen2.5 & Gemma 4 outputs on Pixel hardware.
        val raw = """
            **SUMMARY:**
            Sarah confirmed the new monthly rent of $2,350 starting June 1st.

            **Key Points:**
            *   **New Rent:** $2,350 per month including parking and water
            *   **Deadline:** Sign lease and pay $150 deposit by Friday May 15th
        """.trimIndent()
        val result = SummaryParser.parse(raw)
        assertEquals("Sarah confirmed the new monthly rent of $2,350 starting June 1st.", result.summary)
        assertEquals(2, result.keyPoints.size)
        assertEquals("New Rent: $2,350 per month including parking and water", result.keyPoints[0])
        assertEquals("Deadline: Sign lease and pay $150 deposit by Friday May 15th", result.keyPoints[1])
    }

    @Test
    fun parsesHebrewHeadersAndBulletsCleanly() {
        val raw = """
            **סיכום:**
            דני אישר את מועד הבדיקה ליום חמישי בשעה 10:00.

            **נקודות עיקריות:**
            - עלות הבדיקה היא 450 ש"ח
            - יש להביא כרטיס ביטוח מעודכן
        """.trimIndent()
        val result = SummaryParser.parse(raw)
        assertEquals("דני אישר את מועד הבדיקה ליום חמישי בשעה 10:00.", result.summary)
        assertEquals(2, result.keyPoints.size)
        assertEquals("עלות הבדיקה היא 450 ש\"ח", result.keyPoints[0])
        assertEquals("יש להביא כרטיס ביטוח מעודכן", result.keyPoints[1])
    }

    @Test
    fun audioWindowSplitterSplitsLongAudioAtQuietestPauseUnder30Seconds() {
        val sr = 16_000
        // 65 seconds of active audio with a clear 1-second silence pause at 25.0s..26.0s.
        val samples = FloatArray(65 * sr) { idx ->
            val sec = idx / sr
            if (sec == 25) 0.0f else 0.25f
        }
        val windows = AudioWindowSplitter.split(samples, sampleRate = sr)
        assertTrue(windows.size >= 3)
        // First window should split right inside the quiet 25s..26s pause, well under 30s.
        assertTrue(windows[0].endMs in 25_000L..26_000L)
        assertEquals(windows[0].endMs, windows[1].startMs)
        assertEquals(65_000L, windows.last().endMs)
    }

    @Test
    fun vectorAndSegmentJsonRoundTrip() {
        val v = VectorCodec.l2Normalize(floatArrayOf(3f, 4f))
        assertEquals(0.6f, v[0], 1e-4f)
        assertEquals(0.8f, v[1], 1e-4f)
        val decoded = VectorCodec.decode(VectorCodec.encode(v))
        assertNotNull(decoded)
        assertEquals(1.0f, VectorCodec.cosineSimilarity(v, decoded!!), 1e-4f)

        val segs = listOf(
            TranscriptSegment("Hello world", 1200L, 3400L, speaker = 0),
            TranscriptSegment("Hi there", 3500L, 5100L, speaker = 1),
            TranscriptSegment("Legacy segment", 5200L, 6000L, speaker = null),
        )
        val restored = SegmentJson.decode(SegmentJson.encode(segs))
        assertEquals(segs, restored)
    }

    @Test
    fun diarizationTurnMergerNormalizesSpeakersMergesShortGapsAndDropsBlips() {
        val sr = 16_000
        val samples = FloatArray(15 * sr) { 0.2f }
        val rawTurns = listOf(
            // Raw speaker 2 speaks first -> normalized to Speaker 0
            DiarizationTurn(startMs = 500L, endMs = 3_000L, speaker = 2),
            // Short 600ms gap by same speaker -> merged into first turn
            DiarizationTurn(startMs = 3_600L, endMs = 6_000L, speaker = 2),
            // Tiny 200ms blip -> dropped
            DiarizationTurn(startMs = 6_200L, endMs = 6_400L, speaker = 5),
            // Raw speaker 0 speaks second -> normalized to Speaker 1
            DiarizationTurn(startMs = 6_800L, endMs = 11_000L, speaker = 0),
        )
        val windows = DiarizationTurnMerger.buildWindows(rawTurns, samples, sampleRate = sr)
        assertEquals(2, windows.size)
        assertEquals(0, windows[0].speaker)
        assertEquals(1, windows[1].speaker)
        assertTrue(windows[0].startMs <= 500L)
        assertTrue(windows[0].endMs >= 6_000L)
        assertTrue(windows[1].startMs <= 6_800L)
        assertTrue(windows[1].endMs >= 11_000L)
    }

    @Test
    fun diarizationTurnMergerAssignsBestOverlappingSpeakerToSegments() {
        val turns = listOf(
            DiarizationTurn(0L, 4_000L, speaker = 3),
            DiarizationTurn(4_200L, 9_000L, speaker = 1),
        )
        val segs = listOf(
            TranscriptSegment("שלום", 500L, 3_500L),
            TranscriptSegment("היי מה נשמע", 4_300L, 8_500L),
        )
        val tagged = DiarizationTurnMerger.assignSpeakersToSegments(segs, turns)
        assertEquals(0, tagged[0].speaker)
        assertEquals(1, tagged[1].speaker)
    }

    @Test
    fun sentenceSegmentSplitterSnapsHebrewSentencesToDetectedAudioPauses() {
        val sr = 16_000
        // 10-second turn with a clear quiet pause at 4.2s..4.8s (midpoint ~4.5s).
        val samples = FloatArray(10 * sr) { idx ->
            val ms = (idx.toLong() * 1000L) / sr
            if (ms in 4_200L..4_800L) 0.0f else 0.25f
        }
        val pauses = AudioWindowSplitter.findPauseTimestampsMs(samples, 0, samples.size, sampleRate = sr)
        assertTrue("Expected pause near 4.5s, got $pauses", pauses.any { it in 4_200L..4_800L })

        val split = SentenceSegmentSplitter.splitWindowText(
            text = "שלום דני, רציתי לשאול מתי הרכב מוכן? אפשר להגיע מחר בשעה תשע בבוקר.",
            startMs = 0L,
            endMs = 10_000L,
            speaker = 0,
            pauseTimestampsMs = pauses,
        )
        assertEquals(2, split.size)
        assertEquals(0, split[0].speaker)
        assertEquals(0, split[1].speaker)
        assertTrue("Expected split snapped to audio pause, got ${split[0].endMs}", split[0].endMs in 4_200L..4_800L)
        assertEquals(split[0].endMs, split[1].startMs)
        assertEquals(10_000L, split[1].endMs)
    }

    @Test
    fun wordSeekEstimatorMapsHebrewWordTapToWordStartTimestamp() {
        val text = "שלום דני מתי ניפגש מחר"
        // Tap inside the 3rd word ("מתי", starts at char index 9).
        val target = WordSeekEstimator.estimateForCharOffset(
            text = text,
            charOffset = 10,
            startMs = 10_000L,
            endMs = 20_000L,
        )
        assertEquals("מתי", text.substring(target.wordStartChar, target.wordEndChar))
        assertTrue("Expected seekMs near ~13.8s, got ${target.seekMs}", target.seekMs in 13_000L..15_000L)
    }

    @Test
    fun statefulSincResamplerEliminatesAliasingAndMatchesStreamingChunks() {
        // 12 kHz tone at 48 kHz sample rate (above 16 kHz Nyquist = 8 kHz): anti-aliased resampler
        // must attenuate it heavily instead of folding it back as an audible 4 kHz alias.
        val sr = 48_000
        val input48k = ShortArray(sr / 2) { i ->
            (sin(2.0 * PI * 12_000.0 * i / sr) * 16_000.0).toInt().toShort()
        }
        val singleShot = PcmResampler.resampleTo16k(input48k, sr)
        // Skip first/last 50 samples of edge transient
        var sumSq = 0.0
        for (i in 50 until singleShot.size - 50) {
            val v = singleShot[i].toDouble()
            sumSq += v * v
        }
        val rmsAlias = sqrt(sumSq / (singleShot.size - 100))
        assertTrue("Expected >35 dB alias attenuation, got RMS=$rmsAlias", rmsAlias < 300.0)

        // Streaming across small MediaCodec-sized chunks (e.g. 960 samples = 20 ms) must match single-shot output.
        val voice48k = ShortArray(4800) { i ->
            (sin(2.0 * PI * 1_000.0 * i / sr) * 12_000.0).toInt().toShort()
        }
        val expected = PcmResampler.resampleTo16k(voice48k, sr)
        val streaming = StatefulSincResampler(sr, 16_000)
        val streamedOut = ArrayList<Short>()
        var offset = 0
        while (offset < voice48k.size) {
            val chunk = voice48k.copyOfRange(offset, minOf(voice48k.size, offset + 960))
            streaming.process(chunk).forEach { streamedOut += it }
            offset += 960
        }
        streaming.flush().forEach { streamedOut += it }
        assertEquals(expected.size, streamedOut.size)
        for (i in expected.indices) {
            assertTrue("Sample mismatch at $i: ${expected[i]} vs ${streamedOut[i]}", abs(expected[i] - streamedOut[i]) <= 1)
        }
    }

    @Test
    fun telephonyAudioConditionerBoostsQuietVoiceWithoutAmplifyingSilenceOrDc() {
        val sr = 16_000
        val conditioner = TelephonyAudioConditioner(sr)

        // 0.5 s of near-silence with DC offset -> DC removed, silence NOT amplified into loud hiss.
        val silenceWithDc = FloatArray(sr / 2) { 0.02f }
        conditioner.processInPlace(silenceWithDc)
        var tailDc = 0.0
        for (i in (sr / 4) until silenceWithDc.size) tailDc += abs(silenceWithDc[i].toDouble())
        val avgTail = tailDc / (sr / 4)
        assertTrue("Expected DC offset stripped, got avgTail=$avgTail", avgTail < 0.004)

        // 1.0 s of quiet far-end voice (1 kHz sine at -30 dBFS = ~0.0316 amplitude) -> boosted meaningfully.
        val quietVoice = FloatArray(sr) { i -> (sin(2.0 * PI * 1_000.0 * i / sr) * 0.0316).toFloat() }
        conditioner.processInPlace(quietVoice)
        var quietOutSumSq = 0.0
        for (i in (sr / 2) until quietVoice.size) {
            val v = quietVoice[i].toDouble()
            quietOutSumSq += v * v
        }
        val boostedRms = sqrt(quietOutSumSq / (sr / 2))
        // Input RMS is 0.0316 / sqrt(2) ~= 0.0223; expect meaningful AGC lift (at least 1.8x louder).
        assertTrue("Expected quiet far-end voice lifted, got RMS=$boostedRms", boostedRms > 0.045)
    }

    @Test
    fun summaryLanguageResolverPromptBuilderAndValidatorEnforceConsistency() {
        // Israeli Hebrew call peppered with English tech terms still resolves to HEBREW in "auto" mode.
        val hebrish = "שלום, דיברנו על ה-API של Zoom וה-PDF שנשלח מחר בבוקר."
        assertEquals(SummaryLanguage.HEBREW, SummaryLanguageResolver.resolve("auto", hebrish, sttLanguageHint = "he"))
        assertEquals(SummaryLanguage.ENGLISH, SummaryLanguageResolver.resolve("en", hebrish, sttLanguageHint = "he"))
        assertEquals(SummaryLanguage.HEBREW, SummaryLanguageResolver.resolve("he", "Hello John, let's meet Friday.", sttLanguageHint = "en"))

        val segs = listOf(
            TranscriptSegment("שלום דני, מתי הפגישה?", 0L, 2_000L, speaker = 0),
            TranscriptSegment("מחר בשעה עשר.", 2_100L, 4_000L, speaker = 1),
        )
        val bundle = SummaryPromptBuilder.build(
            segments = segs,
            fallbackTranscript = "שלום דני",
            callTitle = "CallRecording_20260512_100000",
            detectedLanguage = "he",
            summaryLanguageSetting = "auto",
        )
        assertEquals(SummaryLanguage.HEBREW, bundle.language)
        assertTrue(bundle.userPrompt.contains("דובר 1:"))
        assertTrue(bundle.userPrompt.contains("דובר 2:"))
        assertFalse(bundle.userPrompt.contains("Speaker 1"))
        assertFalse(bundle.userPrompt.contains("CallRecording_"))
        assertEquals("נושא: ", bundle.assistantPrefill)

        // Parse Hebrew topic + summary + key points
        val withTopic = """
            נושא: תיאום פגישת Zoom למחר
            סיכום: דני אישר שהפגישה תתקיים מחר בשעה עשר בבוקר.
            נקודות עיקריות:
            - לשלוח קובץ PDF לפני הפגישה
        """.trimIndent()
        val parsedTopic = SummaryParser.parse(withTopic)
        assertEquals("תיאום פגישת Zoom למחר", parsedTopic.topic)
        assertEquals("דני אישר שהפגישה תתקיים מחר בשעה עשר בבוקר.", parsedTopic.summary)
        assertEquals(listOf("לשלוח קובץ PDF לפני הפגישה"), parsedTopic.keyPoints)

        // Validator accepts pure Hebrew (even with English acronym) and rejects English or mixed-language bullets.
        assertTrue(
            SummaryLanguageValidator.matches(
                SummaryResult("דני אישר שהפגישה ב-Zoom תתקיים מחר בשעה עשר.", listOf("לשלוח קובץ PDF לפני הפגישה")),
                SummaryLanguage.HEBREW,
            )
        )
        assertFalse(
            SummaryLanguageValidator.matches(
                SummaryResult("Danny confirmed the meeting tomorrow at 10am.", listOf("Send the PDF before the call")),
                SummaryLanguage.HEBREW,
            )
        )
        assertFalse(
            SummaryLanguageValidator.matches(
                SummaryResult("דני אישר את הפגישה למחר.", listOf("Send contract before noon", "Confirm budget with team")),
                SummaryLanguage.HEBREW,
            )
        )

        // Expanded Hebrew headers + stripping conversational preamble before "סיכום השיחה:".
        val rawWithPreamble = """
            להלן סיכום השיחה:
            **סיכום השיחה:**
            תואמה פגישה למחר בעשר בבוקר.
            **נקודות מפתח:**
            - להביא את המסמכים החתומים
            - משימה: לאשר הגעה בהודעה
        """.trimIndent()
        val parsed = SummaryParser.parse(rawWithPreamble)
        assertEquals("תואמה פגישה למחר בעשר בבוקר.", parsed.summary)
        assertEquals(2, parsed.keyPoints.size)
    }

    @Test
    fun speakerClusterConsolidatorAbsorbsEchoBlipsWhilePreservingThirdSpeakerphoneVoice() {
        // 3 orthogonal unit voiceprints: Speaker A = [1,0,0], Speaker B = [0,1,0], Speaker C (speakerphone) = [0,0,1].
        val embA = floatArrayOf(1f, 0f, 0f)
        val embA2 = floatArrayOf(0.92f, 0.25f, 0.1f) // Slight cellular drift of Speaker A (cosine ~0.95)
        val embB = floatArrayOf(0f, 1f, 0f)
        val embBEcho = floatArrayOf(0.25f, 0.90f, 0.1f) // Short noisy echo of Speaker B
        val embC = floatArrayOf(0f, 0f, 1f) // Distinct 3rd voice on speakerphone (cosine 0.0 to A and B!)

        val rawTurns = listOf(
            DiarizationTurn(0L, 3_000L, speaker = 0),      // A (major)
            DiarizationTurn(3_200L, 6_500L, speaker = 1),  // B (major)
            DiarizationTurn(6_700L, 9_200L, speaker = 4),  // Over-split A2 -> should merge with A
            DiarizationTurn(9_500L, 10_300L, speaker = 5), // Short 0.8s echo of B -> should absorb into B
            DiarizationTurn(10_800L, 12_200L, speaker = 6),// Distinct 1.4s 3rd speaker C -> MUST stay independent!
        )
        val embeddings = mapOf(
            0 to embA,
            1 to embB,
            2 to embA2,
            3 to embBEcho,
            4 to embC,
        )
        val consolidated = SpeakerClusterConsolidator.consolidate(
            rawTurns = rawTurns,
            turnEmbeddings = embeddings,
            mergeSimThreshold = 0.58f,
        )
        val uniqueSpeakers = consolidated.map { it.speaker }.distinct()
        assertEquals("Expected 3 real speakers (A, B, C) with over-splits absorbed", 3, uniqueSpeakers.size)
        // Turn 0 and Turn 2 belong to Speaker 0 (A)
        assertEquals(0, consolidated[0].speaker)
        assertEquals(0, consolidated[2].speaker)
        // Turn 1 and Turn 3 belong to Speaker 1 (B)
        assertEquals(1, consolidated[1].speaker)
        assertEquals(1, consolidated[3].speaker)
        // Turn 4 belongs to Speaker 2 (distinct 3rd speakerphone voice C)
        assertEquals(2, consolidated[4].speaker)
    }

    @Test
    fun diarizationAlignmentPreservesShortHebrewRepliesAndSplitsMultiSpeakerSegments() {
        // 1. Short Hebrew reply "כן." must NOT be swallowed into the previous sentence.
        val split = SentenceSegmentSplitter.splitWindowText(
            text = "האם אפשר להגיע מחר בשעה תשע? כן. מעולה ניפגש.",
            startMs = 0L,
            endMs = 9_000L,
            activeSpans = listOf(3_000L to 5_500L, 6_000L to 6_800L, 7_000L to 9_000L),
        )
        assertEquals(3, split.size)
        assertEquals("כן.", split[1].text)
        // Leading 3s of silence should be skipped so first segment starts at active speech (3_000ms).
        assertEquals(3_000L, split[0].startMs)

        // 2. A single segment spanning two speakers must be split cleanly into 2 speaker-attributed segments.
        val turns = listOf(
            DiarizationTurn(0L, 3_000L, speaker = 0),
            DiarizationTurn(3_100L, 6_000L, speaker = 1),
        )
        val combinedSeg = listOf(
            TranscriptSegment("שלום דני, מתי הרכב מוכן? אפשר להגיע מחר בשעה עשר", 0L, 6_000L)
        )
        val assigned = DiarizationTurnMerger.assignSpeakersToSegments(combinedSeg, turns)
        assertEquals(2, assigned.size)
        assertEquals(0, assigned[0].speaker)
        assertEquals(1, assigned[1].speaker)
        assertTrue(assigned[0].text.contains("שלום"))
        assertTrue(assigned[1].text.contains("מחר"))
    }

    @Test
    fun wordLevelSpeakerAlignmentAppliesHysteresisAndSeparatesSpeakersExactly() {
        // Parakeet-style SentencePiece tokens with exact per-token timestamps across 2 speakers.
        val tokens = arrayOf("▁שלום", "▁דני", "▁מה", "▁נשמע?", "▁הכל", "▁מצוין", "▁תודה.")
        val timestamps = floatArrayOf(0.5f, 0.9f, 1.4f, 1.8f, 3.0f, 3.5f, 4.1f)
        val turns = listOf(
            DiarizationTurn(0L, 2_300L, speaker = 0),
            DiarizationTurn(2_600L, 5_000L, speaker = 1),
        )
        val segs = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "שלום דני מה נשמע? הכל מצוין תודה.",
            tokens = tokens,
            timestampsSec = timestamps,
            diarizationTurns = turns,
        )
        assertEquals(2, segs.size)
        assertEquals(0, segs[0].speaker)
        assertEquals("שלום דני מה נשמע?", segs[0].text)
        assertEquals(500L, segs[0].startMs)
        assertEquals(1, segs[1].speaker)
        assertEquals("הכל מצוין תודה.", segs[1].text)
        assertEquals(3_000L, segs[1].startMs)
    }

    @Test
    fun repetitionLoopStripperAndOverlapMergerCleanUpTranscriptArtifacts() {
        assertEquals(
            "שלום דני תודה רבה נתראה מחר",
            TranscriptPostProcessor.stripRepetitionLoops("שלום דני תודה רבה תודה רבה תודה רבה תודה רבה נתראה מחר"),
        )
        assertEquals(
            "אני חושב שניפגש מחר בשעה עשר בבוקר במשרד",
            TranscriptPostProcessor.mergeOverlappingText(
                "אני חושב שניפגש מחר בשעה עשר",
                "מחר בשעה עשר בבוקר במשרד",
            ),
        )
    }

    @Test
    fun vadWindowBuilderSkipsDeadAirAndOverlapsLongMonologues() {
        val sr = 16_000
        val samples = FloatArray(40 * sr) { 0.2f }
        // 5s ringtone/silence at start, then 26s unbroken speech monologue -> should skip 0..5s and emit 2 overlapped windows.
        val windows = VadWindowBuilder.buildWindows(
            speechSpansMs = listOf(5_000L to 31_000L),
            samples = samples,
            sampleRate = sr,
            maxWindowSec = 22,
            overlapOnLongMonologueMs = 2_000L,
        )
        assertEquals(2, windows.size)
        assertTrue("Expected ringtone/silence before 5s skipped, got ${windows[0].startMs}", windows[0].startMs >= 4_800L)
        assertTrue("Expected overlap between long monologue windows", windows[1].startMs < windows[0].endMs)
        assertTrue(windows[1].endMs >= 31_000L)
    }

    @Test
    fun whisperByteLevelBpeSplitUtf8TokensPreserveIntactHebrewTextWithDtwTimestamps() {
        // Simulates sherpa-onnx Whisper JNI output where a 2-byte UTF-8 Hebrew character split across
        // two BPE tokens becomes U+FFFD in tokens[], while fullText remains intact Hebrew.
        val tokens = arrayOf(" של", "\uFFFD", "\uFFFD", " דני", " כן", " תוד", "\uFFFD")
        val timestamps = floatArrayOf(0.4f, 0.55f, 0.65f, 0.9f, 2.2f, 2.5f, 2.7f)
        val durations = floatArrayOf(0.15f, 0.10f, 0.15f, 0.45f, 0.25f, 0.20f, 0.30f)
        val turns = listOf(
            DiarizationTurn(startMs = 1_300L, endMs = 2_800L, speaker = 0),
            DiarizationTurn(startMs = 3_000L, endMs = 4_500L, speaker = 1),
        )
        val segs = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "שלום דני כן תודה",
            tokens = tokens,
            timestampsSec = timestamps,
            diarizationTurns = turns,
            windowOffsetMs = 1_000L,
            durationsSec = durations,
        )
        assertEquals(2, segs.size)
        assertEquals(0, segs[0].speaker)
        assertEquals("שלום דני", segs[0].text)
        assertEquals(1_400L, segs[0].startMs)
        assertEquals(1, segs[1].speaker)
        assertEquals("כן תודה", segs[1].text)
        assertEquals(3_200L, segs[1].startMs)
    }

    @Test
    fun quietVoiceConditionerBoostsSoftCallerWithoutBoostingDigitalSilence() {
        val sr = 16_000
        val samples = FloatArray(sr * 3)
        // 0..1s: loud near-end voice (~0.45 peak), 1..2s: quiet far-end voice (~0.008 peak, ~-42 dBFS), 2..3s: digital silence
        for (i in 0 until sr) {
            samples[i] = (0.45 * kotlin.math.sin(2.0 * Math.PI * 300.0 * i / sr)).toFloat()
        }
        for (i in sr until 2 * sr) {
            samples[i] = (0.008 * kotlin.math.sin(2.0 * Math.PI * 300.0 * i / sr)).toFloat()
        }
        val beforeQuietRms = rms(samples, sr + sr / 4, 2 * sr)
        TelephonyAudioConditioner(sr).processInPlace(samples)
        val afterQuietRms = rms(samples, sr + sr / 4, 2 * sr)
        val afterSilenceRms = rms(samples, 2 * sr + sr / 4, 3 * sr)

        assertTrue("Quiet voice should be boosted substantially (before=$beforeQuietRms, after=$afterQuietRms)", afterQuietRms > beforeQuietRms * 3.5)
        assertTrue("Digital silence must remain silent (after=$afterSilenceRms)", afterSilenceRms < 1e-4)
    }

    @Test
    fun coverageSafeWindowsRescueQuietMiddleVoiceAndCallEndingMissedByVadAndDiarization() {
        val sr = 16_000
        val samples = FloatArray(sr * 20)
        // Speech across 0..5s (detected), quiet speech at 8..11s (missed by VAD & diar), trailing speech at 16..19.5s (missed!)
        fun fillTone(startSec: Double, endSec: Double, amp: Float) {
            val s0 = (startSec * sr).toInt()
            val s1 = (endSec * sr).toInt()
            for (i in s0 until s1) {
                samples[i] = (amp * kotlin.math.sin(2.0 * Math.PI * 350.0 * i / sr)).toFloat()
            }
        }
        fillTone(0.5, 5.0, 0.25f)
        fillTone(8.0, 11.0, 0.015f)
        fillTone(16.0, 19.5, 0.02f)

        val windows = VadWindowBuilder.buildCoverageSafeWindows(
            vadSpansMs = listOf(500L to 5_000L),
            diarizationTurns = listOf(DiarizationTurn(500L, 5_000L, speaker = 0)),
            samples = samples,
            sampleRate = sr,
            minWindowSec = 10,
            maxWindowSec = 16,
        )
        assertTrue("Quiet middle speech 8..11s must be covered by a window", windows.any { it.startMs <= 8_200L && it.endMs >= 10_800L })
        assertTrue("Trailing call ending 16..19.5s must be covered by a window", windows.any { it.endMs >= 19_300L })
    }

    @Test
    fun tokenSegmenterPreservesGlobalSpeakerIdsAcrossWindowsAndDetectsOverlap() {
        // Global turns: Speaker 0 speaks first (0..3s), Speaker 1 speaks second (5..10s), Speaker 0 overlaps (7..9s).
        val globalTurns = listOf(
            DiarizationTurn(startMs = 0L, endMs = 3_000L, speaker = 0),
            DiarizationTurn(startMs = 5_000L, endMs = 10_000L, speaker = 1),
            DiarizationTurn(startMs = 7_000L, endMs = 9_000L, speaker = 0),
        )
        // Window 2 starts at 6s where Speaker 1 speaks first — must STILL stay Speaker 1 (not flipped to 0!)
        // and must mark Speaker 0 as overlapping during 7..9s.
        val segs = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "בסדר גמור נדבר מחר",
            tokens = arrayOf(" בסדר", " גמור", " נדבר", " מחר"),
            timestampsSec = floatArrayOf(0.2f, 0.5f, 1.4f, 2.2f),
            durationsSec = floatArrayOf(0.25f, 0.30f, 0.60f, 0.60f),
            diarizationTurns = globalTurns,
            windowOffsetMs = 6_000L,
        )
        assertEquals(1, segs.first().speaker)
        assertTrue("Expected Speaker 0 detected as overlapping", segs.any { 0 in it.overlapSpeakers })
    }

    @Test
    fun boundarySnappingFixesStartAndEndWordBleedingBetweenCloseSpeakers() {
        // Scenario 1: Speaker 1 finishes "טוב הבנתי." at 2.0s; Speaker 2 starts "אז ניפגש מחר." at 2.1s,
        // but diarization boundary is 300ms late (2.4s) so "אז" initially lands in Speaker 1.
        val turnsLateBoundary = listOf(
            DiarizationTurn(startMs = 0L, endMs = 2_400L, speaker = 0),
            DiarizationTurn(startMs = 2_400L, endMs = 4_500L, speaker = 1),
        )
        val segs1 = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "טוב הבנתי. אז ניפגש מחר.",
            tokens = arrayOf(" טוב", " הבנתי.", " אז", " ניפגש", " מחר."),
            timestampsSec = floatArrayOf(0.5f, 1.4f, 2.1f, 2.5f, 3.1f),
            durationsSec = floatArrayOf(0.4f, 0.4f, 0.25f, 0.4f, 0.4f),
            diarizationTurns = turnsLateBoundary,
        )
        assertEquals(2, segs1.size)
        assertEquals(0, segs1[0].speaker)
        assertEquals("טוב הבנתי.", segs1[0].text)
        assertEquals(1, segs1[1].speaker)
        assertEquals("אז ניפגש מחר.", segs1[1].text)

        // Scenario 2: Speaker 2 finishes "אז ניפגש מחר." at 3.8s; Speaker 1 replies "סגור תודה." at 3.9s,
        // but diarization boundary is 300ms early (3.4s) so "מחר." initially lands in Speaker 1.
        val turnsEarlyBoundary = listOf(
            DiarizationTurn(startMs = 0L, endMs = 3_400L, speaker = 1),
            DiarizationTurn(startMs = 3_400L, endMs = 5_500L, speaker = 0),
        )
        val segs2 = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "אז ניפגש מחר. סגור תודה.",
            tokens = arrayOf(" אז", " ניפגש", " מחר.", " סגור", " תודה."),
            timestampsSec = floatArrayOf(1.5f, 2.3f, 3.5f, 4.0f, 4.6f),
            durationsSec = floatArrayOf(0.4f, 0.4f, 0.3f, 0.4f, 0.4f),
            diarizationTurns = turnsEarlyBoundary,
        )
        assertEquals(2, segs2.size)
        assertEquals("אז ניפגש מחר.", segs2[0].text)
        assertEquals("סגור תודה.", segs2[1].text)
        assertTrue(segs2[0].speaker != segs2[1].speaker)

        // Scenario 3: Inter-turn pause in Whisper DTW duration (1.2s) must NOT stretch Speaker 0's last
        // word across the pause into Speaker 1's turn.
        val turnsWithPause = listOf(
            DiarizationTurn(startMs = 0L, endMs = 2_200L, speaker = 0),
            DiarizationTurn(startMs = 2_600L, endMs = 5_000L, speaker = 1),
        )
        val segs3 = SherpaTokenSegmenter.toSpeakerAttributedSegments(
            fullText = "בסדר גמור שלום לך",
            tokens = arrayOf(" בסדר", " גמור", " שלום", " לך"),
            timestampsSec = floatArrayOf(0.8f, 1.7f, 3.0f, 3.5f),
            durationsSec = floatArrayOf(0.4f, 1.3f, 0.4f, 0.4f), // 1.3s DTW gap on "גמור"
            diarizationTurns = turnsWithPause,
        )
        assertEquals(2, segs3.size)
        assertEquals(0, segs3[0].speaker)
        assertEquals("בסדר גמור", segs3[0].text)
        assertEquals(1, segs3[1].speaker)
        assertEquals("שלום לך", segs3[1].text)
    }

    private fun rms(samples: FloatArray, start: Int, end: Int): Double {
        var sumSq = 0.0
        for (i in start until end) sumSq += samples[i].toDouble() * samples[i].toDouble()
        return kotlin.math.sqrt(sumSq / (end - start).coerceAtLeast(1))
    }
}

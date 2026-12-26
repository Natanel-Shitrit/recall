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

        val tmpWav = java.io.File.createTempFile("recall_stream_wav_test_", ".wav")
        try {
            val samples = ShortArray(40_000) { i -> ((i * 37) % 60_000 - 30_000).toShort() }
            val fullBytes = ByteArrayOutputStream().apply {
                write(PcmResampler.buildWavHeader(pcmDataBytes = samples.size * 2L))
                PcmResampler.writePcm16(this, samples)
            }.toByteArray()
            tmpWav.writeBytes(fullBytes)
            val fromBytes = PcmResampler.decodeWavBytesToFloat(fullBytes)
            val fromStream = AudioWavDecoder.readWavAsFloatArray(tmpWav)
            assertEquals(fromBytes.size, fromStream.size)
            for (i in fromBytes.indices) {
                assertEquals(fromBytes[i], fromStream[i], 0f)
            }
        } finally {
            tmpWav.delete()
        }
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

    @Test
    fun cleanSpanExtractionExcisesOverlapsAndPreservesVoicesAcrossMergedTurns() {
        // Turn 0 (Sp0: 0..4s) overlaps with Turn 1 (Sp1: 3..6s) during 3..4s, then Sp0 resumes at 4.2..7s
        // (<= 300ms gap after 4s? Wait: 4_200 - 4_000 = 200ms -> Stage 4 merges Sp0's two turns!).
        val rawTurns = listOf(
            DiarizationTurn(0L, 4_000L, speaker = 0),
            DiarizationTurn(3_000L, 6_000L, speaker = 1),
            DiarizationTurn(4_200L, 7_000L, speaker = 0),
        )
        val clean0 = SpeakerClusterConsolidator.extractCleanSpans(rawTurns, 0, minSpanMs = 500L)
        assertEquals(listOf(0L to 3_000L), clean0)
        val clean1 = SpeakerClusterConsolidator.extractCleanSpans(rawTurns, 1, minSpanMs = 500L)
        // 3..6s minus 0..4s and 4.2..7s leaves only 4.0..4.2s (200ms < 500ms) -> empty clean span
        assertTrue(clean1.isEmpty())

        // Merged turns (gap <= 300 ms) must STILL populate speakerVoices for both speakers!
        val mergeTurns = listOf(
            DiarizationTurn(0L, 2_000L, speaker = 0),
            DiarizationTurn(2_200L, 5_000L, speaker = 0), // merged with turn 0 -> [0..5000]
            DiarizationTurn(5_500L, 8_000L, speaker = 1),
            DiarizationTurn(8_150L, 10_000L, speaker = 1), // merged with turn 2 -> [5500..10000]
        )
        val embs = mapOf(
            0 to floatArrayOf(1f, 0f, 0f),
            1 to floatArrayOf(0.98f, 0.2f, 0f),
            2 to floatArrayOf(0f, 1f, 0f),
            3 to floatArrayOf(0f, 0.98f, 0.2f),
        )
        val res = SpeakerClusterConsolidator.consolidateDetailed(mergeTurns, embs, mergeSimThreshold = 0.58f)
        assertEquals(2, res.turns.size)
        assertEquals(2, res.speakerVoices.size)
        assertTrue(res.speakerVoices[0]!![0] > 0.95f)
        assertTrue(res.speakerVoices[1]!![1] > 0.95f)
    }

    @Test
    fun shortCallTwoSpeakersAreNotCollapsedByMicroClusterAbsorption() {
        // Reproduces the real-device 7-second call bug (rawSpeakers=2 -> finalSpeakers=1):
        // Speaker 0 talks 4.5 s; Speaker 1 replies for 1.1 s with telephony cosine ~0.34 against Speaker 0.
        val embA = floatArrayOf(1f, 0f, 0f)
        val embB = floatArrayOf(0.34f, 0.94f, 0f) // cosine ~0.34 (previously collapsed because >= 0.30 & < 0.35 else-branch!)
        val rawTurns = listOf(
            DiarizationTurn(0L, 4_500L, speaker = 0),
            DiarizationTurn(4_800L, 5_900L, speaker = 1),
        )
        val res = SpeakerClusterConsolidator.consolidateDetailed(
            rawTurns = rawTurns,
            turnEmbeddings = mapOf(0 to embA, 1 to embB),
            mergeSimThreshold = 0.58f,
        )
        assertEquals("Short 2-speaker call must stay 2 speakers", 2, res.stats.finalSpeakerCount)
        assertEquals(2, res.turns.size)
        assertEquals(0, res.turns[0].speaker)
        assertEquals(1, res.turns[1].speaker)

        // Meanwhile, on a call that ALREADY has 2 major speakers, a noisy 1.0 s echo fragment at
        // cosine 0.36 must be absorbed rather than spawning a phantom 3rd speaker!
        val embEcho = floatArrayOf(0.36f, 0.30f, 0.88f)
        val twoSpeakerWithEcho = listOf(
            DiarizationTurn(0L, 4_000L, speaker = 0),
            DiarizationTurn(4_200L, 8_000L, speaker = 1),
            DiarizationTurn(8_200L, 9_200L, speaker = 2), // 1.0 s noisy echo fragment
        )
        val res2 = SpeakerClusterConsolidator.consolidateDetailed(
            rawTurns = twoSpeakerWithEcho,
            turnEmbeddings = mapOf(0 to embA, 1 to floatArrayOf(0f, 1f, 0f), 2 to embEcho),
            mergeSimThreshold = 0.44f,
        )
        assertEquals("2-speaker call with noisy 1s echo must stay 2 speakers (not phantom 3rd)", 2, res2.stats.finalSpeakerCount)

        // Short 7.5s call where 2nd caller speaks only 540 ms with orthogonal voice (cos=0.02) MUST stay 2 speakers!
        val short540 = listOf(
            DiarizationTurn(1_000L, 3_000L, speaker = 0),
            DiarizationTurn(4_130L, 4_670L, speaker = 1), // 540 ms
            DiarizationTurn(5_400L, 6_200L, speaker = 0),
        )
        val res540 = SpeakerClusterConsolidator.consolidateDetailed(
            rawTurns = short540,
            turnEmbeddings = mapOf(0 to embA, 1 to floatArrayOf(0.02f, 0.999f, 0f), 2 to embA),
            mergeSimThreshold = 0.44f,
        )
        assertEquals("540 ms distinct 2nd caller must NOT be collapsed to 1 speaker", 2, res540.stats.finalSpeakerCount)

        // 2-speaker call with a 1.6 s noisy cluster split across 2 short turns (anchorEmbCount == 2,
        // cos 0.35 to Speaker 2) must NOT bypass Stage 2 into a phantom 3rd speaker!
        val twoSpkMultiTurnEcho = listOf(
            DiarizationTurn(0L, 4_000L, speaker = 0),
            DiarizationTurn(4_200L, 8_000L, speaker = 1),
            DiarizationTurn(8_200L, 9_000L, speaker = 2), // 0.8 s
            DiarizationTurn(9_500L, 10_300L, speaker = 2), // 0.8 s (total 1.6 s < 2.0 s)
        )
        val resPhantom = SpeakerClusterConsolidator.consolidateDetailed(
            rawTurns = twoSpkMultiTurnEcho,
            turnEmbeddings = mapOf(
                0 to embA,
                1 to floatArrayOf(0f, 1f, 0f),
                2 to floatArrayOf(0.10f, 0.35f, 0.93f),
                3 to floatArrayOf(0.10f, 0.35f, 0.93f),
            ),
            mergeSimThreshold = 0.44f,
        )
        assertEquals("1.6 s multi-turn echo fragment must be absorbed into 2 speakers", 2, resPhantom.stats.finalSpeakerCount)
    }

    @Test
    fun ownerVoiceprintAnchorsBriefListeningOwnerAndEnforcesCannotLink() {
        // Owner ("Me") only says "כן בטח" (0.7 s clean speech) on a call where the remote caller talks 10 s.
        val owner = floatArrayOf(1f, 0f, 0f)
        val ownerTurn = floatArrayOf(0.90f, 0.43f, 0f)  // cos(owner)=0.90
        val callerTurn = floatArrayOf(0.25f, 0.97f, 0f) // cos(owner)=0.25, cos(ownerTurn, callerTurn)=0.64 > 0.58!
        val rawTurns = listOf(
            DiarizationTurn(0L, 5_000L, speaker = 0),
            DiarizationTurn(5_300L, 6_000L, speaker = 1), // 0.7 s owner turn
            DiarizationTurn(6_400L, 11_000L, speaker = 0),
        )
        val res = SpeakerClusterConsolidator.consolidateDetailed(
            rawTurns = rawTurns,
            turnEmbeddings = mapOf(0 to callerTurn, 1 to ownerTurn, 2 to callerTurn),
            mergeSimThreshold = 0.58f,
            ownerVoiceprint = owner,
        )
        assertTrue("Owner cluster should be anchored", res.stats.ownerAnchored)
        assertEquals("Owner cannot-link must prevent collapsing brief owner into caller", 2, res.stats.finalSpeakerCount)
        assertEquals(1, res.turns[1].speaker)
        assertEquals(1, VoiceMatcher.pickOwner(owner, res.speakerVoices))
    }

    @Test
    fun toExclusiveTurnsStripsOverlapWhilePreservingContinuity() {
        val powerset = listOf(
            DiarizationTurn(0L, 5_000L, speaker = 0, confidence = 0.9f),
            DiarizationTurn(3_000L, 7_000L, speaker = 1, confidence = 0.85f),
        )
        val exclusive = SpeakerClusterConsolidator.toExclusiveTurns(powerset)
        assertEquals(2, exclusive.size)
        // Speaker 0 keeps the floor through 0..5s, Speaker 1 takes over cleanly at 5..7s with zero overlap.
        assertEquals(0L, exclusive[0].startMs)
        assertEquals(5_000L, exclusive[0].endMs)
        assertEquals(5_000L, exclusive[1].startMs)
        assertEquals(7_000L, exclusive[1].endMs)
    }

    @Test
    fun overlapWordDedupPreservesExactTimestampsAndGlobalViterbiAlignsAcrossSeams() {
        // Window 1 [0..16s] ends with "ניפגש מחר בשעה עשר"; Window 2 [14..24s] overlaps by 2s and repeats "מחר בשעה עשר".
        val win1 = SherpaTokenSegmenter.extractWindowWords(
            fullText = "שלום ניפגש מחר בשעה עשר",
            tokens = arrayOf(" שלום", " ניפגש", " מחר", " בשעה", " עשר"),
            timestampsSec = floatArrayOf(12.0f, 13.0f, 14.2f, 14.8f, 15.3f),
            durationsSec = floatArrayOf(0.4f, 0.4f, 0.35f, 0.35f, 0.35f),
            windowOffsetMs = 0L,
        )
        val win2 = SherpaTokenSegmenter.extractWindowWords(
            fullText = "מחר בשעה עשר. כן. נתראה שם.",
            tokens = arrayOf(" מחר", " בשעה", " עשר.", " כן.", " נתראה", " שם."),
            timestampsSec = floatArrayOf(0.2f, 0.8f, 1.3f, 2.5f, 3.6f, 4.2f),
            durationsSec = floatArrayOf(0.35f, 0.35f, 0.35f, 0.3f, 0.4f, 0.4f),
            windowOffsetMs = 14_000L,
        )
        assertFalse(win1.usedProportionalFallback)
        assertFalse(win2.usedProportionalFallback)

        val deduped2 = TranscriptPostProcessor.deduplicateOverlapWords(win1.words, win2.words)
        assertEquals(listOf("כן.", "נתראה", "שם."), deduped2.map { it.text })
        // Exact timestamp preserved: "כן." stays at 14_000 + 2_500 = 16_500 ms (NOT shifted backward to 14_200 ms!).
        assertEquals(16_500L, deduped2[0].startMs)
        assertEquals(17_600L, deduped2[1].startMs)

        // Regression test (from knesset_01): a 1-word coincidence ("אני" == "אני...") must NOT
        // short-circuit and leave 8 duplicated overlap words behind!
        val prevOverlap = listOf(
            SherpaTokenSegmenter.TimedWord("חושב", 26_000L, 26_400L),
            SherpaTokenSegmenter.TimedWord("שזה", 26_500L, 26_900L),
            SherpaTokenSegmenter.TimedWord("שולי,", 27_000L, 27_500L),
            SherpaTokenSegmenter.TimedWord("אני", 27_600L, 27_900L),
            SherpaTokenSegmenter.TimedWord("חושב", 28_000L, 28_400L),
            SherpaTokenSegmenter.TimedWord("שזה", 28_500L, 28_900L),
            SherpaTokenSegmenter.TimedWord("מהותי,", 29_000L, 29_400L),
            SherpaTokenSegmenter.TimedWord("אבל", 29_500L, 29_700L),
            SherpaTokenSegmenter.TimedWord("אני...", 29_750L, 29_960L),
        )
        val nextOverlap = listOf(
            SherpaTokenSegmenter.TimedWord("אני", 27_600L, 27_900L),
            SherpaTokenSegmenter.TimedWord("חושב", 28_000L, 28_400L),
            SherpaTokenSegmenter.TimedWord("שזה", 28_500L, 28_900L),
            SherpaTokenSegmenter.TimedWord("מהותי,", 29_000L, 29_400L),
            SherpaTokenSegmenter.TimedWord("אבל", 29_500L, 29_700L),
            SherpaTokenSegmenter.TimedWord("אני", 29_750L, 29_960L),
            SherpaTokenSegmenter.TimedWord("אופטימי", 30_100L, 30_600L),
        )
        val dedupedOverlap = TranscriptPostProcessor.deduplicateOverlapWords(prevOverlap, nextOverlap)
        assertEquals(listOf("אופטימי"), dedupedOverlap.map { it.text })

        // Global Viterbi preserves standalone short Hebrew backchannel "כן." for Speaker 1, then returns to Speaker 0!
        val turns = listOf(
            DiarizationTurn(11_500L, 16_000L, speaker = 0),
            DiarizationTurn(16_300L, 17_000L, speaker = 1),
            DiarizationTurn(17_300L, 19_500L, speaker = 0),
        )
        val aligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(win1.words + deduped2, turns)
        assertEquals(3, aligned.segments.size)
        assertEquals(0, aligned.segments[0].speaker)
        assertEquals(1, aligned.segments[1].speaker)
        assertEquals("כן.", aligned.segments[1].text)
        assertEquals(0, aligned.segments[2].speaker)
        assertEquals("נתראה שם.", aligned.segments[2].text)

        // DTW Token #0 silence-anchor fix: token #0 pinned at 0.00 s while sub-token #1 starts at 1.24 s
        // must snap word #0 forward (~1.10 s) instead of stretching [0.00..1.40 s].
        val dtwZero = SherpaTokenSegmenter.extractWindowWords(
            fullText = "שלום דני",
            tokens = arrayOf(" של", "ום", " דני"),
            timestampsSec = floatArrayOf(0.00f, 1.24f, 1.60f),
            durationsSec = floatArrayOf(0.10f, 0.20f, 0.30f),
            windowOffsetMs = 0L,
        )
        assertEquals(2, dtwZero.words.size)
        assertTrue("Word #0 should snap forward past 1 s leading silence, got ${dtwZero.words[0].startMs}", dtwZero.words[0].startMs >= 1_000L)

        // Isolated 1-word question bracketed by >= 400 ms pauses (reproducing call_41 opening turns)
        // must switch cleanly to Speaker 1 and produce ZERO false overlap badges when turns are sequential!
        val isolatedWords = listOf(
            SherpaTokenSegmenter.TimedWord("שלום", 3_500L, 3_720L),
            SherpaTokenSegmenter.TimedWord("מה?", 4_440L, 4_700L),
            SherpaTokenSegmenter.TimedWord("בסדר", 5_280L, 6_240L),
        )
        val seqTurns = listOf(
            DiarizationTurn(3_290L, 3_840L, speaker = 0),
            DiarizationTurn(4_400L, 4_870L, speaker = 1),
            DiarizationTurn(5_730L, 6_490L, speaker = 0),
        )
        val isolatedAligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(isolatedWords, seqTurns, overlapTurns = seqTurns)
        assertEquals(3, isolatedAligned.segments.size)
        assertEquals(0, isolatedAligned.segments[0].speaker)
        assertEquals(1, isolatedAligned.segments[1].speaker)
        assertEquals("מה?", isolatedAligned.segments[1].text)
        assertEquals(0, isolatedAligned.segments[2].speaker)
        assertTrue("Sequential non-overlapping turns must NEVER emit overlap badges", isolatedAligned.segments.all { it.overlapSpeakers.isEmpty() })

        // Token-span fallback regression: when JNI strips Hebrew BPE spaces so only 1 coarse span is
        // formed for 6 words across 5 turns, character-weighted fallback onto fine-grained `timestampsSec`
        // must STILL separate all 5 turns instead of clamping every word to one multi-second span!
        val fallbackWords = SherpaTokenSegmenter.extractWindowWords(
            fullText = "שלום מה נשמע? בסדר מה? טוב",
            tokens = arrayOf("", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""), // 0 space tokens!
            timestampsSec = floatArrayOf(0.00f, 1.24f, 1.34f, 1.42f, 2.46f, 2.56f, 2.60f, 2.74f, 2.92f, 3.08f, 3.50f, 3.72f, 4.44f, 4.54f, 4.70f, 5.28f, 6.24f),
            durationsSec = floatArrayOf(1.24f, 0.10f, 0.08f, 1.04f, 0.10f, 0.04f, 0.14f, 0.18f, 0.16f, 0.42f, 0.22f, 0.72f, 0.10f, 0.16f, 0.58f, 0.96f, 0.18f),
            windowOffsetMs = 0L,
        )
        assertTrue(fallbackWords.usedProportionalFallback)
        assertEquals(6, fallbackWords.words.size)
        // Words must NOT all share the same [1100..6420] span!
        assertTrue("Word 0 must end before 2s, got ${fallbackWords.words[0].endMs}", fallbackWords.words[0].endMs < 2_000L)
        assertTrue("Word 5 must start after 4.5s, got ${fallbackWords.words[5].startMs}", fallbackWords.words[5].startMs > 4_500L)

        // Rapid 5-turn call opening (exact timing of call_41 Win1: 2 words S0, 1-word question S1,
        // 1 word S0, 1-word question S1, 1 word S0) must separate into 5 alternating speaker bubbles!
        val rapidOpeningWords = listOf(
            SherpaTokenSegmenter.TimedWord("שלום", 1_100L, 1_340L),
            SherpaTokenSegmenter.TimedWord("לך", 1_340L, 1_600L),
            SherpaTokenSegmenter.TimedWord("מדברים?", 2_460L, 3_080L),
            SherpaTokenSegmenter.TimedWord("שומע", 3_080L, 3_900L),
            SherpaTokenSegmenter.TimedWord("מה?", 4_440L, 4_880L),
            SherpaTokenSegmenter.TimedWord("בסדר", 5_280L, 6_420L),
        )
        val rapidOpeningTurns = listOf(
            DiarizationTurn(1_130L, 1_450L, speaker = 0),
            DiarizationTurn(2_340L, 2_980L, speaker = 1),
            DiarizationTurn(3_290L, 3_840L, speaker = 0),
            DiarizationTurn(4_400L, 4_870L, speaker = 1),
            DiarizationTurn(5_730L, 6_490L, speaker = 0),
        )
        val rapidAligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(rapidOpeningWords, rapidOpeningTurns, overlapTurns = rapidOpeningTurns)
        assertEquals("Expected 5 alternating opening bubbles", 5, rapidAligned.segments.size)
        assertEquals(listOf(0, 1, 0, 1, 0), rapidAligned.segments.map { it.speaker })
        assertTrue("Sequential non-overlapping turns must NEVER emit overlap badges", rapidAligned.segments.all { it.overlapSpeakers.isEmpty() })
    }

    @Test
    fun highPassFilterAndAdaptiveLevelingPolicySeparateDiarizationFromWhisper() {
        val sr = 16_000
        // Signal with DC offset (0.15) + 1 kHz voice tone (0.20 amplitude).
        val raw = FloatArray(sr) { i -> (0.15 + 0.20 * sin(2.0 * PI * 1_000.0 * i / sr)).toFloat() }
        val filtered = HighPassFilter90Hz.applyCopy(raw, sr)
        // Measure tail mean (DC stripped) and RMS (1 kHz preserved).
        var tailSum = 0.0
        var tailSq = 0.0
        for (i in sr / 2 until sr) {
            tailSum += filtered[i]
            tailSq += filtered[i] * filtered[i]
        }
        val tailMean = abs(tailSum / (sr / 2))
        val tailRms = sqrt(tailSq / (sr / 2))
        assertTrue("DC offset should be stripped (< 0.005), got $tailMean", tailMean < 0.005)
        assertTrue("1 kHz voice tone must be preserved (~0.141 RMS), got $tailRms", tailRms in 0.12..0.16)

        // Well-leveled call does NOT need adaptive leveling; quiet/imbalanced call DOES.
        assertFalse(AudioLevelSummary(30_000L, p10Db = -40, p50Db = -18, p90Db = -10, activeFramePercent = 80).needsAdaptiveLeveling())
        assertTrue(AudioLevelSummary(30_000L, p10Db = -55, p50Db = -30, p90Db = -8, activeFramePercent = 70).needsAdaptiveLeveling())
        assertTrue(AudioLevelSummary(30_000L, p10Db = -60, p50Db = -36, p90Db = -26, activeFramePercent = 65).needsAdaptiveLeveling())
    }

    @Test
    fun coverageSafeTurnWindowsKeepSpeakersIsolatedRescueMissedEndingAndSplitLongMonologue() {
        val sr = 16_000
        // 30 s call:
        // - 0.5..1.5s Speaker 0, 2.1..3.0s Speaker 0 (600 ms gap -> merged into 1 turn!)
        // - 3.1..4.2s Speaker 1 (100 ms gap after S0 -> midpoint-safe padding must NOT cross 3.05s!)
        // - 5.0..23.0s Speaker 0 monologue with quiet pause at 14.0..15.0s -> split into 2 windows <= 15s both S0!
        // - 26.0..27.5s quiet trailing goodbye missed by diarization (only in VAD/RMS) -> rescued so zero speech is dropped!
        val samples = FloatArray(sr * 30)
        fun fillTone(startSec: Double, endSec: Double, amp: Float = 0.2f) {
            val s0 = (startSec * sr).toInt()
            val s1 = (endSec * sr).toInt()
            for (i in s0 until s1) {
                samples[i] = (amp * sin(2.0 * PI * 320.0 * i / sr)).toFloat()
            }
        }
        fillTone(0.5, 1.5)
        fillTone(2.1, 3.0)
        fillTone(3.1, 4.2)
        fillTone(5.0, 14.0)
        fillTone(15.0, 23.0)
        fillTone(26.0, 27.5, amp = 0.02f)

        val diarTurns = listOf(
            DiarizationTurn(500L, 1_500L, speaker = 0),
            DiarizationTurn(2_100L, 3_000L, speaker = 0),
            DiarizationTurn(3_100L, 4_200L, speaker = 1),
            DiarizationTurn(5_000L, 23_000L, speaker = 0),
        )
        val windows = VadWindowBuilder.buildCoverageSafeTurnWindows(
            diarizationTurns = diarTurns,
            vadSpansMs = listOf(26_000L to 27_500L),
            samples = samples,
            sampleRate = sr,
            maxWindowSec = 15,
        )
        // Expected windows: [0] merged S0 (~0.4..3.05s), [1] S1 (~3.05..4.32s), [2..3] split S0 monologue, [4] rescued trailing S0
        assertEquals("Expected 5 windows (merged S0, S1, 2x split S0 monologue, rescued tail)", 5, windows.size)
        assertEquals(listOf(0, 1, 0, 0, 0), windows.map { it.speaker })
        // Midpoint-safe isolation: S0 window 0 must NOT cross midpoint (3_050ms) into S1 window 1!
        assertTrue("Window 0 end ${windows[0].endMs} must not cross into Window 1 start ${windows[1].startMs}", windows[0].endMs <= windows[1].startMs)
        assertEquals(3_050L, windows[0].endMs)
        assertEquals(3_050L, windows[1].startMs)
        // Long 18s monologue split cleanly under 15s at quiet pause around 14..15s
        assertTrue(windows[2].endMs - windows[2].startMs <= 15_000L)
        assertTrue(windows[3].endMs - windows[3].startMs <= 15_000L)
        // Trailing goodbye at 26..27.5s MUST be rescued!
        assertTrue("Trailing speech must be rescued, last end=${windows.last().endMs}", windows.last().endMs >= 27_400L)
    }

    @Test
    fun groupTurnWordsToSegmentsClampsTrailingSilenceAndMarksOnlyTrueSimultaneousOverlap() {
        // Word timestamp slightly past turnEndMs (from 0.5 s trailing silence pad) must clamp to turnEndMs.
        val words = listOf(
            SherpaTokenSegmenter.TimedWord("שלום", 1_100L, 1_400L),
            SherpaTokenSegmenter.TimedWord("דני.", 1_450L, 1_900L),
            SherpaTokenSegmenter.TimedWord("נדבר", 2_200L, 2_700L),
            SherpaTokenSegmenter.TimedWord("מחר.", 2_750L, 3_400L), // exceeds turnEndMs=3_100
        )
        // True simultaneous crosstalk by Speaker 1 only during 2_300..2_900 (600 ms >= 350 ms),
        // while Speaker 1's sequential turn at 3_150..4_500 must NOT flag overlap!
        val overlapTurns = listOf(
            DiarizationTurn(1_000L, 3_100L, speaker = 0),
            DiarizationTurn(2_300L, 2_900L, speaker = 1),
            DiarizationTurn(3_150L, 4_500L, speaker = 1),
        )
        val segs = SherpaTokenSegmenter.groupTurnWordsToSegments(
            words = words,
            speaker = 0,
            turnStartMs = 1_000L,
            turnEndMs = 3_100L,
            overlapTurns = overlapTurns,
        )
        assertEquals(2, segs.size)
        assertEquals(0, segs[0].speaker)
        assertEquals("שלום דני.", segs[0].text)
        assertTrue("No simultaneous overlap during first sentence", segs[0].overlapSpeakers.isEmpty())
        assertEquals(0, segs[1].speaker)
        assertEquals("נדבר מחר.", segs[1].text)
        assertEquals(3_100L, segs[1].endMs)
        assertEquals(listOf(1), segs[1].overlapSpeakers)
    }

    @Test
    fun extractWindowWordsPreservesExactTimestampsAfterRepetitionTrimAndPunctTokens() {
        // Repetition loop stripped 2 trailing words from rawFullText, plus a space-prefixed period token.
        val ext = SherpaTokenSegmenter.extractWindowWords(
            fullText = "שלום ביי.",
            tokens = arrayOf(" שלום", " ביי", " .", " ביי", " ביי"),
            timestampsSec = floatArrayOf(0.5f, 1.2f, 1.4f, 2.0f, 2.6f),
            durationsSec = floatArrayOf(0.3f, 0.2f, 0.1f, 0.2f, 0.2f),
            windowOffsetMs = 10_000L,
            rawFullText = "שלום ביי. ביי ביי",
        )
        assertEquals(false, ext.usedProportionalFallback)
        assertEquals(2, ext.words.size)
        assertEquals(10_500L, ext.words[0].startMs)
        assertEquals(11_200L, ext.words[1].startMs)

        // buildAsrPhraseTurns splits on sentence punctuation and >= 260 ms pauses.
        val phrases = SherpaTokenSegmenter.buildAsrPhraseTurns(
            listOf(
                SherpaTokenSegmenter.TimedWord("הלו?", 0L, 340L),
                SherpaTokenSegmenter.TimedWord("היי", 360L, 600L),
                SherpaTokenSegmenter.TimedWord("מה", 620L, 900L),
                SherpaTokenSegmenter.TimedWord("נשמע", 1_300L, 1_700L),
            )
        )
        assertEquals(3, phrases.size)
        assertEquals(0L to 340L, phrases[0].startMs to phrases[0].endMs)
        assertEquals(360L to 900L, phrases[1].startMs to phrases[1].endMs)
        assertEquals(1_300L to 1_700L, phrases[2].startMs to phrases[2].endMs)
    }

    @Test
    fun alignGlobalWordsSnapsSilenceDriftedOnsetWordToNextTurn() {
        // Reproduces Whisper cross-attention DTW pinning a short 1-token sentence-initial word
        // into the start of a 1.4 s inter-turn silence gap right after the previous speaker's '.'.
        val turns = listOf(
            DiarizationTurn(4_050L, 5_060L, speaker = 1),
            DiarizationTurn(6_560L, 7_170L, speaker = 0),
        )
        val words = listOf(
            SherpaTokenSegmenter.TimedWord("מחר", 4_060L, 4_570L),
            SherpaTokenSegmenter.TimedWord("בבוקר.", 4_580L, 5_190L),
            // Drifted into -85 dB silence at 5.20..5.45 s instead of Speaker 0's onset at 6.56 s!
            SherpaTokenSegmenter.TimedWord("כן", 5_200L, 5_450L),
            SherpaTokenSegmenter.TimedWord("מעולה.", 6_780L, 7_170L),
        )
        val res = SherpaTokenSegmenter.alignGlobalWordsToSegments(words, turns)
        assertEquals(2, res.segments.size)
        // alignGlobalWordsToSegments orders speakers by first chronological appearance (0 then 1).
        assertEquals(0, res.segments[0].speaker)
        assertEquals("מחר בבוקר.", res.segments[0].text)
        assertEquals(1, res.segments[1].speaker)
        assertEquals("כן מעולה.", res.segments[1].text)
        assertTrue(
            "Snapped onset timestamp should move out of dead silence to ~6.56 s, got ${res.segments[1].startMs}",
            res.segments[1].startMs in 6_500L..6_780L,
        )
    }

    @Test
    fun wave1FixesGiantZombieWordsRepetitionThresholdsDedupStubsAndOverlapBadges() {
        // 1. Mid-window giant zombie word: leading sub-token pinned at 2.0s while continuation lands at 3.5s,
        //    plus delayed punctuation at 4.5s must not stretch spanEndMs across the pause.
        val ext = SherpaTokenSegmenter.extractWindowWords(
            fullText = "שלום בוקר.",
            tokens = arrayOf(" שלום", " בו", "קר", "."),
            timestampsSec = floatArrayOf(1.0f, 2.0f, 3.5f, 4.5f),
            durationsSec = floatArrayOf(0.2f, 0.2f, 0.2f, 0.1f),
            windowOffsetMs = 0L,
        )
        assertEquals(2, ext.words.size)
        assertTrue("Expected snapped mid-window onset near 3.36s, got ${ext.words[1].startMs}", ext.words[1].startMs >= 3_200L)
        assertTrue("Delayed punctuation at 4.5s must not stretch endMs past 3.9s, got ${ext.words[1].endMs}", ext.words[1].endMs <= 3_900L)

        // 2. stripRepetitionLoops preserves legitimate 3x Hebrew goodbye while stripping 5x unigram loop.
        assertEquals("ביי ביי ביי", TranscriptPostProcessor.stripRepetitionLoops("ביי ביי ביי"))
        assertEquals("כן", TranscriptPostProcessor.stripRepetitionLoops("כן כן כן כן כן"))

        // 3. deduplicateOverlapWords returns emptyList when ALL nextWords fall behind prevEndMs (stub window).
        val prevW = listOf(SherpaTokenSegmenter.TimedWord("שלום", 15_000L, 15_900L))
        val stubW = listOf(SherpaTokenSegmenter.TimedWord("רעש", 14_500L, 15_200L))
        assertTrue("Stub overlap window must not be duplicated", TranscriptPostProcessor.deduplicateOverlapWords(prevW, stubW).isEmpty())

        // 4. findTrueSimultaneousOverlaps requires a single contiguous overlap >= minSimultaneousMs (not summed flickers).
        val flickerTurns = listOf(
            DiarizationTurn(0L, 6_000L, speaker = 0),
            DiarizationTurn(500L, 650L, speaker = 1),
            DiarizationTurn(2_000L, 2_150L, speaker = 1),
            DiarizationTurn(4_000L, 4_150L, speaker = 1),
        )
        assertTrue(
            "Three disjoint 150 ms flickers must not trigger a 350 ms overlap badge",
            SherpaTokenSegmenter.findTrueSimultaneousOverlaps(0L, 6_000L, 0, flickerTurns, 350L).isEmpty(),
        )
    }

    @Test
    fun wave3ActiveFrameLevelingPcmDecodersAndUnintelligibleMarkersWork() {
        val sr = 16_000
        // 1. Active-frame percentiles ignore 50% dead silence on a well-leveled (-16 dBFS) call!
        val wellLeveledWithSilence = FloatArray(sr * 10)
        for (i in 0 until sr * 5) {
            wellLeveledWithSilence[i] = (0.22 * sin(2.0 * PI * 400.0 * i / sr)).toFloat()
        }
        val wellStats = AudioLevelSummary.measure(wellLeveledWithSilence, sr)
        assertFalse("50% silence must not force leveling on well-leveled speech ($wellStats)", wellStats.needsAdaptiveLeveling())

        // Asymmetric call: half at -12 dBFS, half quiet far-end at -36 dBFS -> activeP90 - activeP25 >= 15 & activeP25 <= -32.
        val asymmetric = FloatArray(sr * 10)
        for (i in 0 until sr * 5) {
            asymmetric[i] = (0.35 * sin(2.0 * PI * 400.0 * i / sr)).toFloat()
        }
        for (i in sr * 5 until sr * 10) {
            asymmetric[i] = (0.022 * sin(2.0 * PI * 400.0 * i / sr)).toFloat()
        }
        val asymStats = AudioLevelSummary.measure(asymmetric, sr)
        assertTrue("Quiet far-end asymmetric speech must trigger leveling ($asymStats)", asymStats.needsAdaptiveLeveling())

        // 2. Non-16-bit PCM decoders (FLOAT, 8BIT, 24BIT packed, 32BIT) convert cleanly to PCM16 shorts.
        val floatBuf = java.nio.ByteBuffer.allocate(8).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        floatBuf.putFloat(0.5f).putFloat(-1.0f).flip()
        val fShorts = AudioWavDecoder.decodePcmToShorts(floatBuf, 8, android.media.AudioFormat.ENCODING_PCM_FLOAT)
        assertEquals(2, fShorts.size)
        assertTrue(fShorts[0] in 16_300..16_400)
        assertTrue(fShorts[1] <= -32_760)

        val pcm8 = java.nio.ByteBuffer.wrap(byteArrayOf(0x80.toByte(), 0xFF.toByte()))
        val s8 = AudioWavDecoder.decodePcmToShorts(pcm8, 2, android.media.AudioFormat.ENCODING_PCM_8BIT)
        assertEquals(0.toShort(), s8[0])
        assertTrue(s8[1] > 32_000)

        // 3. Unintelligible marker inserts localized [לא ברור] / [unintelligible] only for uncovered failed spans.
        val existing = listOf(com.recall.data.TranscriptSegment("שלום מה נשמע", 0L, 2_000L, speaker = 0))
        val turns = listOf(DiarizationTurn(0L, 2_000L, 0), DiarizationTurn(3_000L, 8_000L, 1))
        val markedHe = SherpaTokenSegmenter.insertUnintelligibleMarkers(existing, listOf(3_000L to 8_000L), turns, "he")
        assertEquals(2, markedHe.size)
        assertEquals("[לא ברור]", markedHe[1].text)
        assertEquals(1, markedHe[1].speaker)

        val markedEn = SherpaTokenSegmenter.insertUnintelligibleMarkers(
            listOf(com.recall.data.TranscriptSegment("Hello there", 0L, 2_000L, speaker = 0)),
            listOf(3_000L to 8_000L),
            turns,
            "en",
        )
        assertEquals("[unintelligible]", markedEn[1].text)
    }

    @Test
    fun acousticSilenceDriftSnapsUnpunctuatedSingleTokenWordsForwardWithoutFalseMoves() {
        val sr = 16_000
        // 4.0 s audio:
        // - 0.0..0.40s: Turn 0 speech (-16 dBFS)
        // - 0.40..1.00s: Dead silence (-96 dBFS)
        // - 1.00..1.60s: Turn 1 speech (-16 dBFS)
        // - 1.60..2.50s: Dead silence
        // - 2.50..3.20s: Turn 2 speech (-16 dBFS)
        val samples = FloatArray(sr * 4)
        fun tone(s0: Double, s1: Double, amp: Float = 0.22f) {
            for (i in (s0 * sr).toInt() until (s1 * sr).toInt()) {
                samples[i] = (amp * sin(2.0 * PI * 350.0 * i / sr)).toFloat()
            }
        }
        tone(0.0, 0.40)
        tone(1.00, 1.60)
        tone(2.50, 3.20)

        // Unpunctuated Whisper output where W1 (actually spoken at 1.00s) got DTW-pinned at
        // 0.36..0.61s in dead silence, while W3 (genuinely spoken at end of Turn 1, 1.35..1.60s)
        // sits on real speech and precedes silence before W4 (at 2.50s).
        val words = listOf(
            SherpaTokenSegmenter.TimedWord("שלום", 0L, 360L),
            SherpaTokenSegmenter.TimedWord("היי", 360L, 610L),     // DRIFTED into silence!
            SherpaTokenSegmenter.TimedWord("מה", 1_180L, 1_350L),
            SherpaTokenSegmenter.TimedWord("שלומך", 1_350L, 1_600L), // REAL speech at Turn 1 tail!
            SherpaTokenSegmenter.TimedWord("בסדר", 2_500L, 3_000L),
        )
        val snapped = SherpaTokenSegmenter.snapAcousticSilenceDriftedWords(words, samples, sr)
        assertTrue("Drifted single-token W1 must snap forward near Turn 1 onset (~0.93s), got ${snapped[1].startMs}", snapped[1].startMs >= 900L)
        assertEquals("Real spoken turn-final W3 must NOT be moved", 1_350L, snapped[3].startMs)

        // Standalone 1-word sentence ("כן.") after '?' pinned at 0.40..0.65s in dead silence while
        // Speaker B's actual reply is a loud speech island at 1.15..1.40s before Speaker A resumes at 2.50s.
        val islandSamples = FloatArray(sr * 3)
        for (i in 0 until (0.40 * sr).toInt()) islandSamples[i] = (0.22 * sin(2.0 * PI * 350.0 * i / sr)).toFloat()
        for (i in (1.15 * sr).toInt() until (1.40 * sr).toInt()) islandSamples[i] = (0.25 * sin(2.0 * PI * 420.0 * i / sr)).toFloat()
        for (i in (2.50 * sr).toInt() until (2.90 * sr).toInt()) islandSamples[i] = (0.22 * sin(2.0 * PI * 350.0 * i / sr)).toFloat()
        val islandWords = listOf(
            SherpaTokenSegmenter.TimedWord("באת?", 0L, 400L),
            SherpaTokenSegmenter.TimedWord("כן.", 401L, 651L),     // DRIFTED standalone reply in dead silence!
            SherpaTokenSegmenter.TimedWord("מעולה", 2_500L, 2_900L),
        )
        val islandSnapped = SherpaTokenSegmenter.snapAcousticSilenceDriftedWords(islandWords, islandSamples, sr)
        assertTrue(
            "Standalone 1-word reply in dead silence must snap onto gap speech island (~1.15s), got ${islandSnapped[1].startMs}",
            islandSnapped[1].startMs in 1_050L..1_350L,
        )
    }

    private fun rms(samples: FloatArray, start: Int, end: Int): Double {
        var sumSq = 0.0
        for (i in start until end) sumSq += samples[i].toDouble() * samples[i].toDouble()
        return kotlin.math.sqrt(sumSq / (end - start).coerceAtLeast(1))
    }
}

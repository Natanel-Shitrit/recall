package io.github.joroizin.callrecorder.ai

import io.github.joroizin.callrecorder.data.SegmentJson
import io.github.joroizin.callrecorder.data.TranscriptSegment
import io.github.joroizin.callrecorder.data.VectorCodec
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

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
}

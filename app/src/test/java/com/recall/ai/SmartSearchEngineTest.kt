package com.recall.ai

import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.TranscriptChunk
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SmartSearchEngineTest {

    private fun sampleRecording(
        id: Long,
        name: String?,
        number: String?,
        summary: String?,
        transcript: String?,
    ) = Recording(
        id = id,
        uri = "content://recordings/$id",
        fileName = "call_$id.m4a",
        mimeType = "audio/mp4",
        startedAt = 1_700_000_000_000L + id * 1000L,
        durationMs = 120_000L,
        direction = Direction.INCOMING,
        number = number,
        name = name,
        sizeBytes = 50_000L,
        lastModified = 1_700_000_000_000L,
        summary = summary,
        transcript = transcript,
    )

    @Test
    fun naturalLanguageEnglishQueryFindsMatchingChunkAndTimestamp() {
        val garage = sampleRecording(
            id = 1L,
            name = "Auto Garage",
            number = "+15551112222",
            summary = "Scheduled brake pad replacement for Thursday morning.",
            transcript = "Hi we can replace your front brake pads on Thursday at 9am for 650.",
        )
        val dentist = sampleRecording(
            id = 2L,
            name = "Dr. Levi",
            number = "+15553334444",
            summary = "Dental cleaning appointment next Monday.",
            transcript = "Your dental cleaning is confirmed for Monday afternoon.",
        )
        val chunks = listOf(
            TranscriptChunk(recordingId = 1L, chunkIndex = 0, startMs = 0L, endMs = 15_000L, text = "Hello checking on my car."),
            TranscriptChunk(recordingId = 1L, chunkIndex = 1, startMs = 15_000L, endMs = 45_000L, text = "We can replace your front brake pads on Thursday at 9am."),
            TranscriptChunk(recordingId = 2L, chunkIndex = 0, startMs = 0L, endMs = 20_000L, text = "Dental cleaning confirmed for Monday."),
        )

        val hits = SmartSearchEngine.search(
            query = "when did I talk about the brake pads?",
            recordings = listOf(garage, dentist),
            chunks = chunks,
        )

        assertTrue(hits.isNotEmpty())
        assertEquals(1L, hits.first().recording.id)
        assertEquals(15_000L, hits.first().matchedTimestampMs)
    }

    @Test
    fun naturalLanguageHebrewQueryMatchesHebrewCall() {
        val bank = sampleRecording(
            id = 10L,
            name = "בנק לאומי",
            number = "031234567",
            summary = "עדכון על ריבית המשכנתא ואישור עקרוני.",
            transcript = "דיברנו על מחזור המשכנתא והריבית הקבועה החדשה.",
        )
        val chunks = listOf(
            TranscriptChunk(recordingId = 10L, chunkIndex = 0, startMs = 32_000L, endMs = 60_000L, text = "דיברנו על מחזור המשכנתא והריבית הקבועה החדשה."),
        )

        val hits = SmartSearchEngine.search(
            query = "השיחה לגבי המשכנתא",
            recordings = listOf(bank),
            chunks = chunks,
        )

        assertEquals(1, hits.size)
        assertEquals(10L, hits.first().recording.id)
        assertEquals(32_000L, hits.first().matchedTimestampMs)
    }

    @Test
    fun semanticVectorSearchFindsConceptualMatchWithoutSharedWords() {
        val plumber = sampleRecording(
            id = 3L,
            name = "Yossi",
            number = "0509998888",
            summary = "Fixed the sink pipe under the kitchen counter.",
            transcript = "The valve under the kitchen basin was dripping all night.",
        )
        val chunks = listOf(
            TranscriptChunk(
                recordingId = 3L,
                chunkIndex = 0,
                startMs = 42_000L,
                endMs = 75_000L,
                text = "The valve under the kitchen basin was dripping all night.",
                embedding = floatArrayOf(0.95f, 0.31f, 0.0f),
            ),
        )

        val hits = SmartSearchEngine.search(
            query = "water leak repair",
            recordings = listOf(plumber),
            chunks = chunks,
            queryEmbedding = floatArrayOf(0.96f, 0.28f, 0.0f),
        )

        assertEquals(1, hits.size)
        assertEquals(3L, hits.first().recording.id)
        assertEquals(MatchReason.SEMANTIC, hits.first().reason)
        assertEquals(42_000L, hits.first().matchedTimestampMs)
    }
}

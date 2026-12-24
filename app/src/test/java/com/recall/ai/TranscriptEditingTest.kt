package com.recall.ai

import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.TranscriptSegment
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

class TranscriptEditingTest {

    @Test
    fun commonCorrectionsAppliesHebrewAndEnglishWholeWordsLongestFirstWithoutLooping() {
        val rules = listOf(
            CorrectionRule(1, "גוגל", "Google"),
            CorrectionRule(2, "גוגל קלאוד", "Google Cloud"),
            CorrectionRule(3, "natan", "Natanel"),
            CorrectionRule(4, "cloud", "AWS"), // Must NOT re-run on already-replaced "Google Cloud"
        )
        val input = "דיברנו עם natan על גוגל קלאוד ועל גוגל, וגם banana."
        val output = CommonCorrectionsEngine.apply(input, rules)
        assertEquals("דיברנו עם Natanel על Google Cloud ועל Google, וגם banana.", output)

        // Must not match inside larger words (e.g. "natan" inside "jonatan")
        assertEquals("jonatan spoke", CommonCorrectionsEngine.apply("jonatan spoke", rules))
    }

    @Test
    fun editSplitReassignAndMergeSpeakersMaintainCleanTimings() {
        val segs = listOf(
            TranscriptSegment("שלום דני מה שלומך הכל טוב", 0L, 6_000L, speaker = 0),
            TranscriptSegment("מעולה תודה", 6_200L, 8_000L, speaker = 1),
            TranscriptSegment("אוקיי נמשיך", 8_500L, 10_000L, speaker = 2, overlapSpeakers = listOf(0)),
        )

        val edited = TranscriptEditOps.editTurnText(segs, listOf(1), "מצוין תודה רבה")
        assertEquals("מצוין תודה רבה", edited[1].text)
        assertEquals(6_200L, edited[1].startMs)

        val split = TranscriptEditOps.splitTurnAtWord(
            segments = segs,
            segmentIndices = listOf(0),
            splitWordIndex = 3,
            beforeSpeaker = 0,
            afterSpeaker = 1,
        )
        assertEquals(4, split.size)
        assertEquals("שלום דני מה", split[0].text)
        assertEquals("שלומך הכל טוב", split[1].text)
        assertEquals(0, split[0].speaker)
        assertEquals(1, split[1].speaker)
        assertEquals(split[0].endMs, split[1].startMs)
        assertTrue(split[0].endMs in 2_000L..4_000L)

        val reassigned = TranscriptEditOps.reassignTurnSpeaker(segs, listOf(2), newSpeaker = 1)
        assertEquals(1, reassigned[2].speaker)

        val merged = TranscriptEditOps.mergeSpeakers(segs, fromSpeaker = 2, intoSpeaker = 0)
        assertEquals(0, merged[2].speaker)
        assertTrue(merged[2].overlapSpeakers.isEmpty())
    }

    @Test
    fun exporterFormatsMarkdownAndPlainTextWithOwnerAndAutoCallerLabel() {
        val rec = Recording(
            id = 1L,
            uri = "content://test/1",
            fileName = "call.ogg",
            mimeType = "audio/ogg",
            startedAt = 1_765_000_000_000L,
            durationMs = 95_000L,
            direction = Direction.INCOMING,
            number = "+972501234567",
            name = "דני כהן",
            sizeBytes = 50_000L,
            lastModified = 1_765_000_000_000L,
            topic = "תיאום משלוח למחר",
            summary = "דני עדכן שהמשלוח יגיע מחר בשעה עשר.",
            keyPoints = listOf("לוודא כתובת", "לשלם לשליח"),
            ownerSpeaker = 0,
            segments = listOf(
                TranscriptSegment("היי דני", 0L, 1_500L, speaker = 0),
                TranscriptSegment("מתי המשלוח מגיע?", 1_600L, 3_200L, speaker = 0),
                TranscriptSegment("מחר בשעה עשר בבוקר.", 3_500L, 6_000L, speaker = 1),
            ),
        )
        val df = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).apply { timeZone = TimeZone.getTimeZone("UTC") }

        val md = TranscriptExporter.format(rec, customNames = emptyMap(), markdown = true, dateFormat = df)
        assertTrue(md.contains("# דני כהן"))
        assertTrue(md.contains("**תיאום משלוח למחר**"))
        assertTrue(md.contains("## Summary"))
        assertTrue(md.contains("- לוודא כתובת"))
        assertTrue(md.contains("**[00:00] You:** היי דני מתי המשלוח מגיע?"))
        assertTrue(md.contains("**[00:03] דני כהן:** מחר בשעה עשר בבוקר."))

        val txt = TranscriptExporter.format(rec, customNames = mapOf(1 to "שליח"), markdown = false, dateFormat = df)
        assertTrue(txt.contains("[00:00] You: היי דני מתי המשלוח מגיע?"))
        assertTrue(txt.contains("[00:03] שליח: מחר בשעה עשר בבוקר."))
    }
}

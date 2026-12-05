package com.recall.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Calendar
import java.util.TimeZone

class FilenameParserTest {
    private val utc = TimeZone.getTimeZone("UTC")

    @Test
    fun parsesStandardGrapheneOsTimestampAndNumber() {
        val parsed = FilenameParser.parse("20260315_143022_+15551234567.m4a", utc)
        assertEquals("+15551234567", parsed.number)
        assertNull(parsed.contactHint)
        assertEquals(Direction.UNKNOWN, parsed.direction)
        assertNotNull(parsed.startedAtMs)

        val cal = Calendar.getInstance(utc).apply { timeInMillis = parsed.startedAtMs!! }
        assertEquals(2026, cal.get(Calendar.YEAR))
        assertEquals(Calendar.MARCH, cal.get(Calendar.MONTH))
        assertEquals(15, cal.get(Calendar.DAY_OF_MONTH))
        assertEquals(14, cal.get(Calendar.HOUR_OF_DAY))
        assertEquals(30, cal.get(Calendar.MINUTE))
        assertEquals(22, cal.get(Calendar.SECOND))
    }

    @Test
    fun parsesCallRecordingPrefixWithContactName() {
        val parsed = FilenameParser.parse("Call recording Dana Cohen_20260401_091500.ogg", utc)
        assertEquals("Dana Cohen", parsed.contactHint)
        assertNull(parsed.number)
        assertNotNull(parsed.startedAtMs)
    }

    @Test
    fun parsesDirectionHintAndFormattedPhone() {
        val parsed = FilenameParser.parse("call_2026-05-10_18-05-00_incoming_+972-50-123-4567.m4a", utc)
        assertEquals(Direction.INCOMING, parsed.direction)
        assertEquals("+972501234567", parsed.number)
        assertNotNull(parsed.startedAtMs)
    }

    @Test
    fun stripsCallRecordPrefixWithoutLeavingRecordAsContactHint() {
        val parsed = FilenameParser.parse("CallRecord_20261204-143022_+15551234567.ogg", utc)
        assertEquals("+15551234567", parsed.number)
        assertNull(parsed.contactHint)
        assertNotNull(parsed.startedAtMs)

        val parsedWithoutPlus = FilenameParser.parse("CallRecord_2026-12-04_14-30-22_0501234567.ogg", utc)
        assertEquals("0501234567", parsedWithoutPlus.number)
        assertNull(parsedWithoutPlus.contactHint)

        val parsedBareRecord = FilenameParser.parse("Record_20261204_143022_+15559876543.ogg", utc)
        assertEquals("+15559876543", parsedBareRecord.number)
        assertNull(parsedBareRecord.contactHint)
    }

    @Test
    fun detectsAudioExtensionsAndMimeTypes() {
        assertTrue(FilenameParser.isAudioFile("test.m4a"))
        assertTrue(FilenameParser.isAudioFile("test.ogg"))
        assertTrue(FilenameParser.isAudioFile("test.opus"))
        assertTrue(FilenameParser.isAudioFile("unknown", "audio/mp4"))
        assertFalse(FilenameParser.isAudioFile("notes.txt", "text/plain"))
    }
}

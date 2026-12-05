package com.recall.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RecordingMetadataTest {

    @Test
    fun formatsBytesAndAudioPropertiesCleanly() {
        assertEquals("512 B", RecordingMetadataFormatter.formatSizeShort(512L))
        assertNull(RecordingMetadataFormatter.formatExactBytes(512L))
        assertEquals("1.5 KB (1,536 bytes)", RecordingMetadataFormatter.formatBytes(1536L))
        assertEquals("2.00 MB", RecordingMetadataFormatter.formatSizeShort(2L * 1024L * 1024L))

        assertEquals("M4A", RecordingMetadataFormatter.formatExtension("20260315_143022.m4a"))
        assertEquals("AAC", RecordingMetadataFormatter.formatCodecShort("audio/mp4a-latm"))
        assertEquals("Opus", RecordingMetadataFormatter.formatCodecShort("audio/opus"))
        assertEquals("16 kHz", RecordingMetadataFormatter.formatSampleRate(16_000))
        assertEquals("44.1 kHz", RecordingMetadataFormatter.formatSampleRate(44_100))
        assertEquals("Mono", RecordingMetadataFormatter.formatChannels(1))
        assertEquals("Stereo", RecordingMetadataFormatter.formatChannels(2))
        assertEquals("64 kbps", RecordingMetadataFormatter.formatBitrate(64_000))
    }

    @Test
    fun formatsContainerAndCodecSummary() {
        assertEquals(
            "M4A · AAC (mp4a-latm) · audio/mp4",
            RecordingMetadataFormatter.formatFormatSummary("call.m4a", "audio/mp4", "audio/mp4a-latm"),
        )
        assertEquals(
            "OGG · Opus · audio/ogg",
            RecordingMetadataFormatter.formatFormatSummary("call.ogg", "audio/ogg", "audio/opus"),
        )
    }

    @Test
    fun buildsConciseFieldsWithoutRedundantNumberOrSourceUri() {
        val rec = Recording(
            id = 1L,
            uri = "content://com.android.externalstorage.documents/tree/primary%3ARecordings/document/test.m4a",
            fileName = "20260315_143022_+15551234567.m4a",
            mimeType = "audio/mp4",
            startedAt = 1_700_000_000_000L,
            durationMs = 95_000L,
            direction = Direction.INCOMING,
            number = "+15551234567",
            name = "Dana",
            sizeBytes = 760_000L,
            lastModified = 1_700_000_000_000L,
        )
        val tech = AudioTechnicalMetadata(
            containerMime = "audio/mp4",
            codecMime = "audio/mp4a-latm",
            sampleRateHz = 48_000,
            channelCount = 1,
            bitrateBps = 64_000,
            durationMs = 95_000L,
        )
        val fields = RecordingMetadataFormatter.buildFields(
            recording = rec,
            tech = tech,
            dateFormatter = { "2026-03-15 14:30:22" },
            durationFormatter = { "01:35" },
        )
        val map = fields.associate { it.label to it.value }
        assertEquals("20260315_143022_+15551234567.m4a", map["File"])
        assertEquals("M4A · AAC (mp4a-latm) · audio/mp4", map["Format"])
        assertEquals("48 kHz", map["Sample rate"])
        assertEquals("Mono", map["Channels"])
        assertEquals("64 kbps", map["Bitrate"])
        assertFalse("Source URI" in map)
        assertFalse("Number" in map)

        val plain = RecordingMetadataFormatter.formatAsPlainText(fields)
        assertTrue(plain.contains("Sample rate: 48 kHz"))
        assertFalse(plain.contains("content://"))
    }
}

package com.recall.data

import android.content.Context
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.text.format.DateUtils
import java.text.DateFormat
import java.util.Date
import java.util.Locale

data class AudioTechnicalMetadata(
    val containerMime: String?,
    val codecMime: String?,
    val sampleRateHz: Int?,
    val channelCount: Int?,
    val bitrateBps: Int?,
    val durationMs: Long?,
)

data class MetadataField(val label: String, val value: String)

/**
 * Probes technical audio metadata (container MIME, codec, sample rate, channel count, bitrate,
 * duration) directly from a `content://` recording URI using Android's MediaExtractor and
 * MediaMetadataRetriever. Call off the main thread.
 */
object RecordingMetadataReader {

    fun read(context: Context, recording: Recording): AudioTechnicalMetadata {
        var containerMime: String? = recording.mimeType.takeIf { it.isNotBlank() && it != "audio/*" }
        var codecMime: String? = null
        var sampleRateHz: Int? = null
        var channelCount: Int? = null
        var bitrateBps: Int? = null
        var durationMs: Long? = recording.durationMs.takeIf { it > 0L }

        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, recording.contentUri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_MIMETYPE)
                ?.takeIf { it.isNotBlank() }
                ?.let { containerMime = it }
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_BITRATE)
                ?.toIntOrNull()
                ?.takeIf { it > 0 }
                ?.let { bitrateBps = it }
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_SAMPLERATE)
                ?.toIntOrNull()
                ?.takeIf { it > 0 }
                ?.let { sampleRateHz = it }
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull()
                ?.takeIf { it > 0L }
                ?.let { durationMs = it }
        } catch (_: Exception) {
        } finally {
            runCatching { retriever.release() }
        }

        val extractor = MediaExtractor()
        try {
            extractor.setDataSource(context, recording.contentUri, null)
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    codecMime = mime
                    if (fmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                        fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE).takeIf { it > 0 }?.let { sampleRateHz = it }
                    }
                    if (fmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                        fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).takeIf { it > 0 }?.let { channelCount = it }
                    }
                    if (bitrateBps == null && fmt.containsKey(MediaFormat.KEY_BIT_RATE)) {
                        fmt.getInteger(MediaFormat.KEY_BIT_RATE).takeIf { it > 0 }?.let { bitrateBps = it }
                    }
                    if (durationMs == null && fmt.containsKey(MediaFormat.KEY_DURATION)) {
                        (fmt.getLong(MediaFormat.KEY_DURATION) / 1000L).takeIf { it > 0L }?.let { durationMs = it }
                    }
                    break
                }
            }
        } catch (_: Exception) {
        } finally {
            runCatching { extractor.release() }
        }

        // Estimate average bitrate from file size + duration if the container omitted it (common in OGG/Opus).
        val effectiveDuration = durationMs ?: recording.durationMs
        if (bitrateBps == null && recording.sizeBytes > 0L && effectiveDuration > 0L) {
            bitrateBps = ((recording.sizeBytes * 8_000L) / effectiveDuration).toInt().takeIf { it > 0 }
        }

        return AudioTechnicalMetadata(
            containerMime = containerMime,
            codecMime = codecMime,
            sampleRateHz = sampleRateHz,
            channelCount = channelCount,
            bitrateBps = bitrateBps,
            durationMs = effectiveDuration.takeIf { it > 0L },
        )
    }
}

/** Pure-Kotlin formatter for displaying and copying concise recording metadata. */
object RecordingMetadataFormatter {

    fun formatExtension(fileName: String): String? =
        fileName.substringAfterLast('.', "")
            .uppercase(Locale.US)
            .takeIf { it.isNotBlank() && it != fileName.uppercase(Locale.US) }

    fun formatSizeShort(bytes: Long): String {
        if (bytes <= 0L) return "Unknown"
        val kb = 1024.0
        val mb = kb * 1024.0
        val gb = mb * 1024.0
        return when {
            bytes >= gb -> String.format(Locale.US, "%.2f GB", bytes / gb)
            bytes >= mb -> String.format(Locale.US, "%.2f MB", bytes / mb)
            bytes >= kb -> String.format(Locale.US, "%.1f KB", bytes / kb)
            else -> "$bytes B"
        }
    }

    fun formatExactBytes(bytes: Long): String? =
        if (bytes >= 1024L) "${String.format(Locale.US, "%,d", bytes)} bytes" else null

    fun formatBytes(bytes: Long): String {
        val short = formatSizeShort(bytes)
        val exact = formatExactBytes(bytes)
        return if (exact != null) "$short ($exact)" else short
    }

    fun formatCodecShort(codecMime: String?): String? = when (codecMime?.lowercase(Locale.US)) {
        null, "" -> null
        "audio/mp4a-latm" -> "AAC"
        "audio/opus" -> "Opus"
        "audio/vorbis" -> "Vorbis"
        "audio/3gpp" -> "AMR-NB"
        "audio/amr-wb" -> "AMR-WB"
        "audio/raw" -> "PCM"
        "audio/mpeg" -> "MP3"
        "audio/flac" -> "FLAC"
        else -> codecMime.removePrefix("audio/").uppercase(Locale.US)
    }

    fun formatCodec(codecMime: String?): String? = when (codecMime?.lowercase(Locale.US)) {
        null, "" -> null
        "audio/mp4a-latm" -> "AAC (mp4a-latm)"
        "audio/opus" -> "Opus"
        "audio/vorbis" -> "Vorbis"
        "audio/3gpp" -> "AMR-NB (3gpp)"
        "audio/amr-wb" -> "AMR-WB"
        "audio/raw" -> "PCM (raw)"
        "audio/mpeg" -> "MP3 (mpeg)"
        "audio/flac" -> "FLAC"
        else -> codecMime
    }

    fun formatFormatSummary(fileName: String, containerMime: String?, codecMime: String?): String {
        val ext = formatExtension(fileName)
        val codec = formatCodec(codecMime)
        val mime = containerMime?.takeIf { it.isNotBlank() && it != "audio/*" }
        return listOfNotNull(ext, codec, mime?.takeIf { it != codecMime })
            .distinct()
            .joinToString(" · ")
            .ifBlank { "Audio" }
    }

    fun formatSampleRate(hz: Int?): String? {
        if (hz == null || hz <= 0) return null
        return if (hz % 1000 == 0) "${hz / 1000} kHz" else String.format(Locale.US, "%.1f kHz", hz / 1000.0)
    }

    fun formatChannels(channels: Int?): String? = when (channels) {
        null -> null
        1 -> "Mono"
        2 -> "Stereo"
        else -> if (channels > 0) "${channels}ch" else null
    }

    fun formatBitrate(bps: Int?): String? {
        if (bps == null || bps <= 0) return null
        val kbps = (bps + 500) / 1000
        return if (kbps > 0) "$kbps kbps" else "$bps bps"
    }

    fun buildFields(
        recording: Recording,
        tech: AudioTechnicalMetadata?,
        dateFormatter: (Long) -> String = { DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.MEDIUM).format(Date(it)) },
        durationFormatter: (Long) -> String = { DateUtils.formatElapsedTime((it / 1000L).coerceAtLeast(0L)) },
    ): List<MetadataField> = buildList {
        add(MetadataField("File", recording.fileName))
        add(
            MetadataField(
                "Format",
                formatFormatSummary(
                    fileName = recording.fileName,
                    containerMime = tech?.containerMime ?: recording.mimeType,
                    codecMime = tech?.codecMime,
                ),
            )
        )
        add(MetadataField("Size", formatBytes(recording.sizeBytes)))
        val dur = tech?.durationMs ?: recording.durationMs.takeIf { it > 0L }
        if (dur != null) add(MetadataField("Duration", durationFormatter(dur)))
        formatSampleRate(tech?.sampleRateHz)?.let { add(MetadataField("Sample rate", it)) }
        formatChannels(tech?.channelCount)?.let { add(MetadataField("Channels", it)) }
        formatBitrate(tech?.bitrateBps)?.let { add(MetadataField("Bitrate", it)) }
        add(MetadataField("Recorded", dateFormatter(recording.startedAt)))
        if (recording.lastModified > 0L && kotlin.math.abs(recording.lastModified - recording.startedAt) > 60_000L) {
            add(MetadataField("Modified", dateFormatter(recording.lastModified)))
        }
    }

    fun formatAsPlainText(fields: List<MetadataField>): String =
        fields.joinToString("\n") { "${it.label}: ${it.value}" }
}

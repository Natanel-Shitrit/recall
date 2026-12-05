package com.recall.data

import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/** Metadata extracted heuristically from a GrapheneOS / AOSP native call recording filename. */
data class ParsedRecordingName(
    val startedAtMs: Long?,
    val number: String?,
    val contactHint: String?,
    val direction: Direction,
)

/**
 * Parses common native call recording filenames created by GrapheneOS / AOSP Dialer and Pixel
 * recorders inside `Recordings/CallRecordings`, such as:
 * - `20260315_143022_+15551234567.m4a`
 * - `2026-03-15_14-30-22_John_Doe.ogg`
 * - `Call recording +1 555-123-4567_260315_143022.m4a`
 * - `Call recording John Doe_20260315_143022.m4a`
 * - `call_2026-03-15_14-30-22_incoming_+972501234567.ogg`
 * - `+972501234567_20260315-143022.m4a`
 */
object FilenameParser {
    private val AUDIO_EXTENSIONS = setOf("m4a", "ogg", "opus", "wav", "mp3", "aac", "amr", "3gp", "flac")

    private val STAMP_PATTERNS: List<Pair<Regex, String>> = listOf(
        Regex("""(\d{4}-\d{2}-\d{2}[_ T-]\d{2}-\d{2}-\d{2})""") to "yyyy-MM-dd_HH-mm-ss",
        Regex("""(\d{4}\d{2}\d{2}[_ T-]\d{2}\d{2}\d{2})""") to "yyyyMMdd_HHmmss",
        Regex("""(\d{2}\d{2}\d{2}[_ T-]\d{2}\d{2}\d{2})""") to "yyMMdd_HHmmss",
    )

    private val DIRECTION_IN = Regex("""(?i)(?:^|[\s_-])(in|incoming)(?:$|[\s_-])""")
    private val DIRECTION_OUT = Regex("""(?i)(?:^|[\s_-])(out|outgoing)(?:$|[\s_-])""")
    private val LEADING_PREFIX = Regex(
        """(?i)^(?:call[\s_-]*recording|call[\s_-]*record|voice[\s_-]*recording|voice[\s_-]*record|recording|record|call)[\s_-]*"""
    )
    private val PLACEHOLDER_HINTS = setOf(
        "record",
        "recording",
        "call",
        "call record",
        "callrecord",
        "call recording",
        "callrecording",
        "voice record",
        "voice recording",
        "unknown",
    )
    private val PHONE_CANDIDATE = Regex("""(\+?\d[\d\s\-()]{5,}\d)""")
    private val MULTI_SPACE = Regex("""\s+""")
    private val PHONE_STRIP = Regex("""[\s\-()]""")

    private val formatters = ThreadLocal.withInitial {
        HashMap<String, SimpleDateFormat>(4)
    }

    private fun getFormatter(pattern: String, timeZone: TimeZone): SimpleDateFormat {
        val map = formatters.get()!!
        val sdf = map.getOrPut(pattern) {
            SimpleDateFormat(pattern, Locale.US).apply { isLenient = false }
        }
        if (sdf.timeZone != timeZone) {
            sdf.timeZone = timeZone
        }
        return sdf
    }

    fun isAudioFile(fileName: String, mimeType: String? = null): Boolean {
        if (mimeType != null && mimeType.startsWith("audio/", ignoreCase = true)) return true
        val ext = fileName.substringAfterLast('.', "").lowercase(Locale.US)
        return ext in AUDIO_EXTENSIONS
    }

    fun parse(fileName: String, timeZone: TimeZone = TimeZone.getDefault()): ParsedRecordingName {
        val stem = fileName.substringBeforeLast('.')
        var working = stem

        val direction = when {
            DIRECTION_IN.containsMatchIn(working) -> {
                working = DIRECTION_IN.replace(working, " ")
                Direction.INCOMING
            }
            DIRECTION_OUT.containsMatchIn(working) -> {
                working = DIRECTION_OUT.replace(working, " ")
                Direction.OUTGOING
            }
            else -> Direction.UNKNOWN
        }

        var startedAtMs: Long? = null
        for ((regex, pattern) in STAMP_PATTERNS) {
            val match = regex.find(working)
            if (match != null) {
                val raw = match.groupValues[1]
                val normalized = normalizeStamp(raw, pattern)
                val parsed = runCatching {
                    getFormatter(pattern, timeZone).parse(normalized)?.time
                }.getOrNull()
                if (parsed != null) {
                    startedAtMs = parsed
                    working = working.removeRange(match.range)
                    break
                }
            }
        }

        working = LEADING_PREFIX.replace(working.trim(' ', '_', '-'), "")
        working = MULTI_SPACE.replace(working.replace('_', ' '), " ").trim(' ', '-', '_')

        val phoneMatch = PHONE_CANDIDATE.find(working)
        val number = phoneMatch?.groupValues?.get(1)
            ?.let { PHONE_STRIP.replace(it, "") }
            ?.takeIf { digitsCount(it) >= 7 }

        val withoutPhone = if (phoneMatch != null && number != null) {
            working.removeRange(phoneMatch.range).trim(' ', '-', '_')
        } else {
            working
        }

        val contactHint = withoutPhone
            .takeIf { it.isNotBlank() && it.any(Char::isLetter) && it.lowercase(Locale.US) !in PLACEHOLDER_HINTS }
            ?.take(80)

        return ParsedRecordingName(
            startedAtMs = startedAtMs,
            number = number,
            contactHint = contactHint,
            direction = direction,
        )
    }

    private fun normalizeStamp(raw: String, pattern: String): String {
        val digits = raw.filter(Char::isDigit)
        return when (pattern) {
            "yyyy-MM-dd_HH-mm-ss" ->
                "${digits.substring(0, 4)}-${digits.substring(4, 6)}-${digits.substring(6, 8)}_" +
                    "${digits.substring(8, 10)}-${digits.substring(10, 12)}-${digits.substring(12, 14)}"
            "yyyyMMdd_HHmmss" -> "${digits.substring(0, 8)}_${digits.substring(8, 14)}"
            "yyMMdd_HHmmss" -> "${digits.substring(0, 6)}_${digits.substring(6, 12)}"
            else -> raw
        }
    }

    private fun digitsCount(s: String): Int = s.count(Char::isDigit)
}

package com.recall.ai

import androidx.compose.runtime.Immutable
import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.TranscriptSegment
import java.text.DateFormat
import java.util.Date
import java.util.Locale
import java.util.regex.Pattern

enum class ExportFormat(val extension: String, val isMarkdown: Boolean) {
    MARKDOWN("md", true),
    PLAIN_TEXT("txt", false),
}

@Immutable
data class CorrectionRule(
    val id: Long = 0L,
    val heard: String,
    val written: String,
    val createdAt: Long = 0L,
) {
    val heardKey: String get() = CommonCorrectionsEngine.keyOf(heard)
}

/**
 * Whole-word / whole-phrase case-insensitive replacement engine for Hebrew & English transcripts.
 * Longest phrase matches first in a single non-overlapping pass so rules never cascade into loops.
 */
object CommonCorrectionsEngine {
    private val whitespace = Regex("""\s+""")

    fun normalize(text: String): String = text.trim().replace(whitespace, " ")

    fun keyOf(heard: String): String = normalize(heard).lowercase(Locale.ROOT)

    fun apply(text: String, rules: List<CorrectionRule>): String {
        if (text.isBlank() || rules.isEmpty()) return text
        val valid = rules
            .mapNotNull { r ->
                val h = normalize(r.heard)
                val w = normalize(r.written)
                if (h.isEmpty() || w.isEmpty() || h.equals(w, ignoreCase = true)) null else h to w
            }
            .sortedByDescending { it.first.length }
        if (valid.isEmpty()) return text

        val pattern = valid.joinToString("|") { (h, _) ->
            val escaped = h.split(' ').joinToString("""\s+""") { Regex.escape(it) }
            """(?<![\p{L}\p{N}])$escaped(?![\p{L}\p{N}])"""
        }
        val regex = Pattern.compile(pattern, Pattern.CASE_INSENSITIVE or Pattern.UNICODE_CASE).toRegex()
        val map = LinkedHashMap<String, String>(valid.size)
        for ((h, w) in valid) map[keyOf(h)] = w
        return regex.replace(text) { match ->
            map[keyOf(match.value)] ?: match.value
        }
    }

    fun applyToSegments(
        segments: List<TranscriptSegment>,
        rules: List<CorrectionRule>,
    ): List<TranscriptSegment> {
        if (segments.isEmpty() || rules.isEmpty()) return segments
        return segments.map { seg ->
            val updated = apply(seg.text, rules)
            if (updated == seg.text) seg else seg.copy(text = updated)
        }
    }
}

/**
 * Pure-Kotlin inline transcript editing helpers (edit text, reassign speaker, split turn at word,
 * and merge two speakers via "Same person as...").
 */
object TranscriptEditOps {
    private val multiSpace = Regex("""\s+""")

    fun wordsOf(text: String): List<String> =
        text.trim().split(multiSpace).filter { it.isNotEmpty() }

    /** Replaces the text of segments at [segmentIndices] with a single combined segment holding [newText]. */
    fun editTurnText(
        segments: List<TranscriptSegment>,
        segmentIndices: List<Int>,
        newText: String,
    ): List<TranscriptSegment> {
        val clean = newText.trim().replace(multiSpace, " ")
        if (clean.isEmpty() || segmentIndices.isEmpty()) return segments
        val valid = segmentIndices.filter { it in segments.indices }.sorted()
        if (valid.isEmpty()) return segments
        val firstIdx = valid.first()
        val lastIdx = valid.last()
        val first = segments[firstIdx]
        val last = segments[lastIdx]
        val mergedOverlap = valid.flatMap { segments[it].overlapSpeakers }.distinct().filter { it != first.speaker }
        val replacement = first.copy(
            text = clean,
            endMs = maxOf(first.startMs, last.endMs),
            overlapSpeakers = mergedOverlap,
        )
        val out = ArrayList<TranscriptSegment>(segments.size - valid.size + 1)
        for (i in segments.indices) {
            if (i == firstIdx) {
                out += replacement
            } else if (i !in valid) {
                out += segments[i]
            }
        }
        return out
    }

    /** Reassigns every segment in [segmentIndices] to [newSpeaker]. */
    fun reassignTurnSpeaker(
        segments: List<TranscriptSegment>,
        segmentIndices: List<Int>,
        newSpeaker: Int,
    ): List<TranscriptSegment> {
        val targetSet = segmentIndices.toHashSet()
        if (targetSet.isEmpty()) return segments
        return segments.mapIndexed { idx, seg ->
            if (idx in targetSet) {
                seg.copy(
                    speaker = newSpeaker,
                    overlapSpeakers = seg.overlapSpeakers.filter { it != newSpeaker },
                )
            } else {
                seg
            }
        }
    }

    /**
     * Splits the turn spanning [segmentIndices] right before word [splitWordIndex] (1-based within the
     * turn's combined word list), assigning the first part to [beforeSpeaker] and the second part to
     * [afterSpeaker], interpolating the split timestamp cleanly from segment timings.
     */
    fun splitTurnAtWord(
        segments: List<TranscriptSegment>,
        segmentIndices: List<Int>,
        splitWordIndex: Int,
        beforeSpeaker: Int,
        afterSpeaker: Int,
    ): List<TranscriptSegment> {
        val valid = segmentIndices.filter { it in segments.indices }.sorted()
        if (valid.isEmpty()) return segments
        val combinedText = valid.joinToString(" ") { segments[it].text.trim() }.trim()
        val words = wordsOf(combinedText)
        if (splitWordIndex !in 1 until words.size) return segments

        val firstSeg = segments[valid.first()]
        val lastSeg = segments[valid.last()]
        val startMs = firstSeg.startMs
        val endMs = maxOf(startMs, lastSeg.endMs)

        // Compute split timestamp using fine-grained segment boundaries when available, else char proportion.
        var wordCursor = 0
        var cutMs = startMs + ((endMs - startMs) * splitWordIndex) / words.size
        for (idx in valid) {
            val seg = segments[idx]
            val segWords = wordsOf(seg.text)
            if (splitWordIndex == wordCursor) {
                cutMs = seg.startMs
                break
            }
            if (splitWordIndex < wordCursor + segWords.size) {
                val localIdx = splitWordIndex - wordCursor
                val frac = localIdx.toDouble() / segWords.size.coerceAtLeast(1).toDouble()
                cutMs = (seg.startMs + ((seg.endMs - seg.startMs) * frac).toLong()).coerceIn(startMs, endMs)
                break
            }
            wordCursor += segWords.size
        }
        val headText = words.subList(0, splitWordIndex).joinToString(" ")
        val tailText = words.subList(splitWordIndex, words.size).joinToString(" ")
        val head = TranscriptSegment(text = headText, startMs = startMs, endMs = cutMs, speaker = beforeSpeaker)
        val tail = TranscriptSegment(text = tailText, startMs = cutMs, endMs = endMs, speaker = afterSpeaker)

        val validSet = valid.toHashSet()
        val out = ArrayList<TranscriptSegment>(segments.size - valid.size + 2)
        for (i in segments.indices) {
            if (i == valid.first()) {
                out += head
                out += tail
            } else if (i !in validSet) {
                out += segments[i]
            }
        }
        return out
    }

    /** Merges all occurrences of [fromSpeaker] into [intoSpeaker] ("Same person as..."). */
    fun mergeSpeakers(
        segments: List<TranscriptSegment>,
        fromSpeaker: Int,
        intoSpeaker: Int,
    ): List<TranscriptSegment> {
        if (fromSpeaker == intoSpeaker) return segments
        return segments.map { seg ->
            val newSpeaker = if (seg.speaker == fromSpeaker) intoSpeaker else seg.speaker
            val newOverlap = seg.overlapSpeakers
                .map { if (it == fromSpeaker) intoSpeaker else it }
                .distinct()
                .filter { it != newSpeaker }
            seg.copy(speaker = newSpeaker, overlapSpeakers = newOverlap)
        }
    }

    fun rebuildFullText(segments: List<TranscriptSegment>): String =
        segments.joinToString(" ") { it.text.trim() }.replace(multiSpace, " ").trim()
}

/**
 * Formats a call recording's metadata, AI topic/summary/key points, and timestamped speaker
 * transcript as clean Markdown (`.md`) or plain text (`.txt`) for sharing or saving.
 */
object TranscriptExporter {
    fun speakerLabel(
        speaker: Int?,
        ownerSpeaker: Int?,
        customNames: Map<Int, String>,
        callerName: String?,
        distinctSpeakers: Set<Int>,
    ): String {
        if (speaker == null) return ""
        customNames[speaker]?.takeIf { it.isNotBlank() }?.let { return it }
        if (ownerSpeaker != null && speaker == ownerSpeaker) return "You"
        // In a 2-speaker call where the user is identified, auto-label the other speaker with the caller's name.
        if (ownerSpeaker != null && !callerName.isNullOrBlank() && distinctSpeakers.size == 2 && speaker != ownerSpeaker) {
            return callerName
        }
        return "Speaker ${speaker + 1}"
    }

    fun format(
        recording: Recording,
        customNames: Map<Int, String> = emptyMap(),
        markdown: Boolean = true,
        dateFormat: DateFormat = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT, Locale.getDefault()),
    ): String {
        val sb = StringBuilder()
        val directionLabel = when (recording.direction) {
            Direction.INCOMING -> "Incoming call"
            Direction.OUTGOING -> "Outgoing call"
            Direction.UNKNOWN -> "Call"
        }
        val dateStr = dateFormat.format(Date(recording.startedAt))
        val durStr = formatClock(recording.durationMs)
        val headerTitle = recording.title

        if (markdown) {
            sb.append("# ").append(headerTitle).append('\n')
            if (!recording.topic.isNullOrBlank()) {
                sb.append("**").append(recording.topic.trim()).append("**\n")
            }
            sb.append("_").append(directionLabel).append(" · ").append(dateStr)
            if (recording.durationMs > 0L) sb.append(" · ").append(durStr)
            sb.append("_\n\n")
        } else {
            sb.append(headerTitle).append('\n')
            if (!recording.topic.isNullOrBlank()) {
                sb.append(recording.topic.trim()).append('\n')
            }
            sb.append(directionLabel).append(" · ").append(dateStr)
            if (recording.durationMs > 0L) sb.append(" · ").append(durStr)
            sb.append("\n\n")
        }

        if (!recording.summary.isNullOrBlank()) {
            sb.append(if (markdown) "## Summary\n" else "SUMMARY\n")
            sb.append(recording.summary.trim()).append("\n\n")
        }

        if (recording.keyPoints.isNotEmpty()) {
            sb.append(if (markdown) "## Key Points\n" else "KEY POINTS\n")
            for (pt in recording.keyPoints) {
                sb.append("- ").append(pt.trim()).append('\n')
            }
            sb.append('\n')
        }

        if (recording.segments.isNotEmpty()) {
            sb.append(if (markdown) "## Transcript\n" else "TRANSCRIPT\n")
            val distinctSpeakers = recording.segments.mapNotNull { it.speaker }.toSet()
            val callerName = recording.name?.takeIf { it.isNotBlank() }
            // Merge consecutive segments by the same speaker into readable turns.
            var i = 0
            while (i < recording.segments.size) {
                val first = recording.segments[i]
                val sp = first.speaker
                val texts = ArrayList<String>()
                texts += first.text.trim()
                var j = i + 1
                while (j < recording.segments.size && recording.segments[j].speaker == sp && sp != null) {
                    texts += recording.segments[j].text.trim()
                    j++
                }
                val ts = formatClock(first.startMs)
                val label = speakerLabel(sp, recording.ownerSpeaker, customNames, callerName, distinctSpeakers)
                val body = texts.joinToString(" ")
                if (markdown) {
                    if (label.isNotEmpty()) sb.append("**[").append(ts).append("] ").append(label).append(":** ").append(body).append("\n\n")
                    else sb.append("`[").append(ts).append("]` ").append(body).append("\n\n")
                } else {
                    if (label.isNotEmpty()) sb.append("[").append(ts).append("] ").append(label).append(": ").append(body).append('\n')
                    else sb.append("[").append(ts).append("] ").append(body).append('\n')
                }
                i = j
            }
        } else if (!recording.transcript.isNullOrBlank()) {
            sb.append(if (markdown) "## Transcript\n" else "TRANSCRIPT\n")
            sb.append(recording.transcript.trim()).append('\n')
        }

        return sb.toString().trimEnd() + "\n"
    }

    fun formatClock(ms: Long): String {
        val total = (ms / 1000L).coerceAtLeast(0L)
        val h = total / 3600L
        val m = (total % 3600L) / 60L
        val s = total % 60L
        return if (h > 0L) "%d:%02d:%02d".format(h, m, s) else "%02d:%02d".format(m, s)
    }
}

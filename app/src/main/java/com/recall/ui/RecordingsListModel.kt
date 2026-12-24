package com.recall.ui

import androidx.compose.runtime.Immutable
import com.recall.data.AiStatus
import com.recall.data.Direction
import com.recall.data.Recording
import java.text.DateFormat
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.TimeZone

enum class DirectionFilter(val label: String) {
    ALL("All"),
    TRANSCRIBED("Transcribed"),
    STARRED("Starred"),
    INCOMING("Incoming"),
    OUTGOING("Outgoing"),
}

@Immutable
data class ContactFilter(
    val displayName: String,
    val number: String?,
) {
    fun matches(recording: Recording): Boolean {
        if (!number.isNullOrBlank() && !recording.number.isNullOrBlank()) {
            val a = number.filter { it.isDigit() }
            val b = recording.number.filter { it.isDigit() }
            if (a.length >= 6 && b.length >= 6 && (a.endsWith(b.takeLast(7)) || b.endsWith(a.takeLast(7)))) {
                return true
            }
        }
        return recording.title.equals(displayName, ignoreCase = true)
    }
}

@Immutable
data class RecordingDisplayItem(
    val recording: Recording,
    val title: String,
    val subtitleText: String,
    val durationText: String,
    val initials: String?,
    val dayStartMs: Long,
    val monthLabel: String,
    val hasTranscript: Boolean,
    val previewLine: String?,
    val searchTitleLower: String,
    val searchTopicLower: String?,
    val searchNumber: String?,
)

@Immutable
sealed interface RecordingsListEntry {
    @Immutable
    data class DayHeader(
        val dayMs: Long,
        val label: String,
        val countLabel: String,
        val monthLabel: String,
    ) : RecordingsListEntry

    @Immutable
    data class CallItem(
        val item: RecordingDisplayItem,
        val isFirstInGroup: Boolean,
        val isLastInGroup: Boolean,
    ) : RecordingsListEntry
}

@Immutable
data class RecordingsSummaryStats(
    val totalCount: Int = 0,
    val transcribedCount: Int = 0,
    val starredCount: Int = 0,
    val incomingCount: Int = 0,
    val outgoingCount: Int = 0,
    val totalDurationMs: Long = 0L,
    val headerSubtitle: String? = null,
) {
    val hasFilterChips: Boolean
        get() = transcribedCount > 0 || starredCount > 0 || incomingCount > 0 || outgoingCount > 0
}

/**
 * Precomputes display strings, day buckets, and flat [LazyColumn] entries in a single O(N) pass
 * using reused `Calendar` / `Date` / `DateFormat` instances so individual list rows do ZERO
 * date formatting, regex work, or calendar allocations during scrolling.
 */
object RecordingsListBuilder {

    fun buildDisplayItems(
        recordings: List<Recording>,
        timeFormat: DateFormat,
        timeZone: TimeZone = TimeZone.getDefault(),
        locale: Locale = Locale.getDefault(),
    ): Pair<List<RecordingDisplayItem>, RecordingsSummaryStats> {
        if (recordings.isEmpty()) return emptyList<RecordingDisplayItem>() to RecordingsSummaryStats()

        val cal = Calendar.getInstance(timeZone, locale)
        val monthFmt = SimpleDateFormat("MMM yyyy", locale).apply { this.timeZone = timeZone }
        val reusableDate = Date(0L)
        val items = ArrayList<RecordingDisplayItem>(recordings.size)

        var transcribed = 0
        var starred = 0
        var incoming = 0
        var outgoing = 0
        var totalDuration = 0L

        for (rec in recordings) {
            val hasTranscript = !rec.transcript.isNullOrBlank() || rec.aiStatus == AiStatus.DONE
            if (hasTranscript) transcribed++
            if (rec.starred) starred++
            when (rec.direction) {
                Direction.INCOMING -> incoming++
                Direction.OUTGOING -> outgoing++
                Direction.UNKNOWN -> Unit
            }
            if (rec.durationMs > 0L) totalDuration += rec.durationMs

            reusableDate.time = rec.startedAt
            val timeStr = timeFormat.format(reusableDate)
            val monthStr = monthFmt.format(reusableDate)
            val numberShown = rec.number?.takeIf { !rec.name.isNullOrBlank() }
            val subtitle = if (numberShown != null) "$timeStr  ·  $numberShown" else timeStr
            val title = rec.title
            val durationStr = if (rec.durationMs > 0L) formatDurationFast(rec.durationMs) else "—"
            val dayMs = startOfDayWith(cal, rec.startedAt)
            val preview = rec.topic?.takeIf { it.isNotBlank() }
                ?: rec.summary?.takeIf { it.isNotBlank() }?.lineSequence()?.firstOrNull()?.take(90)
                ?: rec.transcript?.takeIf { it.isNotBlank() }?.lineSequence()?.firstOrNull()?.take(90)

            items += RecordingDisplayItem(
                recording = rec,
                title = title,
                subtitleText = subtitle,
                durationText = durationStr,
                initials = extractInitialsFast(rec.name),
                dayStartMs = dayMs,
                monthLabel = monthStr,
                hasTranscript = hasTranscript,
                previewLine = preview,
                searchTitleLower = title.lowercase(locale),
                searchTopicLower = rec.topic?.lowercase(locale),
                searchNumber = rec.number,
            )
        }

        val stats = RecordingsSummaryStats(
            totalCount = recordings.size,
            transcribedCount = transcribed,
            starredCount = starred,
            incomingCount = incoming,
            outgoingCount = outgoing,
            totalDurationMs = totalDuration,
            headerSubtitle = buildHeaderSubtitle(recordings.size, totalDuration, transcribed),
        )
        return items to stats
    }

    /**
     * Filters [displayItems] and emits a flat list of [RecordingsListEntry] (day headers + calls)
     * in O(N) time without allocating intermediate maps or `Calendar` instances per row.
     */
    fun buildEntries(
        displayItems: List<RecordingDisplayItem>,
        query: String,
        directionFilter: DirectionFilter,
        nowMs: Long = System.currentTimeMillis(),
        timeZone: TimeZone = TimeZone.getDefault(),
        locale: Locale = Locale.getDefault(),
        contactFilter: ContactFilter? = null,
    ): List<RecordingsListEntry> {
        if (displayItems.isEmpty()) return emptyList()

        val q = query.trim().lowercase(locale)
        val hasQuery = q.isNotEmpty()
        val filtered = if (!hasQuery && directionFilter == DirectionFilter.ALL && contactFilter == null) {
            displayItems
        } else {
            val out = ArrayList<RecordingDisplayItem>(displayItems.size)
            for (item in displayItems) {
                if (contactFilter != null && !contactFilter.matches(item.recording)) continue
                val filterMatch = when (directionFilter) {
                    DirectionFilter.ALL -> true
                    DirectionFilter.TRANSCRIBED -> item.hasTranscript
                    DirectionFilter.STARRED -> item.recording.starred
                    DirectionFilter.INCOMING -> item.recording.direction == Direction.INCOMING
                    DirectionFilter.OUTGOING -> item.recording.direction == Direction.OUTGOING
                }
                if (!filterMatch) continue
                if (hasQuery) {
                    val match = item.searchTitleLower.contains(q) ||
                        (item.searchTopicLower != null && item.searchTopicLower.contains(q)) ||
                        (item.searchNumber != null && item.searchNumber.contains(q, ignoreCase = true))
                    if (!match) continue
                }
                out += item
            }
            out
        }

        if (filtered.isEmpty()) return emptyList()

        val cal = Calendar.getInstance(timeZone, locale)
        val todayStartMs = startOfDayWith(cal, nowMs)
        cal.timeInMillis = todayStartMs
        val currentYear = cal.get(Calendar.YEAR)
        cal.add(Calendar.DAY_OF_YEAR, -1)
        val yesterdayStartMs = cal.timeInMillis

        val sameYearFmt = SimpleDateFormat("EEE, MMM d", locale).apply { this.timeZone = timeZone }
        val otherYearFmt = SimpleDateFormat("EEE, MMM d, yyyy", locale).apply { this.timeZone = timeZone }
        val reusableDate = Date(0L)

        val groups = LinkedHashMap<Long, ArrayList<RecordingDisplayItem>>()
        for (item in filtered) {
            groups.getOrPut(item.dayStartMs) { ArrayList() }.add(item)
        }

        val entries = ArrayList<RecordingsListEntry>(filtered.size + groups.size)
        for ((dayMs, list) in groups) {
            val dayLabel = when (dayMs) {
                todayStartMs -> "Today"
                yesterdayStartMs -> "Yesterday"
                else -> {
                    cal.timeInMillis = dayMs
                    reusableDate.time = dayMs
                    if (cal.get(Calendar.YEAR) == currentYear) {
                        sameYearFmt.format(reusableDate)
                    } else {
                        otherYearFmt.format(reusableDate)
                    }
                }
            }
            entries += RecordingsListEntry.DayHeader(
                dayMs = dayMs,
                label = dayLabel,
                countLabel = if (list.size == 1) "1 call" else "${list.size} calls",
                monthLabel = list.first().monthLabel,
            )
            val lastIdx = list.lastIndex
            for (idx in 0..lastIdx) {
                entries += RecordingsListEntry.CallItem(
                    item = list[idx],
                    isFirstInGroup = idx == 0,
                    isLastInGroup = idx == lastIdx,
                )
            }
        }
        return entries
    }

    /** Zero-Formatter fast `m:ss` / `h:mm:ss` elapsed time formatter. */
    fun formatDurationFast(ms: Long): String {
        val totalSec = (ms / 1000L).coerceAtLeast(0L)
        val hours = totalSec / 3600L
        val minutes = (totalSec % 3600L) / 60L
        val seconds = totalSec % 60L
        return if (hours > 0L) {
            buildString(8) {
                append(hours).append(':')
                if (minutes < 10L) append('0')
                append(minutes).append(':')
                if (seconds < 10L) append('0')
                append(seconds)
            }
        } else {
            buildString(5) {
                append(minutes).append(':')
                if (seconds < 10L) append('0')
                append(seconds)
            }
        }
    }

    /** Zero-Regex fast initials extractor for contact display names. */
    fun extractInitialsFast(name: String?): String? {
        if (name.isNullOrBlank()) return null
        var first = '\u0000'
        var second = '\u0000'
        var inWord = false
        for (idx in name.indices) {
            val ch = name[idx]
            if (ch.isWhitespace()) {
                inWord = false
            } else if (!inWord) {
                inWord = true
                if (ch.isLetterOrDigit()) {
                    if (first == '\u0000') {
                        first = ch.uppercaseChar()
                    } else {
                        second = ch.uppercaseChar()
                        break
                    }
                }
            }
        }
        return when {
            first == '\u0000' -> null
            second == '\u0000' -> first.toString()
            else -> "$first$second"
        }
    }

    fun buildHeaderSubtitle(count: Int, totalDurationMs: Long, transcribedCount: Int = 0): String {
        val countText = if (count == 1) "1 call" else "$count calls"
        val totalMinutes = (totalDurationMs / 60_000L).toInt()
        val durationText = when {
            totalDurationMs <= 0L -> null
            totalMinutes < 1 -> "${(totalDurationMs / 1000L).coerceAtLeast(1L)}s"
            totalMinutes < 60 -> "${totalMinutes}m"
            else -> "${totalMinutes / 60}h ${totalMinutes % 60}m"
        }
        val parts = ArrayList<String>(3)
        parts += countText
        if (transcribedCount > 0) parts += "$transcribedCount transcribed"
        if (durationText != null) parts += durationText
        return parts.joinToString(" · ")
    }

    private fun startOfDayWith(cal: Calendar, timeMs: Long): Long {
        cal.timeInMillis = timeMs
        cal.set(Calendar.HOUR_OF_DAY, 0)
        cal.set(Calendar.MINUTE, 0)
        cal.set(Calendar.SECOND, 0)
        cal.set(Calendar.MILLISECOND, 0)
        return cal.timeInMillis
    }
}

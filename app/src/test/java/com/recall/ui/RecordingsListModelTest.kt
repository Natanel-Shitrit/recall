package com.recall.ui

import com.recall.data.Direction
import com.recall.data.Recording
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

class RecordingsListModelTest {

    private val utc = TimeZone.getTimeZone("UTC")
    private val timeFmt = SimpleDateFormat("HH:mm", Locale.US).apply { timeZone = utc }

    private fun rec(
        id: Long,
        startedAt: Long,
        durationMs: Long = 65_000L,
        direction: Direction = Direction.INCOMING,
        name: String? = "Maya Cohen",
        number: String? = "+15550100",
        starred: Boolean = false,
    ) = Recording(
        id = id,
        uri = "content://test/$id",
        fileName = "call_$id.ogg",
        mimeType = "audio/ogg",
        startedAt = startedAt,
        durationMs = durationMs,
        direction = direction,
        number = number,
        name = name,
        sizeBytes = 100_000L,
        lastModified = startedAt,
        starred = starred,
    )

    @Test
    fun formatDurationFast_handlesSecondsMinutesHours() {
        assertEquals("0:00", RecordingsListBuilder.formatDurationFast(0L))
        assertEquals("0:09", RecordingsListBuilder.formatDurationFast(9_000L))
        assertEquals("4:24", RecordingsListBuilder.formatDurationFast(264_000L))
        assertEquals("1:05:03", RecordingsListBuilder.formatDurationFast(3_903_000L))
    }

    @Test
    fun extractInitialsFast_handlesSingleMultiAndBlank() {
        assertEquals("MC", RecordingsListBuilder.extractInitialsFast("Maya Cohen"))
        assertEquals("A", RecordingsListBuilder.extractInitialsFast("Alex"))
        assertEquals("JD", RecordingsListBuilder.extractInitialsFast("  jane   doe  smith "))
        assertNull(RecordingsListBuilder.extractInitialsFast("   "))
        assertNull(RecordingsListBuilder.extractInitialsFast(null))
    }

    @Test
    fun buildEntries_groupsByDayWithUniqueHeadersAndMarksFirstLast() {
        val dayMs = 86_400_000L
        val now = 1_765_000_000_000L // arbitrary UTC timestamp
        val list = listOf(
            rec(1, now - 1_000L, direction = Direction.INCOMING),
            rec(2, now - 2_000L, direction = Direction.OUTGOING),
            rec(3, now - dayMs - 1_000L, direction = Direction.INCOMING),
        )
        val (displayItems, stats) = RecordingsListBuilder.buildDisplayItems(list, timeFmt, utc, Locale.US)
        assertEquals(3, stats.totalCount)
        assertEquals(2, stats.incomingCount)
        assertEquals(1, stats.outgoingCount)

        val entries = RecordingsListBuilder.buildEntries(displayItems, "", DirectionFilter.ALL, now, utc, Locale.US)
        val headers = entries.filterIsInstance<RecordingsListEntry.DayHeader>()
        assertEquals(2, headers.size)
        assertEquals("Today", headers[0].label)
        assertEquals("2 calls", headers[0].countLabel)
        assertEquals("Yesterday", headers[1].label)
        assertEquals("1 call", headers[1].countLabel)

        val calls = entries.filterIsInstance<RecordingsListEntry.CallItem>()
        assertTrue(calls[0].isFirstInGroup && !calls[0].isLastInGroup)
        assertTrue(!calls[1].isFirstInGroup && calls[1].isLastInGroup)
        assertTrue(calls[2].isFirstInGroup && calls[2].isLastInGroup)
    }

    @Test
    fun buildEntries_handlesTwoThousandCallsQuicklyAndFiltersAccurately() {
        val now = 1_765_000_000_000L
        val largeList = (0 until 2_000).map { i ->
            rec(
                id = i.toLong() + 1L,
                startedAt = now - i * 1_800_000L, // every 30 min across ~41 days
                durationMs = ((i % 600) + 10) * 1_000L,
                direction = if (i % 2 == 0) Direction.INCOMING else Direction.OUTGOING,
                name = if (i % 50 == 0) "Target Contact $i" else "Caller $i",
                number = "+1555${10000 + i}",
            )
        }
        val (displayItems, stats) = RecordingsListBuilder.buildDisplayItems(largeList, timeFmt, utc, Locale.US)
        assertEquals(2_000, stats.totalCount)
        assertEquals(1_000, stats.incomingCount)
        assertEquals(1_000, stats.outgoingCount)

        val allEntries = RecordingsListBuilder.buildEntries(displayItems, "", DirectionFilter.ALL, now, utc, Locale.US)
        val headerDayKeys = allEntries.filterIsInstance<RecordingsListEntry.DayHeader>().map { it.dayMs }
        assertEquals(headerDayKeys.size, headerDayKeys.toSet().size)
        assertEquals(2_000, allEntries.filterIsInstance<RecordingsListEntry.CallItem>().size)

        val filtered = RecordingsListBuilder.buildEntries(
            displayItems,
            query = "target contact",
            directionFilter = DirectionFilter.INCOMING,
            nowMs = now,
            timeZone = utc,
            locale = Locale.US,
        )
        assertEquals(40, filtered.filterIsInstance<RecordingsListEntry.CallItem>().size)
    }

    @Test
    fun buildEntries_filtersStarredCalls() {
        val now = 1_765_000_000_000L
        val list = listOf(
            rec(1, now - 1_000L, starred = true),
            rec(2, now - 2_000L, starred = false),
            rec(3, now - 3_000L, starred = true),
        )
        val (displayItems, stats) = RecordingsListBuilder.buildDisplayItems(list, timeFmt, utc, Locale.US)
        assertEquals(2, stats.starredCount)
        assertTrue(stats.hasFilterChips)

        val starredEntries = RecordingsListBuilder.buildEntries(
            displayItems,
            query = "",
            directionFilter = DirectionFilter.STARRED,
            nowMs = now,
            timeZone = utc,
            locale = Locale.US,
        )
        val calls = starredEntries.filterIsInstance<RecordingsListEntry.CallItem>()
        assertEquals(listOf(1L, 3L), calls.map { it.item.recording.id })
    }

    @Test
    fun buildEntries_filtersTranscribedAndContactFilter() {
        val now = 1_765_000_000_000L
        val list = listOf(
            rec(1, now - 1_000L, name = "Maya Cohen", number = "+972501112233").copy(
                transcript = "שלום",
                topic = "תיאום פגישה",
            ),
            rec(2, now - 2_000L, name = "Maya Cohen", number = "+972501112233"),
            rec(3, now - 3_000L, name = "Dan Levi", number = "+972529998877").copy(transcript = "Hello"),
        )
        val (displayItems, stats) = RecordingsListBuilder.buildDisplayItems(list, timeFmt, utc, Locale.US)
        assertEquals(2, stats.transcribedCount)
        assertEquals("תיאום פגישה", displayItems[0].previewLine)

        val transcribedOnly = RecordingsListBuilder.buildEntries(
            displayItems = displayItems,
            query = "",
            directionFilter = DirectionFilter.TRANSCRIBED,
            nowMs = now,
            timeZone = utc,
            locale = Locale.US,
        ).filterIsInstance<RecordingsListEntry.CallItem>()
        assertEquals(listOf(1L, 3L), transcribedOnly.map { it.item.recording.id })

        val mayaOnly = RecordingsListBuilder.buildEntries(
            displayItems = displayItems,
            query = "",
            directionFilter = DirectionFilter.ALL,
            nowMs = now,
            timeZone = utc,
            locale = Locale.US,
            contactFilter = ContactFilter("Maya Cohen", "050-111-2233"),
        ).filterIsInstance<RecordingsListEntry.CallItem>()
        assertEquals(listOf(1L, 2L), mayaOnly.map { it.item.recording.id })
    }
}

package com.recall.service

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.CallLog
import android.provider.ContactsContract
import com.recall.data.Direction
import kotlin.math.abs

data class CallInfo(val direction: Direction, val number: String?, val name: String?)

/**
 * Enriches native GrapheneOS call recordings by matching timestamps against the system call log
 * and resolving phone numbers to contact display names. All permissions are optional.
 *
 * Supports a batched [BatchResolver] for scanning large folders in O(1) CallLog IPCs + cached
 * contact lookups instead of N separate ContentResolver round-trips.
 */
object CallInfoResolver {

    fun hasCallLogPermission(context: Context): Boolean =
        granted(context, Manifest.permission.READ_CALL_LOG)

    fun hasContactsPermission(context: Context): Boolean =
        granted(context, Manifest.permission.READ_CONTACTS)

    /**
     * Preloads all relevant CallLog rows for `[minAnchorMs, maxEndedAtMs]` in a single query and
     * caches phone-number-to-contact-name lookups across the entire scan pass.
     */
    fun createBatchResolver(
        context: Context,
        minAnchorMs: Long,
        maxEndedAtMs: Long,
    ): BatchResolver {
        val callLogEntries = if (hasCallLogPermission(context) && minAnchorMs <= maxEndedAtMs) {
            loadCallLogRange(context, minAnchorMs - WINDOW_BEFORE_MS, maxEndedAtMs + WINDOW_AFTER_MS)
        } else {
            emptyList()
        }
        return BatchResolver(
            context = context,
            entries = callLogEntries,
            canReadContacts = hasContactsPermission(context),
        )
    }

    class BatchResolver internal constructor(
        private val context: Context,
        private val entries: List<CallLogEntry>,
        private val canReadContacts: Boolean,
    ) {
        private val contactCache = HashMap<String, String?>()

        fun lookup(anchor: Long, endedAt: Long): CallInfo? {
            if (entries.isEmpty()) return null
            val from = anchor - WINDOW_BEFORE_MS
            val to = endedAt + WINDOW_AFTER_MS

            // Binary search for the first entry with date >= from
            var lo = 0
            var hi = entries.size
            while (lo < hi) {
                val mid = (lo + hi) ushr 1
                if (entries[mid].date < from) lo = mid + 1 else hi = mid
            }

            var best: CallLogEntry? = null
            var bestDistance = Long.MAX_VALUE
            var i = lo
            while (i < entries.size && entries[i].date <= to) {
                val entry = entries[i]
                val distance = abs(entry.date - anchor)
                if (distance < bestDistance) {
                    bestDistance = distance
                    best = entry
                }
                i++
            }

            val found = best ?: return null
            val resolvedName = found.cachedName ?: found.number?.let { contactName(it) }
            return CallInfo(found.direction, found.number, resolvedName)
        }

        fun contactName(number: String): String? {
            if (!canReadContacts || number.isBlank()) return null
            if (contactCache.containsKey(number)) return contactCache[number]
            val resolved = queryContactName(context, number)
            contactCache[number] = resolved
            return resolved
        }
    }

    internal data class CallLogEntry(
        val date: Long,
        val direction: Direction,
        val number: String?,
        val cachedName: String?,
    )

    private fun loadCallLogRange(context: Context, from: Long, to: Long): List<CallLogEntry> {
        val list = ArrayList<CallLogEntry>()
        try {
            context.contentResolver.query(
                CallLog.Calls.CONTENT_URI,
                arrayOf(CallLog.Calls.NUMBER, CallLog.Calls.TYPE, CallLog.Calls.CACHED_NAME, CallLog.Calls.DATE),
                "${CallLog.Calls.DATE} >= ? AND ${CallLog.Calls.DATE} <= ? AND ${CallLog.Calls.TYPE} IN (?, ?)",
                arrayOf(
                    from.toString(),
                    to.toString(),
                    CallLog.Calls.INCOMING_TYPE.toString(),
                    CallLog.Calls.OUTGOING_TYPE.toString(),
                ),
                "${CallLog.Calls.DATE} ASC",
            )?.use { c ->
                while (c.moveToNext()) {
                    val number = c.getString(0)?.takeIf { it.isNotBlank() }
                    val direction =
                        if (c.getInt(1) == CallLog.Calls.INCOMING_TYPE) Direction.INCOMING else Direction.OUTGOING
                    val cachedName = c.getString(2)?.takeIf { it.isNotBlank() }
                    val date = c.getLong(3)
                    list += CallLogEntry(date, direction, number, cachedName)
                }
            }
        } catch (_: SecurityException) {
            return emptyList()
        }
        // Ensure ascending sort even if a provider ignores the sortOrder hint
        if (list.size > 1) list.sortBy { it.date }
        return list
    }

    fun lookup(context: Context, anchor: Long, endedAt: Long): CallInfo? {
        if (!hasCallLogPermission(context)) return null
        val from = anchor - WINDOW_BEFORE_MS
        val to = endedAt + WINDOW_AFTER_MS
        var best: CallInfo? = null
        var bestDistance = Long.MAX_VALUE
        try {
            context.contentResolver.query(
                CallLog.Calls.CONTENT_URI,
                arrayOf(CallLog.Calls.NUMBER, CallLog.Calls.TYPE, CallLog.Calls.CACHED_NAME, CallLog.Calls.DATE),
                "${CallLog.Calls.DATE} >= ? AND ${CallLog.Calls.DATE} <= ? AND ${CallLog.Calls.TYPE} IN (?, ?)",
                arrayOf(
                    from.toString(),
                    to.toString(),
                    CallLog.Calls.INCOMING_TYPE.toString(),
                    CallLog.Calls.OUTGOING_TYPE.toString(),
                ),
                null,
            )?.use { c ->
                while (c.moveToNext()) {
                    val distance = abs(c.getLong(3) - anchor)
                    if (distance < bestDistance) {
                        bestDistance = distance
                        val number = c.getString(0)?.takeIf { it.isNotBlank() }
                        val direction =
                            if (c.getInt(1) == CallLog.Calls.INCOMING_TYPE) Direction.INCOMING else Direction.OUTGOING
                        best = CallInfo(direction, number, c.getString(2)?.takeIf { it.isNotBlank() })
                    }
                }
            }
        } catch (_: SecurityException) {
            return null
        }
        val found = best ?: return null
        if (found.name == null && found.number != null) {
            return found.copy(name = contactName(context, found.number))
        }
        return found
    }

    fun contactName(context: Context, number: String): String? {
        if (!hasContactsPermission(context)) return null
        return queryContactName(context, number)
    }

    private fun queryContactName(context: Context, number: String): String? =
        try {
            context.contentResolver.query(
                Uri.withAppendedPath(ContactsContract.PhoneLookup.CONTENT_FILTER_URI, Uri.encode(number)),
                arrayOf(ContactsContract.PhoneLookup.DISPLAY_NAME),
                null,
                null,
                null,
            )?.use { c -> if (c.moveToFirst()) c.getString(0)?.takeIf { it.isNotBlank() } else null }
        } catch (_: Exception) {
            null
        }

    private fun granted(context: Context, permission: String) =
        context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED

    /** An incoming call's log entry is dated when it started ringing, not when recording started. */
    private const val WINDOW_BEFORE_MS = 120_000L
    private const val WINDOW_AFTER_MS = 15_000L
}

package com.recall.ai

import com.recall.data.AiStatus
import org.json.JSONArray
import org.json.JSONObject

/** Reason why queued on-device AI work is paused by WorkManager power constraints. */
enum class AiWaitReason {
    /** Android / WorkManager reports low battery (typically <= 15%). */
    LOW_BATTERY,
    /** "Process only while charging" is enabled and the device is not plugged in. */
    NOT_CHARGING,
    /** Both low battery and "Process only while charging" are blocking execution. */
    LOW_BATTERY_AND_NOT_CHARGING,
}

/** Snapshot of device power state derived from Android's sticky `ACTION_BATTERY_CHANGED` broadcast. */
data class BatteryStatusSnapshot(
    val isBatteryLow: Boolean,
    val isCharging: Boolean,
    val batteryPercent: Int? = null,
)

/** One queued AI work item persisted so the queue survives process death and can be bypassed immediately. */
internal data class QueuedAiJob(
    val recordingId: Long,
    val mode: String,
    val force: Boolean = false,
    val skipConditioning: Boolean = false,
)

/** Contiguous batch of queued jobs sharing the same worker mode and force flag, capped for WorkManager Data limits. */
internal data class QueuedAiJobBatch(
    val mode: String,
    val force: Boolean,
    val recordingIds: List<Long>,
    val skipConditioning: Boolean = false,
)

/**
 * Pure-Kotlin JSON codec for persisting [QueuedAiJob] entries across process restarts without
 * adding SQLite migrations.
 */
internal object QueuedAiJobCodec {
    fun encode(jobs: Collection<QueuedAiJob>): String {
        val arr = JSONArray()
        for (job in jobs) {
            val obj = JSONObject()
                .put("id", job.recordingId)
                .put("m", job.mode)
                .put("f", job.force)
            if (job.skipConditioning) obj.put("sc", true)
            arr.put(obj)
        }
        return arr.toString()
    }

    fun decode(raw: String?): List<QueuedAiJob> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            val out = ArrayList<QueuedAiJob>(arr.length())
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val id = obj.optLong("id", -1L)
                if (id <= 0L) continue
                val mode = obj.optString("m", CallProcessingWorker.MODE_PROCESS_SINGLE)
                    .ifBlank { CallProcessingWorker.MODE_PROCESS_SINGLE }
                val force = obj.optBoolean("f", false)
                val skipConditioning = obj.optBoolean("sc", false)
                out.add(QueuedAiJob(recordingId = id, mode = mode, force = force, skipConditioning = skipConditioning))
            }
            out
        }.getOrDefault(emptyList())
    }
}

/**
 * Pure-Kotlin helpers for evaluating WorkManager battery/charging wait states, formatting user-facing
 * hints, reconciling orphaned DB statuses, and chunking/reordering queued AI jobs.
 */
object AiPowerConstraint {

    /**
     * Low-battery threshold matching AndroidX WorkManager's `BatteryNotLowTracker`
     * (`batteryPercentage <= 0.15f`), which holds `requiresBatteryNotLow` jobs even while plugged
     * in until charge rises above 15%.
     */
    const val LOW_BATTERY_FALLBACK_PERCENT = 15

    /**
     * Maximum recording IDs packed into a single WorkManager `Data` payload so we stay well below
     * `Data.MAX_DATA_BYTES` (10,240 bytes -> ~1,250 longs max).
     */
    const val MAX_IDS_PER_WORK_REQUEST = 200

    fun fromBatteryExtras(
        level: Int,
        scale: Int,
        status: Int,
        plugged: Int,
        batteryLowExtra: Boolean,
        statusCharging: Int,
        statusFull: Int,
    ): BatteryStatusSnapshot {
        val percent = if (level >= 0 && scale > 0) {
            ((level * 100) / scale).coerceIn(0, 100)
        } else {
            null
        }
        val isCharging = status == statusCharging || status == statusFull || plugged != 0
        val isBatteryLow = batteryLowExtra || (percent != null && percent <= LOW_BATTERY_FALLBACK_PERCENT)
        return BatteryStatusSnapshot(
            isBatteryLow = isBatteryLow,
            isCharging = isCharging,
            batteryPercent = percent,
        )
    }

    fun evaluateWaitReason(
        requiresBatteryNotLow: Boolean,
        requiresCharging: Boolean,
        battery: BatteryStatusSnapshot,
    ): AiWaitReason? {
        val blockedByLowBattery = requiresBatteryNotLow && battery.isBatteryLow
        val blockedByCharging = requiresCharging && !battery.isCharging
        return when {
            blockedByLowBattery && blockedByCharging -> AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING
            blockedByCharging -> AiWaitReason.NOT_CHARGING
            blockedByLowBattery -> AiWaitReason.LOW_BATTERY
            else -> null
        }
    }

    fun waitingHeadline(reason: AiWaitReason): String = when (reason) {
        AiWaitReason.LOW_BATTERY -> "AI paused — low battery"
        AiWaitReason.NOT_CHARGING -> "AI paused — waiting for charger"
        AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING -> "AI paused — low battery & unplugged"
    }

    fun waitingHint(reason: AiWaitReason, batteryPercent: Int? = null): String {
        val pctSuffix = batteryPercent?.let { " ($it%)" }.orEmpty()
        return when (reason) {
            AiWaitReason.LOW_BATTERY ->
                "Battery is low$pctSuffix. Processing will resume automatically once charged, or run it now."
            AiWaitReason.NOT_CHARGING ->
                "Waiting for a charger (“Process only while charging” is on), or run it now."
            AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING ->
                "Battery is low$pctSuffix and unplugged. Plug in to start automatically, or run it now."
        }
    }

    fun waitingCompactHint(reason: AiWaitReason, batteryPercent: Int? = null): String {
        val pctSuffix = batteryPercent?.let { " ($it%)" }.orEmpty()
        return when (reason) {
            AiWaitReason.LOW_BATTERY -> "Paused — low battery$pctSuffix"
            AiWaitReason.NOT_CHARGING -> "Paused — waiting for charger"
            AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING -> "Paused — low battery & unplugged$pctSuffix"
        }
    }

    /**
     * Reorders queued jobs (moving [priorityRecordingId] to the front when present), deduplicates
     * by recording ID while preserving `force = true`, and groups consecutive compatible jobs into
     * worker batches capped at [maxBatchSize] IDs each.
     */
    internal fun batchJobsForImmediateRun(
        jobs: List<QueuedAiJob>,
        priorityRecordingId: Long? = null,
        maxBatchSize: Int = MAX_IDS_PER_WORK_REQUEST,
    ): List<QueuedAiJobBatch> {
        if (jobs.isEmpty()) return emptyList()
        val cap = maxBatchSize.coerceAtLeast(1)

        // Deduplicate by recordingId, preferring MODE_PROCESS_SINGLE over reindex and preserving force=true.
        val deduped = LinkedHashMap<Long, QueuedAiJob>(jobs.size)
        for (job in jobs) {
            val existing = deduped[job.recordingId]
            if (existing == null) {
                deduped[job.recordingId] = job
            } else {
                val mergedMode = if (
                    existing.mode == CallProcessingWorker.MODE_PROCESS_SINGLE ||
                    job.mode == CallProcessingWorker.MODE_PROCESS_SINGLE
                ) {
                    CallProcessingWorker.MODE_PROCESS_SINGLE
                } else {
                    job.mode
                }
                deduped[job.recordingId] = existing.copy(
                    mode = mergedMode,
                    force = existing.force || job.force,
                    skipConditioning = job.skipConditioning,
                )
            }
        }

        val ordered = ArrayList<QueuedAiJob>(deduped.size)
        if (priorityRecordingId != null) {
            deduped.remove(priorityRecordingId)?.let { ordered.add(it) }
        }
        ordered.addAll(deduped.values)

        val batches = ArrayList<QueuedAiJobBatch>()
        for (job in ordered) {
            val last = batches.lastOrNull()
            if (
                last != null &&
                last.mode == job.mode &&
                last.force == job.force &&
                last.skipConditioning == job.skipConditioning &&
                last.recordingIds.size < cap
            ) {
                batches[batches.lastIndex] = last.copy(recordingIds = last.recordingIds + job.recordingId)
            } else {
                batches.add(
                    QueuedAiJobBatch(
                        mode = job.mode,
                        force = job.force,
                        recordingIds = listOf(job.recordingId),
                        skipConditioning = job.skipConditioning,
                    )
                )
            }
        }
        return batches
    }

    /**
     * Returns which in-progress [AiStatus] values in SQLite are orphaned given WorkManager's live
     * state. Used on app startup and when WorkManager work finishes/cancels so recordings can never
     * stay permanently stuck in "Queued for AI…" or "Transcribing…" if a job was dropped or crashed.
     */
    fun orphanedStatusesToReset(
        hasRunningWork: Boolean,
        hasEnqueuedWork: Boolean,
        hasActiveLocalRecording: Boolean,
        withinRecentEnqueueGraceWindow: Boolean,
    ): Set<AiStatus> {
        if (hasRunningWork || hasActiveLocalRecording) return emptySet()
        if (hasEnqueuedWork) {
            return setOf(AiStatus.TRANSCRIBING, AiStatus.SUMMARIZING, AiStatus.INDEXING)
        }
        if (withinRecentEnqueueGraceWindow) return emptySet()
        return setOf(AiStatus.QUEUED, AiStatus.TRANSCRIBING, AiStatus.SUMMARIZING, AiStatus.INDEXING)
    }
}

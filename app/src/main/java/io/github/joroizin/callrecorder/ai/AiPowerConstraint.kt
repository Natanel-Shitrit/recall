package io.github.joroizin.callrecorder.ai

/** Reason why queued on-device AI work is paused by WorkManager power constraints. */
enum class AiWaitReason {
    /** Android reports low battery (typically <= 15%). */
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

/** One queued AI work item tracked so the queue can be prioritized or run immediately without power constraints. */
internal data class QueuedAiJob(
    val recordingId: Long,
    val mode: String,
    val force: Boolean = false,
)

/** Contiguous batch of queued jobs sharing the same worker mode and force flag. */
internal data class QueuedAiJobBatch(
    val mode: String,
    val force: Boolean,
    val recordingIds: List<Long>,
)

/**
 * Pure-Kotlin helpers for evaluating WorkManager battery/charging wait states, formatting user-facing
 * hints, and batching/reordering queued AI jobs when the user chooses to process immediately.
 */
object AiPowerConstraint {

    /**
     * Fallback low-battery percentage threshold matching AOSP / WorkManager's `BatteryNotLowTracker`
     * when `BatteryManager.EXTRA_BATTERY_LOW` is unavailable or false despite low charge while unplugged.
     */
    const val LOW_BATTERY_FALLBACK_PERCENT = 15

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
        val isBatteryLow = batteryLowExtra || (!isCharging && percent != null && percent <= LOW_BATTERY_FALLBACK_PERCENT)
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
        AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING -> "AI paused — low battery"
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
            AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING -> "Paused — waiting for charger$pctSuffix"
        }
    }

    /**
     * Reorders queued jobs (moving [priorityRecordingId] to the front when present), deduplicates
     * by recording ID while preserving `force = true`, and groups consecutive compatible jobs into
     * worker batches.
     */
    internal fun batchJobsForImmediateRun(
        jobs: List<QueuedAiJob>,
        priorityRecordingId: Long? = null,
    ): List<QueuedAiJobBatch> {
        if (jobs.isEmpty()) return emptyList()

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
            if (last != null && last.mode == job.mode && last.force == job.force) {
                batches[batches.lastIndex] = last.copy(recordingIds = last.recordingIds + job.recordingId)
            } else {
                batches.add(
                    QueuedAiJobBatch(
                        mode = job.mode,
                        force = job.force,
                        recordingIds = listOf(job.recordingId),
                    )
                )
            }
        }
        return batches
    }
}

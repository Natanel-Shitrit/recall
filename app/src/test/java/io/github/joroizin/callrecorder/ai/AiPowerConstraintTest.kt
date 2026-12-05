package io.github.joroizin.callrecorder.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AiPowerConstraintTest {

    @Test
    fun parsesBatteryExtrasForChargingAndLowStates() {
        val lowUnplugged = AiPowerConstraint.fromBatteryExtras(
            level = 12,
            scale = 100,
            status = 3, // DISCHARGING
            plugged = 0,
            batteryLowExtra = false,
            statusCharging = 2,
            statusFull = 5,
        )
        assertTrue(lowUnplugged.isBatteryLow)
        assertFalse(lowUnplugged.isCharging)
        assertEquals(12, lowUnplugged.batteryPercent)

        val lowButCharging = AiPowerConstraint.fromBatteryExtras(
            level = 12,
            scale = 100,
            status = 2, // CHARGING
            plugged = 1,
            batteryLowExtra = false,
            statusCharging = 2,
            statusFull = 5,
        )
        assertFalse(lowButCharging.isBatteryLow)
        assertTrue(lowButCharging.isCharging)
        assertEquals(12, lowButCharging.batteryPercent)

        val systemFlaggedLow = AiPowerConstraint.fromBatteryExtras(
            level = 18,
            scale = 100,
            status = 3,
            plugged = 0,
            batteryLowExtra = true,
            statusCharging = 2,
            statusFull = 5,
        )
        assertTrue(systemFlaggedLow.isBatteryLow)
        assertEquals(18, systemFlaggedLow.batteryPercent)
    }

    @Test
    fun evaluatesWaitReasonAcrossAllConstraintCombinations() {
        val healthyUnplugged = BatteryStatusSnapshot(isBatteryLow = false, isCharging = false, batteryPercent = 64)
        val lowUnplugged = BatteryStatusSnapshot(isBatteryLow = true, isCharging = false, batteryPercent = 11)
        val charging = BatteryStatusSnapshot(isBatteryLow = false, isCharging = true, batteryPercent = 14)

        assertNull(
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = false,
                battery = healthyUnplugged,
            )
        )
        assertEquals(
            AiWaitReason.LOW_BATTERY,
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = false,
                battery = lowUnplugged,
            )
        )
        assertEquals(
            AiWaitReason.NOT_CHARGING,
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = true,
                battery = healthyUnplugged,
            )
        )
        assertEquals(
            AiWaitReason.LOW_BATTERY_AND_NOT_CHARGING,
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = true,
                battery = lowUnplugged,
            )
        )
        assertNull(
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = true,
                battery = charging,
            )
        )
        assertNull(
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = false,
                requiresCharging = false,
                battery = lowUnplugged,
            )
        )
    }

    @Test
    fun formatsUserFacingHintsWithOptionalBatteryPercent() {
        assertTrue(AiPowerConstraint.waitingHint(AiWaitReason.LOW_BATTERY, 12).contains("12%"))
        assertFalse(AiPowerConstraint.waitingHint(AiWaitReason.LOW_BATTERY, null).contains("%"))
        assertTrue(AiPowerConstraint.waitingHint(AiWaitReason.NOT_CHARGING, 70).contains("Process only while charging"))
        assertTrue(AiPowerConstraint.waitingCompactHint(AiWaitReason.LOW_BATTERY, 9).contains("9%"))
    }

    @Test
    fun batchesAndPrioritizesQueuedJobsForImmediateRun() {
        val jobs = listOf(
            QueuedAiJob(10L, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false),
            QueuedAiJob(20L, CallProcessingWorker.MODE_PROCESS_SINGLE, force = true),
            QueuedAiJob(30L, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false),
            QueuedAiJob(30L, CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false),
            QueuedAiJob(40L, CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false),
        )

        val batches = AiPowerConstraint.batchJobsForImmediateRun(
            jobs = jobs,
            priorityRecordingId = 30L,
        )

        // 30L moved first (merged as MODE_PROCESS_SINGLE, force=false) and grouped with 10L
        assertEquals(3, batches.size)
        assertEquals(
            QueuedAiJobBatch(CallProcessingWorker.MODE_PROCESS_SINGLE, force = false, listOf(30L, 10L)),
            batches[0],
        )
        assertEquals(
            QueuedAiJobBatch(CallProcessingWorker.MODE_PROCESS_SINGLE, force = true, listOf(20L)),
            batches[1],
        )
        assertEquals(
            QueuedAiJobBatch(CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false, listOf(40L)),
            batches[2],
        )
    }

    @Test
    fun preservesForceFlagWhenDeduplicatingQueuedJobs() {
        val jobs = listOf(
            QueuedAiJob(5L, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false),
            QueuedAiJob(5L, CallProcessingWorker.MODE_PROCESS_SINGLE, force = true),
        )

        val batches = AiPowerConstraint.batchJobsForImmediateRun(jobs)
        assertEquals(1, batches.size)
        assertTrue(batches.single().force)
        assertEquals(listOf(5L), batches.single().recordingIds)
    }

    @Test
    fun processingStateWaitingFlagOnlyActiveWhenIdleAndPending() {
        val waiting = ProcessingState(
            activeRecordingId = null,
            pendingCount = 2,
            waitingReason = AiWaitReason.LOW_BATTERY,
            batteryPercent = 12,
        )
        assertTrue(waiting.isBusy)
        assertTrue(waiting.isWaitingOnPower)

        val running = waiting.copy(activeRecordingId = 1L)
        assertTrue(running.isBusy)
        assertFalse(running.isWaitingOnPower)

        val idle = waiting.copy(pendingCount = 0)
        assertFalse(idle.isBusy)
        assertFalse(idle.isWaitingOnPower)
    }
}

package com.recall.ai

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import com.recall.R
import com.recall.app
import com.recall.data.DiagLog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/**
 * Background [CoroutineWorker] that runs on-device transcription, summarization, and semantic
 * indexing sequentially so long calls survive app backgrounding.
 *
 * Notification copy is intentionally generic (zero caller names, phone numbers, or transcript text).
 */
class CallProcessingWorker(
    appContext: Context,
    params: WorkerParameters,
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val mode = inputData.getString(KEY_MODE) ?: MODE_PROCESS_SINGLE
        val recordingIds = inputData.getLongArray(KEY_RECORDING_IDS)?.toList().orEmpty()
        if (recordingIds.isEmpty()) return Result.success()

        runCatching { setForeground(buildForegroundInfo(0, recordingIds.size)) }
            .onFailure { DiagLog.log("ai: worker foreground skipped (${it.javaClass.simpleName})") }

        val coordinator = applicationContext.app.aiCoordinator
        if (runAttemptCount >= MAX_RUN_ATTEMPTS) {
            DiagLog.log("ai: worker exceeded max attempts (attempt=$runAttemptCount, count=${recordingIds.size})")
            coordinator.markInterruptedBatchFailed(recordingIds)
            return Result.failure()
        }
        return try {
            for ((index, id) in recordingIds.withIndex()) {
                if (isStopped) break
                runCatching { setForeground(buildForegroundInfo(index + 1, recordingIds.size)) }
                when (mode) {
                    MODE_REINDEX_EMBEDDINGS -> coordinator.reindexRecordingEmbeddings(id)
                    MODE_RESUMMARIZE -> coordinator.resummarizeRecordingNow(id)
                    else -> coordinator.processRecordingNow(
                        recordingId = id,
                        force = inputData.getBoolean(KEY_FORCE, false),
                        skipConditioning = inputData.getBoolean(KEY_SKIP_CONDITIONING, true),
                    )
                }
            }
            Result.success()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            DiagLog.log("ai: worker error (${e.javaClass.simpleName})")
            Result.failure()
        } finally {
            withContext(NonCancellable) {
                coordinator.onWorkerFinished(wasStopped = isStopped)
            }
        }
    }

    private fun buildForegroundInfo(current: Int, total: Int): ForegroundInfo {
        ensureNotificationChannel()
        val progressText = if (total > 1 && current > 0) {
            "Processing call $current of $total on device"
        } else {
            "Processing call notes on device"
        }
        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_monochrome)
            .setContentTitle(applicationContext.getString(R.string.app_name))
            .setContentText(progressText)
            .setOngoing(true)
            .setSilent(true)
            .setProgress(total.coerceAtLeast(1), current.coerceAtLeast(0), current == 0)
            .build()

        return ForegroundInfo(
            NOTIFICATION_ID,
            notification,
            ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC,
        )
    }

    private fun ensureNotificationChannel() {
        val nm = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        if (nm.getNotificationChannel(CHANNEL_ID) != null) return
        val channel = NotificationChannel(
            CHANNEL_ID,
            "On-Device AI Processing",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Shows progress while Recall transcribes or summarizes calls locally."
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    companion object {
        const val UNIQUE_WORK_NAME = "recall_ai_processing"
        const val KEY_MODE = "mode"
        const val KEY_RECORDING_IDS = "recording_ids"
        const val KEY_FORCE = "force"
        const val KEY_SKIP_CONDITIONING = "skip_conditioning"
        const val MODE_PROCESS_SINGLE = "process"
        const val MODE_REINDEX_EMBEDDINGS = "reindex_embeddings"
        const val MODE_RESUMMARIZE = "resummarize"

        private const val CHANNEL_ID = "recall_ai_processing"
        private const val NOTIFICATION_ID = 4102
        private const val MAX_RUN_ATTEMPTS = 3
    }
}

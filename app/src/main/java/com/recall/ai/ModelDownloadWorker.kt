package com.recall.ai

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.content.pm.ServiceInfo
import androidx.core.app.NotificationCompat
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.ForegroundInfo
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import androidx.work.workDataOf
import com.recall.R
import com.recall.app
import com.recall.data.DiagLog
import com.recall.data.SettingsStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

enum class ModelDownloadPhase {
    IDLE,
    QUEUED,
    DOWNLOADING,
    VERIFYING,
    ERROR,
}

data class ModelDownloadState(
    val phase: ModelDownloadPhase = ModelDownloadPhase.IDLE,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = 0L,
    val detail: String? = null,
    val error: String? = null,
) {
    val isActive: Boolean
        get() = phase == ModelDownloadPhase.QUEUED ||
            phase == ModelDownloadPhase.DOWNLOADING ||
            phase == ModelDownloadPhase.VERIFYING

    val progress: Float
        get() = if (totalBytes > 0L) (bytesDownloaded.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) else 0f
}

/**
 * Coordinates independent, user-initiated, resumable, SHA-256-verified AI model downloads via
 * AndroidX [WorkManager]. Zero network connections are ever opened automatically.
 */
class ModelDownloadCoordinator(
    context: Context,
    private val settings: SettingsStore,
    private val modelManager: ModelManager,
) {
    private val appContext = context.applicationContext
    private val workManager: WorkManager by lazy { WorkManager.getInstance(appContext) }

    private val _states = MutableStateFlow<Map<DownloadableModelId, ModelDownloadState>>(emptyMap())
    val states: StateFlow<Map<DownloadableModelId, ModelDownloadState>> = _states

    val hasAnyActiveDownload: Boolean
        get() = _states.value.values.any { it.isActive }

    /** Starts an explicit user-requested download for [modelId]. */
    fun startDownload(modelId: DownloadableModelId, allowMetered: Boolean = false) {
        val spec = ModelCatalog.byId(modelId)
        _states.update { cur ->
            cur + (modelId to ModelDownloadState(
                phase = ModelDownloadPhase.QUEUED,
                bytesDownloaded = 0L,
                totalBytes = spec.totalSizeBytes,
                detail = if (allowMetered) "Starting download…" else "Waiting for Wi-Fi…",
            ))
        }
        val constraints = Constraints.Builder()
            .setRequiredNetworkType(if (allowMetered) NetworkType.CONNECTED else NetworkType.UNMETERED)
            .build()
        val req = OneTimeWorkRequestBuilder<ModelDownloadWorker>()
            .setConstraints(constraints)
            .setInputData(workDataOf(ModelDownloadWorker.KEY_MODEL_ID to modelId.name))
            .build()
        workManager.enqueueUniqueWork(
            uniqueWorkName(modelId),
            ExistingWorkPolicy.REPLACE,
            req,
        )
        DiagLog.log("download: enqueued ${modelId.name} (allowMetered=$allowMetered)")
    }

    /** Cancels an active or queued download for [modelId] without deleting partial progress. */
    fun cancelDownload(modelId: DownloadableModelId) {
        workManager.cancelUniqueWork(uniqueWorkName(modelId))
        _states.update { cur -> cur - modelId }
        DiagLog.log("download: cancelled ${modelId.name}")
    }

    /** Clears an error state for [modelId]. */
    fun clearError(modelId: DownloadableModelId) {
        _states.update { cur -> cur - modelId }
    }

    internal suspend fun executeDownload(
        modelId: DownloadableModelId,
        onNotificationProgress: suspend (Int) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val spec = ModelCatalog.byId(modelId)
        val stagingRoot = File(appContext.filesDir, "model_downloads/${spec.id.name.lowercase()}").apply { mkdirs() }

        try {
            var completedPrefixBytes = 0L
            for ((index, fileSpec) in spec.files.withIndex()) {
                currentCoroutineContext().ensureActive()
                val partFile = File(stagingRoot, "${fileSpec.fileName}.part")
                val verifiedFile = File(stagingRoot, fileSpec.fileName)

                if (verifiedFile.isFile && verifiedFile.length() == fileSpec.sizeBytes) {
                    completedPrefixBytes += fileSpec.sizeBytes
                    updateState(
                        modelId,
                        ModelDownloadState(
                            phase = ModelDownloadPhase.DOWNLOADING,
                            bytesDownloaded = completedPrefixBytes,
                            totalBytes = spec.totalSizeBytes,
                            detail = "File ${index + 1} of ${spec.files.size} ready",
                        ),
                    )
                    continue
                }

                downloadFileResumable(
                    fileSpec = fileSpec,
                    partFile = partFile,
                    onBytes = { fileBytes ->
                        val totalDown = (completedPrefixBytes + fileBytes).coerceAtMost(spec.totalSizeBytes)
                        updateState(
                            modelId,
                            ModelDownloadState(
                                phase = ModelDownloadPhase.DOWNLOADING,
                                bytesDownloaded = totalDown,
                                totalBytes = spec.totalSizeBytes,
                                detail = if (spec.files.size > 1) {
                                    "Downloading file ${index + 1} of ${spec.files.size}…"
                                } else {
                                    "Downloading…"
                                },
                            ),
                        )
                        val pct = if (spec.totalSizeBytes > 0L) {
                            ((totalDown * 100L) / spec.totalSizeBytes).toInt().coerceIn(0, 100)
                        } else {
                            0
                        }
                        onNotificationProgress(pct)
                    },
                )

                currentCoroutineContext().ensureActive()
                updateState(
                    modelId,
                    ModelDownloadState(
                        phase = ModelDownloadPhase.VERIFYING,
                        bytesDownloaded = completedPrefixBytes + fileSpec.sizeBytes,
                        totalBytes = spec.totalSizeBytes,
                        detail = "Verifying SHA-256…",
                    ),
                )

                if (partFile.length() != fileSpec.sizeBytes) {
                    partFile.delete()
                    error("Size mismatch for ${fileSpec.fileName} (got ${partFile.length()}, expected ${fileSpec.sizeBytes})")
                }
                val digest = computeSha256(partFile)
                if (!digest.equals(fileSpec.sha256, ignoreCase = true)) {
                    partFile.delete()
                    error("SHA-256 verification failed for ${fileSpec.fileName}")
                }

                if (verifiedFile.exists()) verifiedFile.delete()
                if (!partFile.renameTo(verifiedFile)) {
                    error("Could not finalize verified file ${fileSpec.fileName}")
                }
                completedPrefixBytes += fileSpec.sizeBytes
            }

            currentCoroutineContext().ensureActive()
            installVerifiedBundle(spec, stagingRoot)
            stagingRoot.deleteRecursively()
            _states.update { cur -> cur - modelId }
            DiagLog.log("download: installed ${modelId.name} (${ModelCatalog.formatSize(spec.totalSizeBytes)})")
        } catch (e: CancellationException) {
            _states.update { cur -> cur - modelId }
            throw e
        } catch (t: Throwable) {
            val message = friendlyDownloadError(t)
            DiagLog.log("download: error ${modelId.name} (${t.javaClass.simpleName})")
            updateState(
                modelId,
                ModelDownloadState(
                    phase = ModelDownloadPhase.ERROR,
                    totalBytes = spec.totalSizeBytes,
                    error = message,
                ),
            )
            throw t
        }
    }

    private fun installVerifiedBundle(spec: DownloadableModelSpec, stagingRoot: File) {
        val modelsDir = modelManager.modelsDir.apply { mkdirs() }
        val installedTarget = spec.installedTarget(modelsDir)

        if (spec.isDirectoryBundle) {
            val tmpDir = File(modelsDir, "${installedTarget.name}.tmp")
            if (tmpDir.exists()) tmpDir.deleteRecursively()
            tmpDir.mkdirs()
            for (fileSpec in spec.files) {
                val src = File(stagingRoot, fileSpec.fileName)
                val dst = File(tmpDir, fileSpec.fileName)
                if (!src.renameTo(dst)) {
                    src.copyTo(dst, overwrite = true)
                    src.delete()
                }
            }
            if (installedTarget.exists()) installedTarget.deleteRecursively()
            if (!tmpDir.renameTo(installedTarget)) {
                tmpDir.deleteRecursively()
                error("Could not install model directory")
            }
            modelManager.clearSlotExcept(spec.slot, keep = installedTarget)
        } else {
            val src = File(stagingRoot, spec.files.single().fileName)
            if (installedTarget.exists()) installedTarget.delete()
            if (!src.renameTo(installedTarget)) {
                src.copyTo(installedTarget, overwrite = true)
                src.delete()
            }
            modelManager.clearSlotExcept(spec.slot, keep = installedTarget)
        }

        val path = installedTarget.absolutePath
        settings.update { cur ->
            when (spec.slot) {
                ModelSlot.STT -> cur.copy(
                    sttModelPath = path,
                    sttModelName = spec.displayName,
                    sttLanguage = spec.autoSttLanguage ?: cur.sttLanguage,
                )
                ModelSlot.DIARIZATION -> cur.copy(
                    diarizationModelPath = path,
                    diarizationModelName = spec.displayName,
                )
                ModelSlot.LLM -> cur.copy(
                    llmModelPath = path,
                    llmModelName = spec.displayName,
                )
                ModelSlot.EMBED -> cur.copy(
                    embedModelPath = path,
                    embedModelName = spec.displayName,
                )
            }
        }
    }

    private suspend fun downloadFileResumable(
        fileSpec: DownloadableFileSpec,
        partFile: File,
        onBytes: suspend (Long) -> Unit,
    ) {
        var existingBytes = if (partFile.isFile) partFile.length() else 0L
        if (existingBytes > fileSpec.sizeBytes) {
            partFile.delete()
            existingBytes = 0L
        }
        if (existingBytes == fileSpec.sizeBytes) {
            onBytes(existingBytes)
            return
        }

        val conn = openRedirectedConnection(fileSpec.url, rangeStart = existingBytes)
        try {
            val code = conn.responseCode
            val append = when (code) {
                HttpURLConnection.HTTP_PARTIAL -> existingBytes > 0L
                HttpURLConnection.HTTP_OK -> {
                    existingBytes = 0L
                    false
                }
                else -> error("Server returned HTTP $code")
            }

            var written = existingBytes
            var lastReportAt = 0L
            conn.inputStream.use { input ->
                FileOutputStream(partFile, append).use { output ->
                    val buf = ByteArray(128 * 1024)
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                        written += read
                        val now = System.nanoTime()
                        if (now - lastReportAt >= PROGRESS_THROTTLE_NANOS || written >= fileSpec.sizeBytes) {
                            lastReportAt = now
                            onBytes(written)
                        }
                    }
                    output.flush()
                }
            }
            onBytes(written)
        } finally {
            conn.disconnect()
        }
    }

    private fun openRedirectedConnection(startUrl: String, rangeStart: Long): HttpURLConnection {
        var currentUrl = startUrl
        repeat(MAX_REDIRECTS) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                connectTimeout = 20_000
                readTimeout = 45_000
                setRequestProperty("User-Agent", "Recall-Android")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in 301..303 || code == 307 || code == 308) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                require(!location.isNullOrBlank()) { "Redirect missing Location header" }
                currentUrl = URL(URL(currentUrl), location).toString()
            } else {
                return conn
            }
        }
        error("Too many HTTP redirects")
    }

    private fun computeSha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(256 * 1024)
            while (true) {
                val read = input.read(buf)
                if (read <= 0) break
                md.update(buf, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun updateState(modelId: DownloadableModelId, state: ModelDownloadState) {
        _states.update { cur -> cur + (modelId to state) }
    }

    private fun friendlyDownloadError(t: Throwable): String {
        val msg = t.message.orEmpty()
        return when {
            msg.contains("EACCES", ignoreCase = true) ||
                msg.contains("EPERM", ignoreCase = true) ||
                msg.contains("UnknownHost", ignoreCase = true) ||
                t is java.net.UnknownHostException ->
                "No network access. Enable Recall’s Network permission in App Info to download."
            msg.contains("SHA-256", ignoreCase = true) ->
                "Checksum verification failed. Tap Download to retry cleanly."
            msg.isNotBlank() -> msg.take(180)
            else -> "Download failed (${t.javaClass.simpleName})."
        }
    }

    private companion object {
        const val MAX_REDIRECTS = 8
        const val PROGRESS_THROTTLE_NANOS = 250_000_000L

        fun uniqueWorkName(id: DownloadableModelId): String = "recall_model_dl_${id.name.lowercase()}"
    }
}

/**
 * WorkManager foreground worker executing a single user-requested [DownloadableModelId] download.
 */
class ModelDownloadWorker(
    appContext: Context,
    params: WorkerParameters,
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val idName = inputData.getString(KEY_MODEL_ID) ?: return Result.failure()
        val modelId = runCatching { DownloadableModelId.valueOf(idName) }.getOrNull() ?: return Result.failure()
        val coordinator = applicationContext.app.modelDownloader

        runCatching { setForeground(buildForegroundInfo(0)) }
        var lastPct = -1

        return try {
            coordinator.executeDownload(modelId) { pct ->
                if (pct != lastPct) {
                    lastPct = pct
                    runCatching { setForeground(buildForegroundInfo(pct)) }
                }
            }
            Result.success()
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            Result.failure()
        }
    }

    private fun buildForegroundInfo(percent: Int): ForegroundInfo {
        ensureNotificationChannel()
        val notification = NotificationCompat.Builder(applicationContext, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_monochrome)
            .setContentTitle(applicationContext.getString(R.string.app_name))
            .setContentText("Downloading on-device AI model ($percent%)")
            .setOngoing(true)
            .setSilent(true)
            .setProgress(100, percent.coerceIn(0, 100), percent <= 0)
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
            "AI Model Downloads",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "Shows progress while downloading on-device AI models."
            setShowBadge(false)
        }
        nm.createNotificationChannel(channel)
    }

    companion object {
        const val KEY_MODEL_ID = "model_id"
        private const val CHANNEL_ID = "recall_model_downloads"
        private const val NOTIFICATION_ID = 4103
    }
}

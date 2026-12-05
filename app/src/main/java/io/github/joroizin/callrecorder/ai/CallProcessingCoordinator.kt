package io.github.joroizin.callrecorder.ai

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import androidx.core.content.ContextCompat
import androidx.work.Constraints
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequest
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import androidx.work.workDataOf
import io.github.joroizin.callrecorder.data.AiStatus
import io.github.joroizin.callrecorder.data.DiagLog
import io.github.joroizin.callrecorder.data.RecordingStore
import io.github.joroizin.callrecorder.data.SettingsStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

data class ProcessingState(
    val activeRecordingId: Long? = null,
    val activeStage: AiStatus = AiStatus.NONE,
    /** Live sub-step description (e.g. "Decoding audio…", "Separating speakers…", "Transcribing part 2 of 4…"). */
    val detailLabel: String? = null,
    /** Overall 0f..1f pipeline progress for [activeRecordingId], or null when indeterminate. */
    val progress: Float? = null,
    val pendingCount: Int = 0,
    /** Non-null when queued AI work is paused waiting on battery or charging constraints. */
    val waitingReason: AiWaitReason? = null,
    /** Current battery percentage (0..100) while waiting on a battery constraint, if known. */
    val batteryPercent: Int? = null,
    val lastError: String? = null,
) {
    val isBusy: Boolean get() = activeRecordingId != null || pendingCount > 0
    val isWaitingOnPower: Boolean get() = activeRecordingId == null && pendingCount > 0 && waitingReason != null
}

/**
 * Orchestrates on-device AI processing (decode -> STT -> summarize -> chunk/embed) via AndroidX
 * [WorkManager] so long calls survive backgrounding, and exposes hybrid Smart Search.
 */
class CallProcessingCoordinator(
    context: Context,
    private val store: RecordingStore,
    private val settings: SettingsStore,
    private val modelManager: ModelManager,
    private val transcriptionEngine: TranscriptionEngine,
    private val summarizationEngine: SummarizationEngine,
    private val embeddingEngine: EmbeddingEngine,
    private val releaseCachedModels: suspend () -> Unit = {},
) {
    private val appContext = context.applicationContext
    private val workManager: WorkManager by lazy { WorkManager.getInstance(appContext) }
    private val observerScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val queueLock = Any()
    private val pendingJobs = LinkedHashMap<Long, QueuedAiJob>()

    private val _state = MutableStateFlow(ProcessingState())
    val state: StateFlow<ProcessingState> = _state

    init {
        startObservingWorkAndPower()
    }

    /** Enqueues a single recording for on-device transcription / summarization / indexing. */
    fun enqueueRecording(recordingId: Long, force: Boolean = false) {
        val cfg = settings.flow.value
        if (!cfg.hasSttModel && !cfg.hasLlmModel && !cfg.hasEmbedModel) return
        store.setAiStatus(recordingId, AiStatus.QUEUED)
        recordPendingJobs(listOf(recordingId), CallProcessingWorker.MODE_PROCESS_SINGLE, force)
        submitWork(
            ids = listOf(recordingId),
            mode = CallProcessingWorker.MODE_PROCESS_SINGLE,
            force = force,
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
    }

    /** Enqueues all unprocessed calls (plus already-transcribed calls missing embeddings when configured). */
    fun enqueueAllUnprocessed() {
        val cfg = settings.flow.value
        val recordings = store.recordings.value
        val toProcess = if (cfg.hasSttModel) {
            recordings
                .filter { it.aiStatus == AiStatus.NONE || it.aiStatus == AiStatus.ERROR || it.transcript.isNullOrBlank() }
                .map { it.id }
        } else if (cfg.hasLlmModel) {
            recordings
                .filter { !it.transcript.isNullOrBlank() && it.summary.isNullOrBlank() }
                .map { it.id }
        } else {
            emptyList()
        }

        if (toProcess.isNotEmpty()) {
            for (id in toProcess) store.setAiStatus(id, AiStatus.QUEUED)
            recordPendingJobs(toProcess, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false)
            submitWork(
                ids = toProcess,
                mode = CallProcessingWorker.MODE_PROCESS_SINGLE,
                force = false,
                policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
            )
        }

        if (cfg.hasEmbedModel) {
            reindexMissingEmbeddings()
        }
    }

    /** Re-indexes already-transcribed calls whose chunks lack vector embeddings (e.g. after importing an embed model). */
    fun reindexMissingEmbeddings() {
        if (!settings.flow.value.hasEmbedModel) return
        val ids = store.findRecordingIdsMissingEmbeddings()
        if (ids.isEmpty()) return
        recordPendingJobs(ids, CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false)
        submitWork(
            ids = ids,
            mode = CallProcessingWorker.MODE_REINDEX_EMBEDDINGS,
            force = false,
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
    }

    /**
     * Immediately starts all queued AI jobs, bypassing low-battery and charging WorkManager
     * constraints for this run. If [priorityRecordingId] is provided, that recording is placed
     * first in the queue.
     */
    fun processPendingNow(priorityRecordingId: Long? = null) {
        val queuedFromStore = store.recordings.value
            .filter { it.aiStatus == AiStatus.QUEUED }
            .map { QueuedAiJob(it.id, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false) }

        val combinedJobs = synchronized(queueLock) {
            val all = ArrayList<QueuedAiJob>(pendingJobs.size + queuedFromStore.size + 1)
            all.addAll(pendingJobs.values)
            for (fallback in queuedFromStore) {
                if (fallback.recordingId !in pendingJobs) {
                    all.add(fallback)
                }
            }
            if (priorityRecordingId != null && all.none { it.recordingId == priorityRecordingId }) {
                all.add(QueuedAiJob(priorityRecordingId, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false))
            }
            all
        }

        val batches = AiPowerConstraint.batchJobsForImmediateRun(
            jobs = combinedJobs,
            priorityRecordingId = priorityRecordingId,
        )
        if (batches.isEmpty()) return

        if (priorityRecordingId != null) {
            val rec = store.getById(priorityRecordingId)
            if (rec != null && rec.aiStatus != AiStatus.QUEUED) {
                store.setAiStatus(priorityRecordingId, AiStatus.QUEUED)
            }
        }

        val totalIds = batches.sumOf { it.recordingIds.size }
        synchronized(queueLock) {
            pendingJobs.clear()
            for (batch in batches) {
                for (id in batch.recordingIds) {
                    pendingJobs[id] = QueuedAiJob(id, batch.mode, batch.force)
                }
            }
        }

        val requests = batches.map { batch ->
            buildWorkRequest(
                ids = batch.recordingIds,
                mode = batch.mode,
                force = batch.force,
                constraints = Constraints.NONE,
            )
        }

        var continuation = workManager.beginUniqueWork(
            CallProcessingWorker.UNIQUE_WORK_NAME,
            ExistingWorkPolicy.REPLACE,
            requests.first(),
        )
        for (idx in 1 until requests.size) {
            continuation = continuation.then(requests[idx])
        }
        continuation.enqueue()

        DiagLog.log("ai: power constraint bypassed by user (jobs=$totalIds)")
        val cur = _state.value
        _state.value = cur.copy(
            pendingCount = totalIds,
            waitingReason = null,
            batteryPercent = null,
            detailLabel = if (cur.activeRecordingId == null) "Starting on-device AI…" else cur.detailLabel,
        )
    }

    /** Cancels any pending or running background AI work and resets queued states cleanly. */
    fun cancelAll() {
        synchronized(queueLock) { pendingJobs.clear() }
        workManager.cancelUniqueWork(CallProcessingWorker.UNIQUE_WORK_NAME)
        for (rec in store.recordings.value) {
            if (rec.aiStatus in setOf(AiStatus.QUEUED, AiStatus.TRANSCRIBING, AiStatus.SUMMARIZING, AiStatus.INDEXING)) {
                val fallback = if (rec.hasAiNotes) AiStatus.DONE else AiStatus.NONE
                store.setAiStatus(rec.id, fallback)
            }
        }
        _state.value = ProcessingState()
    }

    /** Runs the full local pipeline for one recording (invoked sequentially from [CallProcessingWorker]). */
    suspend fun processRecordingNow(recordingId: Long, force: Boolean = false) = withContext(Dispatchers.IO) {
        val rec = store.getById(recordingId) ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val cfg = settings.flow.value

        try {
            if (force) {
                store.clearAiNotes(recordingId)
            }
            var transcript = if (force) "" else rec.transcript.orEmpty()
            var segments = if (force) emptyList() else rec.segments

            // Stage 1: Audio decode + optional Diarization + Speech-to-Text (0% -> 72%)
            val hasLlm = cfg.llmModelPath?.takeIf { File(it).exists() } != null
            val hasEmbed = cfg.embedModelPath?.takeIf { File(it).exists() } != null
            val sttWeight = when {
                hasLlm && hasEmbed -> 0.72f
                hasLlm -> 0.75f
                hasEmbed -> 0.85f
                else -> 0.96f
            }

            if (force || transcript.isBlank()) {
                val sttDescriptor = modelManager.resolveSttDescriptor(cfg.sttModelPath)
                    ?: error("No valid Speech-to-Text model configured.")
                val diarizationDescriptor = modelManager.resolveDiarizationDescriptor(cfg.diarizationModelPath)
                updateActive(recordingId, AiStatus.TRANSCRIBING, detail = "Decoding audio…", progress = 0.03f)
                val tempWav = File(appContext.cacheDir, "ai_wav_$recordingId.wav")
                try {
                    DiagLog.log("ai: decode start (id=$recordingId)")
                    AudioWavDecoder.decodeTo16kMonoWav(appContext, rec.contentUri, tempWav)
                    val out = transcriptionEngine.transcribe(
                        wavFile = tempWav,
                        model = sttDescriptor,
                        languageCode = cfg.sttLanguage,
                        threadOverride = cfg.sttThreads,
                        diarization = diarizationDescriptor,
                        diarizationSpeakers = cfg.diarizationSpeakers,
                        onProgress = { detail, stageFraction ->
                            val overall = stageFraction?.let { (0.04f + it.coerceIn(0f, 1f) * (sttWeight - 0.04f)) }
                            updateProgress(recordingId, AiStatus.TRANSCRIBING, detail = detail, progress = overall)
                        },
                    )
                    transcript = out.fullText
                    segments = out.segments
                    store.saveTranscript(recordingId, transcript, segments, out.language)
                    DiagLog.log("ai: stt done (id=$recordingId, segments=${segments.size})")
                } finally {
                    tempWav.delete()
                }
            }

            if (transcript.isBlank()) {
                store.markAiDone(recordingId)
                return@withContext
            }

            // Stage 2: Optional LLM Summarization (72% -> 92%)
            val llmPath = cfg.llmModelPath?.takeIf { File(it).exists() }
            if (llmPath != null && (force || rec.summary.isNullOrBlank())) {
                updateActive(
                    recordingId,
                    AiStatus.SUMMARIZING,
                    detail = "Summarizing call & key points…",
                    progress = (sttWeight + 0.05f).coerceAtMost(0.88f),
                )
                val summaryInput = if (segments.any { it.speaker != null }) {
                    segments.joinToString("\n") { seg ->
                        val prefix = seg.speaker?.let { "Speaker ${it + 1}: " }.orEmpty()
                        "$prefix${seg.text}"
                    }
                } else {
                    transcript
                }
                val summary = summarizationEngine.summarize(
                    transcript = summaryInput,
                    callTitle = rec.title,
                    modelPath = llmPath,
                    backendPreference = cfg.llmBackend,
                )
                if (summary.summary.isNotBlank() || summary.keyPoints.isNotEmpty()) {
                    store.saveSummary(recordingId, summary.summary, summary.keyPoints)
                }
                DiagLog.log("ai: summarize done (id=$recordingId, points=${summary.keyPoints.size})")
            }

            // Stage 3: Chunking + optional semantic embeddings (92% -> 100%)
            val baseChunks = TranscriptChunker.chunk(
                recordingId = recordingId,
                segments = segments,
                fallbackTranscript = transcript,
            )
            updateActive(
                recordingId,
                AiStatus.INDEXING,
                detail = if (hasEmbed) "Indexing ${baseChunks.size} chunks for Smart Search…" else "Saving search index…",
                progress = 0.93f,
            )
            val embedPath = cfg.embedModelPath?.takeIf { File(it).exists() }
            val finalChunks = if (embedPath != null && baseChunks.isNotEmpty()) {
                val vectors = embeddingEngine.embedTexts(
                    texts = baseChunks.map { ModelFormatDetector.formatEmbedDocument(embedPath, it.text) },
                    embedModelPath = embedPath,
                )
                baseChunks.mapIndexed { idx, chunk ->
                    chunk.copy(embedding = vectors.getOrNull(idx)?.takeIf { it.isNotEmpty() })
                }
            } else {
                baseChunks
            }
            store.replaceChunks(recordingId, finalChunks)
            store.markAiDone(recordingId)
            updateProgress(recordingId, AiStatus.DONE, detail = "Done", progress = 1f)
            DiagLog.log("ai: done (id=$recordingId, chunks=${finalChunks.size})")
        } catch (t: Throwable) {
            val msg = t.message?.take(240) ?: t.javaClass.simpleName
            DiagLog.log("ai: error (id=$recordingId, type=${t.javaClass.simpleName})")
            store.setAiStatus(recordingId, AiStatus.ERROR, msg)
            _state.value = _state.value.copy(lastError = msg)
        } finally {
            removePendingJob(recordingId)
        }
    }

    /** Generates embeddings for an already-transcribed recording without re-running STT or LLM. */
    suspend fun reindexRecordingEmbeddings(recordingId: Long) = withContext(Dispatchers.IO) {
        val rec = store.getById(recordingId) ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val transcript = rec.transcript?.takeIf { it.isNotBlank() } ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val embedPath = settings.flow.value.embedModelPath?.takeIf { File(it).exists() } ?: run {
            removePendingJob(recordingId)
            return@withContext
        }

        try {
            updateActive(recordingId, AiStatus.INDEXING, detail = "Indexing embeddings for Smart Search…", progress = 0.25f)
            val existing = store.loadChunksForRecording(recordingId)
            val baseChunks = existing.ifEmpty {
                TranscriptChunker.chunk(recordingId, rec.segments, fallbackTranscript = transcript)
            }
            if (baseChunks.isEmpty()) return@withContext
            updateProgress(recordingId, AiStatus.INDEXING, detail = "Embedding ${baseChunks.size} chunks…", progress = 0.55f)
            val vectors = embeddingEngine.embedTexts(
                texts = baseChunks.map { ModelFormatDetector.formatEmbedDocument(embedPath, it.text) },
                embedModelPath = embedPath,
            )
            val embedded = baseChunks.mapIndexed { idx, chunk ->
                chunk.copy(embedding = vectors.getOrNull(idx)?.takeIf { it.isNotEmpty() })
            }
            store.replaceChunks(recordingId, embedded)
            store.markAiDone(recordingId)
            DiagLog.log("ai: reindex embed done (id=$recordingId, chunks=${embedded.size})")
        } catch (t: Throwable) {
            DiagLog.log("ai: reindex embed error (id=$recordingId, type=${t.javaClass.simpleName})")
            store.setAiStatus(recordingId, AiStatus.DONE)
        } finally {
            removePendingJob(recordingId)
        }
    }

    internal suspend fun onWorkerFinished(wasStopped: Boolean = false) {
        releaseCachedModels()
        val remaining = synchronized(queueLock) { pendingJobs.size }
        val cur = _state.value
        _state.value = cur.copy(
            activeRecordingId = null,
            activeStage = AiStatus.NONE,
            detailLabel = if (remaining > 0 && cur.waitingReason == null) cur.detailLabel else null,
            progress = null,
            pendingCount = if (wasStopped) maxOf(cur.pendingCount, remaining) else remaining,
        )
    }

    /** Hybrid on-device Smart Search (lexical + optional semantic vector + optional LLM keyword expansion). */
    suspend fun smartSearch(query: String, useAiExpansion: Boolean = false): List<SearchHit> =
        withContext(Dispatchers.IO) {
            val trimmed = query.trim()
            if (trimmed.isEmpty()) return@withContext emptyList()

            val cfg = settings.flow.value
            val recordings = store.recordings.value
            val chunks = store.loadAllChunks()

            val embedPath = cfg.embedModelPath?.takeIf { File(it).exists() }
            val queryVector = if (embedPath != null && chunks.any { it.embedding != null }) {
                runCatching {
                    embeddingEngine.embedQuery(ModelFormatDetector.formatEmbedQuery(embedPath, trimmed), embedPath)
                }.getOrNull()
            } else {
                null
            }

            val expanded = if (useAiExpansion && queryVector == null) {
                val llmPath = cfg.llmModelPath?.takeIf { File(it).exists() }
                if (llmPath != null) {
                    runCatching {
                        summarizationEngine.expandQueryKeywords(trimmed, llmPath, cfg.llmBackend)
                    }.getOrDefault(emptyList())
                } else {
                    emptyList()
                }
            } else {
                emptyList()
            }

            SmartSearchEngine.search(
                query = trimmed,
                recordings = recordings,
                chunks = chunks,
                queryEmbedding = queryVector,
                expandedKeywords = expanded,
            )
        }

    private fun updateActive(
        recordingId: Long,
        stage: AiStatus,
        detail: String? = null,
        progress: Float? = null,
    ) {
        store.setAiStatus(recordingId, stage)
        _state.value = _state.value.copy(
            activeRecordingId = recordingId,
            activeStage = stage,
            detailLabel = detail,
            progress = progress,
            waitingReason = null,
            batteryPercent = null,
            lastError = null,
        )
    }

    private fun updateProgress(
        recordingId: Long,
        stage: AiStatus,
        detail: String?,
        progress: Float?,
    ) {
        _state.value = _state.value.copy(
            activeRecordingId = recordingId,
            activeStage = stage,
            detailLabel = detail,
            progress = progress,
        )
    }

    private fun recordPendingJobs(ids: List<Long>, mode: String, force: Boolean) {
        synchronized(queueLock) {
            for (id in ids) {
                val existing = pendingJobs[id]
                val mergedMode = if (
                    existing?.mode == CallProcessingWorker.MODE_PROCESS_SINGLE ||
                    mode == CallProcessingWorker.MODE_PROCESS_SINGLE
                ) {
                    CallProcessingWorker.MODE_PROCESS_SINGLE
                } else {
                    mode
                }
                pendingJobs[id] = QueuedAiJob(
                    recordingId = id,
                    mode = mergedMode,
                    force = (existing?.force == true) || force,
                )
            }
        }
    }

    private fun removePendingJob(recordingId: Long) {
        val remaining = synchronized(queueLock) {
            pendingJobs.remove(recordingId)
            pendingJobs.size
        }
        val cur = _state.value
        if (cur.pendingCount != remaining) {
            _state.value = cur.copy(pendingCount = remaining)
        }
    }

    private fun submitWork(
        ids: List<Long>,
        mode: String,
        force: Boolean,
        policy: ExistingWorkPolicy,
    ) {
        val cfg = settings.flow.value
        val constraints = Constraints.Builder()
            .setRequiresBatteryNotLow(true)
            .setRequiresCharging(cfg.processOnlyWhileCharging)
            .build()
        val request = buildWorkRequest(
            ids = ids,
            mode = mode,
            force = force,
            constraints = constraints,
        )
        val pendingTotal = synchronized(queueLock) { pendingJobs.size }.coerceAtLeast(ids.size)
        val cur = _state.value
        val battery = if (cur.activeRecordingId == null) readBatteryStatus() else null
        val waitReason = battery?.let {
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = true,
                requiresCharging = cfg.processOnlyWhileCharging,
                battery = it,
            )
        }
        _state.value = cur.copy(
            pendingCount = pendingTotal,
            waitingReason = if (cur.activeRecordingId == null) waitReason else null,
            batteryPercent = if (cur.activeRecordingId == null && waitReason != null) battery.batteryPercent else null,
        )
        workManager.enqueueUniqueWork(CallProcessingWorker.UNIQUE_WORK_NAME, policy, request)
    }

    private fun buildWorkRequest(
        ids: List<Long>,
        mode: String,
        force: Boolean,
        constraints: Constraints,
    ): OneTimeWorkRequest = OneTimeWorkRequestBuilder<CallProcessingWorker>()
        .setConstraints(constraints)
        .setInputData(
            workDataOf(
                CallProcessingWorker.KEY_MODE to mode,
                CallProcessingWorker.KEY_RECORDING_IDS to ids.toLongArray(),
                CallProcessingWorker.KEY_FORCE to force,
            )
        )
        .build()

    @OptIn(ExperimentalCoroutinesApi::class)
    private fun startObservingWorkAndPower() {
        observerScope.launch {
            runCatching {
                var sawActiveWork = false
                workManager
                    .getWorkInfosForUniqueWorkFlow(CallProcessingWorker.UNIQUE_WORK_NAME)
                    .flatMapLatest { infos ->
                        val hasRunning = infos.any { it.state == WorkInfo.State.RUNNING }
                        val hasWaiting = infos.any {
                            it.state == WorkInfo.State.ENQUEUED || it.state == WorkInfo.State.BLOCKED
                        }
                        if (hasWaiting && !hasRunning) {
                            observeBatteryStatusFlow().map { battery -> infos to battery }
                        } else {
                            flowOf(infos to null)
                        }
                    }
                    .collect { (infos, battery) ->
                        val hasRunning = infos.any { it.state == WorkInfo.State.RUNNING }
                        val enqueuedInfos = infos.filter {
                            it.state == WorkInfo.State.ENQUEUED || it.state == WorkInfo.State.BLOCKED
                        }
                        val hasActive = hasRunning || enqueuedInfos.isNotEmpty()
                        if (hasActive) {
                            sawActiveWork = true
                        }

                        if (hasRunning) {
                            val cur = _state.value
                            if (cur.waitingReason != null || cur.batteryPercent != null) {
                                _state.value = cur.copy(waitingReason = null, batteryPercent = null)
                            }
                        } else if (enqueuedInfos.isNotEmpty()) {
                            val nextInfo = enqueuedInfos.firstOrNull { it.state == WorkInfo.State.ENQUEUED }
                                ?: enqueuedInfos.first()
                            val constraints = nextInfo.constraints
                            val snap = battery ?: readBatteryStatus()
                            val reason = snap?.let {
                                AiPowerConstraint.evaluateWaitReason(
                                    requiresBatteryNotLow = constraints.requiresBatteryNotLow(),
                                    requiresCharging = constraints.requiresCharging(),
                                    battery = it,
                                )
                            }
                            val queuedInStore = store.recordings.value.count { it.aiStatus == AiStatus.QUEUED }
                            val trackedPending = synchronized(queueLock) { pendingJobs.size }
                            val effectivePending = maxOf(trackedPending, queuedInStore, enqueuedInfos.size)
                            val cur = _state.value
                            _state.value = cur.copy(
                                pendingCount = effectivePending,
                                waitingReason = if (cur.activeRecordingId == null) reason else null,
                                batteryPercent = if (cur.activeRecordingId == null && reason != null) snap.batteryPercent else null,
                            )
                        } else if (sawActiveWork) {
                            sawActiveWork = false
                            val cur = _state.value
                            if (cur.activeRecordingId == null) {
                                synchronized(queueLock) { pendingJobs.clear() }
                                _state.value = cur.copy(
                                    pendingCount = 0,
                                    waitingReason = null,
                                    batteryPercent = null,
                                    detailLabel = null,
                                )
                            }
                        }
                    }
            }.onFailure {
                DiagLog.log("ai: work observer unavailable (${it.javaClass.simpleName})")
            }
        }
    }

    private fun observeBatteryStatusFlow(): Flow<BatteryStatusSnapshot?> = callbackFlow {
        trySend(readBatteryStatus())
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(context: Context?, intent: Intent?) {
                trySend(parseBatteryIntent(intent))
            }
        }
        val filter = IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        val registered = runCatching {
            ContextCompat.registerReceiver(appContext, receiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
            true
        }.getOrDefault(false)
        awaitClose {
            if (registered) {
                runCatching { appContext.unregisterReceiver(receiver) }
            }
        }
    }

    private fun readBatteryStatus(): BatteryStatusSnapshot? = runCatching {
        val intent = appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        parseBatteryIntent(intent)
    }.getOrNull()

    private fun parseBatteryIntent(intent: Intent?): BatteryStatusSnapshot? {
        if (intent == null) return null
        return AiPowerConstraint.fromBatteryExtras(
            level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1),
            scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, -1),
            status = intent.getIntExtra(BatteryManager.EXTRA_STATUS, -1),
            plugged = intent.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0),
            batteryLowExtra = intent.getBooleanExtra(BatteryManager.EXTRA_BATTERY_LOW, false),
            statusCharging = BatteryManager.BATTERY_STATUS_CHARGING,
            statusFull = BatteryManager.BATTERY_STATUS_FULL,
        )
    }
}

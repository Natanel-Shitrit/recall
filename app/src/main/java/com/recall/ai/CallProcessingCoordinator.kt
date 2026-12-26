package com.recall.ai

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
import com.recall.data.AiStatus
import com.recall.data.DiagLog
import com.recall.data.RecordingStore
import com.recall.data.SettingsStore
import com.recall.data.TranscriptSegment
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.flow.flatMapLatest
import kotlinx.coroutines.flow.flowOf
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong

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
    private val voiceProfile: VoiceProfileStore? = null,
    private val releaseCachedModels: suspend () -> Unit = {},
    private val audioDecoder: (Context, android.net.Uri, File, Boolean) -> Unit = { ctx, uri, wav, cond ->
        AudioWavDecoder.decodeTo16kMonoWav(
            context = ctx,
            sourceUri = uri,
            outputWav = wav,
            applyConditioning = cond,
        )
    },
    observeWorkManager: Boolean = true,
) {
    private val appContext = context.applicationContext
    private val workManager: WorkManager by lazy { WorkManager.getInstance(appContext) }
    private val queuePrefs by lazy {
        appContext.getSharedPreferences(QUEUE_PREFS_NAME, Context.MODE_PRIVATE)
    }
    private val observerScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    private val queueLock = Any()
    private val pendingJobs = LinkedHashMap<Long, QueuedAiJob>()
    private val runGeneration = AtomicLong(0L)

    @Volatile
    private var lastEnqueueNanos: Long = 0L

    @Volatile
    private var lastBypassNanos: Long = 0L

    @Volatile
    private var lastBypassPriorityId: Long? = null

    @Volatile
    private var lastWaitingHadPowerConstraints: Boolean = false

    private val _state = MutableStateFlow(ProcessingState())
    val state: StateFlow<ProcessingState> = _state

    init {
        loadPersistedQueue()
        pruneOrphanedTempWavs()
        if (observeWorkManager) {
            startObservingWorkAndPower()
            startObservingPowerPolicy()
        }
    }

    /** Deletes orphaned `ai_wav_*.wav` temp files left behind by process kills / OOMs. */
    private fun pruneOrphanedTempWavs() {
        runCatching {
            val cutoffMs = System.currentTimeMillis() - 3_600_000L
            appContext.cacheDir
                .listFiles { f -> f.isFile && f.name.startsWith("ai_wav_") && f.name.endsWith(".wav") }
                ?.forEach { f ->
                    if (f.lastModified() < cutoffMs) f.delete()
                }
        }
    }

    /** Enqueues a single recording for on-device transcription / summarization / indexing. */
    fun enqueueRecording(recordingId: Long, force: Boolean = false, skipConditioning: Boolean = true) {
        val cfg = settings.flow.value
        if (!cfg.hasSttModel && !cfg.hasLlmModel && !cfg.hasEmbedModel) return
        if (_state.value.activeRecordingId == recordingId) return
        val alreadyCovered = synchronized(queueLock) {
            val existing = pendingJobs[recordingId]
            existing != null &&
                existing.mode == CallProcessingWorker.MODE_PROCESS_SINGLE &&
                existing.skipConditioning == skipConditioning &&
                (existing.force || !force)
        }
        if (alreadyCovered) return

        store.setAiStatus(recordingId, AiStatus.QUEUED)
        recordPendingJobs(listOf(recordingId), CallProcessingWorker.MODE_PROCESS_SINGLE, force, skipConditioning)
        submitBatches(
            batches = listOf(
                QueuedAiJobBatch(
                    mode = CallProcessingWorker.MODE_PROCESS_SINGLE,
                    force = force,
                    recordingIds = listOf(recordingId),
                    skipConditioning = skipConditioning,
                )
            ),
            constraints = currentPowerConstraints(cfg.processOnlyWhileCharging),
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
    }

    /** Enqueues a batch of recordings (e.g. newly synced calls) in one SQLite transaction & work chain. */
    fun enqueueRecordings(recordingIds: List<Long>, force: Boolean = false): Int {
        if (recordingIds.isEmpty()) return 0
        val cfg = settings.flow.value
        if (!cfg.hasSttModel && !cfg.hasLlmModel && !cfg.hasEmbedModel) return 0
        val activeId = _state.value.activeRecordingId
        val filtered = synchronized(queueLock) {
            recordingIds.distinct().filter { id ->
                if (id == activeId) return@filter false
                val existing = pendingJobs[id]
                existing == null ||
                    existing.mode != CallProcessingWorker.MODE_PROCESS_SINGLE ||
                    (!existing.force && force)
            }
        }
        if (filtered.isEmpty()) return 0

        store.setAiStatusBatch(filtered, AiStatus.QUEUED)
        recordPendingJobs(filtered, CallProcessingWorker.MODE_PROCESS_SINGLE, force, skipConditioning = true)
        val batches = AiPowerConstraint.batchJobsForImmediateRun(
            jobs = filtered.map {
                QueuedAiJob(it, CallProcessingWorker.MODE_PROCESS_SINGLE, force, skipConditioning = true)
            },
        )
        submitBatches(
            batches = batches,
            constraints = currentPowerConstraints(cfg.processOnlyWhileCharging),
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
        return filtered.size
    }

    /**
     * Enqueues all unprocessed calls (plus already-transcribed calls missing embeddings when configured).
     * Returns the number of recordings added to the queue.
     */
    fun enqueueAllUnprocessed(): Int {
        val cfg = settings.flow.value
        val recordings = store.recordings.value
        val toProcess = if (cfg.hasSttModel) {
            recordings
                .filter { it.aiStatus == AiStatus.NONE || it.aiStatus == AiStatus.ERROR }
                .map { it.id }
        } else if (cfg.hasLlmModel) {
            recordings
                .filter {
                    it.aiStatus !in IN_PROGRESS_STATUSES &&
                        !it.transcript.isNullOrBlank() &&
                        it.summary.isNullOrBlank()
                }
                .map { it.id }
        } else {
            emptyList()
        }

        val queuedMain = enqueueRecordings(toProcess, force = false)
        val queuedEmbed = if (cfg.hasEmbedModel) reindexMissingEmbeddings() else 0
        return queuedMain + queuedEmbed
    }

    /**
     * Re-indexes already-transcribed calls whose chunks lack vector embeddings.
     * Returns the number of recordings added to the re-index queue.
     */
    fun reindexMissingEmbeddings(): Int {
        val cfg = settings.flow.value
        if (!cfg.hasEmbedModel) return 0
        val activeId = _state.value.activeRecordingId
        val ids = store.findRecordingIdsMissingEmbeddings().filter { id ->
            id != activeId && synchronized(queueLock) { id !in pendingJobs }
        }
        if (ids.isEmpty()) return 0

        recordPendingJobs(ids, CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false)
        val batches = AiPowerConstraint.batchJobsForImmediateRun(
            jobs = ids.map { QueuedAiJob(it, CallProcessingWorker.MODE_REINDEX_EMBEDDINGS, force = false) },
        )
        submitBatches(
            batches = batches,
            constraints = currentPowerConstraints(cfg.processOnlyWhileCharging),
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
        return ids.size
    }

    /**
     * Immediately starts all queued AI jobs, bypassing low-battery and charging WorkManager
     * constraints for this run. If [priorityRecordingId] is provided, that recording is placed
     * first in the queue.
     */
    fun processPendingNow(priorityRecordingId: Long? = null) {
        if (_state.value.activeRecordingId != null) return
        val nowNanos = System.nanoTime()
        synchronized(queueLock) {
            if (
                lastBypassNanos != 0L &&
                (nowNanos - lastBypassNanos) < BYPASS_DEBOUNCE_NANOS &&
                lastBypassPriorityId == priorityRecordingId
            ) {
                return
            }
        }

        val existingIds = store.recordings.value.mapTo(HashSet()) { it.id }
        val queuedFromStore = store.recordings.value
            .filter { it.aiStatus == AiStatus.QUEUED }
            .map { QueuedAiJob(it.id, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false, skipConditioning = true) }

        val combinedJobs = synchronized(queueLock) {
            val all = ArrayList<QueuedAiJob>(pendingJobs.size + queuedFromStore.size + 1)
            for (job in pendingJobs.values) {
                if (job.recordingId in existingIds) all.add(job)
            }
            for (fallback in queuedFromStore) {
                if (fallback.recordingId !in pendingJobs) {
                    all.add(fallback)
                }
            }
            if (
                priorityRecordingId != null &&
                priorityRecordingId in existingIds &&
                all.none { it.recordingId == priorityRecordingId }
            ) {
                all.add(QueuedAiJob(priorityRecordingId, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false, skipConditioning = true))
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
                    pendingJobs[id] = QueuedAiJob(id, batch.mode, batch.force, batch.skipConditioning)
                }
            }
            persistPendingJobsLocked()
            lastEnqueueNanos = nowNanos
            lastBypassNanos = nowNanos
            lastBypassPriorityId = priorityRecordingId
            lastWaitingHadPowerConstraints = false
        }

        enqueueWorkBatches(batches, Constraints.NONE, ExistingWorkPolicy.REPLACE)

        DiagLog.log("ai: power constraint bypassed by user (jobs=$totalIds)")
        _state.update { cur ->
            cur.copy(
                pendingCount = totalIds,
                waitingReason = null,
                batteryPercent = null,
                detailLabel = if (cur.activeRecordingId == null) STARTING_LABEL else cur.detailLabel,
            )
        }
    }

    /** Removes deleted recording IDs from the pending queue and cancels ghost work if none remain. */
    fun onRecordingsDeleted(deletedIds: Collection<Long>) {
        if (deletedIds.isEmpty()) return
        val deletedSet = deletedIds.toHashSet()
        val remainingJobs = synchronized(queueLock) {
            var removedAny = false
            for (id in deletedSet) {
                if (pendingJobs.remove(id) != null) removedAny = true
            }
            if (!removedAny) return
            persistPendingJobsLocked()
            pendingJobs.values.toList()
        }

        val curActive = _state.value.activeRecordingId
        if (remainingJobs.isEmpty() && curActive == null) {
            runCatching { workManager.cancelUniqueWork(CallProcessingWorker.UNIQUE_WORK_NAME) }
            lastWaitingHadPowerConstraints = false
            _state.update { cur ->
                if (cur.activeRecordingId != null) {
                    cur.copy(pendingCount = 0)
                } else {
                    cur.copy(
                        pendingCount = 0,
                        waitingReason = null,
                        batteryPercent = null,
                        detailLabel = null,
                    )
                }
            }
        } else {
            _state.update { cur -> cur.copy(pendingCount = remainingJobs.size) }
            if (curActive == null && remainingJobs.isNotEmpty() && lastWaitingHadPowerConstraints) {
                val cfg = settings.flow.value
                val batches = AiPowerConstraint.batchJobsForImmediateRun(remainingJobs)
                submitBatches(
                    batches = batches,
                    constraints = currentPowerConstraints(cfg.processOnlyWhileCharging),
                    policy = ExistingWorkPolicy.REPLACE,
                )
            }
        }
    }

    /** Prunes any pending queue entries whose recordings no longer exist in [RecordingStore]. */
    fun pruneDeletedRecordings() {
        val existingIds = store.recordings.value.mapTo(HashSet()) { it.id }
        val staleIds = synchronized(queueLock) {
            pendingJobs.keys.filter { it !in existingIds }
        }
        if (staleIds.isNotEmpty()) {
            onRecordingsDeleted(staleIds)
        }
    }

    /** Cancels any pending or running background AI work and resets queued states cleanly. */
    fun cancelAll() {
        runGeneration.incrementAndGet()
        synchronized(queueLock) {
            pendingJobs.clear()
            persistPendingJobsLocked()
            lastBypassNanos = 0L
            lastBypassPriorityId = null
            lastWaitingHadPowerConstraints = false
        }
        runCatching { workManager.cancelUniqueWork(CallProcessingWorker.UNIQUE_WORK_NAME) }
        store.resetStatusesToFallback(IN_PROGRESS_STATUSES)
        _state.value = ProcessingState()
    }

    /** Enqueues LLM re-summarization for an already-transcribed recording (e.g. after manual edits). */
    fun enqueueResummarize(recordingId: Long) {
        val cfg = settings.flow.value
        if (!cfg.hasLlmModel) return
        if (_state.value.activeRecordingId == recordingId) return
        store.setAiStatus(recordingId, AiStatus.QUEUED)
        recordPendingJobs(listOf(recordingId), CallProcessingWorker.MODE_RESUMMARIZE, force = true, skipConditioning = true)
        submitBatches(
            batches = listOf(
                QueuedAiJobBatch(
                    mode = CallProcessingWorker.MODE_RESUMMARIZE,
                    force = true,
                    recordingIds = listOf(recordingId),
                    skipConditioning = true,
                )
            ),
            constraints = currentPowerConstraints(cfg.processOnlyWhileCharging),
            policy = ExistingWorkPolicy.APPEND_OR_REPLACE,
        )
    }

    /**
     * Marks [speaker] on [recordingId] as the phone owner ("Me"), learns their stored TitaNet
     * voiceprint if available, and auto-tags matching speakers on other calls.
     */
    suspend fun markSpeakerAsMe(recordingId: Long, speaker: Int): Int = withContext(Dispatchers.IO) {
        store.setOwnerSpeaker(recordingId, speaker, manual = true)
        val voices = store.loadSpeakerVoices(recordingId)
        val vec = voices[speaker]
        var updatedOthers = 0
        if (vec != null && voiceProfile != null) {
            val updatedProfile = voiceProfile.addSample(vec)
            updatedOthers = store.matchOwnerAcrossCalls(updatedProfile)
            DiagLog.log("voice: learned owner sample (count=${voiceProfile.sampleCount.value}, matchedCalls=$updatedOthers)")
        }
        updatedOthers
    }

    /** Clears the owner ("Me") marker on a single recording without erasing the learned profile. */
    suspend fun unmarkSpeakerAsMe(recordingId: Long) = withContext(Dispatchers.IO) {
        store.setOwnerSpeaker(recordingId, speaker = null, manual = true)
    }

    /** Erases the local "Me" voiceprint and clears automatic (non-manual) owner tags across calls. */
    suspend fun forgetMyVoice() = withContext(Dispatchers.IO) {
        voiceProfile?.clear()
        store.clearAutoOwners()
        DiagLog.log("voice: cleared owner voiceprint")
    }

    /** Saves user-edited transcript segments and refreshes search chunks synchronously. */
    suspend fun saveEditedSegments(
        recordingId: Long,
        segments: List<TranscriptSegment>,
        mergedFromSpeaker: Int? = null,
        mergedIntoSpeaker: Int? = null,
    ) = withContext(Dispatchers.IO) {
        val fullText = TranscriptEditOps.rebuildFullText(segments)
        store.updateSegments(
            id = recordingId,
            segments = segments,
            edited = true,
            mergedFromSpeaker = mergedFromSpeaker,
            mergedIntoSpeaker = mergedIntoSpeaker,
        )
        val chunks = TranscriptChunker.chunk(recordingId, segments, fallbackTranscript = fullText)
        store.replaceChunks(recordingId, chunks)
    }

    /** Runs the full local pipeline for one recording (invoked sequentially from [CallProcessingWorker]). */
    suspend fun processRecordingNow(
        recordingId: Long,
        force: Boolean = false,
        skipConditioning: Boolean = true,
    ) = withContext(Dispatchers.IO) {
        val gen = runGeneration.get()
        val rec = store.getById(recordingId) ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val cfg = settings.flow.value
        var shouldRemovePending = true

        try {
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen)) return@withContext

            if (force) {
                store.clearAiNotes(recordingId)
            }
            var transcript = if (force) "" else rec.transcript.orEmpty()
            var segments = if (force) emptyList() else rec.segments
            var detectedLanguage: String? = if (force) null else rec.language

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
                updateActive(recordingId, AiStatus.TRANSCRIBING, gen = gen, detail = "Decoding audio…", progress = 0.03f)
                val tempWav = File(appContext.cacheDir, "ai_wav_$recordingId.wav")
                try {
                    DiagLog.log("ai: decode start (id=$recordingId, conditioning=${!skipConditioning})")
                    audioDecoder(appContext, rec.contentUri, tempWav, !skipConditioning)
                    currentCoroutineContext().ensureActive()
                    if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

                    val ownerVec = voiceProfile?.load()
                    val out = transcriptionEngine.transcribe(
                        wavFile = tempWav,
                        model = sttDescriptor,
                        languageCode = cfg.sttLanguage,
                        threadOverride = cfg.sttThreads,
                        diarization = diarizationDescriptor,
                        diarizationSpeakers = cfg.diarizationSpeakers,
                        enableVoiceSplit = cfg.enableVoiceSplit,
                        ownerVoiceprint = ownerVec,
                        onProgress = { detail, stageFraction ->
                            if (!isCancelledRun(gen)) {
                                val overall = stageFraction?.let { (0.04f + it.coerceIn(0f, 1f) * (sttWeight - 0.04f)) }
                                updateProgress(recordingId, AiStatus.TRANSCRIBING, gen = gen, detail = detail, progress = overall)
                            }
                        },
                    )
                    currentCoroutineContext().ensureActive()
                    if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

                    val rules = store.corrections.value
                    val correctedSegments = if (rules.isNotEmpty() && out.segments.isNotEmpty()) {
                        CommonCorrectionsEngine.applyToSegments(out.segments, rules)
                    } else {
                        out.segments
                    }
                    transcript = if (correctedSegments.isNotEmpty()) {
                        TranscriptEditOps.rebuildFullText(correctedSegments)
                    } else if (rules.isNotEmpty()) {
                        CommonCorrectionsEngine.apply(out.fullText, rules)
                    } else {
                        out.fullText
                    }
                    segments = correctedSegments
                    detectedLanguage = out.language
                    store.saveTranscript(recordingId, transcript, segments, out.language)
                    if (out.speakerVoices.isNotEmpty()) {
                        val matchedOwner = if (ownerVec != null) {
                            VoiceMatcher.pickOwner(ownerVec, out.speakerVoices, narrowband = out.isNarrowband)
                        } else {
                            null
                        }
                        store.saveSpeakerVoices(recordingId, out.speakerVoices, ownerSpeaker = matchedOwner)
                    }
                    DiagLog.log("ai: stt done (id=$recordingId, segments=${segments.size}, voices=${out.speakerVoices.size})")
                } finally {
                    tempWav.delete()
                }
            }

            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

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
                    gen = gen,
                    detail = "Summarizing call & key points…",
                    progress = (sttWeight + 0.05f).coerceAtMost(0.88f),
                )
                val summary = summarizationEngine.summarize(
                    transcript = transcript,
                    callTitle = rec.title,
                    modelPath = llmPath,
                    backendPreference = cfg.llmBackend,
                    segments = segments,
                    detectedLanguage = detectedLanguage,
                    summaryLanguageSetting = cfg.summaryLanguage,
                )
                currentCoroutineContext().ensureActive()
                if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

                if (summary.summary.isNotBlank() || summary.keyPoints.isNotEmpty() || summary.topic.isNotBlank()) {
                    store.saveSummary(recordingId, summary.summary, summary.keyPoints, topic = summary.topic)
                }
                DiagLog.log("ai: summarize done (id=$recordingId, points=${summary.keyPoints.size}, topic=${summary.topic.isNotBlank()})")
            }

            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

            // Stage 3: Chunking + optional semantic embeddings (92% -> 100%)
            val baseChunks = TranscriptChunker.chunk(
                recordingId = recordingId,
                segments = segments,
                fallbackTranscript = transcript,
            )
            updateActive(
                recordingId,
                AiStatus.INDEXING,
                gen = gen,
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
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

            store.replaceChunks(recordingId, finalChunks)
            store.markAiDone(recordingId)
            DiagLog.log("ai: done (id=$recordingId, chunks=${finalChunks.size})")
        } catch (e: CancellationException) {
            if (!isCancelledRun(gen)) {
                // WorkManager stopped the worker (e.g. power constraint or OS preemption): keep it queued for retry.
                shouldRemovePending = false
                if (store.getById(recordingId) != null) {
                    store.setAiStatus(recordingId, AiStatus.QUEUED)
                }
            }
            throw e
        } catch (t: Throwable) {
            if (!isCancelledRun(gen) && store.getById(recordingId) != null) {
                val msg = t.message?.take(240) ?: t.javaClass.simpleName
                DiagLog.log("ai: error (id=$recordingId, type=${t.javaClass.simpleName})")
                store.setAiStatus(recordingId, AiStatus.ERROR, msg)
                _state.update { it.copy(lastError = msg) }
            }
        } finally {
            if (shouldRemovePending) {
                removePendingJob(recordingId)
            }
        }
    }

    /** Re-summarizes an already-transcribed call (e.g. after inline transcript edits) without re-running STT. */
    suspend fun resummarizeRecordingNow(recordingId: Long) = withContext(Dispatchers.IO) {
        val gen = runGeneration.get()
        val rec = store.getById(recordingId) ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val transcript = rec.transcript?.takeIf { it.isNotBlank() } ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        val cfg = settings.flow.value
        val llmPath = cfg.llmModelPath?.takeIf { File(it).exists() } ?: run {
            removePendingJob(recordingId)
            return@withContext
        }
        var shouldRemovePending = true
        try {
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen)) return@withContext
            updateActive(recordingId, AiStatus.SUMMARIZING, gen = gen, detail = "Updating summary & topic…", progress = 0.35f)
            val summary = summarizationEngine.summarize(
                transcript = transcript,
                callTitle = rec.title,
                modelPath = llmPath,
                backendPreference = cfg.llmBackend,
                segments = rec.segments,
                detectedLanguage = rec.language,
                summaryLanguageSetting = cfg.summaryLanguage,
            )
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext
            if (summary.summary.isNotBlank() || summary.keyPoints.isNotEmpty() || summary.topic.isNotBlank()) {
                store.saveSummary(recordingId, summary.summary, summary.keyPoints, topic = summary.topic)
            }
            store.markAiDone(recordingId)
            DiagLog.log("ai: resummarize done (id=$recordingId, points=${summary.keyPoints.size})")
        } catch (e: CancellationException) {
            if (!isCancelledRun(gen)) {
                shouldRemovePending = false
                if (store.getById(recordingId) != null) {
                    store.setAiStatus(recordingId, AiStatus.DONE)
                }
            }
            throw e
        } catch (t: Throwable) {
            if (!isCancelledRun(gen) && store.getById(recordingId) != null) {
                val msg = t.message?.take(240) ?: t.javaClass.simpleName
                DiagLog.log("ai: resummarize error (id=$recordingId, type=${t.javaClass.simpleName})")
                // Preserve DONE status since the transcript itself is intact; surface failure via lastError.
                store.setAiStatus(recordingId, AiStatus.DONE)
                _state.update { it.copy(lastError = msg) }
            }
        } finally {
            if (shouldRemovePending) {
                removePendingJob(recordingId)
            }
        }
    }

    /** Generates embeddings for an already-transcribed recording without re-running STT or LLM. */
    suspend fun reindexRecordingEmbeddings(recordingId: Long) = withContext(Dispatchers.IO) {
        val gen = runGeneration.get()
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
        var shouldRemovePending = true

        try {
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen)) return@withContext

            updateActive(recordingId, AiStatus.INDEXING, gen = gen, detail = "Indexing embeddings for Smart Search…", progress = 0.25f)
            val existing = store.loadChunksForRecording(recordingId)
            val baseChunks = existing.ifEmpty {
                TranscriptChunker.chunk(recordingId, rec.segments, fallbackTranscript = transcript)
            }
            if (baseChunks.isEmpty()) return@withContext
            updateProgress(recordingId, AiStatus.INDEXING, gen = gen, detail = "Embedding ${baseChunks.size} chunks…", progress = 0.55f)
            val vectors = embeddingEngine.embedTexts(
                texts = baseChunks.map { ModelFormatDetector.formatEmbedDocument(embedPath, it.text) },
                embedModelPath = embedPath,
            )
            currentCoroutineContext().ensureActive()
            if (isCancelledRun(gen) || store.getById(recordingId) == null) return@withContext

            val embedded = baseChunks.mapIndexed { idx, chunk ->
                chunk.copy(embedding = vectors.getOrNull(idx)?.takeIf { it.isNotEmpty() })
            }
            store.replaceChunks(recordingId, embedded)
            store.markAiDone(recordingId)
            DiagLog.log("ai: reindex embed done (id=$recordingId, chunks=${embedded.size})")
        } catch (e: CancellationException) {
            if (!isCancelledRun(gen)) {
                shouldRemovePending = false
                if (store.getById(recordingId) != null) {
                    store.setAiStatus(recordingId, AiStatus.DONE)
                }
            }
            throw e
        } catch (t: Throwable) {
            if (!isCancelledRun(gen) && store.getById(recordingId) != null) {
                DiagLog.log("ai: reindex embed error (id=$recordingId, type=${t.javaClass.simpleName})")
                store.setAiStatus(recordingId, AiStatus.DONE)
            }
        } finally {
            if (shouldRemovePending) {
                removePendingJob(recordingId)
            }
        }
    }

    internal suspend fun onWorkerFinished(wasStopped: Boolean = false) {
        releaseCachedModels()
        val remaining = synchronized(queueLock) { pendingJobs.size }
        _state.update { cur ->
            val keepStartingLabel = remaining > 0 && cur.waitingReason == null && cur.detailLabel == STARTING_LABEL
            cur.copy(
                activeRecordingId = null,
                activeStage = AiStatus.NONE,
                detailLabel = if (keepStartingLabel) cur.detailLabel else null,
                progress = null,
                pendingCount = if (wasStopped) maxOf(cur.pendingCount, remaining) else remaining,
            )
        }
    }

    internal suspend fun markInterruptedBatchFailed(recordingIds: List<Long>) = withContext(Dispatchers.IO) {
        val msg = "Processing was interrupted repeatedly (out of memory or native error). Tap Re-process to try again."
        for (id in recordingIds) {
            removePendingJob(id)
            if (store.getById(id) != null) {
                store.setAiStatus(id, AiStatus.ERROR, msg)
            }
        }
        onWorkerFinished(wasStopped = false)
        _state.update { it.copy(lastError = msg) }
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

    private fun isCancelledRun(gen: Long): Boolean = runGeneration.get() != gen

    private fun updateActive(
        recordingId: Long,
        stage: AiStatus,
        gen: Long,
        detail: String? = null,
        progress: Float? = null,
    ) {
        if (isCancelledRun(gen)) return
        // Set activeRecordingId BEFORE writing SQLite so WorkInfo observer never mistakes it for an orphan.
        _state.update { cur ->
            if (isCancelledRun(gen)) {
                cur
            } else {
                cur.copy(
                    activeRecordingId = recordingId,
                    activeStage = stage,
                    detailLabel = detail,
                    progress = progress,
                    waitingReason = null,
                    batteryPercent = null,
                    lastError = null,
                )
            }
        }
        if (!isCancelledRun(gen)) {
            store.setAiStatus(recordingId, stage)
        }
    }

    private fun updateProgress(
        recordingId: Long,
        stage: AiStatus,
        gen: Long,
        detail: String?,
        progress: Float?,
    ) {
        if (isCancelledRun(gen)) return
        _state.update { cur ->
            if (isCancelledRun(gen)) {
                cur
            } else {
                cur.copy(
                    activeRecordingId = recordingId,
                    activeStage = stage,
                    detailLabel = detail,
                    progress = progress,
                )
            }
        }
    }

    private fun loadPersistedQueue() {
        runCatching {
            val raw = queuePrefs.getString(KEY_PENDING_JOBS, null)
            val restored = QueuedAiJobCodec.decode(raw)
            if (restored.isNotEmpty()) {
                synchronized(queueLock) {
                    for (job in restored) {
                        pendingJobs[job.recordingId] = job
                    }
                }
            }
        }
    }

    private fun persistPendingJobsLocked() {
        runCatching {
            if (pendingJobs.isEmpty()) {
                queuePrefs.edit().remove(KEY_PENDING_JOBS).apply()
            } else {
                queuePrefs.edit().putString(KEY_PENDING_JOBS, QueuedAiJobCodec.encode(pendingJobs.values)).apply()
            }
        }
    }

    private fun recordPendingJobs(
        ids: List<Long>,
        mode: String,
        force: Boolean,
        skipConditioning: Boolean = true,
    ) {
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
                    skipConditioning = skipConditioning,
                )
            }
            persistPendingJobsLocked()
        }
    }

    private fun removePendingJob(recordingId: Long) {
        val remaining = synchronized(queueLock) {
            if (pendingJobs.remove(recordingId) != null) {
                persistPendingJobsLocked()
            }
            pendingJobs.size
        }
        _state.update { cur ->
            if (cur.pendingCount != remaining) cur.copy(pendingCount = remaining) else cur
        }
    }

    private fun currentPowerConstraints(requireCharging: Boolean): Constraints =
        Constraints.Builder()
            .setRequiresBatteryNotLow(true)
            .setRequiresCharging(requireCharging)
            .build()

    private fun submitBatches(
        batches: List<QueuedAiJobBatch>,
        constraints: Constraints,
        policy: ExistingWorkPolicy,
    ) {
        if (batches.isEmpty()) return
        val totalBatchIds = batches.sumOf { it.recordingIds.size }
        val pendingTotal = synchronized(queueLock) {
            lastEnqueueNanos = System.nanoTime()
            lastWaitingHadPowerConstraints = constraints.requiresBatteryNotLow() || constraints.requiresCharging()
            pendingJobs.size
        }.coerceAtLeast(totalBatchIds)

        val battery = if (_state.value.activeRecordingId == null) readBatteryStatus() else null
        val waitReason = battery?.let {
            AiPowerConstraint.evaluateWaitReason(
                requiresBatteryNotLow = constraints.requiresBatteryNotLow(),
                requiresCharging = constraints.requiresCharging(),
                battery = it,
            )
        }
        _state.update { cur ->
            cur.copy(
                pendingCount = pendingTotal,
                waitingReason = if (cur.activeRecordingId == null) waitReason else null,
                batteryPercent = if (cur.activeRecordingId == null && waitReason != null) battery.batteryPercent else null,
            )
        }
        enqueueWorkBatches(batches, constraints, policy)
    }

    private fun enqueueWorkBatches(
        batches: List<QueuedAiJobBatch>,
        constraints: Constraints,
        policy: ExistingWorkPolicy,
    ) {
        val requests = batches.map { batch ->
            buildWorkRequest(
                ids = batch.recordingIds,
                mode = batch.mode,
                force = batch.force,
                skipConditioning = batch.skipConditioning,
                constraints = constraints,
            )
        }
        var continuation = workManager.beginUniqueWork(
            CallProcessingWorker.UNIQUE_WORK_NAME,
            policy,
            requests.first(),
        )
        for (idx in 1 until requests.size) {
            continuation = continuation.then(requests[idx])
        }
        continuation.enqueue()
    }

    private fun buildWorkRequest(
        ids: List<Long>,
        mode: String,
        force: Boolean,
        skipConditioning: Boolean,
        constraints: Constraints,
    ): OneTimeWorkRequest = OneTimeWorkRequestBuilder<CallProcessingWorker>()
        .setConstraints(constraints)
        .setInputData(
            workDataOf(
                CallProcessingWorker.KEY_MODE to mode,
                CallProcessingWorker.KEY_RECORDING_IDS to ids.toLongArray(),
                CallProcessingWorker.KEY_FORCE to force,
                CallProcessingWorker.KEY_SKIP_CONDITIONING to skipConditioning,
            )
        )
        .build()

    private fun startObservingPowerPolicy() {
        observerScope.launch {
            runCatching {
                settings.flow
                    .map { it.processOnlyWhileCharging }
                    .distinctUntilChanged()
                    .drop(1)
                    .collect { requireCharging ->
                        reapplyPowerConstraintsIfWaiting(requireCharging)
                    }
            }
        }
    }

    private fun reapplyPowerConstraintsIfWaiting(requireCharging: Boolean) {
        if (_state.value.activeRecordingId != null) return
        if (!lastWaitingHadPowerConstraints) return

        val existingIds = store.recordings.value.mapTo(HashSet()) { it.id }
        val queuedFromStore = store.recordings.value
            .filter { it.aiStatus == AiStatus.QUEUED }
            .map { QueuedAiJob(it.id, CallProcessingWorker.MODE_PROCESS_SINGLE, force = false, skipConditioning = true) }
        val jobs = synchronized(queueLock) {
            val all = ArrayList<QueuedAiJob>(pendingJobs.size + queuedFromStore.size)
            for (job in pendingJobs.values) {
                if (job.recordingId in existingIds) all.add(job)
            }
            for (fallback in queuedFromStore) {
                if (fallback.recordingId !in pendingJobs) all.add(fallback)
            }
            all
        }
        if (jobs.isEmpty()) return

        val batches = AiPowerConstraint.batchJobsForImmediateRun(jobs)
        DiagLog.log("ai: power policy updated while waiting (chargingOnly=$requireCharging, jobs=${jobs.size})")
        submitBatches(
            batches = batches,
            constraints = currentPowerConstraints(requireCharging),
            policy = ExistingWorkPolicy.REPLACE,
        )
    }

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
                            lastWaitingHadPowerConstraints = false
                            val trackedPending = synchronized(queueLock) { pendingJobs.size }
                            val queuedInStore = store.recordings.value.count { it.aiStatus == AiStatus.QUEUED }
                            val effectivePending = maxOf(trackedPending, queuedInStore)
                            _state.update { cur ->
                                val nextPending = maxOf(cur.pendingCount, effectivePending)
                                if (cur.waitingReason != null || cur.batteryPercent != null || cur.pendingCount != nextPending) {
                                    cur.copy(
                                        pendingCount = nextPending,
                                        waitingReason = null,
                                        batteryPercent = null,
                                    )
                                } else {
                                    cur
                                }
                            }
                        } else if (enqueuedInfos.isNotEmpty()) {
                            val persistedIds = synchronized(queueLock) { pendingJobs.keys.toHashSet() }
                            val orphaned = AiPowerConstraint.orphanedStatusesToReset(
                                hasRunningWork = false,
                                hasEnqueuedWork = true,
                                hasActiveLocalRecording = _state.value.activeRecordingId != null,
                                withinRecentEnqueueGraceWindow = false,
                            )
                            if (orphaned.isNotEmpty()) {
                                val reconciled = store.resetStatusesToFallback(
                                    statuses = orphaned,
                                    overrideToQueuedIds = persistedIds,
                                )
                                if (reconciled > 0) {
                                    DiagLog.log("ai: reconciled $reconciled interrupted status(es)")
                                }
                            }

                            val nextInfo = enqueuedInfos.firstOrNull { it.state == WorkInfo.State.ENQUEUED }
                                ?: enqueuedInfos.first()
                            val constraints = nextInfo.constraints
                            lastWaitingHadPowerConstraints =
                                constraints.requiresBatteryNotLow() || constraints.requiresCharging()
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
                            _state.update { cur ->
                                cur.copy(
                                    pendingCount = effectivePending,
                                    waitingReason = if (cur.activeRecordingId == null) reason else null,
                                    batteryPercent = if (cur.activeRecordingId == null && reason != null) snap.batteryPercent else null,
                                )
                            }
                        } else {
                            lastWaitingHadPowerConstraints = false
                            val withinGrace = synchronized(queueLock) {
                                pendingJobs.isNotEmpty() &&
                                    (System.nanoTime() - lastEnqueueNanos) < ENQUEUE_GRACE_WINDOW_NANOS
                            }
                            val toReset = AiPowerConstraint.orphanedStatusesToReset(
                                hasRunningWork = false,
                                hasEnqueuedWork = false,
                                hasActiveLocalRecording = _state.value.activeRecordingId != null,
                                withinRecentEnqueueGraceWindow = withinGrace,
                            )
                            if (toReset.isNotEmpty()) {
                                val reconciled = store.resetStatusesToFallback(toReset)
                                if (reconciled > 0) {
                                    DiagLog.log("ai: reconciled $reconciled orphaned status(es)")
                                }
                            }
                            if (sawActiveWork || (!withinGrace && _state.value.activeRecordingId == null)) {
                                sawActiveWork = false
                                if (_state.value.activeRecordingId == null && !withinGrace) {
                                    synchronized(queueLock) {
                                        if (pendingJobs.isNotEmpty()) {
                                            pendingJobs.clear()
                                            persistPendingJobsLocked()
                                        }
                                        lastBypassNanos = 0L
                                        lastBypassPriorityId = null
                                    }
                                    _state.update { cur ->
                                        if (cur.activeRecordingId != null) {
                                            cur
                                        } else if (
                                            cur.pendingCount != 0 ||
                                            cur.waitingReason != null ||
                                            cur.batteryPercent != null ||
                                            cur.detailLabel != null
                                        ) {
                                            cur.copy(
                                                pendingCount = 0,
                                                waitingReason = null,
                                                batteryPercent = null,
                                                detailLabel = null,
                                            )
                                        } else {
                                            cur
                                        }
                                    }
                                }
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

    private companion object {
        const val QUEUE_PREFS_NAME = "ai_pending_queue"
        const val KEY_PENDING_JOBS = "pending_jobs"
        const val STARTING_LABEL = "Starting on-device AI…"
        const val ENQUEUE_GRACE_WINDOW_NANOS = 2_000_000_000L
        const val BYPASS_DEBOUNCE_NANOS = 1_500_000_000L
        val IN_PROGRESS_STATUSES = setOf(
            AiStatus.QUEUED,
            AiStatus.TRANSCRIBING,
            AiStatus.SUMMARIZING,
            AiStatus.INDEXING,
        )
    }
}

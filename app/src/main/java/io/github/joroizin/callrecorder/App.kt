package io.github.joroizin.callrecorder

import android.app.Application
import android.content.Context
import android.os.Process
import android.os.SystemClock
import io.github.joroizin.callrecorder.ai.CallProcessingCoordinator
import io.github.joroizin.callrecorder.ai.LocalAiRuntime
import io.github.joroizin.callrecorder.ai.ModelManager
import io.github.joroizin.callrecorder.data.CallRecordingsScanner
import io.github.joroizin.callrecorder.data.DiagLog
import io.github.joroizin.callrecorder.data.RecordingStore
import io.github.joroizin.callrecorder.data.SettingsStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.yield

class App : Application() {
    lateinit var settings: SettingsStore
        private set
    lateinit var store: RecordingStore
        private set
    lateinit var modelManager: ModelManager
        private set
    lateinit var aiRuntime: LocalAiRuntime
        private set
    lateinit var aiCoordinator: CallProcessingCoordinator
        private set

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val _scanning = MutableStateFlow(false)
    val scanning: StateFlow<Boolean> = _scanning

    @Volatile
    private var lastSyncFinishedAtMs: Long = 0L
    private var durationProbeJob: Job? = null
    private val unprobableUris = java.util.Collections.synchronizedSet(HashSet<String>())

    override fun onCreate() {
        super.onCreate()
        DiagLog.init(this)
        settings = SettingsStore(this)
        store = RecordingStore(this)
        modelManager = ModelManager(this)
        aiRuntime = LocalAiRuntime(this)
        aiCoordinator = CallProcessingCoordinator(
            context = this,
            store = store,
            settings = settings,
            modelManager = modelManager,
            transcriptionEngine = aiRuntime,
            summarizationEngine = aiRuntime,
            embeddingEngine = aiRuntime,
            releaseCachedModels = { aiRuntime.releaseCachedModels() },
        )
    }

    /**
     * Incrementally syncs recordings from `Recordings/CallRecordings`.
     *
     * Phase 1 (fast): Reads folder listing, reuses cached metadata for unchanged files, and
     * runs a single batched CallLog query for new files so the UI updates immediately.
     * Phase 2 (background): Lazily probes audio durations for any newly added files whose
     * duration wasn't provided by the content provider, committing in small batches.
     */
    fun syncRecordingsAsync(force: Boolean = true) {
        if (_scanning.value) return
        val now = SystemClock.elapsedRealtime()
        if (!force && lastSyncFinishedAtMs > 0L && now - lastSyncFinishedAtMs < AUTO_SYNC_COOLDOWN_MS) {
            return
        }

        scope.launch {
            _scanning.value = true
            var newlyAddedIds: List<Long> = emptyList()
            try {
                val existing = store.existingByUriSnapshot()
                val discovered = CallRecordingsScanner.scan(this@App, settings.flow.value, existing)
                newlyAddedIds = store.syncDiscovered(discovered)
                lastSyncFinishedAtMs = SystemClock.elapsedRealtime()
                DiagLog.log("sync: found ${discovered.size} recording(s), ${newlyAddedIds.size} new")
            } catch (e: Exception) {
                DiagLog.log("sync error: ${e.message}")
            } finally {
                _scanning.value = false
            }

            launchMissingDurationProbe()

            aiCoordinator.pruneDeletedRecordings()

            val cfg = settings.flow.value
            if (cfg.autoProcessNewCalls && cfg.hasSttModel && newlyAddedIds.isNotEmpty()) {
                aiCoordinator.enqueueRecordings(newlyAddedIds)
            }
        }
    }

    private fun launchMissingDurationProbe() {
        if (durationProbeJob?.isActive == true) return
        val missing = store.recordings.value.filter { it.durationMs <= 0L && it.uri !in unprobableUris }
        if (missing.isEmpty()) return

        durationProbeJob = scope.launch {
            runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND) }
            val batch = HashMap<Long, Long>(DURATION_LATER_BATCH_SIZE)
            var flushedFirstBatch = false
            for (rec in missing) {
                yield()
                val duration = CallRecordingsScanner.probeDurationMs(this@App, rec.contentUri)
                if (duration > 0L) {
                    batch[rec.id] = duration
                } else {
                    unprobableUris.add(rec.uri)
                }
                val threshold = if (flushedFirstBatch) DURATION_LATER_BATCH_SIZE else DURATION_FIRST_BATCH_SIZE
                if (batch.size >= threshold) {
                    store.updateDurations(batch)
                    batch.clear()
                    flushedFirstBatch = true
                }
            }
            if (batch.isNotEmpty()) {
                store.updateDurations(batch)
            }
        }
    }

    private companion object {
        const val AUTO_SYNC_COOLDOWN_MS = 10_000L
        const val DURATION_FIRST_BATCH_SIZE = 25
        const val DURATION_LATER_BATCH_SIZE = 150
    }
}

val Context.app: App get() = applicationContext as App

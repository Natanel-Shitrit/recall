package com.recall.ai

import android.content.Context
import androidx.test.core.app.ApplicationProvider
import com.recall.data.AiStatus
import com.recall.data.Direction
import com.recall.data.DiscoveredAudioFile
import com.recall.data.LlmBackendPreference
import com.recall.data.RecordingStore
import com.recall.data.SettingsStore
import com.recall.data.TranscriptSegment
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class CallProcessingCoordinatorTest {

    private lateinit var context: Context
    private lateinit var store: RecordingStore
    private lateinit var settings: SettingsStore
    private lateinit var modelManager: ModelManager
    private lateinit var voiceProfile: VoiceProfileStore

    @Before
    fun setUp() {
        context = ApplicationProvider.getApplicationContext()
        store = RecordingStore(context, dbName = "test_call_notes_${System.nanoTime()}.db")
        settings = SettingsStore(context)
        modelManager = ModelManager(context)
        voiceProfile = VoiceProfileStore(context)
        voiceProfile.clear()

        // Create dummy on-disk model files so File(path).exists() checks pass cleanly
        val sttDir = File(modelManager.modelsDir, "stt_ivrit-whisper-large-v3-turbo").apply { mkdirs() }
        File(sttDir, "encoder.int8.onnx").writeBytes(byteArrayOf(1))
        File(sttDir, "decoder.fp16.onnx").writeBytes(byteArrayOf(1))
        File(sttDir, "tokens.txt").writeText("a\n")
        val llmFile = File(modelManager.modelsDir, "llm_gemma3.gguf").apply { writeBytes(byteArrayOf(1)) }
        val embFile = File(modelManager.modelsDir, "embed_bge-m3.gguf").apply { writeBytes(byteArrayOf(1)) }

        settings.update {
            it.copy(
                sttModelPath = sttDir.absolutePath,
                sttModelName = "Fake Whisper",
                llmModelPath = llmFile.absolutePath,
                llmModelName = "Fake Gemma",
                embedModelPath = embFile.absolutePath,
                embedModelName = "Fake BGE",
            )
        }
    }

    private val seededFiles = ArrayList<DiscoveredAudioFile>()

    private fun seedRecording(uri: String, name: String): Long {
        seededFiles += DiscoveredAudioFile(
            uri = uri,
            fileName = "call_${seededFiles.size + 1}.ogg",
            mimeType = "audio/ogg",
            startedAt = 1_765_000_000_000L + seededFiles.size * 1_000L,
            durationMs = 45_000L,
            direction = Direction.INCOMING,
            number = "+972501234567",
            name = name,
            sizeBytes = 12_345L,
            lastModified = 1_765_000_000_000L,
        )
        val added = store.syncDiscovered(seededFiles.toList())
        return added.single()
    }

    @Test
    fun fullPipelineAppliesCorrectionsSavesTopicVoicesAndLearnsOwnerAcrossCalls() = runBlocking {
        // Seed a Common Correction before transcribing
        store.upsertCorrection("גוגל קלאוד", "Google Cloud")

        val ownerVec = floatArrayOf(1f, 0f, 0f)
        val callerVec = floatArrayOf(0f, 1f, 0f)

        var lastOwnerPassed: FloatArray? = null
        val fakeStt = object : TranscriptionEngine {
            override suspend fun transcribe(
                wavFile: File,
                model: SttModelDescriptor,
                languageCode: String,
                threadOverride: Int,
                diarization: DiarizationModelDescriptor?,
                diarizationSpeakers: Int,
                enableVoiceSplit: Boolean,
                ownerVoiceprint: FloatArray?,
                onProgress: (detail: String, fraction: Float?) -> Unit,
            ): TranscriptOutput {
                lastOwnerPassed = ownerVoiceprint
                onProgress("Transcribing…", 0.5f)
                return TranscriptOutput(
                    fullText = "שלום דיברנו על גוגל קלאוד בסדר גמור",
                    language = "he",
                    segments = listOf(
                        TranscriptSegment("שלום דיברנו על גוגל קלאוד", 0L, 4_000L, speaker = 0),
                        TranscriptSegment("בסדר גמור", 4_200L, 6_000L, speaker = 1),
                    ),
                    speakerVoices = mapOf(0 to ownerVec, 1 to callerVec),
                )
            }
        }
        val fakeLlm = object : SummarizationEngine {
            override suspend fun summarize(
                transcript: String,
                callTitle: String,
                modelPath: String,
                backendPreference: LlmBackendPreference,
                segments: List<TranscriptSegment>,
                detectedLanguage: String?,
                summaryLanguageSetting: String,
            ): SummaryResult = SummaryResult(
                summary = "שוחחנו על ההתקנה ב-Google Cloud.",
                keyPoints = listOf("לבדוק את ההרשאות"),
                topic = "התקנת Google Cloud",
            )

            override suspend fun expandQueryKeywords(
                query: String,
                modelPath: String,
                backendPreference: LlmBackendPreference,
            ): List<String> = emptyList()
        }
        val fakeEmbed = object : EmbeddingEngine {
            override suspend fun embedTexts(texts: List<String>, embedModelPath: String): List<FloatArray> =
                texts.map { floatArrayOf(0.6f, 0.8f) }

            override suspend fun embedQuery(query: String, embedModelPath: String): FloatArray =
                floatArrayOf(0.6f, 0.8f)
        }

        val coordinator = CallProcessingCoordinator(
            context = context,
            store = store,
            settings = settings,
            modelManager = modelManager,
            transcriptionEngine = fakeStt,
            summarizationEngine = fakeLlm,
            embeddingEngine = fakeEmbed,
            voiceProfile = voiceProfile,
            audioDecoder = { _, _, wav, _ -> wav.writeBytes(byteArrayOf(0, 1)) },
            observeWorkManager = false,
        )

        val id1 = seedRecording("content://test/call_1", "דני כהן")
        val id2 = seedRecording("content://test/call_2", "מאיה לוי")

        coordinator.processRecordingNow(id1, force = true, skipConditioning = true)
        coordinator.processRecordingNow(id2, force = true, skipConditioning = true)

        val rec1 = store.getById(id1)!!
        assertEquals(AiStatus.DONE, rec1.aiStatus)
        assertEquals("התקנת Google Cloud", rec1.topic)
        assertTrue(rec1.transcript!!.contains("Google Cloud"))
        assertEquals(listOf("לבדוק את ההרשאות"), rec1.keyPoints)
        assertNull(rec1.ownerSpeaker)

        // Marking speaker 0 as "Me" on call 1 automatically tags speaker 0 on call 2!
        val matchedOthers = coordinator.markSpeakerAsMe(id1, speaker = 0)
        assertEquals(1, matchedOthers)
        assertEquals(1, voiceProfile.sampleCount.value)
        assertEquals(0, store.getById(id1)!!.ownerSpeaker)
        assertEquals(0, store.getById(id2)!!.ownerSpeaker)

        // Future call automatically passes ownerVoiceprint INTO diarization and picks up ownerSpeaker = 0!
        val id3 = seedRecording("content://test/call_3", "אבי ישראלי")
        coordinator.processRecordingNow(id3, force = true, skipConditioning = true)
        assertNotNull("Expected enrolled owner voiceprint passed into TranscriptionEngine", lastOwnerPassed)
        assertEquals(0, store.getById(id3)!!.ownerSpeaker)

        // Forgetting voice clears automatic owner labels while preserving manual ones
        coordinator.forgetMyVoice()
        assertEquals(0, voiceProfile.sampleCount.value)
        assertEquals(0, store.getById(id1)!!.ownerSpeaker)
        assertNull(store.getById(id2)!!.ownerSpeaker)
        assertNull(store.getById(id3)!!.ownerSpeaker)
    }

    @Test
    fun cancelAllMidTranscriptionStopsPipelineCleanly() = runBlocking {
        val slowStt = object : TranscriptionEngine {
            override suspend fun transcribe(
                wavFile: File,
                model: SttModelDescriptor,
                languageCode: String,
                threadOverride: Int,
                diarization: DiarizationModelDescriptor?,
                diarizationSpeakers: Int,
                enableVoiceSplit: Boolean,
                ownerVoiceprint: FloatArray?,
                onProgress: (detail: String, fraction: Float?) -> Unit,
            ): TranscriptOutput {
                onProgress("Transcribing…", 0.25f)
                delay(500)
                return TranscriptOutput(
                    fullText = "Should not be saved",
                    language = "en",
                    segments = emptyList(),
                )
            }
        }
        val noopLlm = object : SummarizationEngine {
            override suspend fun summarize(
                transcript: String,
                callTitle: String,
                modelPath: String,
                backendPreference: LlmBackendPreference,
                segments: List<TranscriptSegment>,
                detectedLanguage: String?,
                summaryLanguageSetting: String,
            ) = SummaryResult("", emptyList())

            override suspend fun expandQueryKeywords(
                query: String,
                modelPath: String,
                backendPreference: LlmBackendPreference,
            ) = emptyList<String>()
        }
        val noopEmbed = object : EmbeddingEngine {
            override suspend fun embedTexts(texts: List<String>, embedModelPath: String) = emptyList<FloatArray>()
            override suspend fun embedQuery(query: String, embedModelPath: String) = null
        }

        val coordinator = CallProcessingCoordinator(
            context = context,
            store = store,
            settings = settings,
            modelManager = modelManager,
            transcriptionEngine = slowStt,
            summarizationEngine = noopLlm,
            embeddingEngine = noopEmbed,
            voiceProfile = voiceProfile,
            audioDecoder = { _, _, wav, _ -> wav.writeBytes(byteArrayOf(0, 1)) },
            observeWorkManager = false,
        )

        val id = seedRecording("content://test/cancel_call", "Test Caller")
        val job = launch { coordinator.processRecordingNow(id, force = true, skipConditioning = true) }
        delay(80)
        coordinator.cancelAll()
        job.join()

        val rec = store.getById(id)!!
        assertEquals(AiStatus.NONE, rec.aiStatus)
        assertNull(rec.transcript)
        assertNotNull(rec)
    }

    @Test
    fun upgradesLegacyV5DatabaseMissingV2ColumnsWithoutDataLoss() {
        val dbName = "legacy_v5_${System.nanoTime()}.db"
        val dbFile = context.getDatabasePath(dbName)
        dbFile.parentFile?.mkdirs()
        android.database.sqlite.SQLiteDatabase.openOrCreateDatabase(dbFile, null).use { raw ->
            raw.execSQL(
                "CREATE TABLE recordings (" +
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, uri TEXT NOT NULL UNIQUE, file_name TEXT NOT NULL, " +
                    "mime_type TEXT NOT NULL DEFAULT 'audio/*', started_at INTEGER NOT NULL, " +
                    "duration_ms INTEGER NOT NULL DEFAULT 0, direction TEXT NOT NULL DEFAULT 'UNKNOWN', " +
                    "number TEXT, name TEXT, size_bytes INTEGER NOT NULL DEFAULT 0, " +
                    "last_modified INTEGER NOT NULL DEFAULT 0, starred INTEGER NOT NULL DEFAULT 0, " +
                    "transcript TEXT, transcript_segments TEXT, language TEXT, summary TEXT, key_points TEXT, " +
                    "ai_status TEXT NOT NULL DEFAULT 'NONE', ai_error TEXT, ai_processed_at INTEGER NOT NULL DEFAULT 0)"
            )
            raw.execSQL(
                "INSERT INTO recordings (uri, file_name, started_at, name, transcript, ai_status) " +
                    "VALUES ('content://legacy/1', 'old.ogg', 1765000000000, 'Legacy Caller', 'Hello', 'DONE')"
            )
            raw.version = 5
        }

        val upgradedStore = RecordingStore(context, eagerLoad = true, dbName = dbName)
        assertEquals(1, upgradedStore.recordings.value.size)
        assertEquals("Legacy Caller", upgradedStore.recordings.value.single().name)
        assertEquals("Hello", upgradedStore.recordings.value.single().transcript)
    }
}

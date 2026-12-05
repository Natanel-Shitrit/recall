package io.github.joroizin.callrecorder.ai

import android.content.Context
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.k2fsa.sherpa.onnx.FastClusteringConfig
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarization
import com.k2fsa.sherpa.onnx.OfflineSpeakerDiarizationConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationModelConfig
import com.k2fsa.sherpa.onnx.OfflineSpeakerSegmentationPyannoteModelConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.llamatik.core.platform.LlamaBridge
import com.llamatik.core.platform.WhisperBridge
import io.github.joroizin.callrecorder.data.DiagLog
import io.github.joroizin.callrecorder.data.LlmBackendPreference
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File

/** Capability-specific AI engine abstractions so each stage is pluggable and unit-testable. */
interface TranscriptionEngine {
    suspend fun transcribe(
        wavFile: File,
        model: SttModelDescriptor,
        languageCode: String,
        threadOverride: Int = 0,
        diarization: DiarizationModelDescriptor? = null,
        diarizationSpeakers: Int = 2,
        onProgress: (detail: String, fraction: Float?) -> Unit = { _, _ -> },
    ): TranscriptOutput
}

interface SummarizationEngine {
    suspend fun summarize(
        transcript: String,
        callTitle: String,
        modelPath: String,
        backendPreference: LlmBackendPreference = LlmBackendPreference.AUTO,
    ): SummaryResult

    suspend fun expandQueryKeywords(
        query: String,
        modelPath: String,
        backendPreference: LlmBackendPreference = LlmBackendPreference.AUTO,
    ): List<String>
}

interface EmbeddingEngine {
    suspend fun embedTexts(texts: List<String>, embedModelPath: String): List<FloatArray>
    suspend fun embedQuery(query: String, embedModelPath: String): FloatArray?
}

/**
 * Coordinates all on-device AI runtimes (`sherpa-onnx`, `llama.cpp` / `whisper.cpp`, and `LiteRT-LM`)
 * behind a **single [Mutex]**, unloading any cached native model before loading another so RAM
 * stays strictly bounded across Pixel 6 (8 GB) through Pixel 10 Pro XL (16 GB).
 */
class LocalAiRuntime(context: Context) : TranscriptionEngine, SummarizationEngine, EmbeddingEngine {
    private val appContext = context.applicationContext
    private val lock = Mutex()
    private var loadedEmbedPath: String? = null

    private val availableCores: Int
        get() = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

    override suspend fun transcribe(
        wavFile: File,
        model: SttModelDescriptor,
        languageCode: String,
        threadOverride: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput = lock.withLock {
        unloadEmbedIfNeeded()
        val threads = AiCapabilities.recommendedSttThreads(availableCores, threadOverride)
        when (model) {
            is SttModelDescriptor.SherpaParakeet -> transcribeSherpaParakeet(wavFile, model, threads, diarization, diarizationSpeakers, onProgress)
            is SttModelDescriptor.SherpaWhisper -> transcribeSherpaWhisper(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, onProgress)
            is SttModelDescriptor.WhisperGgml -> transcribeWhisperCpp(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, onProgress)
        }
    }

    override suspend fun summarize(
        transcript: String,
        callTitle: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
    ): SummaryResult = lock.withLock {
        unloadEmbedIfNeeded()
        when (ModelFormatDetector.detectLlmFormat(modelPath)) {
            LlmModelFormat.LITERT_LM -> summarizeWithLiteRt(transcript, callTitle, modelPath, backendPreference)
            LlmModelFormat.GGUF -> summarizeWithLlamaCpp(transcript, callTitle, modelPath)
        }
    }

    override suspend fun expandQueryKeywords(
        query: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
    ): List<String> = lock.withLock {
        unloadEmbedIfNeeded()
        val trimmed = query.trim()
        if (trimmed.isEmpty()) return@withLock emptyList()
        val raw = when (ModelFormatDetector.detectLlmFormat(modelPath)) {
            LlmModelFormat.LITERT_LM -> runLiteRtPrompt(
                prompt = "Extract 4 to 8 short search keywords or synonyms in the SAME language as the query to match phone call transcripts. Output ONLY a comma-separated list of words.\nQuery: $trimmed",
                modelPath = modelPath,
                backendPreference = backendPreference,
                maxTokens = 1024,
            )
            LlmModelFormat.GGUF -> runLlamaCppKeywordExpansion(trimmed, modelPath)
        }
        raw.replace(Regex("""<think>[\s\S]*?</think>""", RegexOption.IGNORE_CASE), "")
            .split(',', '\n', ';')
            .map { it.trim().trim('"', '\'', '-', '•', '.', '*') }
            .filter { it.length >= 2 }
            .distinct()
            .take(8)
    }

    override suspend fun embedTexts(texts: List<String>, embedModelPath: String): List<FloatArray> = lock.withLock {
        if (texts.isEmpty()) return@withLock emptyList()
        ensureEmbedModelLoaded(embedModelPath)
        texts.map { text ->
            runCatching { LlamaBridge.embed(text) }.getOrDefault(FloatArray(0))
        }
    }

    override suspend fun embedQuery(query: String, embedModelPath: String): FloatArray? = lock.withLock {
        val trimmed = query.trim()
        if (trimmed.isEmpty()) return@withLock null
        ensureEmbedModelLoaded(embedModelPath)
        runCatching { LlamaBridge.embed(trimmed) }
            .getOrNull()
            ?.takeIf { it.isNotEmpty() }
    }

    /** Releases any cached embedding model (e.g. under memory pressure or after batch processing). */
    suspend fun releaseCachedModels() = lock.withLock {
        unloadEmbedIfNeeded()
    }

    // --- Diarization & STT implementations ---

    /**
     * Runs `sherpa-onnx` offline speaker diarization (pyannote segmentation + speaker embedding
     * clustering) and strictly releases its native memory before any STT model is loaded.
     */
    private fun runSpeakerDiarization(
        samples: FloatArray,
        diarization: DiarizationModelDescriptor,
        threads: Int,
        expectedSpeakers: Int,
    ): List<DiarizationTurn> {
        val numClusters = if (expectedSpeakers > 0) expectedSpeakers else -1
        // When auto-detecting on cellular audio, use a looser threshold (0.80) so telephony compression
        // and echo don't fragment 2 callers into 5-7 phantom speakers.
        val clusterThreshold = if (numClusters > 0) 0.5f else 0.80f
        DiagLog.log("ai: diarization start (threads=$threads, numClusters=$numClusters, threshold=$clusterThreshold)")
        return runCatching {
            val config = OfflineSpeakerDiarizationConfig(
                segmentation = OfflineSpeakerSegmentationModelConfig(
                    pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(model = diarization.segmentationPath),
                    numThreads = threads,
                    provider = "cpu",
                ),
                embedding = SpeakerEmbeddingExtractorConfig(
                    model = diarization.embeddingPath,
                    numThreads = threads,
                    provider = "cpu",
                ),
                clustering = FastClusteringConfig(
                    numClusters = numClusters,
                    threshold = clusterThreshold,
                ),
                minDurationOn = 0.3f,
                minDurationOff = 0.5f,
            )
            val diarizer = OfflineSpeakerDiarization(assetManager = null, config = config)
            try {
                val raw = diarizer.process(samples)
                val turns = raw.mapNotNull { seg ->
                    val s = (seg.start * 1000f).toLong().coerceAtLeast(0L)
                    val e = (seg.end * 1000f).toLong().coerceAtLeast(s)
                    if (e > s) DiarizationTurn(startMs = s, endMs = e, speaker = seg.speaker) else null
                }
                val speakerCount = turns.map { it.speaker }.distinct().size
                DiagLog.log("ai: diarization done (turns=${turns.size}, speakers=$speakerCount)")
                turns
            } finally {
                runCatching { diarizer.release() }
            }
        }.onFailure { t ->
            DiagLog.log("ai: diarization failed (${t.javaClass.simpleName}), continuing without speakers")
        }.getOrDefault(emptyList())
    }

    private fun transcribeSherpaParakeet(
        wavFile: File,
        model: SttModelDescriptor.SherpaParakeet,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
        val rawTurns = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers)
        } else {
            emptyList()
        }
        onProgress("Transcribing audio…", 0.30f)
        DiagLog.log("ai: stt sherpa-parakeet init (threads=$threads)")
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = PcmResampler.TARGET_SAMPLE_RATE, featureDim = 80),
            modelConfig = OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = model.encoderPath,
                    decoder = model.decoderPath,
                    joiner = model.joinerPath,
                ),
                tokens = model.tokensPath,
                modelType = "nemo_transducer",
                numThreads = threads,
                provider = "cpu",
            ),
        )
        val recognizer = OfflineRecognizer(assetManager = null, config = config)
        try {
            val stream = recognizer.createStream()
            try {
                stream.acceptWaveform(samples, PcmResampler.TARGET_SAMPLE_RATE)
                recognizer.decode(stream)
                val result = recognizer.getResult(stream)
                val fullText = result.text.replace(Regex("""\s+"""), " ").trim()
                val baseSegments = SherpaTokenSegmenter.toSegments(
                    fullText = fullText,
                    tokens = result.tokens,
                    timestampsSec = result.timestamps,
                )
                val segments = if (rawTurns.isNotEmpty()) {
                    DiarizationTurnMerger.assignSpeakersToSegments(baseSegments, rawTurns)
                } else {
                    baseSegments
                }
                val lang = result.lang.trim().takeIf { it.isNotEmpty() }
                return TranscriptOutput(language = lang, fullText = fullText, segments = segments)
            } finally {
                runCatching { stream.release() }
            }
        } finally {
            runCatching { recognizer.release() }
        }
    }

    private fun transcribeSherpaWhisper(
        wavFile: File,
        model: SttModelDescriptor.SherpaWhisper,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val langArg = languageCode.takeUnless { it.isBlank() || it == "auto" }.orEmpty()
        val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
        val rawTurns = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers)
        } else {
            emptyList()
        }

        // Always feed Whisper full ~16-24s conversational windows (never tiny clipped diarization slices)
        // so it preserves full context, runs 5-8x faster, and never clips trailing words at turn edges.
        // Keep maxWindowSec <= 24 so 24s + 0.5s trailing silence + 3.0s tailPaddings <= Whisper's 30s limit.
        val windows = AudioWindowSplitter.split(
            samples = samples,
            sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
            minWindowSec = 16,
            maxWindowSec = 24,
        )
        val featureDim = ModelFormatDetector.detectWhisperFeatureDim(model.encoderPath, model.rootPath)
        DiagLog.log(
            "ai: stt sherpa-whisper init (threads=$threads, mels=$featureDim, lang=${langArg.ifEmpty { "auto" }}, windows=${windows.size}, diarized=${rawTurns.isNotEmpty()})"
        )
        if (windows.isEmpty()) return TranscriptOutput(language = langArg.ifEmpty { null }, fullText = "", segments = emptyList())

        onProgress("Loading speech model…", 0.14f)
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = PcmResampler.TARGET_SAMPLE_RATE, featureDim = featureDim),
            modelConfig = OfflineModelConfig(
                whisper = OfflineWhisperModelConfig(
                    encoder = model.encoderPath,
                    decoder = model.decoderPath,
                    language = langArg,
                    task = "transcribe",
                    tailPaddings = 300,
                    enableSegmentTimestamps = true,
                ),
                tokens = model.tokensPath,
                numThreads = threads,
                provider = "cpu",
            ),
        )
        val recognizer = OfflineRecognizer(assetManager = null, config = config)
        val allSegments = ArrayList<io.github.joroizin.callrecorder.data.TranscriptSegment>()
        var detectedLang = langArg
        val trailingSilenceSamples = PcmResampler.TARGET_SAMPLE_RATE / 2 // 0.5 s silence tail prevents cutting off final word
        try {
            val totalWindows = windows.size
            for ((idx, win) in windows.withIndex()) {
                val startFrac = 0.16f + 0.80f * (idx.toFloat() / totalWindows.toFloat())
                onProgress(
                    if (totalWindows > 1) "Transcribing part ${idx + 1} of $totalWindows…" else "Transcribing audio…",
                    startFrac,
                )
                val sliceLen = win.endSample - win.startSample
                val paddedSlice = FloatArray(sliceLen + trailingSilenceSamples)
                samples.copyInto(paddedSlice, destinationOffset = 0, startIndex = win.startSample, endIndex = win.endSample)
                val stream = recognizer.createStream()
                try {
                    stream.acceptWaveform(paddedSlice, PcmResampler.TARGET_SAMPLE_RATE)
                    recognizer.decode(stream)
                    val result = recognizer.getResult(stream)
                    val text = result.text.replace(Regex("""\s+"""), " ").trim()
                    if (detectedLang.isEmpty() && result.lang.isNotBlank()) {
                        detectedLang = result.lang.trim()
                    }
                    if (text.isNotEmpty()) {
                        if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                            val sub = SherpaTokenSegmenter.toSegments(text, result.tokens, result.timestamps)
                            for (seg in sub) {
                                allSegments += seg.copy(
                                    startMs = win.startMs + seg.startMs,
                                    endMs = (win.startMs + seg.endMs).coerceAtMost(win.endMs),
                                )
                            }
                        } else {
                            val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(
                                samples = samples,
                                startSample = win.startSample,
                                endSample = win.endSample,
                                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                            )
                            val speakerBoundaries = rawTurns
                                .flatMap { listOf(it.startMs, it.endMs) }
                                .filter { it > win.startMs + 300L && it < win.endMs - 300L }
                            allSegments += SentenceSegmentSplitter.splitWindowText(
                                text = text,
                                startMs = win.startMs,
                                endMs = win.endMs,
                                speaker = null,
                                pauseTimestampsMs = (audioPauses + speakerBoundaries).distinct().sorted(),
                            )
                        }
                    }
                    val doneFrac = 0.16f + 0.84f * ((idx + 1).toFloat() / totalWindows.toFloat())
                    onProgress(
                        if (totalWindows > 1) "Transcribed part ${idx + 1} of $totalWindows" else "Transcription complete",
                        doneFrac,
                    )
                    DiagLog.log(
                        "ai: stt sherpa-whisper window ${idx + 1}/${windows.size} done (toks=${result.tokens.size}, ts=${result.timestamps.size})"
                    )
                } finally {
                    runCatching { stream.release() }
                }
            }
            val taggedSegments = if (rawTurns.isNotEmpty()) {
                DiarizationTurnMerger.assignSpeakersToSegments(allSegments, rawTurns)
            } else {
                allSegments
            }
            val fullText = taggedSegments.joinToString(" ") { it.text }.trim()
            return TranscriptOutput(
                language = detectedLang.takeIf { it.isNotEmpty() },
                fullText = fullText,
                segments = taggedSegments,
            )
        } finally {
            runCatching { recognizer.release() }
        }
    }

    private fun transcribeWhisperCpp(
        wavFile: File,
        model: SttModelDescriptor.WhisperGgml,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val rawTurns = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers)
        } else {
            emptyList()
        }
        onProgress("Transcribing audio…", 0.25f)
        val langArg = languageCode.takeUnless { it.isBlank() || it == "auto" }
        DiagLog.log("ai: stt whisper.cpp init (${File(model.rootPath).name}, lang=${langArg ?: "auto"})")
        check(WhisperBridge.initModel(model.rootPath)) {
            "Failed to initialize Whisper model: ${File(model.rootPath).name}"
        }
        val out = try {
            val rawJson = WhisperBridge.transcribeWavSegments(
                wavPath = wavFile.absolutePath,
                language = langArg,
                initialPrompt = null,
                translate = false,
                diarize = false,
            )
            WhisperOutputParser.parse(rawJson)
        } finally {
            runCatching { WhisperBridge.release() }
        }
        return if (rawTurns.isNotEmpty()) {
            out.copy(segments = DiarizationTurnMerger.assignSpeakersToSegments(out.segments, rawTurns))
        } else {
            out
        }
    }

    // --- LLM implementations ---

    private fun summarizeWithLlamaCpp(
        transcript: String,
        callTitle: String,
        modelPath: String,
    ): SummaryResult {
        val threads = AiCapabilities.recommendedLlamaThreads(availableCores)
        DiagLog.log("ai: llm llama.cpp summarize (${File(modelPath).name}, threads=$threads)")
        LlamaBridge.updateGenerateParams(
            temperature = 0.2f,
            maxTokens = 384,
            topP = 0.9f,
            topK = 40,
            repeatPenalty = 1.1f,
            contextLength = 4096,
            numThreads = threads,
            useMmap = true,
            flashAttention = true,
            batchSize = 512,
            gpuLayers = 0,
        )
        check(LlamaBridge.initGenerateModel(modelPath)) {
            "Failed to initialize GGUF model: ${File(modelPath).name}"
        }
        return try {
            runCatching { LlamaBridge.sessionReset() }
            val contextBlock = SummaryParser.prepareContext(transcript)
            val userPrompt = SummaryParser.buildUserPrompt(callTitle)
            val raw = LlamaBridge.generateWithContext(
                systemPrompt = SummaryParser.SYSTEM_PROMPT,
                contextBlock = contextBlock,
                userPrompt = userPrompt,
            )
            SummaryParser.parse(raw)
        } finally {
            runCatching { LlamaBridge.sessionReset() }
            runCatching { LlamaBridge.shutdown() }
        }
    }

    private fun runLlamaCppKeywordExpansion(query: String, modelPath: String): String {
        val threads = AiCapabilities.recommendedLlamaThreads(availableCores)
        LlamaBridge.updateGenerateParams(
            temperature = 0.1f,
            maxTokens = 64,
            topP = 0.9f,
            topK = 20,
            repeatPenalty = 1.1f,
            contextLength = 1024,
            numThreads = threads,
            useMmap = true,
            flashAttention = true,
            batchSize = 256,
            gpuLayers = 0,
        )
        if (!LlamaBridge.initGenerateModel(modelPath)) return ""
        return try {
            runCatching { LlamaBridge.sessionReset() }
            LlamaBridge.generateWithContext(
                systemPrompt = "Extract 4 to 8 short search keywords or synonyms in the SAME language as the user's query to find matching phone call transcripts. Output ONLY a comma-separated list of words.",
                contextBlock = "",
                userPrompt = query,
            )
        } catch (_: Exception) {
            ""
        } finally {
            runCatching { LlamaBridge.sessionReset() }
            runCatching { LlamaBridge.shutdown() }
        }
    }

    private fun summarizeWithLiteRt(
        transcript: String,
        callTitle: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
    ): SummaryResult {
        val contextBlock = SummaryParser.prepareContext(transcript, maxChars = 6_000)
        val prompt = buildString {
            appendLine(SummaryParser.SYSTEM_PROMPT)
            appendLine()
            appendLine(SummaryParser.buildUserPrompt(callTitle))
            appendLine()
            append(contextBlock)
        }
        val raw = runLiteRtPrompt(
            prompt = prompt,
            modelPath = modelPath,
            backendPreference = backendPreference,
            maxTokens = 2048,
        )
        return SummaryParser.parse(raw)
    }

    private fun runLiteRtPrompt(
        prompt: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
        maxTokens: Int,
    ): String {
        val modelFile = File(modelPath)
        val soc = AiCapabilities.deviceSocModel()
        val resolved = AiCapabilities.resolveLiteRtBackend(
            preference = backendPreference,
            socModel = soc,
            modelFileName = modelFile.name,
        )

        val candidates = when (resolved) {
            ResolvedLiteRtBackend.NPU -> {
                if (AiCapabilities.hasExtractedTensorNpuDispatch(appContext)) {
                    listOf(ResolvedLiteRtBackend.NPU, ResolvedLiteRtBackend.CPU)
                } else {
                    DiagLog.log("ai: litert npu dispatch lib missing, falling back to CPU")
                    listOf(ResolvedLiteRtBackend.CPU)
                }
            }
            ResolvedLiteRtBackend.GPU -> listOf(ResolvedLiteRtBackend.GPU, ResolvedLiteRtBackend.CPU)
            ResolvedLiteRtBackend.CPU -> listOf(ResolvedLiteRtBackend.CPU)
        }

        var lastError: Throwable? = null
        for (choice in candidates) {
            try {
                val backend = when (choice) {
                    ResolvedLiteRtBackend.NPU -> Backend.NPU(appContext.applicationInfo.nativeLibraryDir)
                    ResolvedLiteRtBackend.GPU -> Backend.GPU()
                    ResolvedLiteRtBackend.CPU -> Backend.CPU()
                }
                val cacheDir = File(appContext.cacheDir, "litert_${modelFile.name.hashCode()}_${choice.name}").apply {
                    mkdirs()
                }
                DiagLog.log("ai: llm litert-lm init (${modelFile.name}, backend=${choice.name})")
                val cfg = EngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = backend,
                    cacheDir = cacheDir.absolutePath,
                    maxNumTokens = maxTokens,
                )
                Engine(cfg).use { engine ->
                    engine.initialize()
                    engine.createConversation().use { conv ->
                        return conv.sendMessage(prompt).toString()
                    }
                }
            } catch (t: Throwable) {
                lastError = t
                DiagLog.log("ai: litert-lm ${choice.name} failed (${t.javaClass.simpleName}), trying fallback")
            }
        }
        throw IllegalStateException("LiteRT-LM failed for ${modelFile.name}", lastError)
    }

    // --- Embedding helpers ---

    private fun ensureEmbedModelLoaded(embedModelPath: String) {
        if (loadedEmbedPath == embedModelPath) return
        unloadEmbedIfNeeded()
        DiagLog.log("ai: embed init (${File(embedModelPath).name})")
        check(LlamaBridge.initEmbedModel(embedModelPath)) {
            "Failed to initialize embedding model: ${File(embedModelPath).name}"
        }
        loadedEmbedPath = embedModelPath
    }

    private fun unloadEmbedIfNeeded() {
        if (loadedEmbedPath != null) {
            runCatching { LlamaBridge.shutdown() }
            loadedEmbedPath = null
        }
    }
}

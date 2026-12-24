package com.recall.ai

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
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import com.llamatik.core.platform.LlamaBridge
import com.llamatik.core.platform.WhisperBridge
import com.recall.data.DiagLog
import com.recall.data.LlmBackendPreference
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
        enableVoiceSplit: Boolean = true,
        onProgress: (detail: String, fraction: Float?) -> Unit = { _, _ -> },
    ): TranscriptOutput
}

interface SummarizationEngine {
    suspend fun summarize(
        transcript: String,
        callTitle: String,
        modelPath: String,
        backendPreference: LlmBackendPreference = LlmBackendPreference.AUTO,
        segments: List<com.recall.data.TranscriptSegment> = emptyList(),
        detectedLanguage: String? = null,
        summaryLanguageSetting: String = "auto",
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
        enableVoiceSplit: Boolean,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput = lock.withLock {
        unloadEmbedIfNeeded()
        val threads = AiCapabilities.recommendedSttThreads(availableCores, threadOverride)
        when (model) {
            is SttModelDescriptor.SherpaParakeet -> transcribeSherpaParakeet(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, onProgress)
            is SttModelDescriptor.SherpaWhisper -> transcribeSherpaWhisper(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, onProgress)
            is SttModelDescriptor.WhisperGgml -> transcribeWhisperCpp(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, onProgress)
        }
    }

    override suspend fun summarize(
        transcript: String,
        callTitle: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
        segments: List<com.recall.data.TranscriptSegment>,
        detectedLanguage: String?,
        summaryLanguageSetting: String,
    ): SummaryResult = lock.withLock {
        unloadEmbedIfNeeded()
        when (ModelFormatDetector.detectLlmFormat(modelPath)) {
            LlmModelFormat.LITERT_LM -> summarizeWithLiteRt(
                transcript = transcript,
                segments = segments,
                callTitle = callTitle,
                detectedLanguage = detectedLanguage,
                summaryLanguageSetting = summaryLanguageSetting,
                modelPath = modelPath,
                backendPreference = backendPreference,
            )
            LlmModelFormat.GGUF -> summarizeWithLlamaCpp(
                transcript = transcript,
                segments = segments,
                callTitle = callTitle,
                detectedLanguage = detectedLanguage,
                summaryLanguageSetting = summaryLanguageSetting,
                modelPath = modelPath,
            )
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

    // --- Silero VAD, Diarization & STT implementations ---

    /**
     * Runs bundled MIT-licensed `silero_vad.onnx` (629 KB, <1 ms per 30 s audio) to detect true
     * neural speech intervals and strip ringtones, dial tones, and dead air before STT.
     * Strictly releases native VAD memory in `finally` before any diarizer or STT engine loads.
     */
    private fun runSileroVad(samples: FloatArray): List<Pair<Long, Long>> {
        if (samples.isEmpty()) return emptyList()
        return runCatching {
            val sr = PcmResampler.TARGET_SAMPLE_RATE
            val winSize = 512
            val config = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = "silero_vad.onnx",
                    // Sensitive threshold (0.28) catches quiet far-end voices and soft trailing goodbyes.
                    threshold = 0.28f,
                    minSilenceDuration = 0.40f,
                    minSpeechDuration = 0.15f,
                    windowSize = winSize,
                    maxSpeechDuration = 16.0f,
                ),
                sampleRate = sr,
                numThreads = 1,
                provider = "cpu",
            )
            val vad = Vad(assetManager = appContext.assets, config = config)
            val spans = ArrayList<Pair<Long, Long>>()
            try {
                var offset = 0
                while (offset < samples.size) {
                    val end = minOf(samples.size, offset + winSize)
                    val chunk = if (end - offset == winSize) {
                        samples.copyOfRange(offset, end)
                    } else {
                        FloatArray(winSize).also { samples.copyInto(it, 0, offset, end) }
                    }
                    vad.acceptWaveform(chunk)
                    while (!vad.empty()) {
                        val seg = vad.front()
                        vad.pop()
                        val sMs = (seg.start * 1000L) / sr
                        val eMs = ((seg.start + seg.samples.size) * 1000L) / sr
                        if (eMs > sMs) spans += sMs to eMs
                    }
                    offset += winSize
                }
                vad.flush()
                while (!vad.empty()) {
                    val seg = vad.front()
                    vad.pop()
                    val sMs = (seg.start * 1000L) / sr
                    val eMs = ((seg.start + seg.samples.size) * 1000L) / sr
                    if (eMs > sMs) spans += sMs to eMs
                }
                DiagLog.log("ai: silero-vad done (speechSpans=${spans.size})")
                spans
            } finally {
                runCatching { vad.release() }
            }
        }.onFailure { t ->
            DiagLog.log("ai: silero-vad skipped (${t.javaClass.simpleName})")
        }.getOrDefault(emptyList())
    }

    /**
     * Runs two-stage automatic speaker diarization (no artificial 2-speaker cap):
     * 1. `OfflineSpeakerDiarization` (`reverb` / `pyannote` segmentation + initial conservative clustering,
     *    `numClusters = -1`, `threshold = 0.55f`, `computeConfidence = true`) so multiple voices on
     *    speakerphone are never prematurely collapsed.
     * 2. Re-embeds turns via `SpeakerEmbeddingExtractor` and runs [SpeakerClusterConsolidator]
     *    (cosine AHC + pyannote-style `min_cluster_size` outlier absorption) so phantom echo/codec
     *    clusters are absorbed while genuinely distinct speakers keep independent identities.
     * Both native engines are strictly released before any STT model is loaded.
     */
    private data class DiarizationResult(
        val turns: List<DiarizationTurn>,
        val speakerVoices: Map<Int, FloatArray>,
    )

    private fun runSpeakerDiarization(
        samples: FloatArray,
        diarization: DiarizationModelDescriptor,
        threads: Int,
        @Suppress("UNUSED_PARAMETER") expectedSpeakers: Int,
        enableVoiceSplit: Boolean = true,
    ): DiarizationResult {
        DiagLog.log("ai: diarization start (auto-cluster, voiceSplit=$enableVoiceSplit, threads=$threads, seg=${File(diarization.segmentationPath).name}, emb=${File(diarization.embeddingPath).name})")
        return runCatching {
            val sr = PcmResampler.TARGET_SAMPLE_RATE
            val audioEndMs = (samples.size.toLong() * 1000L) / sr
            // Pad 0.5 s of trailing silence to prevent sherpa-onnx native "segment too short" aborts on abrupt endings.
            val paddedSamples = FloatArray(samples.size + sr / 2).also { samples.copyInto(it) }
            val rawTurns: List<DiarizationTurn> = run {
                val config = OfflineSpeakerDiarizationConfig(
                    segmentation = OfflineSpeakerSegmentationModelConfig(
                        pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(
                            model = diarization.segmentationPath,
                            windowShiftRatio = 0.1f,
                        ),
                        numThreads = threads,
                        provider = "cpu",
                    ),
                    embedding = SpeakerEmbeddingExtractorConfig(
                        model = diarization.embeddingPath,
                        numThreads = threads,
                        provider = "cpu",
                    ),
                    clustering = FastClusteringConfig(
                        numClusters = -1,
                        threshold = 0.55f,
                        computeConfidence = true,
                    ),
                    minDurationOn = 0.25f,
                    minDurationOff = 0.15f,
                )
                val diarizer = OfflineSpeakerDiarization(assetManager = null, config = config)
                try {
                    diarizer.process(paddedSamples).mapNotNull { seg ->
                        val s = (seg.start * 1000f).toLong().coerceAtLeast(0L)
                        val e = (seg.end * 1000f).toLong().coerceAtMost(audioEndMs)
                        if (e > s && s < audioEndMs) {
                            DiarizationTurn(
                                startMs = s,
                                endMs = e,
                                speaker = seg.speaker,
                                confidence = seg.confidence,
                            )
                        } else {
                            null
                        }
                    }
                } finally {
                    runCatching { diarizer.release() }
                }
            }
            if (rawTurns.isEmpty()) {
                DiagLog.log("ai: diarization done (turns=0, speakers=0)")
                return@runCatching DiarizationResult(emptyList(), emptyMap())
            }

            val rawSpeakerCount = rawTurns.map { it.speaker }.distinct().size
            val mergeSim = ModelFormatDetector.recommendedDiarizationMergeSimilarity(diarization.embeddingPath)
            val (finalTurns, speakerVoices) = consolidateAndVoiceSplit(
                samples = samples,
                rawTurns = rawTurns,
                embeddingModelPath = diarization.embeddingPath,
                threads = threads,
                mergeSim = mergeSim,
                enableVoiceSplit = enableVoiceSplit,
            )
            val finalSpeakerCount = finalTurns.map { it.speaker }.distinct().size
            DiagLog.log(
                "ai: diarization done (rawSpeakers=$rawSpeakerCount -> finalSpeakers=$finalSpeakerCount, turns=${finalTurns.size}, voices=${speakerVoices.size}, mergeSim=$mergeSim)"
            )
            DiarizationResult(finalTurns, speakerVoices)
        }.onFailure { t ->
            DiagLog.log("ai: diarization failed (${t.javaClass.simpleName}), continuing without speakers")
        }.getOrDefault(DiarizationResult(emptyList(), emptyMap()))
    }

    /**
     * Loads `SpeakerEmbeddingExtractor` once to:
     * 1. Extract turn embeddings and consolidate clusters via [SpeakerClusterConsolidator].
     * 2. Build duration-weighted L2-normalized per-speaker voiceprints (`speakerVoices`).
     * 3. Optionally run [VoiceSplitter.resplit] on turns >= 3 s to catch mid-turn speaker takeovers.
     * Strictly releases native extractor RAM in `finally`.
     */
    private fun consolidateAndVoiceSplit(
        samples: FloatArray,
        rawTurns: List<DiarizationTurn>,
        embeddingModelPath: String,
        threads: Int,
        mergeSim: Float,
        enableVoiceSplit: Boolean,
    ): Pair<List<DiarizationTurn>, Map<Int, FloatArray>> {
        val sr = PcmResampler.TARGET_SAMPLE_RATE
        val minSamples = sr / 2 // 500 ms minimum for a reliable voiceprint
        val winSamples = (sr * 2.5f).toInt()
        val hopSamples = (sr * 1.5f).toInt()
        val turnEmbeddings = HashMap<Int, FloatArray>()

        val extractor = SpeakerEmbeddingExtractor(
            assetManager = null,
            config = SpeakerEmbeddingExtractorConfig(
                model = embeddingModelPath,
                numThreads = threads,
                provider = "cpu",
            ),
        )
        return try {
            fun computeSpan(startSample: Int, endSample: Int): FloatArray? {
                if (endSample - startSample < minSamples) return null
                val slice = samples.copyOfRange(startSample, endSample)
                val stream = extractor.createStream()
                return try {
                    stream.acceptWaveform(slice, sr)
                    stream.inputFinished()
                    if (extractor.isReady(stream)) {
                        extractor.compute(stream).takeIf { it.isNotEmpty() }
                    } else {
                        null
                    }
                } finally {
                    runCatching { stream.release() }
                }
            }

            for (i in rawTurns.indices) {
                val t = rawTurns[i]
                val s0 = ((t.startMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                val s1 = ((t.endMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                val len = s1 - s0
                if (len < minSamples) continue

                if (len <= (sr * 3.5f).toInt()) {
                    computeSpan(s0, s1)?.let { turnEmbeddings[i] = it }
                } else {
                    var acc: DoubleArray? = null
                    var count = 0
                    var pos = s0
                    while (pos + minSamples <= s1 && count < 6) {
                        val subEnd = minOf(s1, pos + winSamples)
                        val emb = computeSpan(pos, subEnd)
                        if (emb != null) {
                            if (acc == null) acc = DoubleArray(emb.size)
                            if (acc.size == emb.size) {
                                var normSq = 0.0
                                for (v in emb) normSq += v * v
                                val inv = if (normSq > 1e-12) 1.0 / kotlin.math.sqrt(normSq) else 1.0
                                for (d in emb.indices) acc[d] += emb[d] * inv
                                count++
                            }
                        }
                        if (subEnd >= s1) break
                        pos += hopSamples
                    }
                    if (acc != null && count > 0) {
                        turnEmbeddings[i] = FloatArray(acc.size) { (acc[it] / count.toDouble()).toFloat() }
                    }
                }
            }

            val consolidated = SpeakerClusterConsolidator.consolidate(
                rawTurns = rawTurns,
                turnEmbeddings = turnEmbeddings,
                mergeSimThreshold = mergeSim,
            )
            // Re-map turn embeddings onto consolidated turns (by exact timestamp match) to build per-speaker voiceprints.
            val consolidatedEmbs = HashMap<Int, FloatArray>()
            val rawBySpan = HashMap<Pair<Long, Long>, FloatArray>(turnEmbeddings.size * 2)
            for ((idx, emb) in turnEmbeddings) {
                val rt = rawTurns[idx]
                rawBySpan[rt.startMs to rt.endMs] = emb
            }
            for (i in consolidated.indices) {
                val ct = consolidated[i]
                rawBySpan[ct.startMs to ct.endMs]?.let { consolidatedEmbs[i] = it }
            }
            val voices = VoiceMatcher.buildSpeakerVoiceprints(consolidated, consolidatedEmbs)

            val splitTurns = if (enableVoiceSplit && voices.size >= 2) {
                val sortedSpeakers = voices.keys.sorted()
                val voiceList = sortedSpeakers.map { voices.getValue(it) }
                val resplit = VoiceSplitter.resplit(consolidated, sortedSpeakers) { winStartMs, winEndMs ->
                    val s0 = ((winStartMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((winEndMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    val emb = computeSpan(s0, s1) ?: return@resplit null
                    FloatArray(voiceList.size) { k -> com.recall.data.VectorCodec.cosineSimilarity(emb, voiceList[k]) }
                }
                if (resplit.size != consolidated.size) {
                    DiagLog.log("ai: voiceSplit refined turns (${consolidated.size} -> ${resplit.size})")
                }
                resplit
            } else {
                consolidated
            }
            splitTurns to voices
        } finally {
            runCatching { extractor.release() }
        }
    }

    private fun transcribeSherpaParakeet(
        wavFile: File,
        model: SttModelDescriptor.SherpaParakeet,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        enableVoiceSplit: Boolean,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
        val vadSpans = runSileroVad(samples)
        val diarResult = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers, enableVoiceSplit)
        } else {
            DiarizationResult(emptyList(), emptyMap())
        }
        val rawTurns = diarResult.turns
        val windows = VadWindowBuilder.buildCoverageSafeWindows(
            vadSpansMs = vadSpans,
            diarizationTurns = rawTurns,
            samples = samples,
            sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
            minWindowSec = 35,
            maxWindowSec = 55,
        ).ifEmpty {
            listOf(
                AudioWindow(
                    startSample = 0,
                    endSample = samples.size,
                    startMs = 0L,
                    endMs = (samples.size.toLong() * 1000L) / PcmResampler.TARGET_SAMPLE_RATE,
                )
            )
        }
        if (windows.isEmpty()) return TranscriptOutput(language = languageCode.takeUnless { it.isBlank() || it == "auto" }, fullText = "", segments = emptyList())

        val featureDim = ModelFormatDetector.detectParakeetFeatureDim(model.encoderPath, model.rootPath)
        onProgress("Loading speech model…", 0.16f)
        DiagLog.log("ai: stt sherpa-parakeet init (threads=$threads, mels=$featureDim, windows=${windows.size}, diarized=${rawTurns.isNotEmpty()})")
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = PcmResampler.TARGET_SAMPLE_RATE, featureDim = featureDim),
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
        val allSegments = ArrayList<com.recall.data.TranscriptSegment>()
        var detectedLang: String? = languageCode.takeUnless { it.isBlank() || it == "auto" }
        try {
            val totalWindows = windows.size
            for ((idx, win) in windows.withIndex()) {
                val startFrac = 0.18f + 0.78f * (idx.toFloat() / totalWindows.toFloat())
                onProgress(
                    if (totalWindows > 1) "Transcribing part ${idx + 1} of $totalWindows…" else "Transcribing audio…",
                    startFrac,
                )
                val slice = samples.copyOfRange(win.startSample, win.endSample)
                val stream = recognizer.createStream()
                try {
                    stream.acceptWaveform(slice, PcmResampler.TARGET_SAMPLE_RATE)
                    recognizer.decode(stream)
                    val result = recognizer.getResult(stream)
                    var text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                    // Deduplicate boundary words if this window overlapped the previous window on a >22s monologue.
                    if (idx > 0 && win.startMs < windows[idx - 1].endMs && allSegments.isNotEmpty() && text.isNotEmpty()) {
                        val prevText = allSegments.last().text
                        val merged = TranscriptPostProcessor.mergeOverlappingText(prevText, text)
                        text = if (merged.startsWith(prevText)) {
                            merged.removePrefix(prevText).trim()
                        } else {
                            text
                        }
                    }
                    if (result.lang.isNotBlank()) {
                        detectedLang = result.lang.trim()
                    }
                    if (text.isNotEmpty()) {
                        val windowSegments = SherpaTokenSegmenter.toSpeakerAttributedSegments(
                            fullText = text,
                            tokens = result.tokens,
                            timestampsSec = result.timestamps,
                            diarizationTurns = rawTurns,
                            windowOffsetMs = win.startMs,
                            durationsSec = result.durations,
                        )
                        allSegments += windowSegments
                    }
                    DiagLog.log("ai: stt sherpa-parakeet window ${idx + 1}/$totalWindows done (toks=${result.tokens.size}, ts=${result.timestamps.size})")
                } finally {
                    runCatching { stream.release() }
                }
            }
            val fullText = allSegments.joinToString(" ") { it.text }.trim()
            return TranscriptOutput(
                language = detectedLang,
                fullText = fullText,
                segments = allSegments,
                speakerVoices = diarResult.speakerVoices,
            )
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
        enableVoiceSplit: Boolean,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val langArg = languageCode.takeUnless { it.isBlank() || it == "auto" }.orEmpty()
        val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
        val audioStats = AudioLevelSummary.measure(samples)
        val vadSpans = runSileroVad(samples)
        val diarResult = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers, enableVoiceSplit)
        } else {
            DiarizationResult(emptyList(), emptyMap())
        }
        val rawTurns = diarResult.turns

        // Build coverage-safe 10–16 s windows from the UNION of Silero VAD, diarization turns, and
        // a low-threshold RMS scan so quiet speakers and trailing call endings are NEVER dropped,
        // while keeping each window well below sherpa-onnx's n_text_ctx/2 (224-token) Hebrew ceiling.
        val windows = VadWindowBuilder.buildCoverageSafeWindows(
            vadSpansMs = vadSpans,
            diarizationTurns = rawTurns,
            samples = samples,
            sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
            minWindowSec = 10,
            maxWindowSec = 16,
        ).ifEmpty {
            AudioWindowSplitter.split(
                samples = samples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                minWindowSec = 10,
                maxWindowSec = 16,
                silenceRmsThreshold = 0.0005f,
            )
        }
        val featureDim = ModelFormatDetector.detectWhisperFeatureDim(model.encoderPath, model.rootPath)
        val vadLastMs = vadSpans.maxOfOrNull { it.second } ?: 0L
        val diarLastMs = rawTurns.maxOfOrNull { it.endMs } ?: 0L
        val winLastMs = windows.maxOfOrNull { it.endMs } ?: 0L
        DiagLog.log(
            "ai: audio stats (durMs=${audioStats.durationMs}, dB=${audioStats.p10Db}/${audioStats.p50Db}/${audioStats.p90Db}, active=${audioStats.activeFramePercent}%, vadEndMs=$vadLastMs, diarEndMs=$diarLastMs, winEndMs=$winLastMs)"
        )
        DiagLog.log(
            "ai: stt sherpa-whisper init (threads=$threads, mels=$featureDim, lang=${langArg.ifEmpty { "auto" }}, windows=${windows.size}, vad=${vadSpans.size}, diarized=${rawTurns.isNotEmpty()})"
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
                    enableTokenTimestamps = true,
                    // Keep false so Whisper emits OpenAI's no_timestamps DTW anchor token, avoids
                    // wasting token budget on <|t|> markers, and avoids premature segment-EOT cutoffs.
                    enableSegmentTimestamps = false,
                ),
                tokens = model.tokensPath,
                numThreads = threads,
                provider = "cpu",
            ),
        )
        val recognizer = OfflineRecognizer(assetManager = null, config = config)
        val allSegments = ArrayList<com.recall.data.TranscriptSegment>()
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
                    // Critical for Hebrew byte-level BPE (2.5–4.5 tokens/word): sherpa-onnx's default
                    // max_tokens_per_second=6 truncates dense Hebrew windows and call endings!
                    stream.setOption("max_tokens_per_second", "16")
                    stream.acceptWaveform(paddedSlice, PcmResampler.TARGET_SAMPLE_RATE)
                    recognizer.decode(stream)
                    val result = recognizer.getResult(stream)
                    var text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                    // Deduplicate boundary words if this window overlapped the previous window on a >16s monologue.
                    if (idx > 0 && win.startMs < windows[idx - 1].endMs && allSegments.isNotEmpty() && text.isNotEmpty()) {
                        val prevText = allSegments.last().text
                        val merged = TranscriptPostProcessor.mergeOverlappingText(prevText, text)
                        text = if (merged.startsWith(prevText)) {
                            merged.removePrefix(prevText).trim()
                        } else {
                            text
                        }
                    }
                    if (detectedLang.isEmpty() && result.lang.isNotBlank()) {
                        detectedLang = result.lang.trim()
                    }
                    if (text.isNotEmpty()) {
                        if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                            allSegments += SherpaTokenSegmenter.toSpeakerAttributedSegments(
                                fullText = text,
                                tokens = result.tokens,
                                timestampsSec = result.timestamps,
                                diarizationTurns = rawTurns,
                                windowOffsetMs = win.startMs,
                                durationsSec = result.durations,
                            )
                        } else {
                            val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(
                                samples = samples,
                                startSample = win.startSample,
                                endSample = win.endSample,
                                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                            )
                            val speakerBoundaries = rawTurns
                                .flatMap { listOf(it.startMs, it.endMs) }
                                .filter { it > win.startMs + 200L && it < win.endMs - 200L }
                            val activeSpans = if (rawTurns.isNotEmpty()) {
                                rawTurns.mapNotNull { t ->
                                    val s = maxOf(win.startMs, t.startMs)
                                    val e = minOf(win.endMs, t.endMs)
                                    if (e > s) s to e else null
                                }
                            } else {
                                vadSpans.mapNotNull { (s0, e0) ->
                                    val s = maxOf(win.startMs, s0)
                                    val e = minOf(win.endMs, e0)
                                    if (e > s) s to e else null
                                }
                            }
                            allSegments += SentenceSegmentSplitter.splitWindowText(
                                text = text,
                                startMs = win.startMs,
                                endMs = win.endMs,
                                speaker = null,
                                pauseTimestampsMs = (audioPauses + speakerBoundaries).distinct().sorted(),
                                activeSpans = activeSpans,
                            )
                        }
                    }
                    val doneFrac = 0.16f + 0.84f * ((idx + 1).toFloat() / totalWindows.toFloat())
                    onProgress(
                        if (totalWindows > 1) "Transcribed part ${idx + 1} of $totalWindows" else "Transcription complete",
                        doneFrac,
                    )
                    DiagLog.log(
                        "ai: stt sherpa-whisper window ${idx + 1}/${windows.size} [${win.startMs}..${win.endMs}ms] done (toks=${result.tokens.size}, ts=${result.timestamps.size})"
                    )
                } finally {
                    runCatching { stream.release() }
                }
            }
            val taggedSegments = if (rawTurns.isNotEmpty() && allSegments.any { it.speaker == null }) {
                DiarizationTurnMerger.assignSpeakersToSegments(allSegments, rawTurns)
            } else {
                allSegments
            }
            val fullText = taggedSegments.joinToString(" ") { it.text }.trim()
            return TranscriptOutput(
                language = detectedLang.takeIf { it.isNotEmpty() },
                fullText = fullText,
                segments = taggedSegments,
                speakerVoices = diarResult.speakerVoices,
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
        enableVoiceSplit: Boolean,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        val diarResult = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            val samples = AudioWavDecoder.readWavAsFloatArray(wavFile)
            runSpeakerDiarization(samples, diarization, threads, diarizationSpeakers, enableVoiceSplit)
        } else {
            DiarizationResult(emptyList(), emptyMap())
        }
        val rawTurns = diarResult.turns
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
            out.copy(
                segments = DiarizationTurnMerger.assignSpeakersToSegments(out.segments, rawTurns),
                speakerVoices = diarResult.speakerVoices,
            )
        } else {
            out
        }
    }

    // --- LLM implementations ---

    private fun summarizeWithLlamaCpp(
        transcript: String,
        segments: List<com.recall.data.TranscriptSegment>,
        callTitle: String,
        detectedLanguage: String?,
        summaryLanguageSetting: String,
        modelPath: String,
    ): SummaryResult {
        val threads = AiCapabilities.recommendedLlamaThreads(availableCores)
        val bundle = SummaryPromptBuilder.build(
            segments = segments,
            fallbackTranscript = transcript,
            callTitle = callTitle,
            detectedLanguage = detectedLanguage,
            summaryLanguageSetting = summaryLanguageSetting,
        )
        DiagLog.log("ai: llm llama.cpp summarize (${File(modelPath).name}, threads=$threads, lang=${bundle.language.name})")
        LlamaBridge.updateGenerateParams(
            temperature = 0.2f,
            maxTokens = 512,
            topP = 0.9f,
            topK = 40,
            repeatPenalty = 1.05f,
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
            val prompt1 = formatLlamaChatPrompt(
                modelPath = modelPath,
                systemPrompt = bundle.systemPrompt,
                userPrompt = bundle.userPrompt,
                assistantPrefill = "",
            )
            val raw1 = LlamaBridge.generate(prompt1)
            val result1 = SummaryParser.parse(raw1)
            if (SummaryLanguageValidator.matches(result1, bundle.language)) {
                return result1
            }

            // Single in-memory retry (zero model reload) with greedy decoding + native header prefill
            // so summaries & key points stay strictly in the target language.
            DiagLog.log("ai: llm summary language mismatch (target=${bundle.language.name}), retrying")
            runCatching { LlamaBridge.sessionReset() }
            LlamaBridge.updateGenerateParams(
                temperature = 0.0f,
                maxTokens = 512,
                topP = 0.9f,
                topK = 40,
                repeatPenalty = 1.05f,
                contextLength = 4096,
                numThreads = threads,
                useMmap = true,
                flashAttention = true,
                batchSize = 512,
                gpuLayers = 0,
            )
            val prompt2 = formatLlamaChatPrompt(
                modelPath = modelPath,
                systemPrompt = bundle.systemPrompt,
                userPrompt = bundle.userPrompt + bundle.retryReminder,
                assistantPrefill = bundle.assistantPrefill,
            )
            val raw2 = bundle.assistantPrefill + LlamaBridge.generate(prompt2)
            val result2 = SummaryParser.parse(raw2)
            when {
                SummaryLanguageValidator.matches(result2, bundle.language) -> result2
                SummaryLanguageValidator.targetScriptScore(result2, bundle.language) >
                    SummaryLanguageValidator.targetScriptScore(result1, bundle.language) &&
                    result2.summary.isNotBlank() -> result2
                else -> result1
            }
        } finally {
            runCatching { LlamaBridge.sessionReset() }
            runCatching { LlamaBridge.shutdown() }
        }
    }

    /**
     * Formats chat turns using the loaded GGUF model's native chat template (avoiding Llamatik's
     * hardcoded English `CONTEXT:`/`QUESTION:` wrapper and Gemma `<start_of_turn>system` mismatch).
     */
    private fun formatLlamaChatPrompt(
        modelPath: String,
        systemPrompt: String,
        userPrompt: String,
        assistantPrefill: String,
    ): String {
        val template = runCatching { LlamaBridge.getModelChatTemplate() }.getOrNull().orEmpty()
        val isGemma = modelPath.lowercase().contains("gemma") || template.contains("<start_of_turn>")
        val messages = if (isGemma) {
            listOf("user" to "$systemPrompt\n\n$userPrompt")
        } else {
            listOf("system" to systemPrompt, "user" to userPrompt)
        }
        val rendered = runCatching {
            LlamaBridge.applyChatTemplate(messages, true)
        }.getOrNull()?.takeIf { it.isNotBlank() }

        val base = rendered ?: if (isGemma) {
            "<start_of_turn>user\n$systemPrompt\n\n$userPrompt<end_of_turn>\n<start_of_turn>model\n"
        } else {
            "<|im_start|>system\n$systemPrompt<|im_end|>\n<|im_start|>user\n$userPrompt<|im_end|>\n<|im_start|>assistant\n"
        }
        return if (assistantPrefill.isNotEmpty()) base + assistantPrefill else base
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
            val prompt = formatLlamaChatPrompt(
                modelPath = modelPath,
                systemPrompt = "Extract 4 to 8 short search keywords or synonyms in the SAME language as the user's query to find matching phone call transcripts. Output ONLY a comma-separated list of words.",
                userPrompt = query,
                assistantPrefill = "",
            )
            LlamaBridge.generate(prompt)
        } catch (_: Exception) {
            ""
        } finally {
            runCatching { LlamaBridge.sessionReset() }
            runCatching { LlamaBridge.shutdown() }
        }
    }

    private fun summarizeWithLiteRt(
        transcript: String,
        segments: List<com.recall.data.TranscriptSegment>,
        callTitle: String,
        detectedLanguage: String?,
        summaryLanguageSetting: String,
        modelPath: String,
        backendPreference: LlmBackendPreference,
    ): SummaryResult {
        val bundle = SummaryPromptBuilder.build(
            segments = segments,
            fallbackTranscript = transcript,
            callTitle = callTitle,
            detectedLanguage = detectedLanguage,
            summaryLanguageSetting = summaryLanguageSetting,
            maxContextChars = 5_000,
        )
        val prompt1 = "${bundle.systemPrompt}\n\n${bundle.userPrompt}"
        val prompt2 = "${bundle.systemPrompt}\n\n${bundle.userPrompt}${bundle.retryReminder}"
        return runLiteRtSummarize(
            prompt1 = prompt1,
            prompt2 = prompt2,
            targetLanguage = bundle.language,
            modelPath = modelPath,
            backendPreference = backendPreference,
            maxTokens = 2048,
        )
    }

    private fun runLiteRtSummarize(
        prompt1: String,
        prompt2: String,
        targetLanguage: SummaryLanguage,
        modelPath: String,
        backendPreference: LlmBackendPreference,
        maxTokens: Int,
    ): SummaryResult {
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
                DiagLog.log("ai: llm litert-lm init (${modelFile.name}, backend=${choice.name}, lang=${targetLanguage.name})")
                val cfg = EngineConfig(
                    modelPath = modelFile.absolutePath,
                    backend = backend,
                    cacheDir = cacheDir.absolutePath,
                    maxNumTokens = maxTokens,
                )
                Engine(cfg).use { engine ->
                    engine.initialize()
                    val raw1 = engine.createConversation().use { conv ->
                        conv.sendMessage(prompt1).toString()
                    }
                    val result1 = SummaryParser.parse(raw1)
                    if (SummaryLanguageValidator.matches(result1, targetLanguage)) return result1

                    DiagLog.log("ai: litert summary language mismatch (target=${targetLanguage.name}), retrying")
                    val raw2 = engine.createConversation().use { conv ->
                        conv.sendMessage(prompt2).toString()
                    }
                    val result2 = SummaryParser.parse(raw2)
                    return when {
                        SummaryLanguageValidator.matches(result2, targetLanguage) -> result2
                        SummaryLanguageValidator.targetScriptScore(result2, targetLanguage) >
                            SummaryLanguageValidator.targetScriptScore(result1, targetLanguage) &&
                            result2.summary.isNotBlank() -> result2
                        else -> result1
                    }
                }
            } catch (t: Throwable) {
                lastError = t
                DiagLog.log("ai: litert-lm ${choice.name} failed (${t.javaClass.simpleName}), trying fallback")
            }
        }
        throw IllegalStateException("LiteRT-LM failed for ${modelFile.name}", lastError)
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

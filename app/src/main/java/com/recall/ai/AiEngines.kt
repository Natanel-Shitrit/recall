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
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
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
        ownerVoiceprint: FloatArray? = null,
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

    /** Internal A/B evaluation hooks (defaults match production behavior 100%). */
    @Volatile
    internal var evalForcePerTurn: Boolean = false

    @Volatile
    internal var evalDisableAdaptiveLeveling: Boolean = false

    @Volatile
    internal var evalWhisperMinSec: Int = 10

    @Volatile
    internal var evalWhisperMaxSec: Int = 16

    @Volatile
    internal var evalWhisperLongSilenceMs: Long = 1_800L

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
    ): TranscriptOutput = lock.withLock {
        unloadEmbedIfNeeded()
        val ctx = currentCoroutineContext()
        val isCancelled: () -> Boolean = { !ctx.isActive }
        val threads = AiCapabilities.recommendedSttThreads(availableCores, threadOverride)
        when (model) {
            is SttModelDescriptor.SherpaParakeet -> transcribeSherpaParakeet(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, ownerVoiceprint, onProgress, isCancelled)
            is SttModelDescriptor.SherpaWhisper -> transcribeSherpaWhisper(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, ownerVoiceprint, onProgress, isCancelled)
            is SttModelDescriptor.WhisperGgml -> transcribeWhisperCpp(wavFile, model, languageCode, threads, diarization, diarizationSpeakers, enableVoiceSplit, ownerVoiceprint, onProgress)
        }
    }

    /** Single item input for staged single-load [transcribeBatch]. */
    internal data class BatchTranscribeItem(
        val id: String,
        val wavFile: File,
        val languageCode: String,
    )

    /** Per-item output from staged single-load [transcribeBatch], including per-item stage logs & timed words. */
    internal data class BatchTranscribeResult(
        val id: String,
        val output: TranscriptOutput?,
        val elapsedMs: Long,
        val diagLogs: List<String>,
        val error: String? = null,
        val globalWords: List<SherpaTokenSegmenter.TimedWord> = emptyList(),
    )

    /**
     * Staged single-load batch transcription: runs the exact production Stage 1+2 pipeline across
     * multiple WAV files while loading each native ONNX engine (`Silero VAD`, `OfflineSpeakerDiarization`,
     * `SpeakerEmbeddingExtractor`, and `OfflineRecognizer`) **strictly once** and releasing it before
     * loading the next. Eliminates N× model initialization overhead while strictly preserving the
     * single-native-model-in-RAM invariant.
     */
    internal suspend fun transcribeBatch(
        items: List<BatchTranscribeItem>,
        model: SttModelDescriptor,
        threadOverride: Int = 0,
        diarization: DiarizationModelDescriptor? = null,
        diarizationSpeakers: Int = 2,
        enableVoiceSplit: Boolean = true,
        ownerVoiceprint: FloatArray? = null,
        precomputedWordsById: Map<String, List<SherpaTokenSegmenter.TimedWord>> = emptyMap(),
    ): List<BatchTranscribeResult> = lock.withLock {
        if (items.isEmpty()) return@withLock emptyList()
        if (model !is SttModelDescriptor.SherpaWhisper && model !is SttModelDescriptor.SherpaParakeet) {
            return@withLock items.map { item ->
                val t0 = android.os.SystemClock.elapsedRealtime()
                val marker = "batch: item=${item.id} single"
                DiagLog.log(marker)
                val res = runCatching {
                    unloadEmbedIfNeeded()
                    val threads = AiCapabilities.recommendedSttThreads(availableCores, threadOverride)
                    transcribeWhisperCpp(
                        item.wavFile,
                        model as SttModelDescriptor.WhisperGgml,
                        item.languageCode,
                        threads,
                        diarization,
                        diarizationSpeakers,
                        enableVoiceSplit,
                        ownerVoiceprint,
                    ) { _, _ -> }
                }
                val el = (android.os.SystemClock.elapsedRealtime() - t0).coerceAtLeast(1L)
                val all = DiagLog.lines.value
                val idx = all.indexOfLast { it.endsWith(marker) }
                val logs = if (idx >= 0 && idx + 1 < all.size) all.subList(idx + 1, all.size) else emptyList()
                BatchTranscribeResult(
                    id = item.id,
                    output = res.getOrNull(),
                    elapsedMs = el,
                    diagLogs = logs,
                    error = res.exceptionOrNull()?.let { "${it.javaClass.simpleName}: ${it.message}" },
                )
            }
        }

        unloadEmbedIfNeeded()
        val threads = AiCapabilities.recommendedSttThreads(availableCores, threadOverride)
        val n = items.size
        val elapsedByItem = LongArray(n)
        val logsByItem = Array(n) { ArrayList<String>() }
        val errorsByItem = arrayOfNulls<String>(n)

        fun <T> captureStage(i: Int, tag: String, block: () -> T): T? {
            if (errorsByItem[i] != null) return null
            val marker = "batch: item=${items[i].id} $tag"
            DiagLog.log(marker)
            val t0 = android.os.SystemClock.elapsedRealtime()
            return try {
                block()
            } catch (t: Throwable) {
                errorsByItem[i] = "${t.javaClass.simpleName}: ${t.message}"
                null
            } finally {
                elapsedByItem[i] += (android.os.SystemClock.elapsedRealtime() - t0).coerceAtLeast(1L)
                val all = DiagLog.lines.value
                val mIdx = all.indexOfLast { it.endsWith(marker) }
                if (mIdx >= 0 && mIdx + 1 < all.size) {
                    logsByItem[i].addAll(all.subList(mIdx + 1, all.size))
                }
            }
        }

        fun loadSttAndDiarSamples(wavFile: File): Pair<FloatArray, AudioLevelSummary> {
            val diar = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it)
            }
            val stats = AudioLevelSummary.measure(diar)
            return diar to stats
        }

        fun toSttSamples(diar: FloatArray, leveled: Boolean): FloatArray =
            if (leveled) diar.copyOf().also { TelephonyAudioConditioner(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it) } else diar

        // Pass 1: Silero VAD (loaded ONCE across all items).
        val statsByItem = arrayOfNulls<AudioLevelSummary>(n)
        val leveledByItem = BooleanArray(n)
        val vadSpansByItem = Array<List<Pair<Long, Long>>>(n) { emptyList() }
        val vad = runCatching { createSileroVad() }.getOrNull()
        try {
            for (i in 0 until n) {
                captureStage(i, "vad") {
                    val (diar, stats) = loadSttAndDiarSamples(items[i].wavFile)
                    val leveled = !evalDisableAdaptiveLeveling && stats.needsAdaptiveLeveling()
                    val stt = toSttSamples(diar, leveled)
                    statsByItem[i] = stats
                    leveledByItem[i] = leveled
                    vadSpansByItem[i] = runSileroVad(stt, preloadedVad = vad)
                }
            }
        } finally {
            runCatching { vad?.release() }
        }

        // Pass 2 & Pass 3: Diarization Stage 1 (loaded ONCE) -> Stage 2 Extractor (loaded ONCE).
        val rawTurnsByItem = Array<List<DiarizationTurn>>(n) { emptyList() }
        val diarByItem = Array(n) { DiarizationResult(emptyList(), emptyList(), emptyMap()) }
        if (diarization != null) {
            val diarizer = runCatching { createStage1Diarizer(diarization, threads, numClusters = -1) }.getOrNull()
            try {
                if (diarizer != null) {
                    for (i in 0 until n) {
                        captureStage(i, "diar1") {
                            DiagLog.log("ai: diarization start (auto-cluster, segLeveled=${leveledByItem[i]}, voiceSplit=$enableVoiceSplit, ownerEnrolled=${ownerVoiceprint != null}, threads=$threads, seg=${File(diarization.segmentationPath).name}, emb=${File(diarization.embeddingPath).name})")
                            val (diar, _) = loadSttAndDiarSamples(items[i].wavFile)
                            val segSamples = toSttSamples(diar, leveledByItem[i])
                            rawTurnsByItem[i] = runStage1With(diarizer, segSamples)
                        }
                    }
                }
            } finally {
                runCatching { diarizer?.release() }
            }

            val extractor = runCatching {
                SpeakerEmbeddingExtractor(
                    assetManager = null,
                    config = SpeakerEmbeddingExtractorConfig(
                        model = diarization.embeddingPath,
                        numThreads = threads,
                        provider = "cpu",
                    ),
                )
            }.getOrNull()
            try {
                if (extractor != null) {
                    for (i in 0 until n) {
                        captureStage(i, "diar2") {
                            val rawTurns = rawTurnsByItem[i]
                            if (rawTurns.isEmpty()) {
                                DiagLog.log("ai: diarization done (turns=0, speakers=0)")
                                diarByItem[i] = DiarizationResult(emptyList(), emptyList(), emptyMap())
                            } else {
                                val (diar, _) = loadSttAndDiarSamples(items[i].wavFile)
                                diarByItem[i] = consolidateAndVoiceSplit(
                                    samples = diar,
                                    rawTurns = rawTurns,
                                    embeddingModelPath = diarization.embeddingPath,
                                    threads = threads,
                                    enableVoiceSplit = enableVoiceSplit,
                                    ownerVoiceprint = ownerVoiceprint,
                                    segLeveled = leveledByItem[i],
                                    vadSpans = vadSpansByItem[i],
                                    narrowband = statsByItem[i]?.isNarrowband == true,
                                    preloadedExtractor = extractor,
                                )
                            }
                        }
                    }
                }
            } finally {
                runCatching { extractor?.release() }
            }
        }

        // Pass 4: STT OfflineRecognizer (loaded ONCE per distinct language for Whisper, ONCE total for Parakeet!).
        // If precomputedWordsById is supplied (fast diarization-only eval mode), skip loading STT for cached items.
        val globalWordsByItem = Array<List<SherpaTokenSegmenter.TimedWord>>(n) { emptyList() }
        val perTurnSegsByItem = Array<List<com.recall.data.TranscriptSegment>>(n) { emptyList() }
        val fallbackSegsByItem = Array<List<com.recall.data.TranscriptSegment>>(n) { emptyList() }
        val detectedLangByItem = arrayOfNulls<String>(n)
        val tokenFallbackWinsByItem = IntArray(n)
        val perTurnModeByItem = BooleanArray(n)
        val windowCountByItem = IntArray(n)
        val totalPerTurnWordsByItem = IntArray(n)
        val unintelligibleSpansByItem = Array<MutableList<Pair<Long, Long>>>(n) { ArrayList() }

        var allPrecomputed = true
        for (i in 0 until n) {
            val cached = precomputedWordsById[items[i].id]
            if (cached != null) {
                globalWordsByItem[i] = cached.map { it.copy(speaker = -1) }
                detectedLangByItem[i] = items[i].languageCode.takeUnless { it.isBlank() || it == "auto" }
            } else {
                allPrecomputed = false
            }
        }

        if (!allPrecomputed) when (model) {
            is SttModelDescriptor.SherpaParakeet -> {
                val featureDim = ModelFormatDetector.detectParakeetFeatureDim(model.encoderPath, model.rootPath)
                val recognizer = OfflineRecognizer(
                    assetManager = null,
                    config = OfflineRecognizerConfig(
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
                    ),
                )
                try {
                    for (i in 0 until n) {
                        if (items[i].id in precomputedWordsById) continue
                        captureStage(i, "stt") {
                            val (diar, stats) = loadSttAndDiarSamples(items[i].wavFile)
                            val sttSamples = toSttSamples(diar, leveledByItem[i])
                            val diarRes = diarByItem[i]
                            val rawTurns = diarRes.turns
                            val perTurnMode = rawTurns.isNotEmpty() && evalForcePerTurn
                            perTurnModeByItem[i] = perTurnMode
                            val windows = if (perTurnMode) {
                                VadWindowBuilder.buildCoverageSafeTurnWindows(rawTurns, vadSpansByItem[i], sttSamples, PcmResampler.TARGET_SAMPLE_RATE, maxWindowSec = 45)
                            } else {
                                VadWindowBuilder.buildCoverageSafeWindows(vadSpansByItem[i], rawTurns, sttSamples, PcmResampler.TARGET_SAMPLE_RATE, minWindowSec = 35, maxWindowSec = 55)
                            }.ifEmpty {
                                listOf(AudioWindow(0, sttSamples.size, 0L, (sttSamples.size.toLong() * 1000L) / PcmResampler.TARGET_SAMPLE_RATE))
                            }
                            windowCountByItem[i] = windows.size
                            DiagLog.log("ai: stt sherpa-parakeet init (threads=$threads, mels=$featureDim, mode=${if (perTurnMode) "per-turn" else "vad"}, windows=${windows.size}, sttLeveled=${leveledByItem[i]}, hbP50=${stats.highBandPermilleP50}, diarized=$perTurnMode)")
                            val globalWords = ArrayList<SherpaTokenSegmenter.TimedWord>()
                            val perTurnSegs = ArrayList<com.recall.data.TranscriptSegment>()
                            val fallbackSegs = ArrayList<com.recall.data.TranscriptSegment>()
                            var detLang: String? = items[i].languageCode.takeUnless { it.isBlank() || it == "auto" }
                            for ((idx, win) in windows.withIndex()) {
                                val slice = sttSamples.copyOfRange(win.startSample, win.endSample)
                                val stream = recognizer.createStream()
                                try {
                                    stream.acceptWaveform(slice, PcmResampler.TARGET_SAMPLE_RATE)
                                    recognizer.decode(stream)
                                    val result = recognizer.getResult(stream)
                                    val text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                                    if (result.lang.isNotBlank()) detLang = result.lang.trim()
                                    if (text.isNotEmpty()) {
                                        val extraction = SherpaTokenSegmenter.extractWindowWords(text, result.tokens, result.timestamps, result.durations, win.startMs, rawFullText = result.text)
                                        if (extraction.usedProportionalFallback) tokenFallbackWinsByItem[i]++
                                        val winSpeaker = win.speaker
                                        if (perTurnMode && winSpeaker != null) {
                                            if (extraction.words.isNotEmpty()) {
                                                totalPerTurnWordsByItem[i] += extraction.words.size
                                                perTurnSegs += SherpaTokenSegmenter.groupTurnWordsToSegments(extraction.words, winSpeaker, win.startMs, win.endMs, diarRes.overlapTurns)
                                            } else {
                                                totalPerTurnWordsByItem[i] += text.split(' ').count { it.isNotEmpty() }
                                                perTurnSegs += com.recall.data.TranscriptSegment(text, win.startMs, win.endMs, winSpeaker, SherpaTokenSegmenter.findTrueSimultaneousOverlaps(win.startMs, win.endMs, winSpeaker, diarRes.overlapTurns))
                                            }
                                        } else if (extraction.words.isNotEmpty()) {
                                            globalWords += if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                                TranscriptPostProcessor.deduplicateOverlapWords(globalWords, extraction.words)
                                            } else {
                                                extraction.words
                                            }
                                        } else {
                                            fallbackSegs += com.recall.data.TranscriptSegment(text, win.startMs, win.endMs)
                                        }
                                    }
                                    DiagLog.log("ai: stt sherpa-parakeet window ${idx + 1}/${windows.size} done (toks=${result.tokens.size}, ts=${result.timestamps.size})")
                                } finally {
                                    runCatching { stream.release() }
                                }
                            }
                            globalWordsByItem[i] = globalWords
                            perTurnSegsByItem[i] = perTurnSegs
                            fallbackSegsByItem[i] = fallbackSegs
                            detectedLangByItem[i] = detLang
                        }
                    }
                } finally {
                    runCatching { recognizer.release() }
                }
            }
            is SttModelDescriptor.SherpaWhisper -> {
                val featureDim = ModelFormatDetector.detectWhisperFeatureDim(model.encoderPath, model.rootPath)
                val trailingSilenceSamples = PcmResampler.TARGET_SAMPLE_RATE / 2
                // Group by normalized language arg so Whisper loads ONCE per language (usually 1 load total!).
                val byLang = (0 until n).groupBy { items[it].languageCode.takeUnless { l -> l.isBlank() || l == "auto" }.orEmpty() }
                for ((langArg, indices) in byLang) {
                    val recognizer = OfflineRecognizer(
                        assetManager = null,
                        config = OfflineRecognizerConfig(
                            featConfig = FeatureConfig(sampleRate = PcmResampler.TARGET_SAMPLE_RATE, featureDim = featureDim),
                            modelConfig = OfflineModelConfig(
                                whisper = OfflineWhisperModelConfig(
                                    encoder = model.encoderPath,
                                    decoder = model.decoderPath,
                                    language = langArg,
                                    task = "transcribe",
                                    tailPaddings = 300,
                                    enableTokenTimestamps = true,
                                    enableSegmentTimestamps = false,
                                ),
                                tokens = model.tokensPath,
                                numThreads = threads,
                                provider = "cpu",
                            ),
                        ),
                    )
                    try {
                        for (i in indices) {
                            if (items[i].id in precomputedWordsById) continue
                            captureStage(i, "stt") {
                                val (diar, stats) = loadSttAndDiarSamples(items[i].wavFile)
                                val sttSamples = toSttSamples(diar, leveledByItem[i])
                                val diarRes = diarByItem[i]
                                val rawTurns = diarRes.turns
                                val vadSpans = vadSpansByItem[i]
                                val perTurnMode = rawTurns.isNotEmpty() && evalForcePerTurn
                                perTurnModeByItem[i] = perTurnMode
                                val windows = if (perTurnMode) {
                                    VadWindowBuilder.buildCoverageSafeTurnWindows(rawTurns, vadSpans, sttSamples, PcmResampler.TARGET_SAMPLE_RATE, maxWindowSec = 15)
                                } else {
                                    VadWindowBuilder.buildCoverageSafeWindows(
                                        vadSpansMs = vadSpans,
                                        diarizationTurns = rawTurns,
                                        samples = sttSamples,
                                        sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                                        minWindowSec = evalWhisperMinSec,
                                        maxWindowSec = evalWhisperMaxSec,
                                        longSilenceBreakMs = evalWhisperLongSilenceMs,
                                    )
                                }.ifEmpty {
                                    AudioWindowSplitter.split(sttSamples, PcmResampler.TARGET_SAMPLE_RATE, minWindowSec = evalWhisperMinSec, maxWindowSec = evalWhisperMaxSec, silenceRmsThreshold = 0.0005f)
                                }
                                windowCountByItem[i] = windows.size
                                val vadLastMs = vadSpans.maxOfOrNull { it.second } ?: 0L
                                val diarLastMs = rawTurns.maxOfOrNull { it.endMs } ?: 0L
                                val winLastMs = windows.maxOfOrNull { it.endMs } ?: 0L
                                DiagLog.log("ai: audio stats (durMs=${stats.durationMs}, dB=${stats.p10Db}/${stats.p50Db}/${stats.p90Db}, active=${stats.activeFramePercent}%, hbP50=${stats.highBandPermilleP50}, uhbP90=${stats.ultraHighPermilleP90}, nb=${stats.isNarrowband}, sttLeveled=${leveledByItem[i]}, vadEndMs=$vadLastMs, diarEndMs=$diarLastMs, winEndMs=$winLastMs)")
                                DiagLog.log("ai: stt sherpa-whisper batch-item (threads=$threads, mels=$featureDim, lang=${langArg.ifEmpty { "auto" }}, mode=${if (perTurnMode) "per-turn" else "vad"}, windows=${windows.size}, vad=${vadSpans.size}, diarized=$perTurnMode)")
                                val globalWords = ArrayList<SherpaTokenSegmenter.TimedWord>()
                                val perTurnSegs = ArrayList<com.recall.data.TranscriptSegment>()
                                val fallbackSegs = ArrayList<com.recall.data.TranscriptSegment>()
                                var detLang = langArg
                                for ((idx, win) in windows.withIndex()) {
                                    val sliceLen = win.endSample - win.startSample
                                    val paddedSlice = FloatArray(sliceLen + trailingSilenceSamples)
                                    sttSamples.copyInto(paddedSlice, 0, win.startSample, win.endSample)
                                    val stream = recognizer.createStream()
                                    try {
                                        stream.setOption("max_tokens_per_second", "18")
                                        stream.acceptWaveform(paddedSlice, PcmResampler.TARGET_SAMPLE_RATE)
                                        recognizer.decode(stream)
                                        val result = recognizer.getResult(stream)
                                        var text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                                        if (detLang.isEmpty() && result.lang.isNotBlank()) detLang = result.lang.trim()
                                        var winWords = 0
                                        var winSpans = 0
                                        var winFb = false
                                        val winSpeaker = win.speaker
                                        if (text.isNotEmpty()) {
                                            if (perTurnMode && winSpeaker != null) {
                                                if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                                                    val extraction = SherpaTokenSegmenter.extractWindowWords(text, result.tokens, result.timestamps, result.durations, win.startMs, rawFullText = result.text)
                                                    winWords = extraction.words.size; winSpans = extraction.tokenSpanCount; winFb = extraction.usedProportionalFallback
                                                    if (winFb) tokenFallbackWinsByItem[i]++
                                                    if (extraction.words.isNotEmpty()) {
                                                        totalPerTurnWordsByItem[i] += extraction.words.size
                                                        perTurnSegs += SherpaTokenSegmenter.groupTurnWordsToSegments(extraction.words, winSpeaker, win.startMs, win.endMs, diarRes.overlapTurns)
                                                    } else {
                                                        totalPerTurnWordsByItem[i] += text.split(' ').count { it.isNotEmpty() }
                                                        perTurnSegs += com.recall.data.TranscriptSegment(text, win.startMs, win.endMs, winSpeaker, SherpaTokenSegmenter.findTrueSimultaneousOverlaps(win.startMs, win.endMs, winSpeaker, diarRes.overlapTurns))
                                                    }
                                                } else {
                                                    winWords = text.split(' ').count { it.isNotEmpty() }
                                                    totalPerTurnWordsByItem[i] += winWords
                                                    val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(sttSamples, win.startSample, win.endSample, PcmResampler.TARGET_SAMPLE_RATE)
                                                    perTurnSegs += SentenceSegmentSplitter.splitWindowText(text, win.startMs, win.endMs, winSpeaker, audioPauses).map { seg ->
                                                        seg.copy(overlapSpeakers = SherpaTokenSegmenter.findTrueSimultaneousOverlaps(seg.startMs, seg.endMs, winSpeaker, diarRes.overlapTurns))
                                                    }
                                                }
                                            } else if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                                                var extraction = SherpaTokenSegmenter.extractWindowWords(text, result.tokens, result.timestamps, result.durations, win.startMs, rawFullText = result.text)
                                                val isLoop = isWhisperLoopFailure(result.text, text, result.tokens.size, win.endMs - win.startMs)
                                                val retried = if (isLoop) {
                                                    maybeRetryWhisperLoopWindow(recognizer, sttSamples, win, trailingSilenceSamples, result.text, text, result.tokens.size, extraction.words)
                                                } else {
                                                    null
                                                }
                                                if (retried != null) {
                                                    extraction = SherpaTokenSegmenter.WindowWordExtraction(retried, usedProportionalFallback = false, tokenSpanCount = retried.size)
                                                } else if (isLoop && extraction.words.isEmpty() && (win.endMs - win.startMs) >= 4_000L) {
                                                    unintelligibleSpansByItem[i] += win.startMs to win.endMs
                                                }
                                                winWords = extraction.words.size; winSpans = extraction.tokenSpanCount; winFb = extraction.usedProportionalFallback
                                                if (winFb) tokenFallbackWinsByItem[i]++
                                                globalWords += if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                                    TranscriptPostProcessor.deduplicateOverlapWords(globalWords, extraction.words)
                                                } else {
                                                    extraction.words
                                                }
                                            } else {
                                                if (idx > 0 && win.startMs < windows[idx - 1].endMs && fallbackSegs.isNotEmpty()) {
                                                    val prevText = fallbackSegs.last().text
                                                    val merged = TranscriptPostProcessor.mergeOverlappingText(prevText, text)
                                                    if (merged.startsWith(prevText)) text = merged.removePrefix(prevText).trim()
                                                }
                                                if (text.isNotEmpty()) {
                                                    val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(sttSamples, win.startSample, win.endSample, PcmResampler.TARGET_SAMPLE_RATE)
                                                    val activeSpans = vadSpans.mapNotNull { (s0, e0) ->
                                                        val s = maxOf(win.startMs, s0); val e = minOf(win.endMs, e0)
                                                        if (e > s) s to e else null
                                                    }
                                                    fallbackSegs += SentenceSegmentSplitter.splitWindowText(text, win.startMs, win.endMs, null, audioPauses, activeSpans)
                                                }
                                            }
                                        } else if (!perTurnMode && isWhisperLoopFailure(result.text, text, result.tokens.size, win.endMs - win.startMs)) {
                                            val retried = maybeRetryWhisperLoopWindow(recognizer, sttSamples, win, trailingSilenceSamples, result.text, text, result.tokens.size, emptyList())
                                            if (retried != null && retried.isNotEmpty()) {
                                                winWords = retried.size; winSpans = retried.size
                                                globalWords += if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                                    TranscriptPostProcessor.deduplicateOverlapWords(globalWords, retried)
                                                } else {
                                                    retried
                                                }
                                            } else if ((win.endMs - win.startMs) >= 4_000L) {
                                                unintelligibleSpansByItem[i] += win.startMs to win.endMs
                                            }
                                        }
                                        val spTag = winSpeaker?.let { " S$it" }.orEmpty()
                                        DiagLog.log("ai: stt sherpa-whisper window ${idx + 1}/${windows.size} [${win.startMs}..${win.endMs}ms$spTag] done (toks=${result.tokens.size}, ts=${result.timestamps.size}, words=$winWords, spans=$winSpans, fb=$winFb)")
                                    } finally {
                                        runCatching { stream.release() }
                                    }
                                }
                                globalWordsByItem[i] = globalWords
                                perTurnSegsByItem[i] = perTurnSegs
                                fallbackSegsByItem[i] = fallbackSegs
                                detectedLangByItem[i] = detLang.takeIf { it.isNotEmpty() }
                            }
                        }
                    } finally {
                        runCatching { recognizer.release() }
                    }
                }
            }
            is SttModelDescriptor.WhisperGgml -> Unit
        }

        // Pass 5: Post-STT ASR-phrase refinement (loaded ONCE only if any item qualifies).
        // - From-scratch re-clustering when Stage 1 merged zero-pause switches or collapsed on short calls.
        // - Intersected phrase-voice refinement on normal >= 2-speaker calls using Stage 2's learned voices.
        val fromScratchRefine = BooleanArray(n) { i ->
            errorsByItem[i] == null &&
                !perTurnModeByItem[i] &&
                diarization != null &&
                shouldRunAsrPhraseRefine(diarByItem[i], globalWordsByItem[i], statsByItem[i]?.durationMs ?: Long.MAX_VALUE)
        }
        val voicePhraseRefine = BooleanArray(n) { i ->
            errorsByItem[i] == null &&
                !perTurnModeByItem[i] &&
                !fromScratchRefine[i] &&
                diarization != null &&
                shouldRunVoicePhraseRefine(diarByItem[i], globalWordsByItem[i])
        }
        val refineIndices = (0 until n).filter { fromScratchRefine[it] || voicePhraseRefine[it] }
        if (refineIndices.isNotEmpty() && diarization != null) {
            val extractor = runCatching {
                SpeakerEmbeddingExtractor(
                    assetManager = null,
                    config = SpeakerEmbeddingExtractorConfig(
                        model = diarization.embeddingPath,
                        numThreads = threads,
                        provider = "cpu",
                    ),
                )
            }.getOrNull()
            try {
                if (extractor != null) {
                    for (i in refineIndices) {
                        captureStage(i, "refine") {
                            if (fromScratchRefine[i]) {
                                refineDiarizationWithAsrPhrases(
                                    wavFile = items[i].wavFile,
                                    globalWords = globalWordsByItem[i],
                                    diarization = diarization,
                                    threads = threads,
                                    ownerVoiceprint = ownerVoiceprint,
                                    narrowband = statsByItem[i]?.isNarrowband == true,
                                    preloadedExtractor = extractor,
                                )?.let { diarByItem[i] = it }
                            } else {
                                refineTurnsWithAsrPhrasesUsingVoices(
                                    wavFile = items[i].wavFile,
                                    diar = diarByItem[i],
                                    globalWords = globalWordsByItem[i],
                                    diarization = diarization,
                                    threads = threads,
                                    narrowband = statsByItem[i]?.isNarrowband == true,
                                    preloadedExtractor = extractor,
                                )?.let { diarByItem[i] = it }
                            }
                        }
                    }
                }
            } finally {
                runCatching { extractor?.release() }
            }
        }

        // Pass 5b: Acoustic silence-drift snapping for Whisper single-token words right before
        // Viterbi alignment (fixes unpunctuated 1-word onset bleeds without perturbing speaker clustering).
        if (model is SttModelDescriptor.SherpaWhisper) {
            for (i in 0 until n) {
                if (errorsByItem[i] != null || perTurnModeByItem[i] || globalWordsByItem[i].size < 2) continue
                captureStage(i, "snap") {
                    val rawSamples = AudioWavDecoder.readWavAsFloatArray(items[i].wavFile)
                    HighPassFilter90Hz(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(rawSamples)
                    val before = globalWordsByItem[i]
                    val snapped = SherpaTokenSegmenter.snapAcousticSilenceDriftedWords(before, rawSamples, PcmResampler.TARGET_SAMPLE_RATE)
                    val moved = before.indices.count { k -> before[k].startMs != snapped[k].startMs }
                    if (moved > 0) {
                        DiagLog.log("ai: stt acoustic-onset-snap moved $moved/${before.size} words")
                    }
                    globalWordsByItem[i] = snapped
                }
            }
        }

        // Pass 6: Pure-Kotlin Viterbi alignment & final output assembly.
        return@withLock (0 until n).map { i ->
            if (errorsByItem[i] != null) {
                BatchTranscribeResult(items[i].id, null, elapsedByItem[i], logsByItem[i], errorsByItem[i])
            } else {
                val out = captureStage(i, "align") {
                    val effectiveDiar = diarByItem[i]
                    val segments = if (perTurnModeByItem[i]) {
                        DiagLog.log("ai: stt per-turn done (turns=${windowCountByItem[i]}, segments=${perTurnSegsByItem[i].size}, words=${totalPerTurnWordsByItem[i]}, tokenFallbackWins=${tokenFallbackWinsByItem[i]})")
                        perTurnSegsByItem[i]
                    } else if (globalWordsByItem[i].isNotEmpty()) {
                        val aligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(
                            words = globalWordsByItem[i],
                            diarizationTurns = effectiveDiar.turns,
                            overlapTurns = effectiveDiar.overlapTurns,
                        )
                        val segPreview = aligned.segments.take(8).joinToString(",") { seg ->
                            val wCnt = seg.text.split(' ').count { it.isNotEmpty() }
                            "${String.format(java.util.Locale.US, "%.1f", seg.startMs / 1000f)}-${String.format(java.util.Locale.US, "%.1f", seg.endMs / 1000f)}/S${seg.speaker ?: -1}/${wCnt}w"
                        }
                        DiagLog.log("ai: stt align done (words=${globalWordsByItem[i].size}, segments=${aligned.segments.size}, viterbiSwitches=${aligned.viterbiSwitches}, tokenFallbackWins=${tokenFallbackWinsByItem[i]}, unintelligibleSpans=${unintelligibleSpansByItem[i].size}, firstSegs=[$segPreview])")
                        val base = if (fallbackSegsByItem[i].isEmpty()) aligned.segments else (aligned.segments + fallbackSegsByItem[i]).sortedBy { it.startMs }
                        SherpaTokenSegmenter.insertUnintelligibleMarkers(base, unintelligibleSpansByItem[i], effectiveDiar.turns, detectedLangByItem[i] ?: items[i].languageCode)
                    } else {
                        SherpaTokenSegmenter.insertUnintelligibleMarkers(fallbackSegsByItem[i], unintelligibleSpansByItem[i], effectiveDiar.turns, detectedLangByItem[i] ?: items[i].languageCode)
                    }
                    TranscriptOutput(
                        language = detectedLangByItem[i],
                        fullText = segments.joinToString(" ") { it.text }.trim(),
                        segments = segments,
                        speakerVoices = effectiveDiar.speakerVoices,
                        isNarrowband = statsByItem[i]?.isNarrowband == true,
                    )
                }
                BatchTranscribeResult(items[i].id, out, elapsedByItem[i], logsByItem[i], errorsByItem[i], globalWordsByItem[i])
            }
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
    private fun createSileroVad(): Vad {
        val sr = PcmResampler.TARGET_SAMPLE_RATE
        val config = VadModelConfig(
            sileroVadModelConfig = SileroVadModelConfig(
                model = "silero_vad.onnx",
                // Sensitive threshold (0.28) catches quiet far-end voices and soft trailing goodbyes.
                threshold = 0.28f,
                minSilenceDuration = 0.40f,
                minSpeechDuration = 0.15f,
                windowSize = 512,
                maxSpeechDuration = 16.0f,
            ),
            sampleRate = sr,
            numThreads = 1,
            provider = "cpu",
        )
        return Vad(assetManager = appContext.assets, config = config)
    }

    private fun runSileroVad(samples: FloatArray, preloadedVad: Vad? = null): List<Pair<Long, Long>> {
        if (samples.isEmpty()) return emptyList()
        return runCatching {
            val sr = PcmResampler.TARGET_SAMPLE_RATE
            val winSize = 512
            val ownsVad = preloadedVad == null
            val vad = preloadedVad ?: createSileroVad()
            if (!ownsVad) {
                runCatching { vad.reset() }
            }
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
                if (ownsVad) runCatching { vad.release() }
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
        val overlapTurns: List<DiarizationTurn>,
        val speakerVoices: Map<Int, FloatArray>,
        val rawStage1SpeakerCount: Int = 0,
    )

    private fun createStage1Diarizer(
        diarization: DiarizationModelDescriptor,
        threads: Int,
        numClusters: Int = -1,
    ): OfflineSpeakerDiarization {
        val config = OfflineSpeakerDiarizationConfig(
            segmentation = OfflineSpeakerSegmentationModelConfig(
                pyannote = OfflineSpeakerSegmentationPyannoteModelConfig(
                    model = diarization.segmentationPath,
                    // 0.20 (2.0 s step on 10 s window = 5x overlap) is 2.0x faster than 0.10 with equivalent turns.
                    windowShiftRatio = 0.20f,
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
                numClusters = numClusters,
                // Conservative distance cutoff (0.42): prevents C++ FastClustering from prematurely
                // collapsing two real callers before Stage 2 clean-span consolidation runs.
                threshold = 0.42f,
                computeConfidence = true,
            ),
            minDurationOn = 0.18f,
            minDurationOff = 0.15f,
        )
        return OfflineSpeakerDiarization(assetManager = null, config = config)
    }

    private fun runStage1With(diarizer: OfflineSpeakerDiarization, segSamples: FloatArray): List<DiarizationTurn> {
        val sr = PcmResampler.TARGET_SAMPLE_RATE
        val audioEndMs = (segSamples.size.toLong() * 1000L) / sr
        // Pad 0.5 s of trailing silence to prevent sherpa-onnx native "segment too short" aborts on abrupt endings.
        val paddedSamples = FloatArray(segSamples.size + sr / 2).also { segSamples.copyInto(it) }
        return diarizer.process(paddedSamples).mapNotNull { seg ->
            val s = (seg.start * 1000f).toLong().coerceAtLeast(0L)
            val e = (seg.end * 1000f).toLong().coerceAtMost(audioEndMs)
            if (e > s && s < audioEndMs) {
                DiarizationTurn(startMs = s, endMs = e, speaker = seg.speaker, confidence = seg.confidence)
            } else {
                null
            }
        }
    }

    private fun runSpeakerDiarization(
        segSamples: FloatArray,
        embSamples: FloatArray,
        diarization: DiarizationModelDescriptor,
        threads: Int,
        @Suppress("UNUSED_PARAMETER") expectedSpeakers: Int,
        enableVoiceSplit: Boolean = true,
        ownerVoiceprint: FloatArray? = null,
        segLeveled: Boolean = false,
        vadSpans: List<Pair<Long, Long>> = emptyList(),
        narrowband: Boolean = false,
    ): DiarizationResult {
        DiagLog.log("ai: diarization start (auto-cluster, segLeveled=$segLeveled, nb=$narrowband, voiceSplit=$enableVoiceSplit, ownerEnrolled=${ownerVoiceprint != null}, threads=$threads, seg=${File(diarization.segmentationPath).name}, emb=${File(diarization.embeddingPath).name})")
        return runCatching {
            val diarizer = createStage1Diarizer(diarization, threads, numClusters = -1)
            val rawTurns: List<DiarizationTurn> = try {
                runStage1With(diarizer, segSamples)
            } finally {
                runCatching { diarizer.release() }
            }
            if (rawTurns.isEmpty()) {
                DiagLog.log("ai: diarization done (turns=0, speakers=0)")
                return@runCatching DiarizationResult(emptyList(), emptyList(), emptyMap())
            }

            // Stage 2 runs pure-Kotlin Normalized Spectral Clustering directly on clean-span
            // sub-turn embeddings (bypassing sherpa-onnx C++ FastClustering's min_active_ratio
            // collapse bug and multi-turn phone-call over-splitting), so no duplicate Stage 1 pass is needed!
            consolidateAndVoiceSplit(
                samples = embSamples,
                rawTurns = rawTurns,
                embeddingModelPath = diarization.embeddingPath,
                threads = threads,
                enableVoiceSplit = enableVoiceSplit,
                ownerVoiceprint = ownerVoiceprint,
                segLeveled = segLeveled,
                vadSpans = vadSpans,
                narrowband = narrowband,
            )
        }.onFailure { t ->
            DiagLog.log("ai: diarization failed (${t.javaClass.simpleName}), continuing without speakers")
        }.getOrDefault(DiarizationResult(emptyList(), emptyList(), emptyMap()))
    }

    /**
     * Loads `SpeakerEmbeddingExtractor` once to:
     * 1. Geometrically excise overlapping speech (`extractCleanSpans`) and extract per-slice
     *    linear RMS-normalized turn embeddings (up to 15 s clean speech per turn) without AGC
     *    pumping or crosstalk contamination.
     * 2. Consolidate clusters via exact average-linkage AHC + owner-anchored protection
     *    ([SpeakerClusterConsolidator.consolidateDetailed]) and directly build clean `speakerVoices`.
     * 3. Rescue collapsed 1-speaker calls when `ownerVoiceprint` is enrolled ([VoiceSplitter.rescueCollapsedOwnerCall]),
     *    or run pause-snapped [VoiceSplitter.resplit] strictly on exclusive turns when at least
     *    two speakers have strong clean voiceprints (>= 1.5 s each).
     * Strictly releases native extractor RAM in `finally`.
     */
    private fun consolidateAndVoiceSplit(
        samples: FloatArray,
        rawTurns: List<DiarizationTurn>,
        embeddingModelPath: String,
        threads: Int,
        enableVoiceSplit: Boolean,
        ownerVoiceprint: FloatArray?,
        segLeveled: Boolean,
        vadSpans: List<Pair<Long, Long>> = emptyList(),
        narrowband: Boolean = false,
        preloadedExtractor: SpeakerEmbeddingExtractor? = null,
    ): DiarizationResult {
        val sr = PcmResampler.TARGET_SAMPLE_RATE
        val minSamples = (sr * 0.45f).toInt() // 450 ms minimum for spectral graph & pure centroids
        val minShortTurnSamples = (sr * 0.16f).toInt() // 160 ms minimum to score short replies ("הלו"/"כן"/"ביי") against discovered centroids
        val winSamples = (sr * 2.5f).toInt()
        val hopSamples = (sr * 1.8f).toInt()
        val maxSpectralNodes = 140

        val ownsExtractor = preloadedExtractor == null
        val extractor = preloadedExtractor ?: SpeakerEmbeddingExtractor(
            assetManager = null,
            config = SpeakerEmbeddingExtractorConfig(
                model = embeddingModelPath,
                numThreads = threads,
                provider = "cpu",
            ),
        )
        return try {
            fun normalizeSliceLinear(slice: FloatArray): FloatArray {
                // Constant scalar RMS normalization to -18 dBFS (0.125): 100% linear (zero AGC
                // distortion), ensuring quiet -46 dBFS far-end slices and loud -11 dBFS near-end
                // slices enter CAM++/TitaNet at consistent amplitude.
                var sumSq = 0.0
                var peak = 0.0f
                for (v in slice) {
                    sumSq += v * v
                    val a = kotlin.math.abs(v)
                    if (a > peak) peak = a
                }
                val rms = kotlin.math.sqrt(sumSq / slice.size.coerceAtLeast(1))
                if (rms < 1e-4 || peak < 1e-4f) return slice
                val targetGain = (0.125 / rms).toFloat().coerceAtMost(0.90f / peak).coerceIn(0.25f, 32f)
                if (kotlin.math.abs(targetGain - 1f) < 0.08f) return slice
                return FloatArray(slice.size) { slice[it] * targetGain }
            }

            fun computeSpan(startSample: Int, endSample: Int, minRequiredSamples: Int = minSamples): FloatArray? {
                if (endSample - startSample < minRequiredSamples) return null
                val slice = normalizeSliceLinear(samples.copyOfRange(startSample, endSample))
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

            // 1. Collect candidate clean-span sub-turn windows (excising simultaneous overlap first).
            //    If a very short rapid-fire call yields < 6 nodes at 450 ms, fall back to 250 ms
            //    so short alternating replies ("הלו", "כן", "ביי") are not starved out of the graph.
            data class CandidateWin(val turnIdx: Int, val s0: Int, val s1: Int, val startMs: Long, val endMs: Long)
            fun collectCandidateWins(minSpanMs: Long, minReqSamples: Int): ArrayList<CandidateWin> {
                val out = ArrayList<CandidateWin>(rawTurns.size * 2)
                for (i in rawTurns.indices) {
                    val cleanSpans = SpeakerClusterConsolidator.extractCleanSpans(rawTurns, i, minSpanMs = minSpanMs)
                    for ((spStartMs, spEndMs) in cleanSpans) {
                        val s0 = ((spStartMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                        val s1 = ((spEndMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                        val len = s1 - s0
                        if (len < minReqSamples) continue
                        if (len <= (sr * 3.5f).toInt()) {
                            out += CandidateWin(i, s0, s1, spStartMs, spEndMs)
                        } else {
                            var pos = s0
                            while (pos + minReqSamples <= s1) {
                                val subEnd = minOf(s1, pos + winSamples)
                                out += CandidateWin(
                                    turnIdx = i,
                                    s0 = pos,
                                    s1 = subEnd,
                                    startMs = (pos.toLong() * 1000L) / sr,
                                    endMs = (subEnd.toLong() * 1000L) / sr,
                                )
                                if (subEnd >= s1) break
                                pos += hopSamples
                            }
                        }
                    }
                }
                return out
            }
            var effectiveNodeMinSamples = minSamples
            var candidateWins = collectCandidateWins(minSpanMs = 450L, minReqSamples = minSamples)
            if (candidateWins.size < 6) {
                val shortMinSamples = (sr * 0.25f).toInt()
                val shortWins = collectCandidateWins(minSpanMs = 250L, minReqSamples = shortMinSamples)
                if (shortWins.size > candidateWins.size) {
                    candidateWins = shortWins
                    effectiveNodeMinSamples = shortMinSamples
                }
            }

            // Filter out 0-speech noise/ringback Pyannote turns using Silero VAD before building
            // Stage 2 spectral nodes so non-speech noise never pollutes speaker centroids.
            if (vadSpans.isNotEmpty() && candidateWins.size >= 4) {
                val vadFiltered = candidateWins.filter { cw ->
                    val dur = (cw.endMs - cw.startMs).coerceAtLeast(1L)
                    var ov = 0L
                    for ((vs, ve) in vadSpans) {
                        if (ve <= cw.startMs) continue
                        if (vs >= cw.endMs) break
                        ov += (minOf(cw.endMs, ve) - maxOf(cw.startMs, vs)).coerceAtLeast(0L)
                    }
                    ov * 4L >= dur // >= 25% real Silero VAD speech overlap
                }
                if (vadFiltered.size >= 3) {
                    candidateWins = ArrayList(vadFiltered)
                }
            }

            // Keep spectral graph bounded at <= maxSpectralNodes on very long calls (O(N^3) < 20 ms),
            // prioritizing 1 representative clean window per distinct turn so short turns are never
            // starved by long monologues before filling remaining budget with extra sub-windows.
            val selectedWins = if (candidateWins.size <= maxSpectralNodes) {
                candidateWins
            } else {
                val byTurn = LinkedHashMap<Int, MutableList<CandidateWin>>()
                for (cw in candidateWins) {
                    byTurn.getOrPut(cw.turnIdx) { ArrayList() } += cw
                }
                val primary = ArrayList<CandidateWin>(byTurn.size)
                val extras = ArrayList<CandidateWin>(candidateWins.size)
                for ((_, list) in byTurn) {
                    val best = list.maxByOrNull { it.s1 - it.s0 } ?: continue
                    primary += best
                    for (cw in list) {
                        if (cw !== best) extras += cw
                    }
                }
                val picked = ArrayList<CandidateWin>(maxSpectralNodes)
                if (primary.size <= maxSpectralNodes) {
                    picked += primary
                    val rem = maxSpectralNodes - picked.size
                    if (rem > 0 && extras.isNotEmpty()) {
                        val step = extras.size.toDouble() / rem.toDouble()
                        for (k in 0 until rem) {
                            picked += extras[(k * step).toInt().coerceIn(0, extras.lastIndex)]
                        }
                    }
                } else {
                    val step = primary.size.toDouble() / maxSpectralNodes.toDouble()
                    for (k in 0 until maxSpectralNodes) {
                        picked += primary[(k * step).toInt().coerceIn(0, primary.lastIndex)]
                    }
                }
                picked.sortBy { it.startMs }
                picked
            }

            val spectralNodes = ArrayList<SpectralSpeakerClusterer.EmbeddingNode>(selectedWins.size)
            for (cw in selectedWins) {
                val emb = computeSpan(cw.s0, cw.s1, effectiveNodeMinSamples) ?: continue
                spectralNodes += SpectralSpeakerClusterer.EmbeddingNode(
                    turnIndex = cw.turnIdx,
                    startMs = cw.startMs,
                    endMs = cw.endMs,
                    embedding = emb,
                )
            }

            // 2. Adaptive Normalized Spectral Clustering (discovers 1, 2, or 3+ speakers per call).
            val spectralRes = SpectralSpeakerClusterer.clusterTurns(
                rawTurns = rawTurns,
                nodes = spectralNodes,
                ownerVoiceprint = ownerVoiceprint,
                narrowband = narrowband,
                embedSpan = { spanStartMs, spanEndMs ->
                    val s0 = ((spanStartMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((spanEndMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    computeSpan(s0, s1, minRequiredSamples = minShortTurnSamples)
                },
            )
            val consolidatedTurns = spectralRes.turns
            var voices = spectralRes.speakerVoices
            val exclusiveBase = SpeakerClusterConsolidator.toExclusiveTurns(consolidatedTurns)
            val pauseTimestampsMs = AudioWindowSplitter.findPauseTimestampsMs(
                samples = samples,
                startSample = 0,
                endSample = samples.size,
                sampleRate = sr,
                minPauseMs = 180,
            )

            var finalTurns = exclusiveBase
            val overlapTurns = consolidatedTurns
            var ownerRescued = false
            var voiceSplitBefore = exclusiveBase.size
            var voiceSplitAfter = exclusiveBase.size

            val durBySpeaker = HashMap<Int, Long>()
            for (t in exclusiveBase) {
                durBySpeaker[t.speaker] = (durBySpeaker[t.speaker] ?: 0L) + (t.endMs - t.startMs)
            }
            val strongVoiceCount = durBySpeaker.values.count { it >= 1_500L }

            if (spectralRes.speakerCount == 1 && ownerVoiceprint != null && ownerVoiceprint.isNotEmpty()) {
                val ownerUnit = com.recall.data.VectorCodec.l2Normalize(ownerVoiceprint)
                val rescued = VoiceSplitter.rescueCollapsedOwnerCall(
                    turns = exclusiveBase,
                    pauseTimestampsMs = pauseTimestampsMs,
                ) { winStartMs, winEndMs ->
                    val s0 = ((winStartMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((winEndMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    val emb = computeSpan(s0, s1) ?: return@rescueCollapsedOwnerCall null
                    com.recall.data.VectorCodec.cosineSimilarity(emb, ownerUnit)
                }
                if (rescued != null) {
                    ownerRescued = true
                    finalTurns = rescued
                    val rebuilt = LinkedHashMap<Int, FloatArray>()
                    for (sp in rescued.map { it.speaker }.distinct().sorted()) {
                        var acc: DoubleArray? = null
                        var wSum = 0.0
                        for (t in rescued.filter { it.speaker == sp && it.endMs - it.startMs >= 500L }.take(8)) {
                            val s0 = ((t.startMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                            val s1 = ((t.endMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                            val emb = computeSpan(s0, s1) ?: continue
                            val unit = com.recall.data.VectorCodec.l2Normalize(emb)
                            val w = (t.endMs - t.startMs).toDouble()
                            if (acc == null) acc = DoubleArray(unit.size)
                            if (acc.size == unit.size) {
                                for (d in unit.indices) acc[d] += unit[d] * w
                                wSum += w
                            }
                        }
                        if (acc != null && wSum > 0.0) {
                            rebuilt[sp] = com.recall.data.VectorCodec.l2Normalize(
                                FloatArray(acc.size) { (acc[it] / wSum).toFloat() }
                            )
                        }
                    }
                    if (rebuilt.isNotEmpty()) voices = rebuilt
                }
            } else if (enableVoiceSplit && voices.size >= 2 && strongVoiceCount >= 2) {
                val sortedSpeakers = voices.keys.sorted()
                val voiceList = sortedSpeakers.map { voices.getValue(it) }
                val resplit = VoiceSplitter.resplit(
                    turns = exclusiveBase,
                    speakers = sortedSpeakers,
                    pauseTimestampsMs = pauseTimestampsMs,
                ) { winStartMs, winEndMs ->
                    val s0 = ((winStartMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((winEndMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    val emb = computeSpan(s0, s1) ?: return@resplit null
                    FloatArray(voiceList.size) { k -> com.recall.data.VectorCodec.cosineSimilarity(emb, voiceList[k]) }
                }
                voiceSplitBefore = exclusiveBase.size
                voiceSplitAfter = resplit.size
                finalTurns = resplit
            }

            val rawSpkCount = rawTurns.map { it.speaker }.distinct().size
            val finalSpeakerCount = finalTurns.map { it.speaker }.distinct().size
            val durStr = (0 until finalSpeakerCount).joinToString(",") { sp ->
                String.format(java.util.Locale.US, "%.1f", (durBySpeaker[sp] ?: 0L) / 1000f)
            }
            DiagLog.log(
                "ai: diarization done (mode=spectral, rawSpk=$rawSpkCount->finalSpk=$finalSpeakerCount, nodes=${spectralRes.nodeCount}, segLeveled=$segLeveled, turns=${finalTurns.size}, voices=${voices.size}, durSec=[$durStr], p10=${String.format(java.util.Locale.US, "%.2f", spectralRes.p10Cos)}, med=${String.format(java.util.Locale.US, "%.2f", spectralRes.medianCos)}, sil=${String.format(java.util.Locale.US, "%.2f", spectralRes.bestSilhouette)}, maxInterCos=${String.format(java.util.Locale.US, "%.2f", spectralRes.maxInterClusterCos)}, ownerSim=${String.format(java.util.Locale.US, "%.2f", spectralRes.ownerTopSim)}, ownerMargin=${String.format(java.util.Locale.US, "%.2f", spectralRes.ownerMargin)}, ownerRescue=$ownerRescued, voiceSplit=$voiceSplitBefore->$voiceSplitAfter)"
            )
            DiarizationResult(
                turns = finalTurns,
                overlapTurns = overlapTurns,
                speakerVoices = voices,
                rawStage1SpeakerCount = rawSpkCount,
            )
        } finally {
            if (ownsExtractor) runCatching { extractor.release() }
        }
    }

    /**
     * Post-STT ASR-phrase re-diarization fallback: runs ONLY after STT has been unloaded from RAM
     * (preserving the single-model-in-RAM invariant) when Stage 1 segmentation returned `rawSpk <= 1`
     * (missed zero-pause speaker switches) yet Stage 2 spectral clustering confirmed `>= 2` voices.
     * Re-embeds exact sentence/pause-delimited ASR phrases with linear RMS normalization and clusters
     * them via [SpectralSpeakerClusterer] so zero-pause turn boundaries snap cleanly to real phrases.
     */
    private fun shouldRunAsrPhraseRefine(
        diar: DiarizationResult,
        globalWords: List<SherpaTokenSegmenter.TimedWord>,
        audioDurationMs: Long,
    ): Boolean {
        if (globalWords.size < 4) return false
        // Case 1: Stage 1 merged zero-pause switches into <= 1 raw speaker, yet Stage 2 proved >= 2 voices.
        if (diar.rawStage1SpeakerCount <= 1 && diar.speakerVoices.size >= 2) return true
        // Case 2: Short rapid-fire call (<= 20 s) where Stage 1 saw >= 2 voices yet Stage 2
        // collapsed to <= 1 voice (coarse turns blended rapid alternating replies) while ASR
        // recovered >= 6 distinct sentence/pause phrases.
        if (audioDurationMs <= 20_000L && diar.rawStage1SpeakerCount >= 2 && diar.speakerVoices.size <= 1 && diar.turns.size <= 4) {
            if (SherpaTokenSegmenter.buildAsrPhraseTurns(globalWords).size >= 6) return true
        }
        return false
    }

    private fun shouldRunVoicePhraseRefine(
        diar: DiarizationResult,
        globalWords: List<SherpaTokenSegmenter.TimedWord>,
    ): Boolean = diar.speakerVoices.size >= 2 && diar.turns.size >= 2 && globalWords.size >= 8

    /**
     * Intersected post-STT phrase-voice refinement: runs strictly after STT unload (preserving
     * 1 native model in RAM) on normal `>= 2`-speaker calls. Intersects Stage 2's exclusive turns
     * with sentence/pause-delimited ASR phrases (NEVER merging across existing Pyannote boundaries)
     * and scores sub-phrases against Stage 2's already-learned `speakerVoices`, splitting/re-labeling
     * a sub-phrase only when an opposing voice wins with a strong acoustic margin (`>= 0.14`).
     */
    private fun refineTurnsWithAsrPhrasesUsingVoices(
        wavFile: File,
        diar: DiarizationResult,
        globalWords: List<SherpaTokenSegmenter.TimedWord>,
        diarization: DiarizationModelDescriptor,
        threads: Int,
        narrowband: Boolean = false,
        preloadedExtractor: SpeakerEmbeddingExtractor? = null,
    ): DiarizationResult? {
        if (diar.speakerVoices.size < 2 || diar.turns.isEmpty() || globalWords.size < 8) return null
        val asrPhrases = SherpaTokenSegmenter.buildAsrPhraseTurns(globalWords)
        if (asrPhrases.size < 3) return null

        // Pre-compute normalized voice vectors keyed by speaker ID. For narrowband 8 kHz calls,
        // subtract the call-mean speaker voice to cancel the shared narrowband codec bias!
        val rawVoices = diar.speakerVoices.mapValues { (_, v) -> com.recall.data.VectorCodec.l2Normalize(v) }
        val voiceDim = rawVoices.values.firstOrNull()?.size ?: return null
        val voiceMean: FloatArray? = if (narrowband && rawVoices.size >= 2) {
            val acc = DoubleArray(voiceDim)
            for (v in rawVoices.values) {
                if (v.size == voiceDim) for (m in 0 until voiceDim) acc[m] += v[m]
            }
            FloatArray(voiceDim) { m -> (acc[m] / rawVoices.size.toDouble()).toFloat() }
        } else {
            null
        }
        fun toVoiceSpace(unit: FloatArray): FloatArray {
            val mu = voiceMean ?: return unit
            return com.recall.data.VectorCodec.l2Normalize(FloatArray(unit.size) { m -> unit[m] - mu[m] })
        }
        val voices = rawVoices.mapValues { (_, v) -> toVoiceSpace(v) }

        // For each existing Stage 2 exclusive turn, collect intersecting ASR sub-phrases (>= 250 ms).
        val sortedTurns = diar.turns.filter { it.endMs > it.startMs }.sortedBy { it.startMs }
        data class TurnWork(val turn: DiarizationTurn, val subPhrases: List<Pair<Long, Long>>)
        val work = ArrayList<TurnWork>(sortedTurns.size)
        var candidateSubSpans = 0
        for (t in sortedTurns) {
            val subs = ArrayList<Pair<Long, Long>>()
            for (p in asrPhrases) {
                if (p.endMs <= t.startMs) continue
                if (p.startMs >= t.endMs) break
                val s = maxOf(t.startMs, p.startMs)
                val e = minOf(t.endMs, p.endMs)
                if (e - s >= 250L) subs += s to e
            }
            // Refine turns that split into >= 2 ASR phrases (catching zero-pause intra-turn handoffs)
            // OR standalone turns <= 3.5 s that may have been mis-assigned by Stage 2.
            val shouldCheck = subs.size >= 2 || (subs.size == 1 && (t.endMs - t.startMs) <= 3_500L)
            if (shouldCheck) {
                work += TurnWork(t, subs)
                candidateSubSpans += subs.size
            } else {
                work += TurnWork(t, emptyList())
            }
        }
        if (candidateSubSpans == 0) return null

        return runCatching {
            val sr = PcmResampler.TARGET_SAMPLE_RATE
            val minSamples = (sr * 0.25f).toInt()
            val samples = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(sr).processInPlace(it)
            }
            val ownsExtractor = preloadedExtractor == null
            val extractor = preloadedExtractor ?: SpeakerEmbeddingExtractor(
                assetManager = null,
                config = SpeakerEmbeddingExtractorConfig(
                    model = diarization.embeddingPath,
                    numThreads = threads,
                    provider = "cpu",
                ),
            )
            try {
                fun embedSpan(startMs: Long, endMs: Long): FloatArray? {
                    val s0 = ((startMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((endMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    if (s1 - s0 < minSamples) return null
                    val slice = samples.copyOfRange(s0, s1)
                    var sumSq = 0.0
                    var peak = 0.0f
                    for (v in slice) {
                        sumSq += v * v
                        val a = kotlin.math.abs(v)
                        if (a > peak) peak = a
                    }
                    val rms = kotlin.math.sqrt(sumSq / slice.size.coerceAtLeast(1))
                    if (rms >= 1e-4 && peak >= 1e-4f) {
                        val gain = (0.125 / rms).toFloat().coerceAtMost(0.90f / peak).coerceIn(0.25f, 32f)
                        if (kotlin.math.abs(gain - 1f) >= 0.08f) {
                            for (k in slice.indices) slice[k] *= gain
                        }
                    }
                    val stream = extractor.createStream()
                    return try {
                        stream.acceptWaveform(slice, sr)
                        stream.inputFinished()
                        if (extractor.isReady(stream)) extractor.compute(stream).takeIf { it.size == voiceDim } else null
                    } finally {
                        runCatching { stream.release() }
                    }
                }

                val refinedRaw = ArrayList<DiarizationTurn>(sortedTurns.size + 8)
                var checked = 0
                var relabeled = 0

                for ((turn, subs) in work) {
                    if (subs.isEmpty()) {
                        refinedRaw += turn
                        continue
                    }
                    val origSp = turn.speaker
                    val origVoice = voices[origSp]
                    if (origVoice == null) {
                        refinedRaw += turn
                        continue
                    }

                    if (subs.size == 1) {
                        // Single-phrase short turn: only flip if opposing voice beats origVoice decisively.
                        val (s, e) = subs[0]
                        val emb = embedSpan(s, e)
                        checked++
                        if (emb != null) {
                            val unit = toVoiceSpace(com.recall.data.VectorCodec.l2Normalize(emb))
                            val origSim = com.recall.data.VectorCodec.cosineSimilarity(unit, origVoice)
                            var bestSp = origSp
                            var bestSim = origSim
                            for ((sp, vec) in voices) {
                                val sim = com.recall.data.VectorCodec.cosineSimilarity(unit, vec)
                                if (sim > bestSim) {
                                    bestSim = sim
                                    bestSp = sp
                                }
                            }
                            if (bestSp != origSp && (bestSim - origSim) >= 0.16f && (narrowband || bestSim >= 0.26f)) {
                                refinedRaw += turn.copy(speaker = bestSp, confidence = (bestSim - origSim).coerceIn(0.25f, 1.0f))
                                relabeled++
                                continue
                            }
                        }
                        refinedRaw += turn
                    } else {
                        // Turn contains >= 2 ASR sub-phrases: score each sub-phrase and preserve
                        // uncovered gaps under the original speaker so no turn coverage is lost.
                        val subSpeakers = IntArray(subs.size) { origSp }
                        val subConfs = FloatArray(subs.size) { turn.confidence }
                        var anyChanged = false
                        for (idx in subs.indices) {
                            val (s, e) = subs[idx]
                            val emb = embedSpan(s, e) ?: continue
                            checked++
                            val unit = toVoiceSpace(com.recall.data.VectorCodec.l2Normalize(emb))
                            val origSim = com.recall.data.VectorCodec.cosineSimilarity(unit, origVoice)
                            var bestSp = origSp
                            var bestSim = origSim
                            for ((sp, vec) in voices) {
                                val sim = com.recall.data.VectorCodec.cosineSimilarity(unit, vec)
                                if (sim > bestSim) {
                                    bestSim = sim
                                    bestSp = sp
                                }
                            }
                            if (bestSp != origSp && (bestSim - origSim) >= 0.14f && (narrowband || bestSim >= 0.24f)) {
                                subSpeakers[idx] = bestSp
                                subConfs[idx] = (bestSim - origSim).coerceIn(0.25f, 1.0f)
                                anyChanged = true
                                relabeled++
                            }
                        }
                        if (!anyChanged) {
                            refinedRaw += turn
                        } else {
                            // Partition [turn.startMs, turn.endMs] across the sub-phrases using midpoints.
                            for (idx in subs.indices) {
                                val pieceStart = if (idx == 0) turn.startMs else (subs[idx - 1].second + subs[idx].first) / 2L
                                val pieceEnd = if (idx == subs.lastIndex) turn.endMs else (subs[idx].second + subs[idx + 1].first) / 2L
                                if (pieceEnd > pieceStart) {
                                    refinedRaw += DiarizationTurn(pieceStart, pieceEnd, subSpeakers[idx], subConfs[idx])
                                }
                            }
                        }
                    }
                }

                if (relabeled == 0) return@runCatching null

                // Merge adjacent same-speaker turns within 300 ms while preserving speaker count.
                val merged = ArrayList<DiarizationTurn>(refinedRaw.size)
                for (t in refinedRaw.sortedBy { it.startMs }) {
                    val prev = merged.lastOrNull()
                    if (prev != null && prev.speaker == t.speaker && t.startMs - prev.endMs <= 300L) {
                        merged[merged.lastIndex] = prev.copy(
                            endMs = maxOf(prev.endMs, t.endMs),
                            confidence = maxOf(prev.confidence, t.confidence),
                        )
                    } else {
                        merged += t
                    }
                }
                // Never accidentally collapse a >= 2-speaker call down to 1 speaker during refinement.
                if (merged.map { it.speaker }.distinct().size < 2) return@runCatching null

                DiagLog.log("ai: diarization post-stt phrase-voice refine (checked=$checked, relabeled=$relabeled, turns=${sortedTurns.size}->${merged.size})")
                diar.copy(turns = merged)
            } finally {
                if (ownsExtractor) runCatching { extractor.release() }
            }
        }.onFailure { t ->
            DiagLog.log("ai: diarization post-stt phrase-voice refine skipped (${t.javaClass.simpleName})")
        }.getOrNull()
    }

    private fun refineDiarizationWithAsrPhrases(
        wavFile: File,
        globalWords: List<SherpaTokenSegmenter.TimedWord>,
        diarization: DiarizationModelDescriptor,
        threads: Int,
        ownerVoiceprint: FloatArray?,
        narrowband: Boolean = false,
        preloadedExtractor: SpeakerEmbeddingExtractor? = null,
    ): DiarizationResult? {
        val phraseTurns = SherpaTokenSegmenter.buildAsrPhraseTurns(globalWords)
        if (phraseTurns.size < 3) return null
        return runCatching {
            val sr = PcmResampler.TARGET_SAMPLE_RATE
            val minSamples = (sr * 0.16f).toInt()
            val samples = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(sr).processInPlace(it)
            }
            val ownsExtractor = preloadedExtractor == null
            val extractor = preloadedExtractor ?: SpeakerEmbeddingExtractor(
                assetManager = null,
                config = SpeakerEmbeddingExtractorConfig(
                    model = diarization.embeddingPath,
                    numThreads = threads,
                    provider = "cpu",
                ),
            )
            try {
                fun embedPhrase(startMs: Long, endMs: Long): FloatArray? {
                    val s0 = ((startMs * sr) / 1000L).toInt().coerceIn(0, samples.size)
                    val s1 = ((endMs * sr) / 1000L).toInt().coerceIn(s0, samples.size)
                    if (s1 - s0 < minSamples) return null
                    val slice = samples.copyOfRange(s0, s1)
                    var sumSq = 0.0
                    var peak = 0.0f
                    for (v in slice) {
                        sumSq += v * v
                        val a = kotlin.math.abs(v)
                        if (a > peak) peak = a
                    }
                    val rms = kotlin.math.sqrt(sumSq / slice.size.coerceAtLeast(1))
                    if (rms >= 1e-4 && peak >= 1e-4f) {
                        val gain = (0.125 / rms).toFloat().coerceAtMost(0.90f / peak).coerceIn(0.25f, 32f)
                        if (kotlin.math.abs(gain - 1f) >= 0.08f) {
                            for (i in slice.indices) slice[i] *= gain
                        }
                    }
                    val stream = extractor.createStream()
                    return try {
                        stream.acceptWaveform(slice, sr)
                        stream.inputFinished()
                        if (extractor.isReady(stream)) extractor.compute(stream).takeIf { it.isNotEmpty() } else null
                    } finally {
                        runCatching { stream.release() }
                    }
                }

                // Build the spectral graph from phrases >= 300 ms so sub-300 ms single-word glitches
                // never hijack the spectral cut while keeping short 0.30–0.44 s greetings in the graph;
                // shorter 160–299 ms phrases are still scored cleanly via embedSpan afterward.
                val graphMinMs = 300L
                val nodes = ArrayList<SpectralSpeakerClusterer.EmbeddingNode>(phraseTurns.size)
                for ((idx, pt) in phraseTurns.withIndex()) {
                    if (pt.endMs - pt.startMs < graphMinMs) continue
                    val emb = embedPhrase(pt.startMs, pt.endMs) ?: continue
                    nodes += SpectralSpeakerClusterer.EmbeddingNode(
                        turnIndex = idx,
                        startMs = pt.startMs,
                        endMs = pt.endMs,
                        embedding = emb,
                    )
                }
                if (nodes.size < 3) return@runCatching null
                val res = SpectralSpeakerClusterer.clusterTurns(
                    rawTurns = phraseTurns,
                    nodes = nodes,
                    ownerVoiceprint = ownerVoiceprint,
                    narrowband = narrowband,
                    embedSpan = ::embedPhrase,
                )
                if (res.speakerCount < 2) return@runCatching null
                // Guard against a singleton 1-phrase outlier cut (e.g. a noisy trailing word splitting
                // off from the rest of the call): require at least 2 speakers with meaningful duration.
                val durBySp = HashMap<Int, Long>()
                val turnsBySp = HashMap<Int, Int>()
                for (t in res.turns) {
                    durBySp[t.speaker] = (durBySp[t.speaker] ?: 0L) + (t.endMs - t.startMs)
                    turnsBySp[t.speaker] = (turnsBySp[t.speaker] ?: 0) + 1
                }
                val totalRefDur = durBySp.values.sum().coerceAtLeast(1L)
                val minSpDur = durBySp.values.minOrNull() ?: 0L
                val minSpTurns = turnsBySp.values.minOrNull() ?: 0
                if (phraseTurns.size >= 5 && minSpTurns < 2 && minSpDur.toDouble() / totalRefDur < 0.18) {
                    DiagLog.log("ai: diarization asr-phrase refine rejected singleton cut (phrases=${phraseTurns.size}, minSpTurns=$minSpTurns, minSpMs=$minSpDur)")
                    return@runCatching null
                }
                DiagLog.log(
                    "ai: diarization asr-phrase refine (phrases=${phraseTurns.size}, nodes=${nodes.size}, spk=${res.speakerCount}, turns=${res.turns.size}, p10=${String.format(java.util.Locale.US, "%.2f", res.p10Cos)}, sil=${String.format(java.util.Locale.US, "%.2f", res.bestSilhouette)}, maxInterCos=${String.format(java.util.Locale.US, "%.2f", res.maxInterClusterCos)})"
                )
                DiarizationResult(
                    turns = res.turns,
                    overlapTurns = res.turns,
                    speakerVoices = res.speakerVoices,
                    rawStage1SpeakerCount = 1,
                )
            } finally {
                if (ownsExtractor) runCatching { extractor.release() }
            }
        }.onFailure { t ->
            DiagLog.log("ai: diarization asr-phrase refine skipped (${t.javaClass.simpleName})")
        }.getOrNull()
    }

    private fun transcribeSherpaParakeet(
        wavFile: File,
        model: SttModelDescriptor.SherpaParakeet,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        enableVoiceSplit: Boolean,
        ownerVoiceprint: FloatArray?,
        onProgress: (detail: String, fraction: Float?) -> Unit,
        isCancelled: () -> Boolean = { false },
    ): TranscriptOutput {
        var sttLeveled = false
        lateinit var audioStats: AudioLevelSummary
        lateinit var vadSpans: List<Pair<Long, Long>>
        lateinit var diarResult: DiarizationResult
        val sttSamples: FloatArray = run {
            val diarSamples = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it)
            }
            audioStats = AudioLevelSummary.measure(diarSamples)
            sttLeveled = !evalDisableAdaptiveLeveling && audioStats.needsAdaptiveLeveling()
            val leveledSamples = if (sttLeveled) {
                diarSamples.copyOf().also { TelephonyAudioConditioner(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it) }
            } else {
                diarSamples
            }
            vadSpans = runSileroVad(leveledSamples)
            diarResult = if (diarization != null) {
                onProgress("Separating speakers…", 0.08f)
                // Feed leveled audio to Stage 1 segmentation (so -30..-46 dBFS far-end callers are heard)
                // while Stage 2 embeddings use raw+HPF audio with per-slice linear RMS normalization.
                runSpeakerDiarization(
                    segSamples = leveledSamples,
                    embSamples = diarSamples,
                    diarization = diarization,
                    threads = threads,
                    expectedSpeakers = diarizationSpeakers,
                    enableVoiceSplit = enableVoiceSplit,
                    ownerVoiceprint = ownerVoiceprint,
                    segLeveled = sttLeveled,
                    vadSpans = vadSpans,
                    narrowband = audioStats.isNarrowband,
                )
            } else {
                DiarizationResult(emptyList(), emptyList(), emptyMap())
            }
            leveledSamples
        } // diarSamples goes out of scope before loading Parakeet into RAM
        val rawTurns = diarResult.turns
        val perTurnMode = rawTurns.isNotEmpty() && evalForcePerTurn
        val windows = if (perTurnMode) {
            VadWindowBuilder.buildCoverageSafeTurnWindows(
                diarizationTurns = rawTurns,
                vadSpansMs = vadSpans,
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                maxWindowSec = 45,
            )
        } else {
            VadWindowBuilder.buildCoverageSafeWindows(
                vadSpansMs = vadSpans,
                diarizationTurns = rawTurns,
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                minWindowSec = 35,
                maxWindowSec = 55,
            )
        }.ifEmpty {
            listOf(
                AudioWindow(
                    startSample = 0,
                    endSample = sttSamples.size,
                    startMs = 0L,
                    endMs = (sttSamples.size.toLong() * 1000L) / PcmResampler.TARGET_SAMPLE_RATE,
                )
            )
        }
        if (windows.isEmpty()) return TranscriptOutput(language = languageCode.takeUnless { it.isBlank() || it == "auto" }, fullText = "", segments = emptyList())

        val featureDim = ModelFormatDetector.detectParakeetFeatureDim(model.encoderPath, model.rootPath)
        onProgress("Loading speech model…", 0.16f)
        DiagLog.log("ai: stt sherpa-parakeet init (threads=$threads, mels=$featureDim, mode=${if (perTurnMode) "per-turn" else "vad"}, windows=${windows.size}, sttLeveled=$sttLeveled, hbP50=${audioStats.highBandPermilleP50}, diarized=$perTurnMode)")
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
        val globalWords = ArrayList<SherpaTokenSegmenter.TimedWord>()
        val perTurnSegments = ArrayList<com.recall.data.TranscriptSegment>()
        val fallbackSegments = ArrayList<com.recall.data.TranscriptSegment>()
        var tokenFallbackWins = 0
        var totalWords = 0
        var detectedLang: String? = languageCode.takeUnless { it.isBlank() || it == "auto" }
        try {
            val totalWindows = windows.size
            for ((idx, win) in windows.withIndex()) {
                if (isCancelled()) throw CancellationException("Transcription cancelled")
                val startFrac = 0.18f + 0.78f * (idx.toFloat() / totalWindows.toFloat())
                onProgress(
                    if (totalWindows > 1) "Transcribing part ${idx + 1} of $totalWindows…" else "Transcribing audio…",
                    startFrac,
                )
                val slice = sttSamples.copyOfRange(win.startSample, win.endSample)
                val stream = recognizer.createStream()
                try {
                    stream.acceptWaveform(slice, PcmResampler.TARGET_SAMPLE_RATE)
                    recognizer.decode(stream)
                    val result = recognizer.getResult(stream)
                    val text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                    if (result.lang.isNotBlank()) {
                        detectedLang = result.lang.trim()
                    }
                    if (text.isNotEmpty()) {
                        val extraction = SherpaTokenSegmenter.extractWindowWords(
                            fullText = text,
                            tokens = result.tokens,
                            timestampsSec = result.timestamps,
                            durationsSec = result.durations,
                            windowOffsetMs = win.startMs,
                            rawFullText = result.text,
                        )
                        if (extraction.usedProportionalFallback) tokenFallbackWins++
                        val winSpeaker = win.speaker
                        if (perTurnMode && winSpeaker != null) {
                            if (extraction.words.isNotEmpty()) {
                                totalWords += extraction.words.size
                                perTurnSegments += SherpaTokenSegmenter.groupTurnWordsToSegments(
                                    words = extraction.words,
                                    speaker = winSpeaker,
                                    turnStartMs = win.startMs,
                                    turnEndMs = win.endMs,
                                    overlapTurns = diarResult.overlapTurns,
                                )
                            } else {
                                totalWords += text.split(' ').count { it.isNotEmpty() }
                                perTurnSegments += com.recall.data.TranscriptSegment(
                                    text = text,
                                    startMs = win.startMs,
                                    endMs = win.endMs,
                                    speaker = winSpeaker,
                                    overlapSpeakers = SherpaTokenSegmenter.findTrueSimultaneousOverlaps(
                                        win.startMs,
                                        win.endMs,
                                        winSpeaker,
                                        diarResult.overlapTurns,
                                    ),
                                )
                            }
                        } else if (extraction.words.isNotEmpty()) {
                            val wordsToAdd = if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                TranscriptPostProcessor.deduplicateOverlapWords(globalWords, extraction.words)
                            } else {
                                extraction.words
                            }
                            globalWords += wordsToAdd
                        } else {
                            fallbackSegments += com.recall.data.TranscriptSegment(text, win.startMs, win.endMs)
                        }
                    }
                    DiagLog.log("ai: stt sherpa-parakeet window ${idx + 1}/$totalWindows done (toks=${result.tokens.size}, ts=${result.timestamps.size})")
                } finally {
                    runCatching { stream.release() }
                }
            }
        } finally {
            runCatching { recognizer.release() }
        }
        val effectiveDiar = if (!perTurnMode && diarization != null) {
            when {
                shouldRunAsrPhraseRefine(diarResult, globalWords, audioStats.durationMs) ->
                    refineDiarizationWithAsrPhrases(wavFile, globalWords, diarization, threads, ownerVoiceprint, narrowband = audioStats.isNarrowband) ?: diarResult
                shouldRunVoicePhraseRefine(diarResult, globalWords) ->
                    refineTurnsWithAsrPhrasesUsingVoices(wavFile, diarResult, globalWords, diarization, threads, narrowband = audioStats.isNarrowband) ?: diarResult
                else -> diarResult
            }
        } else {
            diarResult
        }
        val finalSegments = if (perTurnMode) {
            DiagLog.log("ai: stt per-turn done (turns=${windows.size}, segments=${perTurnSegments.size}, words=$totalWords, tokenFallbackWins=$tokenFallbackWins)")
            perTurnSegments
        } else if (globalWords.isNotEmpty()) {
            val aligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(
                words = globalWords,
                diarizationTurns = effectiveDiar.turns,
                overlapTurns = effectiveDiar.overlapTurns,
            )
            DiagLog.log("ai: stt align done (words=${globalWords.size}, segments=${aligned.segments.size}, viterbiSwitches=${aligned.viterbiSwitches}, tokenFallbackWins=$tokenFallbackWins)")
            if (fallbackSegments.isEmpty()) aligned.segments else (aligned.segments + fallbackSegments).sortedBy { it.startMs }
        } else {
            fallbackSegments
        }
        val fullText = finalSegments.joinToString(" ") { it.text }.trim()
        return TranscriptOutput(
            language = detectedLang,
            fullText = fullText,
            segments = finalSegments,
            speakerVoices = effectiveDiar.speakerVoices,
            isNarrowband = audioStats.isNarrowband,
        )
    }

    private fun isWhisperLoopFailure(
        rawText: String,
        strippedText: String,
        tokenCount: Int,
        durMs: Long,
    ): Boolean {
        if (durMs < 5_000L) return false
        val rawWordCount = rawText.trim().split(Regex("""\s+""")).count { it.isNotEmpty() }
        val cleanWordCount = strippedText.split(' ').count { it.isNotEmpty() }
        return (rawWordCount - cleanWordCount >= 8) || (tokenCount >= 160 && cleanWordCount * 4 < tokenCount)
    }

    /**
     * When greedy Whisper enters a repetition loop inside a >= 5 s super-window (`>= 8` stripped
     * words or `>= 160` tokens collapsing to `< 1/4` as many words), split the window once at its
     * quietest acoustic boundary and decode the two halves independently to recover lost speech.
     */
    private fun maybeRetryWhisperLoopWindow(
        recognizer: OfflineRecognizer,
        sttSamples: FloatArray,
        win: AudioWindow,
        trailingSilenceSamples: Int,
        rawText: String,
        strippedText: String,
        tokenCount: Int,
        initialWords: List<SherpaTokenSegmenter.TimedWord>,
    ): List<SherpaTokenSegmenter.TimedWord>? {
        if (!isWhisperLoopFailure(rawText, strippedText, tokenCount, win.endMs - win.startMs)) return null

        val sr = PcmResampler.TARGET_SAMPLE_RATE
        val sliceLen = win.endSample - win.startSample
        val searchStart = win.startSample + sliceLen / 3
        val searchEnd = win.startSample + (sliceLen * 2) / 3
        val frameSamples = (sr / 25).coerceAtLeast(1)
        val splitSample = if (searchEnd - searchStart >= frameSamples * 2) {
            AudioWindowSplitter.findQuietestBoundary(sttSamples, searchStart, searchEnd, frameSamples)
        } else {
            win.startSample + sliceLen / 2
        }
        val splitMs = (splitSample.toLong() * 1000L) / sr
        val halves = listOf(
            AudioWindow(win.startSample, splitSample, win.startMs, splitMs),
            AudioWindow(splitSample, win.endSample, splitMs, win.endMs),
        )
        val recovered = ArrayList<SherpaTokenSegmenter.TimedWord>()
        for (h in halves) {
            val hLen = h.endSample - h.startSample
            if (hLen <= 0) continue
            val buf = FloatArray(hLen + trailingSilenceSamples)
            sttSamples.copyInto(buf, 0, h.startSample, h.endSample)
            val stream = recognizer.createStream()
            try {
                stream.setOption("max_tokens_per_second", "18")
                stream.acceptWaveform(buf, sr)
                recognizer.decode(stream)
                val r = recognizer.getResult(stream)
                val t = TranscriptPostProcessor.stripRepetitionLoops(r.text)
                if (t.isNotEmpty() && r.timestamps.isNotEmpty() && r.tokens.isNotEmpty()) {
                    val ext = SherpaTokenSegmenter.extractWindowWords(t, r.tokens, r.timestamps, r.durations, h.startMs, rawFullText = r.text)
                    recovered += if (recovered.isNotEmpty() && ext.words.isNotEmpty()) {
                        TranscriptPostProcessor.deduplicateOverlapWords(recovered, ext.words)
                    } else {
                        ext.words
                    }
                }
            } finally {
                runCatching { stream.release() }
            }
        }
        if (recovered.size > initialWords.size) {
            DiagLog.log("ai: stt sherpa-whisper loop-retry [${win.startMs}..${win.endMs}ms] recovered ${initialWords.size}->${recovered.size} words (split=${splitMs}ms)")
            return recovered
        }
        return null
    }

    private fun transcribeSherpaWhisper(
        wavFile: File,
        model: SttModelDescriptor.SherpaWhisper,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        enableVoiceSplit: Boolean,
        ownerVoiceprint: FloatArray?,
        onProgress: (detail: String, fraction: Float?) -> Unit,
        isCancelled: () -> Boolean = { false },
    ): TranscriptOutput {
        val langArg = languageCode.takeUnless { it.isBlank() || it == "auto" }.orEmpty()
        // Linear 90 Hz HPF in-place preserves vocal-tract timbre for speaker embeddings & segmentation
        // without allocating a redundant full-call copy; adaptive loudness leveling runs only when needed.
        var sttLeveled = false
        lateinit var audioStats: AudioLevelSummary
        lateinit var vadSpans: List<Pair<Long, Long>>
        lateinit var diarResult: DiarizationResult
        val sttSamples: FloatArray = run {
            val diarSamples = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it)
            }
            audioStats = AudioLevelSummary.measure(diarSamples)
            sttLeveled = !evalDisableAdaptiveLeveling && audioStats.needsAdaptiveLeveling()
            val leveledSamples = if (sttLeveled) {
                diarSamples.copyOf().also { TelephonyAudioConditioner(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it) }
            } else {
                diarSamples
            }
            vadSpans = runSileroVad(leveledSamples)
            diarResult = if (diarization != null) {
                onProgress("Separating speakers…", 0.08f)
                // Feed leveled audio to Stage 1 segmentation (so -30..-46 dBFS far-end callers are heard)
                // while Stage 2 embeddings use raw+HPF audio with per-slice linear RMS normalization.
                runSpeakerDiarization(
                    segSamples = leveledSamples,
                    embSamples = diarSamples,
                    diarization = diarization,
                    threads = threads,
                    expectedSpeakers = diarizationSpeakers,
                    enableVoiceSplit = enableVoiceSplit,
                    ownerVoiceprint = ownerVoiceprint,
                    segLeveled = sttLeveled,
                    vadSpans = vadSpans,
                    narrowband = audioStats.isNarrowband,
                )
            } else {
                DiarizationResult(emptyList(), emptyList(), emptyMap())
            }
            leveledSamples
        } // diarSamples goes out of scope before loading Whisper into RAM
        val rawTurns = diarResult.turns
        val perTurnMode = rawTurns.isNotEmpty() && evalForcePerTurn

        // When diarization turns exist, transcribe each consolidated speaker turn directly (with
        // midpoint-safe ±120 ms padding + Silero VAD/RMS coverage-safety net so quiet speech and
        // call endings are never dropped) to eliminate cross-speaker word bleeding by construction.
        // Without diarization, fall back to coverage-safe 10–16 s VAD+RMS windows.
        val windows = if (perTurnMode) {
            VadWindowBuilder.buildCoverageSafeTurnWindows(
                diarizationTurns = rawTurns,
                vadSpansMs = vadSpans,
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                maxWindowSec = 15,
            )
        } else {
            // Whisper's 30 s encoder always pads to 3000 Mel frames regardless of input length;
            // 18-26 s pause-aligned windows halve encoder passes & seams while leaving headroom
            // for our 0.5 s EOT silence tail and Whisper's 448-token Hebrew BPE ceiling.
            VadWindowBuilder.buildCoverageSafeWindows(
                vadSpansMs = vadSpans,
                diarizationTurns = rawTurns,
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                minWindowSec = evalWhisperMinSec,
                maxWindowSec = evalWhisperMaxSec,
                longSilenceBreakMs = evalWhisperLongSilenceMs,
            )
        }.ifEmpty {
            AudioWindowSplitter.split(
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                minWindowSec = evalWhisperMinSec,
                maxWindowSec = evalWhisperMaxSec,
                silenceRmsThreshold = 0.0005f,
            )
        }
        val featureDim = ModelFormatDetector.detectWhisperFeatureDim(model.encoderPath, model.rootPath)
        val vadLastMs = vadSpans.maxOfOrNull { it.second } ?: 0L
        val diarLastMs = rawTurns.maxOfOrNull { it.endMs } ?: 0L
        val winLastMs = windows.maxOfOrNull { it.endMs } ?: 0L
        DiagLog.log(
            "ai: audio stats (durMs=${audioStats.durationMs}, dB=${audioStats.p10Db}/${audioStats.p50Db}/${audioStats.p90Db}, active=${audioStats.activeFramePercent}%, hbP50=${audioStats.highBandPermilleP50}, uhbP90=${audioStats.ultraHighPermilleP90}, nb=${audioStats.isNarrowband}, sttLeveled=$sttLeveled, vadEndMs=$vadLastMs, diarEndMs=$diarLastMs, winEndMs=$winLastMs)"
        )
        DiagLog.log(
            "ai: stt sherpa-whisper init (threads=$threads, mels=$featureDim, lang=${langArg.ifEmpty { "auto" }}, mode=${if (perTurnMode) "per-turn" else "vad"}, windows=${windows.size}, vad=${vadSpans.size}, diarized=$perTurnMode)"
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
        val globalWords = ArrayList<SherpaTokenSegmenter.TimedWord>()
        val perTurnSegments = ArrayList<com.recall.data.TranscriptSegment>()
        val fallbackSegments = ArrayList<com.recall.data.TranscriptSegment>()
        var tokenFallbackWins = 0
        var totalWords = 0
        var detectedLang = langArg
        val trailingSilenceSamples = PcmResampler.TARGET_SAMPLE_RATE / 2 // 0.5 s silence tail prevents cutting off final word
        val unintelligibleSpans = ArrayList<Pair<Long, Long>>()
        try {
            val totalWindows = windows.size
            for ((idx, win) in windows.withIndex()) {
                if (isCancelled()) throw CancellationException("Transcription cancelled")
                val startFrac = 0.16f + 0.80f * (idx.toFloat() / totalWindows.toFloat())
                onProgress(
                    if (totalWindows > 1) "Transcribing part ${idx + 1} of $totalWindows…" else "Transcribing audio…",
                    startFrac,
                )
                val sliceLen = win.endSample - win.startSample
                val paddedSlice = FloatArray(sliceLen + trailingSilenceSamples)
                sttSamples.copyInto(paddedSlice, destinationOffset = 0, startIndex = win.startSample, endIndex = win.endSample)
                val stream = recognizer.createStream()
                try {
                    // Critical for Hebrew byte-level BPE (2.5–4.5 tokens/word): sherpa-onnx's default
                    // max_tokens_per_second=6 truncates dense Hebrew windows and fast short turns!
                    stream.setOption("max_tokens_per_second", "18")
                    stream.acceptWaveform(paddedSlice, PcmResampler.TARGET_SAMPLE_RATE)
                    recognizer.decode(stream)
                    val result = recognizer.getResult(stream)
                    var text = TranscriptPostProcessor.stripRepetitionLoops(result.text)
                    if (detectedLang.isEmpty() && result.lang.isNotBlank()) {
                        detectedLang = result.lang.trim()
                    }
                    var winWords = 0
                    var winSpans = 0
                    var winFb = false
                    val winSpeaker = win.speaker
                    if (text.isNotEmpty()) {
                        if (perTurnMode && winSpeaker != null) {
                            if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                                val extraction = SherpaTokenSegmenter.extractWindowWords(
                                    fullText = text,
                                    tokens = result.tokens,
                                    timestampsSec = result.timestamps,
                                    durationsSec = result.durations,
                                    windowOffsetMs = win.startMs,
                                    rawFullText = result.text,
                                )
                                winWords = extraction.words.size
                                winSpans = extraction.tokenSpanCount
                                winFb = extraction.usedProportionalFallback
                                if (extraction.usedProportionalFallback) tokenFallbackWins++
                                if (extraction.words.isNotEmpty()) {
                                    totalWords += extraction.words.size
                                    perTurnSegments += SherpaTokenSegmenter.groupTurnWordsToSegments(
                                        words = extraction.words,
                                        speaker = winSpeaker,
                                        turnStartMs = win.startMs,
                                        turnEndMs = win.endMs,
                                        overlapTurns = diarResult.overlapTurns,
                                    )
                                } else {
                                    totalWords += text.split(' ').count { it.isNotEmpty() }
                                    perTurnSegments += com.recall.data.TranscriptSegment(
                                        text = text,
                                        startMs = win.startMs,
                                        endMs = win.endMs,
                                        speaker = winSpeaker,
                                        overlapSpeakers = SherpaTokenSegmenter.findTrueSimultaneousOverlaps(
                                            win.startMs,
                                            win.endMs,
                                            winSpeaker,
                                            diarResult.overlapTurns,
                                        ),
                                    )
                                }
                            } else {
                                winWords = text.split(' ').count { it.isNotEmpty() }
                                totalWords += winWords
                                val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(
                                    samples = sttSamples,
                                    startSample = win.startSample,
                                    endSample = win.endSample,
                                    sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                                )
                                perTurnSegments += SentenceSegmentSplitter.splitWindowText(
                                    text = text,
                                    startMs = win.startMs,
                                    endMs = win.endMs,
                                    speaker = winSpeaker,
                                    pauseTimestampsMs = audioPauses,
                                ).map { seg ->
                                    seg.copy(
                                        overlapSpeakers = SherpaTokenSegmenter.findTrueSimultaneousOverlaps(
                                            seg.startMs,
                                            seg.endMs,
                                            winSpeaker,
                                            diarResult.overlapTurns,
                                        )
                                    )
                                }
                            }
                        } else if (result.timestamps.isNotEmpty() && result.tokens.isNotEmpty()) {
                            // Non-diarized VAD fallback: extract word timestamps BEFORE overlap dedup.
                            var extraction = SherpaTokenSegmenter.extractWindowWords(
                                fullText = text,
                                tokens = result.tokens,
                                timestampsSec = result.timestamps,
                                durationsSec = result.durations,
                                windowOffsetMs = win.startMs,
                                rawFullText = result.text,
                            )
                            val isLoop = isWhisperLoopFailure(result.text, text, result.tokens.size, win.endMs - win.startMs)
                            val retried = if (isLoop) {
                                maybeRetryWhisperLoopWindow(recognizer, sttSamples, win, trailingSilenceSamples, result.text, text, result.tokens.size, extraction.words)
                            } else {
                                null
                            }
                            if (retried != null) {
                                extraction = SherpaTokenSegmenter.WindowWordExtraction(retried, usedProportionalFallback = false, tokenSpanCount = retried.size)
                            } else if (isLoop && extraction.words.isEmpty() && (win.endMs - win.startMs) >= 4_000L) {
                                unintelligibleSpans += win.startMs to win.endMs
                            }
                            winWords = extraction.words.size
                            winSpans = extraction.tokenSpanCount
                            winFb = extraction.usedProportionalFallback
                            if (extraction.usedProportionalFallback) tokenFallbackWins++
                            val wordsToAdd = if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                TranscriptPostProcessor.deduplicateOverlapWords(globalWords, extraction.words)
                            } else {
                                extraction.words
                            }
                            globalWords += wordsToAdd
                        } else {
                            if (idx > 0 && win.startMs < windows[idx - 1].endMs && fallbackSegments.isNotEmpty()) {
                                val prevText = fallbackSegments.last().text
                                val merged = TranscriptPostProcessor.mergeOverlappingText(prevText, text)
                                if (merged.startsWith(prevText)) {
                                    text = merged.removePrefix(prevText).trim()
                                }
                            }
                            if (text.isNotEmpty()) {
                                val audioPauses = AudioWindowSplitter.findPauseTimestampsMs(
                                    samples = sttSamples,
                                    startSample = win.startSample,
                                    endSample = win.endSample,
                                    sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
                                )
                                val activeSpans = vadSpans.mapNotNull { (s0, e0) ->
                                    val s = maxOf(win.startMs, s0)
                                    val e = minOf(win.endMs, e0)
                                    if (e > s) s to e else null
                                }
                                fallbackSegments += SentenceSegmentSplitter.splitWindowText(
                                    text = text,
                                    startMs = win.startMs,
                                    endMs = win.endMs,
                                    speaker = null,
                                    pauseTimestampsMs = audioPauses,
                                    activeSpans = activeSpans,
                                )
                            }
                        }
                    } else if (!perTurnMode && isWhisperLoopFailure(result.text, text, result.tokens.size, win.endMs - win.startMs)) {
                        val retried = maybeRetryWhisperLoopWindow(recognizer, sttSamples, win, trailingSilenceSamples, result.text, text, result.tokens.size, emptyList())
                        if (retried != null && retried.isNotEmpty()) {
                            winWords = retried.size
                            winSpans = retried.size
                            globalWords += if (idx > 0 && win.startMs < windows[idx - 1].endMs && globalWords.isNotEmpty()) {
                                TranscriptPostProcessor.deduplicateOverlapWords(globalWords, retried)
                            } else {
                                retried
                            }
                        } else if ((win.endMs - win.startMs) >= 4_000L) {
                            unintelligibleSpans += win.startMs to win.endMs
                        }
                    }
                    val doneFrac = 0.16f + 0.84f * ((idx + 1).toFloat() / totalWindows.toFloat())
                    onProgress(
                        if (totalWindows > 1) "Transcribed part ${idx + 1} of $totalWindows" else "Transcription complete",
                        doneFrac,
                    )
                    val spTag = winSpeaker?.let { " S$it" }.orEmpty()
                    DiagLog.log(
                        "ai: stt sherpa-whisper window ${idx + 1}/${windows.size} [${win.startMs}..${win.endMs}ms$spTag] done (toks=${result.tokens.size}, ts=${result.timestamps.size}, words=$winWords, spans=$winSpans, fb=$winFb)"
                    )
                } finally {
                    runCatching { stream.release() }
                }
            }
        } finally {
            runCatching { recognizer.release() }
        }

        val effectiveDiar = if (!perTurnMode && diarization != null) {
            when {
                shouldRunAsrPhraseRefine(diarResult, globalWords, audioStats.durationMs) ->
                    refineDiarizationWithAsrPhrases(wavFile, globalWords, diarization, threads, ownerVoiceprint, narrowband = audioStats.isNarrowband) ?: diarResult
                shouldRunVoicePhraseRefine(diarResult, globalWords) ->
                    refineTurnsWithAsrPhrasesUsingVoices(wavFile, diarResult, globalWords, diarization, threads, narrowband = audioStats.isNarrowband) ?: diarResult
                else -> diarResult
            }
        } else {
            diarResult
        }

        val snappedGlobalWords = if (!perTurnMode && globalWords.size >= 2) {
            val snapped = SherpaTokenSegmenter.snapAcousticSilenceDriftedWords(
                words = globalWords,
                samples = sttSamples,
                sampleRate = PcmResampler.TARGET_SAMPLE_RATE,
            )
            val moved = globalWords.indices.count { k -> globalWords[k].startMs != snapped[k].startMs }
            if (moved > 0) {
                DiagLog.log("ai: stt acoustic-onset-snap moved $moved/${globalWords.size} words")
            }
            snapped
        } else {
            globalWords
        }

        val taggedSegments = if (perTurnMode) {
            val segPreview = perTurnSegments.take(8).joinToString(",") { seg ->
                val wCnt = seg.text.split(' ').count { it.isNotEmpty() }
                "${String.format(java.util.Locale.US, "%.1f", seg.startMs / 1000f)}-${String.format(java.util.Locale.US, "%.1f", seg.endMs / 1000f)}/S${seg.speaker ?: -1}/${wCnt}w"
            }
            DiagLog.log(
                "ai: stt per-turn done (turns=${windows.size}, segments=${perTurnSegments.size}, words=$totalWords, tokenFallbackWins=$tokenFallbackWins, firstSegs=[$segPreview])"
            )
            perTurnSegments
        } else if (snappedGlobalWords.isNotEmpty()) {
            val aligned = SherpaTokenSegmenter.alignGlobalWordsToSegments(
                words = snappedGlobalWords,
                diarizationTurns = effectiveDiar.turns,
                overlapTurns = effectiveDiar.overlapTurns,
            )
            val segPreview = aligned.segments.take(8).joinToString(",") { seg ->
                val wCnt = seg.text.split(' ').count { it.isNotEmpty() }
                "${String.format(java.util.Locale.US, "%.1f", seg.startMs / 1000f)}-${String.format(java.util.Locale.US, "%.1f", seg.endMs / 1000f)}/S${seg.speaker ?: -1}/${wCnt}w"
            }
            DiagLog.log(
                "ai: stt align done (words=${snappedGlobalWords.size}, segments=${aligned.segments.size}, viterbiSwitches=${aligned.viterbiSwitches}, tokenFallbackWins=$tokenFallbackWins, unintelligibleSpans=${unintelligibleSpans.size}, firstSegs=[$segPreview])"
            )
            val base = if (fallbackSegments.isEmpty()) {
                aligned.segments
            } else {
                (aligned.segments + fallbackSegments).sortedBy { it.startMs }
            }
            SherpaTokenSegmenter.insertUnintelligibleMarkers(base, unintelligibleSpans, effectiveDiar.turns, detectedLang.ifEmpty { languageCode })
        } else {
            SherpaTokenSegmenter.insertUnintelligibleMarkers(fallbackSegments, unintelligibleSpans, effectiveDiar.turns, detectedLang.ifEmpty { languageCode })
        }
        val fullText = taggedSegments.joinToString(" ") { it.text }.trim()
        return TranscriptOutput(
            language = detectedLang.takeIf { it.isNotEmpty() },
            fullText = fullText,
            segments = taggedSegments,
            speakerVoices = effectiveDiar.speakerVoices,
            isNarrowband = audioStats.isNarrowband,
        )
    }

    private fun transcribeWhisperCpp(
        wavFile: File,
        model: SttModelDescriptor.WhisperGgml,
        languageCode: String,
        threads: Int,
        diarization: DiarizationModelDescriptor?,
        diarizationSpeakers: Int,
        enableVoiceSplit: Boolean,
        ownerVoiceprint: FloatArray?,
        onProgress: (detail: String, fraction: Float?) -> Unit,
    ): TranscriptOutput {
        var isNarrowband = false
        val diarResult = if (diarization != null) {
            onProgress("Separating speakers…", 0.08f)
            val diarSamples = AudioWavDecoder.readWavAsFloatArray(wavFile).also {
                HighPassFilter90Hz(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it)
            }
            val stats = AudioLevelSummary.measure(diarSamples)
            isNarrowband = stats.isNarrowband
            val leveled = stats.needsAdaptiveLeveling()
            val segSamples = if (leveled) {
                diarSamples.copyOf().also { TelephonyAudioConditioner(PcmResampler.TARGET_SAMPLE_RATE).processInPlace(it) }
            } else {
                diarSamples
            }
            runSpeakerDiarization(segSamples, diarSamples, diarization, threads, diarizationSpeakers, enableVoiceSplit, ownerVoiceprint, segLeveled = leveled, narrowband = stats.isNarrowband)
        } else {
            DiarizationResult(emptyList(), emptyList(), emptyMap())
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
                isNarrowband = isNarrowband,
            )
        } else {
            out.copy(isNarrowband = isNarrowband)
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

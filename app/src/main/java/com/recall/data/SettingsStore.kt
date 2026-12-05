package com.recall.data

import android.content.Context
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

enum class LlmBackendPreference {
    /** Pick Tensor G5+ NPU automatically for matching AOT `.litertlm` models; otherwise CPU. */
    AUTO,
    CPU,
    /** Opt-in OpenCL GPU acceleration for `.litertlm` models (note: higher RAM & first-run compile). */
    GPU,
    /** Force NPU when a matching SoC AOT `.litertlm` model is installed; falls back to CPU safely. */
    NPU,
}

data class AppSettings(
    /** Persisted SAF tree URI for the GrapheneOS Recordings/CallRecordings directory. */
    val folderTreeUri: String? = null,
    val folderDisplayName: String? = null,
    /** Also scan MediaStore audio under Recordings/CallRecordings when permission is granted. */
    val useMediaStoreScan: Boolean = true,
    /** The user chose "Not now" for the optional setup items on the home screen. */
    val hideSetupHints: Boolean = false,
    /** Use wallpaper Material You dynamic colors instead of Recall's default soft sage theme. */
    val useDynamicColor: Boolean = false,
    // --- On-device AI settings (100% offline, locally imported models) ---
    /** Path to either a sherpa-onnx model directory (Parakeet / Whisper ONNX) or a Whisper `.bin` file. */
    val sttModelPath: String? = null,
    val sttModelName: String? = null,
    /** Language hint (`"auto"` or ISO-639-1 like `"en"`, `"he"`). */
    val sttLanguage: String = "auto",
    /** 0 = auto (4 performance-core threads on 8-core Pixels). */
    val sttThreads: Int = 0,
    /** Path to a `.gguf` (llama.cpp) or `.litertlm` (LiteRT-LM) summarization model. */
    val llmModelPath: String? = null,
    val llmModelName: String? = null,
    val llmBackend: LlmBackendPreference = LlmBackendPreference.AUTO,
    /** Output language for summaries & key points (`"auto"` = match call, `"he"` = Hebrew, `"en"` = English). */
    val summaryLanguage: String = "auto",
    /** Path to a `.gguf` embedding model (e.g. `nomic-embed-text-v1.5.Q4_K_M.gguf`) for semantic search. */
    val embedModelPath: String? = null,
    val embedModelName: String? = null,
    /** Optional folder containing segmentation ONNX + speaker embedding ONNX for automatic speaker separation. */
    val diarizationModelPath: String? = null,
    val diarizationModelName: String? = null,
    /** 0 = automatic multi-speaker discovery (default). */
    val diarizationSpeakers: Int = 0,
    /** Automatically queue newly synced calls for on-device AI processing when an STT model is configured. */
    val autoProcessNewCalls: Boolean = false,
    /** Require the phone to be charging before WorkManager starts background AI jobs. */
    val processOnlyWhileCharging: Boolean = false,
) {
    val hasSttModel: Boolean get() = !sttModelPath.isNullOrBlank()
    val hasLlmModel: Boolean get() = !llmModelPath.isNullOrBlank()
    val hasEmbedModel: Boolean get() = !embedModelPath.isNullOrBlank()
    val hasDiarizationModel: Boolean get() = !diarizationModelPath.isNullOrBlank()
}

class SettingsStore(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val _flow = MutableStateFlow(load())
    val flow: StateFlow<AppSettings> = _flow

    private fun load(): AppSettings {
        val d = AppSettings()
        val backendRaw = prefs.getString("llmBackend", d.llmBackend.name)
        val backend = runCatching {
            LlmBackendPreference.valueOf(backendRaw ?: d.llmBackend.name)
        }.getOrDefault(d.llmBackend)
        return AppSettings(
            folderTreeUri = prefs.getString("folderTreeUri", d.folderTreeUri),
            folderDisplayName = prefs.getString("folderDisplayName", d.folderDisplayName),
            useMediaStoreScan = prefs.getBoolean("useMediaStoreScan", d.useMediaStoreScan),
            hideSetupHints = prefs.getBoolean("hideSetupHints", d.hideSetupHints),
            useDynamicColor = prefs.getBoolean("useDynamicColor", d.useDynamicColor),
            sttModelPath = prefs.getString("sttModelPath", d.sttModelPath),
            sttModelName = prefs.getString("sttModelName", d.sttModelName),
            sttLanguage = prefs.getString("sttLanguage", d.sttLanguage) ?: d.sttLanguage,
            sttThreads = prefs.getInt("sttThreads", d.sttThreads),
            llmModelPath = prefs.getString("llmModelPath", d.llmModelPath),
            llmModelName = prefs.getString("llmModelName", d.llmModelName),
            llmBackend = backend,
            summaryLanguage = prefs.getString("summaryLanguage", d.summaryLanguage) ?: d.summaryLanguage,
            embedModelPath = prefs.getString("embedModelPath", d.embedModelPath),
            embedModelName = prefs.getString("embedModelName", d.embedModelName),
            diarizationModelPath = prefs.getString("diarizationModelPath", d.diarizationModelPath),
            diarizationModelName = prefs.getString("diarizationModelName", d.diarizationModelName),
            diarizationSpeakers = prefs.getInt("diarizationSpeakers", d.diarizationSpeakers),
            autoProcessNewCalls = prefs.getBoolean("autoProcessNewCalls", d.autoProcessNewCalls),
            processOnlyWhileCharging = prefs.getBoolean("processOnlyWhileCharging", d.processOnlyWhileCharging),
        )
    }

    @Synchronized
    fun update(transform: (AppSettings) -> AppSettings) {
        val v = transform(_flow.value)
        prefs.edit()
            .putString("folderTreeUri", v.folderTreeUri)
            .putString("folderDisplayName", v.folderDisplayName)
            .putBoolean("useMediaStoreScan", v.useMediaStoreScan)
            .putBoolean("hideSetupHints", v.hideSetupHints)
            .putBoolean("useDynamicColor", v.useDynamicColor)
            .putString("sttModelPath", v.sttModelPath)
            .putString("sttModelName", v.sttModelName)
            .putString("sttLanguage", v.sttLanguage)
            .putInt("sttThreads", v.sttThreads)
            .putString("llmModelPath", v.llmModelPath)
            .putString("llmModelName", v.llmModelName)
            .putString("llmBackend", v.llmBackend.name)
            .putString("summaryLanguage", v.summaryLanguage)
            .putString("embedModelPath", v.embedModelPath)
            .putString("embedModelName", v.embedModelName)
            .putString("diarizationModelPath", v.diarizationModelPath)
            .putString("diarizationModelName", v.diarizationModelName)
            .putInt("diarizationSpeakers", v.diarizationSpeakers)
            .putBoolean("autoProcessNewCalls", v.autoProcessNewCalls)
            .putBoolean("processOnlyWhileCharging", v.processOnlyWhileCharging)
            .apply()
        _flow.value = v
    }
}

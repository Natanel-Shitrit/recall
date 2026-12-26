package com.recall.ai

import java.io.File
import java.util.Locale

/** Independent downloadable on-device AI model bundles offered in Setup and Settings. */
enum class DownloadableModelId {
    STT_HEBREW,
    STT_EUROPEAN,
    DIARIZATION,
    LLM_SUMMARY,
    EMBED_SEARCH,
}

data class DownloadableFileSpec(
    /** Filename inside the slot directory (for multi-file bundles) or inside `files/models/`. */
    val fileName: String,
    /** Pinned HTTPS release/commit URL (never a mutable branch URL). */
    val url: String,
    /** Exact verified byte count. */
    val sizeBytes: Long,
    /** Lowercase 64-char hex SHA-256 checksum verified before atomic install. */
    val sha256: String,
)

data class DownloadableModelSpec(
    val id: DownloadableModelId,
    val slot: ModelSlot,
    val title: String,
    val subtitle: String,
    val badge: String?,
    val displayName: String,
    /** Directory name inside `files/models/` for multi-file bundles, or null for single-file models. */
    val targetDirName: String?,
    /** Optional language code to apply automatically when this STT model is installed. */
    val autoSttLanguage: String? = null,
    val files: List<DownloadableFileSpec>,
) {
    val totalSizeBytes: Long get() = files.sumOf { it.sizeBytes }
    val isDirectoryBundle: Boolean get() = targetDirName != null

    /** Installed path inside `files/models/` (either the bundle directory or the single file). */
    fun installedTarget(modelsDir: File): File = if (targetDirName != null) {
        File(modelsDir, targetDirName)
    } else {
        File(modelsDir, files.single().fileName)
    }

    fun isInstalledAt(modelsDir: File): Boolean {
        val target = installedTarget(modelsDir)
        return if (targetDirName != null) {
            target.isDirectory && files.all { spec ->
                val f = File(target, spec.fileName)
                f.isFile && f.length() == spec.sizeBytes
            }
        } else {
            target.isFile && target.length() == files.single().sizeBytes
        }
    }
}

/**
 * Curated, pinned, SHA-256-verified catalog of on-device AI models that Recall can download
 * independently when the user temporarily enables OS Network access.
 */
object ModelCatalog {

    val STT_HEBREW = DownloadableModelSpec(
        id = DownloadableModelId.STT_HEBREW,
        slot = ModelSlot.STT,
        title = "Hebrew + English (ivrit.ai Turbo)",
        subtitle = "Best accuracy for Hebrew & bilingual Hebrish calls. Hybrid INT8 encoder + FP16 decoder.",
        badge = "Recommended for Hebrew",
        displayName = "ivrit.ai Whisper Large v3 Turbo",
        targetDirName = "stt_ivrit-whisper-large-v3-turbo",
        autoSttLanguage = "he",
        files = listOf(
            DownloadableFileSpec(
                fileName = "encoder.int8.onnx",
                url = "https://github.com/Natanel-Shitrit/longhand/releases/download/models-he-1/ivrit-whisper-large-v3-turbo-encoder.int8.onnx",
                sizeBytes = 674_716_510L,
                sha256 = "1a9d1b9ee7e246fe1c34ea091804eccee40b4392e05034adff68199eee7a929c",
            ),
            DownloadableFileSpec(
                fileName = "decoder.fp16.onnx",
                url = "https://github.com/Natanel-Shitrit/longhand/releases/download/models-he-1/ivrit-whisper-large-v3-turbo-decoder.fp16.onnx",
                sizeBytes = 318_674_050L,
                sha256 = "ed5f7f58476ec91e2fd0bb3e4af8d5ca9e845e5c7c8ecd7805f50445c69c55a2",
            ),
            DownloadableFileSpec(
                fileName = "tokens.txt",
                url = "https://github.com/Natanel-Shitrit/longhand/releases/download/models-he-1/ivrit-whisper-large-v3-turbo-tokens.txt",
                sizeBytes = 816_730L,
                sha256 = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126",
            ),
        ),
    )

    val STT_EUROPEAN = DownloadableModelSpec(
        id = DownloadableModelId.STT_EUROPEAN,
        slot = ModelSlot.STT,
        title = "English & 25 European Languages (Parakeet v3)",
        subtitle = "Ultra-fast (~10x real-time) NVIDIA Parakeet TDT 0.6B with native word timestamps.",
        badge = "Fastest · English/EU",
        displayName = "Parakeet TDT 0.6B v3",
        targetDirName = "stt_parakeet-tdt-0.6b-v3",
        autoSttLanguage = "auto",
        files = listOf(
            DownloadableFileSpec(
                fileName = "encoder.int8.onnx",
                url = "https://github.com/christiantwu/longhand/releases/download/models-1/parakeet-tdt-0.6b-v3-encoder.int8.onnx",
                sizeBytes = 665_796_726L,
                sha256 = "013290f8001e0434a33bfc1f4ea2a9039107a878d894a51a212c48802b58efac",
            ),
            DownloadableFileSpec(
                fileName = "decoder.int8.onnx",
                url = "https://github.com/christiantwu/longhand/releases/download/models-1/parakeet-tdt-0.6b-v3-decoder.int8.onnx",
                sizeBytes = 11_845_275L,
                sha256 = "179e50c43d1a9de79c8a24149a2f9bac6eb5981823f2a2ed88d655b24248db4e",
            ),
            DownloadableFileSpec(
                fileName = "joiner.int8.onnx",
                url = "https://github.com/christiantwu/longhand/releases/download/models-1/parakeet-tdt-0.6b-v3-joiner.int8.onnx",
                sizeBytes = 6_355_277L,
                sha256 = "3164c13fc2821009440d20fcb5fdc78bff28b4db2f8d0f0b329101719c0948b3",
            ),
            DownloadableFileSpec(
                fileName = "tokens.txt",
                url = "https://github.com/christiantwu/longhand/releases/download/models-1/parakeet-tdt-0.6b-v3-tokens.txt",
                sizeBytes = 93_939L,
                sha256 = "d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d",
            ),
        ),
    )

    val DIARIZATION = DownloadableModelSpec(
        id = DownloadableModelId.DIARIZATION,
        slot = ModelSlot.DIARIZATION,
        title = "Speaker Separation (Pyannote 3.0 + CAM++)",
        subtitle = "Fast, lightweight caller separation (MIT + Apache 2.0) that detects turn handoffs and learns your voice (“You”).",
        badge = "Recommended",
        displayName = "Pyannote 3.0 + CAM++",
        targetDirName = "diar_pyannote3-campplus-en",
        files = listOf(
            DownloadableFileSpec(
                fileName = "model.onnx",
                url = "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/model.onnx",
                sizeBytes = 5_992_913L,
                sha256 = "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
            ),
            DownloadableFileSpec(
                fileName = "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
                url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
                sizeBytes = 29_596_979L,
                sha256 = "98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5",
            ),
        ),
    )

    val LLM_SUMMARY = DownloadableModelSpec(
        id = DownloadableModelId.LLM_SUMMARY,
        slot = ModelSlot.LLM,
        title = "Call Summaries & Topics (Gemma 3 4B)",
        subtitle = "Generates 2–5 word topics, structured summaries, and key points in Hebrew or English.",
        badge = "Fast · Multilingual",
        displayName = "Gemma 3 4B IT (Q4_K_M)",
        targetDirName = null,
        files = listOf(
            DownloadableFileSpec(
                fileName = "llm_google_gemma-3-4b-it-Q4_K_M.gguf",
                url = "https://huggingface.co/bartowski/google_gemma-3-4b-it-GGUF/resolve/71506238f970075ca85125cd749c28b1b0eee84e/google_gemma-3-4b-it-Q4_K_M.gguf",
                sizeBytes = 2_489_758_112L,
                sha256 = "4996030242583a40aa151ff93f49ed787ac8c25e4120c3ae4588b2e2a7d1ae94",
            ),
        ),
    )

    val EMBED_SEARCH = DownloadableModelSpec(
        id = DownloadableModelId.EMBED_SEARCH,
        slot = ModelSlot.EMBED,
        title = "Smart Search Embeddings (bge-m3)",
        subtitle = "Multilingual semantic search so you can find calls by meaning, not only exact words.",
        badge = "Optional",
        displayName = "bge-m3 (Q4_K_M)",
        targetDirName = null,
        files = listOf(
            DownloadableFileSpec(
                fileName = "embed_bge-m3-Q4_K_M.gguf",
                url = "https://huggingface.co/gpustack/bge-m3-GGUF/resolve/2d48f1737679ad900d5c26c5aad5410e9c70fdca/bge-m3-Q4_K_M.gguf",
                sizeBytes = 437_778_496L,
                sha256 = "6d39681b26c61279ac1f82db35a04a05009e94c415b51c858ff571489a82fc06",
            ),
        ),
    )

    val ALL: List<DownloadableModelSpec> = listOf(
        STT_HEBREW,
        STT_EUROPEAN,
        DIARIZATION,
        LLM_SUMMARY,
        EMBED_SEARCH,
    )

    fun byId(id: DownloadableModelId): DownloadableModelSpec =
        ALL.first { it.id == id }

    fun formatSize(bytes: Long): String {
        if (bytes <= 0L) return "0 MB"
        val gb = bytes / (1024.0 * 1024.0 * 1024.0)
        if (gb >= 1.0) return String.format(Locale.US, "%.2f GB", gb)
        val mb = bytes / (1024.0 * 1024.0)
        return String.format(Locale.US, "%.0f MB", mb.coerceAtLeast(1.0))
    }
}

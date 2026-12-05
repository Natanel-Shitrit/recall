package com.recall.ai

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import com.recall.data.LlmBackendPreference
import java.io.File

/** Pure-Kotlin capability detection & hardware guardrails backed by Pixel 6 / 9 / 10 benchmarks. */
object AiCapabilities {

    /**
     * Optimal STT thread count.
     * On 8-core Pixel Tensor G4/G5 SoCs, 4 threads outperformed 6 threads by up to 1.8x by
     * staying on performance cores instead of synchronizing across efficiency cores.
     */
    fun recommendedSttThreads(availableCores: Int, overrideThreads: Int = 0): Int {
        if (overrideThreads > 0) return overrideThreads.coerceIn(1, availableCores.coerceAtLeast(1))
        return when {
            availableCores >= 8 -> 4
            availableCores >= 4 -> 3
            else -> availableCores.coerceAtLeast(1)
        }
    }

    /** Optimal llama.cpp CPU thread count for GGUF generation/embeddings. */
    fun recommendedLlamaThreads(availableCores: Int): Int = when {
        availableCores >= 8 -> 6
        availableCores >= 4 -> 4
        else -> availableCores.coerceAtLeast(1)
    }

    /**
     * Normalizes a SoC model string (e.g. `"Tensor G5"` -> `"tensor_g5"`) so we can match
     * LiteRT-LM AOT-compiled NPU model bundles safely.
     */
    fun normalizeSocTag(socModel: String?): String? {
        val raw = socModel?.trim()?.lowercase().orEmpty()
        if (raw.isEmpty() || raw == "unknown") return null
        return raw.replace(Regex("""[^a-z0-9]+"""), "_").trim('_').takeIf { it.isNotEmpty() }
    }

    /**
     * Returns true ONLY when [modelFileName] is an AOT-compiled `.litertlm` bundle specifically
     * targeting [socModel] (currently Google Tensor G5 / G6 and higher).
     *
     * CRITICAL: Passing an uncompiled `.litertlm` model to `Backend.NPU` triggers LiteRT's
     * on-device compiler fallback, which spikes RAM to 6-8+ GB (OOM on 8 GB devices) and runs
     * slower than CPU. Always gate `Backend.NPU` through this check.
     */
    fun isNpuAotCompatible(socModel: String?, modelFileName: String): Boolean {
        val lowerName = modelFileName.lowercase()
        if (!lowerName.endsWith(".litertlm")) return false
        val socTag = normalizeSocTag(socModel) ?: return false

        // Tensor G1..G4 do not support LiteRT-LM AOT NPU execution (Tensor G5+ starts on Pixel 10).
        val tensorGen = Regex("""tensor_g(\d+)""").find(socTag)?.groupValues?.get(1)?.toIntOrNull()
        if (tensorGen != null) {
            if (tensorGen < 5) return false
            return lowerName.contains("tensor_g$tensorGen") || lowerName.contains("tensor-g$tensorGen")
        }

        // Support other explicit SoC AOT tags (e.g. sm8750, mt6991) if the user imports matching bundles.
        return socTag.length >= 4 && lowerName.contains(socTag)
    }

    /** Resolves the effective LiteRT-LM execution backend safely for this device & model. */
    fun resolveLiteRtBackend(
        preference: LlmBackendPreference,
        socModel: String?,
        modelFileName: String,
    ): ResolvedLiteRtBackend {
        val npuOk = isNpuAotCompatible(socModel, modelFileName)
        return when (preference) {
            LlmBackendPreference.NPU -> if (npuOk) ResolvedLiteRtBackend.NPU else ResolvedLiteRtBackend.CPU
            LlmBackendPreference.GPU -> ResolvedLiteRtBackend.GPU
            LlmBackendPreference.CPU -> ResolvedLiteRtBackend.CPU
            LlmBackendPreference.AUTO -> if (npuOk) ResolvedLiteRtBackend.NPU else ResolvedLiteRtBackend.CPU
        }
    }

    /** Current device SoC string (e.g. `"Tensor G5"`, `"Tensor G4"`, `"Tensor"`). */
    fun deviceSocModel(): String {
        val fromBuild = runCatching { Build.SOC_MODEL }.getOrNull().orEmpty().trim()
        if (fromBuild.isNotEmpty() && !fromBuild.equals("unknown", ignoreCase = true)) {
            return fromBuild
        }
        return Build.HARDWARE.orEmpty()
    }

    /** Approximate device total RAM in MiB for diagnostics / UI hints. */
    fun totalRamMb(context: Context): Long {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager ?: return 0L
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        return mi.totalMem / (1024L * 1024L)
    }

    /** Returns true if LiteRT's extracted Google Tensor dispatch `.so` is present in `nativeLibraryDir`. */
    fun hasExtractedTensorNpuDispatch(context: Context): Boolean {
        val dir = context.applicationInfo.nativeLibraryDir ?: return false
        return File(dir, "libLiteRtDispatch_GoogleTensor.so").exists()
    }
}

enum class ResolvedLiteRtBackend { CPU, GPU, NPU }

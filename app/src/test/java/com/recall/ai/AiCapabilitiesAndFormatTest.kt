package com.recall.ai

import com.recall.data.LlmBackendPreference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AiCapabilitiesAndFormatTest {

    @Test
    fun recommendsFourSttThreadsOnEightCorePixels() {
        assertEquals(4, AiCapabilities.recommendedSttThreads(availableCores = 8))
        assertEquals(2, AiCapabilities.recommendedSttThreads(availableCores = 8, overrideThreads = 2))
        assertEquals(6, AiCapabilities.recommendedLlamaThreads(availableCores = 8))
    }

    @Test
    fun gatesLiteRtNpuStrictlyToMatchingAotTensorG5PlusModels() {
        // Pixel 10 (Tensor G5) + matching AOT model -> allowed
        assertTrue(
            AiCapabilities.isNpuAotCompatible(
                socModel = "Tensor G5",
                modelFileName = "gemma-4-E2B-it_Google_Tensor_G5.litertlm",
            )
        )
        // Generic uncompiled .litertlm on Tensor G5 -> rejected (prevents OOM/slow fallback)
        assertFalse(
            AiCapabilities.isNpuAotCompatible(
                socModel = "Tensor G5",
                modelFileName = "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            )
        )
        // Pixel 9 (Tensor G4) -> rejected even if filename mentions Tensor G5
        assertFalse(
            AiCapabilities.isNpuAotCompatible(
                socModel = "Tensor G4",
                modelFileName = "gemma-4-E2B-it_Google_Tensor_G5.litertlm",
            )
        )
        // Pixel 6 (Tensor G1) -> rejected
        assertFalse(
            AiCapabilities.isNpuAotCompatible(
                socModel = "Tensor",
                modelFileName = "Qwen3-0.6B.litertlm",
            )
        )
    }

    @Test
    fun resolvesLiteRtBackendSafely() {
        assertEquals(
            ResolvedLiteRtBackend.NPU,
            AiCapabilities.resolveLiteRtBackend(
                preference = LlmBackendPreference.AUTO,
                socModel = "Tensor G5",
                modelFileName = "gemma-4-E2B-it_Google_Tensor_G5.litertlm",
            )
        )
        assertEquals(
            ResolvedLiteRtBackend.CPU,
            AiCapabilities.resolveLiteRtBackend(
                preference = LlmBackendPreference.NPU,
                socModel = "Tensor G4",
                modelFileName = "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            )
        )
        assertEquals(
            ResolvedLiteRtBackend.GPU,
            AiCapabilities.resolveLiteRtBackend(
                preference = LlmBackendPreference.GPU,
                socModel = "Tensor G4",
                modelFileName = "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            )
        )
    }

    @Test
    fun detectsSttAndLlmModelFormatsAndPrefersInt8Onnx() {
        val parakeet = ModelFormatDetector.detectSttModel(
            rootPath = "/data/models/stt_parakeet",
            filesInDirectory = listOf(
                "encoder.onnx",
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "joiner.int8.onnx",
                "tokens.txt",
            ),
        )
        assertTrue(parakeet is SttModelDescriptor.SherpaParakeet)
        assertTrue((parakeet as SttModelDescriptor.SherpaParakeet).encoderPath.endsWith("encoder.int8.onnx"))

        val whisperOnnx = ModelFormatDetector.detectSttModel(
            rootPath = "/data/models/stt_whisper",
            filesInDirectory = listOf(
                "encoder.int8.onnx",
                "encoder.onnx",
                "decoder.int8.onnx",
                "decoder.fp16.onnx",
                "tokens.txt",
            ),
        )
        assertTrue(whisperOnnx is SttModelDescriptor.SherpaWhisper)
        assertTrue((whisperOnnx as SttModelDescriptor.SherpaWhisper).encoderPath.endsWith("encoder.int8.onnx"))
        assertTrue(whisperOnnx.decoderPath.endsWith("decoder.fp16.onnx"))

        val whisperBin = ModelFormatDetector.detectSttModel("/data/models/stt_ggml-base.en-q5_1.bin")
        assertTrue(whisperBin is SttModelDescriptor.WhisperGgml)

        assertEquals(LlmModelFormat.LITERT_LM, ModelFormatDetector.detectLlmFormat("/models/gemma-4-E2B-it_Google_Tensor_G5.litertlm"))
        assertEquals(LlmModelFormat.GGUF, ModelFormatDetector.detectLlmFormat("/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"))
    }

    @Test
    fun detectsDiarizationFolderPrefersFp32AndRejectsSttFolder() {
        val diar = ModelFormatDetector.detectDiarizationModel(
            rootPath = "/data/models/diar_reverb",
            filesInDirectory = listOf(
                "reverb_segmentation.onnx",
                "segmentation.int8.onnx",
                "nemo_en_titanet_large.onnx",
            ),
        )
        assertTrue(diar != null)
        assertTrue(diar!!.segmentationPath.endsWith("reverb_segmentation.onnx"))
        assertTrue(diar.embeddingPath.endsWith("nemo_en_titanet_large.onnx"))
        assertEquals(0.52f, ModelFormatDetector.recommendedDiarizationMergeSimilarity(diar.embeddingPath), 1e-4f)
        assertEquals(
            0.45f,
            ModelFormatDetector.recommendedDiarizationMergeSimilarity("/data/models/diar/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"),
            1e-4f,
        )

        val rejectedStt = ModelFormatDetector.detectDiarizationModel(
            rootPath = "/data/models/stt_whisper",
            filesInDirectory = listOf(
                "encoder.int8.onnx",
                "decoder.int8.onnx",
                "tokens.txt",
            ),
        )
        assertEquals(null, rejectedStt)
    }

    @Test
    fun detectsWhisperFeatureDimForLargeV3TurboVsBase() {
        assertEquals(
            128,
            ModelFormatDetector.detectWhisperFeatureDim(
                encoderPath = "/data/models/stt_ivrit-whisper-large-v3-turbo-hebrew-sherpa/encoder.int8.onnx",
                rootPath = "/data/models/stt_ivrit-whisper-large-v3-turbo-hebrew-sherpa",
            )
        )
        assertEquals(
            80,
            ModelFormatDetector.detectWhisperFeatureDim(
                encoderPath = "/data/models/stt_whisper-base/base-encoder.int8.onnx",
                rootPath = "/data/models/stt_whisper-base",
            )
        )
        assertEquals(
            128,
            ModelFormatDetector.detectParakeetFeatureDim(
                encoderPath = "/data/models/stt_parakeet_he_int8/encoder.int8.onnx",
                rootPath = "/data/models/stt_parakeet_he_int8",
            )
        )
        assertEquals(
            80,
            ModelFormatDetector.detectParakeetFeatureDim(
                encoderPath = "/data/models/stt_parakeet_110m/encoder.int8.onnx",
                rootPath = "/data/models/stt_parakeet_110m",
            )
        )
    }

    @Test
    fun appliesAppropriateEmbeddingPrefixesByModelFamily() {
        assertEquals("search_document: שלום", ModelFormatDetector.formatEmbedDocument("nomic-embed-text-v1.5.gguf", "שלום"))
        assertEquals("search_query: שלום", ModelFormatDetector.formatEmbedQuery("nomic-embed-text-v1.5.gguf", "שלום"))
        assertEquals("passage: שלום", ModelFormatDetector.formatEmbedDocument("multilingual-e5-base.gguf", "שלום"))
        assertEquals("query: שלום", ModelFormatDetector.formatEmbedQuery("multilingual-e5-base.gguf", "שלום"))
        assertEquals("שלום", ModelFormatDetector.formatEmbedDocument("bge-m3-Q4_K_M.gguf", "שלום"))
        assertEquals("שלום", ModelFormatDetector.formatEmbedQuery("bge-m3-Q4_K_M.gguf", "שלום"))
    }
}

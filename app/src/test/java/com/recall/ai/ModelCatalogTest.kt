package com.recall.ai

import com.recall.data.AppSettings
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogTest {

    private val sha256Regex = Regex("^[0-9a-f]{64}$")

    @Test
    fun allCatalogModelsUsePinnedHttpsUrlsExactSizesAndValidSha256() {
        assertEquals(5, ModelCatalog.ALL.size)
        for (spec in ModelCatalog.ALL) {
            assertTrue("${spec.id} must have files", spec.files.isNotEmpty())
            assertTrue("${spec.id} totalSizeBytes > 0", spec.totalSizeBytes > 0L)
            for (f in spec.files) {
                assertTrue("${f.fileName} must use HTTPS", f.url.startsWith("https://"))
                assertFalse("${f.fileName} must not use mutable /main/ branch URL", f.url.contains("/resolve/main/"))
                assertFalse("${f.fileName} must not use mutable /master/ branch URL", f.url.contains("/resolve/master/"))
                assertTrue("${f.fileName} size > 0", f.sizeBytes > 0L)
                assertTrue("${f.fileName} invalid sha256: ${f.sha256}", sha256Regex.matches(f.sha256))
            }
        }
    }

    @Test
    fun catalogFoldersResolveCorrectlyThroughModelFormatDetector() {
        val hebrewStt = ModelCatalog.STT_HEBREW
        val hebrewDesc = ModelFormatDetector.detectSttModel(
            "/models/${hebrewStt.targetDirName}",
            hebrewStt.files.map { it.fileName },
        ) as? SttModelDescriptor.SherpaWhisper
        assertNotNull(hebrewDesc)
        assertEquals(128, ModelFormatDetector.detectWhisperFeatureDim(hebrewDesc!!.encoderPath, hebrewDesc.rootPath))
        assertTrue(hebrewDesc.decoderPath.endsWith("decoder.fp16.onnx"))

        val euStt = ModelCatalog.STT_EUROPEAN
        val euDesc = ModelFormatDetector.detectSttModel(
            "/models/${euStt.targetDirName}",
            euStt.files.map { it.fileName },
        ) as? SttModelDescriptor.SherpaParakeet
        assertNotNull(euDesc)
        assertEquals(128, ModelFormatDetector.detectParakeetFeatureDim(euDesc!!.encoderPath, euDesc.rootPath))

        val diar = ModelCatalog.DIARIZATION
        val diarDesc = ModelFormatDetector.detectDiarizationModel(
            "/models/${diar.targetDirName}",
            diar.files.map { it.fileName },
        )
        assertNotNull(diarDesc)
        assertTrue(diarDesc!!.segmentationPath.endsWith("model.onnx"))
        assertTrue(diarDesc.embeddingPath.endsWith("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"))
        assertEquals(0.45f, ModelFormatDetector.recommendedDiarizationMergeSimilarity(diarDesc.embeddingPath), 1e-4f)
    }

    @Test
    fun networkReminderFiresOnlyWhenNetworkOnModelsInstalledAndIdle() {
        val offline = NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false)
        val onlineWifi = NetworkStatus(hasNetworkAccess = true, isWifi = true, isUnmetered = true)
        val noModels = AppSettings()
        val withStt = AppSettings(sttModelPath = "/models/stt_ivrit")

        assertFalse(NetworkGuard.shouldRemindToDisableNetwork(offline, withStt, isDownloading = false))
        assertFalse(NetworkGuard.shouldRemindToDisableNetwork(onlineWifi, noModels, isDownloading = false))
        assertFalse(NetworkGuard.shouldRemindToDisableNetwork(onlineWifi, withStt, isDownloading = true))
        assertTrue(NetworkGuard.shouldRemindToDisableNetwork(onlineWifi, withStt, isDownloading = false))
    }
}

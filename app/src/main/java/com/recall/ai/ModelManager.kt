package com.recall.ai

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.OpenableColumns
import java.io.File

enum class ModelSlot(val prefix: String, val label: String) {
    STT("stt", "Speech-to-Text (Parakeet / Whisper)"),
    DIARIZATION("diar", "Speaker Separation (Diarization)"),
    LLM("llm", "LLM (Summarization)"),
    EMBED("embed", "Embeddings (Smart Search)"),
}

data class DiarizationModelDescriptor(
    val rootPath: String,
    val segmentationPath: String,
    val embeddingPath: String,
)

sealed interface SttModelDescriptor {
    val rootPath: String

    /** NVIDIA Parakeet TDT / NeMo transducer ONNX model directory for `sherpa-onnx`. */
    data class SherpaParakeet(
        override val rootPath: String,
        val encoderPath: String,
        val decoderPath: String,
        val joinerPath: String,
        val tokensPath: String,
    ) : SttModelDescriptor

    /** Whisper ONNX model directory for `sherpa-onnx`. */
    data class SherpaWhisper(
        override val rootPath: String,
        val encoderPath: String,
        val decoderPath: String,
        val tokensPath: String,
    ) : SttModelDescriptor

    /** Legacy single-file GGML Whisper `.bin` model for `whisper.cpp` (Llamatik). */
    data class WhisperGgml(
        override val rootPath: String,
    ) : SttModelDescriptor
}

enum class LlmModelFormat { GGUF, LITERT_LM }

data class ImportedModel(
    val path: String,
    val displayName: String,
    val sizeBytes: Long,
)

/** Pure-Kotlin model format & layout detector so it can be unit-tested without Android. */
object ModelFormatDetector {

    fun detectLlmFormat(pathOrName: String): LlmModelFormat =
        if (pathOrName.trim().lowercase().endsWith(".litertlm")) {
            LlmModelFormat.LITERT_LM
        } else {
            LlmModelFormat.GGUF
        }

    /**
     * Inspects either a single file (`.bin` GGML Whisper) or a directory containing `sherpa-onnx`
     * ONNX files (`encoder*.onnx`, `decoder*.onnx`, optional `joiner*.onnx`, `*tokens*.txt`).
     */
    fun detectSttModel(rootPath: String, filesInDirectory: List<String> = emptyList()): SttModelDescriptor? {
        val trimmed = rootPath.trim()
        if (trimmed.isEmpty()) return null

        if (filesInDirectory.isEmpty()) {
            if (trimmed.lowercase().endsWith(".bin") || trimmed.lowercase().endsWith(".gguf")) {
                return SttModelDescriptor.WhisperGgml(trimmed)
            }
            return null
        }

        fun pick(predicate: (String) -> Boolean): String? {
            val matches = filesInDirectory.filter(predicate)
            if (matches.isEmpty()) return null
            // Prefer quantized INT8 ONNX files when both fp32 and int8 are present in the same folder.
            return matches.firstOrNull { it.lowercase().contains("int8") } ?: matches.first()
        }

        val encoder = pick { it.lowercase().endsWith(".onnx") && it.lowercase().contains("encoder") }
        val joiner = pick { it.lowercase().endsWith(".onnx") && it.lowercase().contains("joiner") }
        val tokens = pick { it.lowercase().endsWith(".txt") && it.lowercase().contains("tokens") }
        val decoderMatches = filesInDirectory.filter { it.lowercase().endsWith(".onnx") && it.lowercase().contains("decoder") }
        val decoder = if (joiner != null) {
            // Transducer (Parakeet): prefer INT8 decoder.
            decoderMatches.firstOrNull { it.lowercase().contains("int8") } ?: decoderMatches.firstOrNull()
        } else {
            // Whisper: prefer FP16/FP32 decoder over dynamic INT8 when both exist (much sharper 4-layer turbo logits).
            decoderMatches.firstOrNull { it.lowercase().contains("fp16") }
                ?: decoderMatches.firstOrNull { !it.lowercase().contains("int8") }
                ?: decoderMatches.firstOrNull()
        }

        if (encoder != null && decoder != null && joiner != null && tokens != null) {
            return SttModelDescriptor.SherpaParakeet(
                rootPath = trimmed,
                encoderPath = joinPath(trimmed, encoder),
                decoderPath = joinPath(trimmed, decoder),
                joinerPath = joinPath(trimmed, joiner),
                tokensPath = joinPath(trimmed, tokens),
            )
        }
        if (encoder != null && decoder != null && tokens != null) {
            return SttModelDescriptor.SherpaWhisper(
                rootPath = trimmed,
                encoderPath = joinPath(trimmed, encoder),
                decoderPath = joinPath(trimmed, decoder),
                tokensPath = joinPath(trimmed, tokens),
            )
        }
        return null
    }

    /**
     * Inspects a folder for a `sherpa-onnx` offline speaker diarization bundle consisting of
     * a segmentation `.onnx` model (reverb-diarization-v1 / pyannote) + a speaker embedding `.onnx`
     * model (TitaNet-Large / WeSpeaker / 3D-Speaker). Prefers FP32 over INT8 for accuracy.
     */
    fun detectDiarizationModel(
        rootPath: String,
        filesInDirectory: List<String>,
    ): DiarizationModelDescriptor? {
        val trimmed = rootPath.trim()
        if (trimmed.isEmpty() || filesInDirectory.isEmpty()) return null
        val onnxFiles = filesInDirectory.filter { it.lowercase().endsWith(".onnx") }
        if (onnxFiles.size < 2) return null

        fun pickPreferFp32(candidates: List<String>): String? {
            if (candidates.isEmpty()) return null
            return candidates.firstOrNull { !it.lowercase().contains("int8") } ?: candidates.first()
        }

        val segCandidates = onnxFiles.filter { name ->
            val l = name.lowercase()
            l.contains("seg") || l.contains("pyannote") || l.contains("reverb") ||
                l == "model.onnx" || l == "model.int8.onnx"
        }
        val embedCandidates = onnxFiles.filter { name ->
            val l = name.lowercase()
            l.contains("embed") || l.contains("speaker") || l.contains("eres2net") ||
                l.contains("wespeaker") || l.contains("campplus") || l.contains("ecapa") ||
                l.contains("titanet") || l.contains("3dspeaker") || l.contains("resnet")
        }

        val seg = pickPreferFp32(segCandidates)
            ?: pickPreferFp32(onnxFiles.filterNot { it in embedCandidates })
        val embed = pickPreferFp32(embedCandidates.filterNot { it == seg })
            ?: pickPreferFp32(onnxFiles.filterNot { it == seg })

        if (seg == null || embed == null || seg == embed) return null
        // Guard against misclassifying a Whisper/Parakeet folder (encoder + decoder).
        val bothAreSttParts = (seg.lowercase().contains("encoder") || seg.lowercase().contains("decoder")) &&
            (embed.lowercase().contains("encoder") || embed.lowercase().contains("decoder"))
        if (bothAreSttParts) return null

        return DiarizationModelDescriptor(
            rootPath = trimmed,
            segmentationPath = joinPath(trimmed, seg),
            embeddingPath = joinPath(trimmed, embed),
        )
    }

    /**
     * Model-calibrated L2-normalized centroid cosine threshold for Stage-2 AHC speaker
     * consolidation (verified across 9 real Hebrew calls spanning 7 s..6 min & 8..48 kHz:
     * CAM++ cross-speaker <= 0.41, same-speaker >= 0.49 -> 0.45f sits dead-center).
     */
    fun recommendedDiarizationMergeSimilarity(embeddingPath: String): Float {
        val lower = embeddingPath.lowercase()
        return when {
            lower.contains("campplus") -> 0.45f
            lower.contains("titanet") -> 0.52f
            lower.contains("resnet293") -> 0.48f
            lower.contains("wespeaker") || lower.contains("resnet34") -> 0.48f
            else -> 0.48f
        }
    }

    /**
     * Detects the expected mel-filterbank dimension for a Parakeet / NeMo transducer ONNX encoder:
     * Parakeet TDT 0.6B v2 / v3 (including Hebrew `voice-parakeet-he`) use `128` mel bins, whereas
     * older 110M NeMo FastConformer models use `80`.
     */
    fun detectParakeetFeatureDim(encoderPath: String, rootPath: String = ""): Int {
        val combined = "$rootPath/$encoderPath".lowercase()
        if (combined.contains("110m")) return 80
        if (combined.contains("parakeet") || combined.contains("0.6b") || combined.contains("tdt")) {
            return 128
        }
        return 80
    }

    /**
     * Detects the expected mel-filterbank dimension for a Whisper ONNX encoder:
     * Whisper `large-v3` and `large-v3-turbo` require `128` mel bins, whereas older Whisper sizes
     * (`tiny`, `base`, `small`, `medium`, `large-v1/v2`) use `80`.
     */
    fun detectWhisperFeatureDim(encoderPath: String, rootPath: String = ""): Int {
        val combined = "$rootPath/$encoderPath".lowercase()
        if (combined.contains("large-v3") || combined.contains("large_v3") || combined.contains("turbo")) {
            return 128
        }
        return 80
    }

    /** Formats document/query text with model-appropriate prefixes (`nomic` vs `e5` vs raw for `bge-m3`). */
    fun formatEmbedDocument(embedModelPath: String, text: String): String {
        val lower = embedModelPath.lowercase()
        return when {
            lower.contains("nomic") -> "search_document: $text"
            lower.contains("e5") -> "passage: $text"
            else -> text
        }
    }

    fun formatEmbedQuery(embedModelPath: String, query: String): String {
        val lower = embedModelPath.lowercase()
        return when {
            lower.contains("nomic") -> "search_query: $query"
            lower.contains("e5") -> "query: $query"
            else -> query
        }
    }

    private fun joinPath(dir: String, file: String): String =
        if (dir.endsWith("/")) "$dir$file" else "$dir/$file"
}

/**
 * Manages local on-device AI model files inside app-private storage (`filesDir/models/`).
 * Models are imported locally via Android's document / folder picker so Recall needs zero internet access.
 */
class ModelManager(context: Context) {
    private val appContext = context.applicationContext
    private val dir = File(appContext.filesDir, "models").apply { mkdirs() }

    /** Root app-private storage directory for both imported and downloaded AI models. */
    val modelsDir: File get() = dir

    /** Removes any other entries in [slot] besides [keep] (used after downloads or imports). */
    fun clearSlotExcept(slot: ModelSlot, keep: File) {
        clearOtherSlotEntries(slot, keep)
    }

    /** Imports a single model file (`.gguf`, `.litertlm`, or Whisper `.bin`) into app storage. */
    fun importModelFile(slot: ModelSlot, sourceUri: Uri): ImportedModel {
        val displayName = queryDisplayName(sourceUri) ?: "${slot.prefix}_model.bin"
        val safeName = sanitize(displayName)
        val target = File(dir, "${slot.prefix}_$safeName")
        val tmp = File(dir, "${slot.prefix}_$safeName.tmp")

        appContext.contentResolver.openInputStream(sourceUri)?.use { input ->
            tmp.outputStream().use { output ->
                input.copyTo(output, bufferSize = 256 * 1024)
            }
        } ?: error("Could not read selected model file.")

        if (!tmp.renameTo(target)) {
            tmp.delete()
            error("Could not save imported model file.")
        }

        clearOtherSlotEntries(slot, keep = target)

        return ImportedModel(
            path = target.absolutePath,
            displayName = displayName,
            sizeBytes = target.length(),
        )
    }

    /**
     * Imports a multi-file `sherpa-onnx` STT model folder picked via `ACTION_OPEN_DOCUMENT_TREE`
     * (e.g. `sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8` or `sherpa-onnx-whisper-base.en`).
     * Only copies `.onnx` and `*tokens*.txt` files (preferring `.int8.onnx` when duplicates exist).
     */
    fun importSttDirectory(treeUri: Uri): ImportedModel {
        val treeDocId = DocumentsContract.getTreeDocumentId(treeUri)
        val folderName = treeDocId.substringAfterLast('/').substringAfterLast(':').ifBlank { "sherpa_stt" }
        val safeFolder = sanitize(folderName)
        val targetDir = File(dir, "${ModelSlot.STT.prefix}_$safeFolder")
        val tmpDir = File(dir, "${ModelSlot.STT.prefix}_${safeFolder}.tmp")
        if (tmpDir.exists()) tmpDir.deleteRecursively()
        tmpDir.mkdirs()

        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, treeDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
        )

        var totalBytes = 0L
        try {
            val entries = ArrayList<Pair<String, String>>()
            appContext.contentResolver.query(childrenUri, projection, null, null, null)?.use { c ->
                while (c.moveToNext()) {
                    val docId = c.getString(0) ?: continue
                    val name = c.getString(1) ?: continue
                    val mime = c.getString(2).orEmpty()
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) continue
                    val lower = name.lowercase()
                    if (lower.endsWith(".onnx") || (lower.endsWith(".txt") && lower.contains("tokens"))) {
                        entries += docId to name
                    }
                }
            }

            require(entries.isNotEmpty()) {
                "Selected folder does not contain sherpa-onnx model files (.onnx + tokens.txt)."
            }

            // Deduplicate encoder/decoder/joiner variants while matching ModelFormatDetector.detectSttModel:
            // - Encoders & joiners: prefer INT8 to save storage and RAM.
            // - Transducer (Parakeet) decoders: prefer INT8.
            // - Whisper decoders: prefer FP16/FP32 over INT8 so 4-layer turbo logits stay sharp.
            val names = entries.map { it.second }
            val hasJoiner = names.any { it.lowercase().endsWith(".onnx") && it.lowercase().contains("joiner") }
            val hasInt8Encoder = names.any { it.lowercase().contains("encoder") && it.lowercase().contains("int8") }
            val hasInt8Joiner = names.any { it.lowercase().contains("joiner") && it.lowercase().contains("int8") }
            val decoderNames = names.filter { it.lowercase().endsWith(".onnx") && it.lowercase().contains("decoder") }
            val preferredDecoder = if (hasJoiner) {
                decoderNames.firstOrNull { it.lowercase().contains("int8") } ?: decoderNames.firstOrNull()
            } else {
                decoderNames.firstOrNull { it.lowercase().contains("fp16") }
                    ?: decoderNames.firstOrNull { !it.lowercase().contains("int8") }
                    ?: decoderNames.firstOrNull()
            }

            for ((docId, name) in entries) {
                val lower = name.lowercase()
                if (lower.endsWith(".onnx")) {
                    if (lower.contains("encoder") && !lower.contains("int8") && hasInt8Encoder) continue
                    if (lower.contains("joiner") && !lower.contains("int8") && hasInt8Joiner) continue
                    if (lower.contains("decoder") && preferredDecoder != null && name != preferredDecoder) continue
                }
                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                val dest = File(tmpDir, sanitize(name))
                appContext.contentResolver.openInputStream(docUri)?.use { input ->
                    dest.outputStream().use { output ->
                        input.copyTo(output, bufferSize = 256 * 1024)
                    }
                } ?: error("Could not read $name from selected folder.")
                totalBytes += dest.length()
            }

            val descriptor = resolveSttDescriptor(tmpDir.absolutePath)
            require(descriptor != null) {
                "Folder is missing required encoder/decoder/tokens files for sherpa-onnx."
            }

            if (targetDir.exists()) targetDir.deleteRecursively()
            if (!tmpDir.renameTo(targetDir)) {
                error("Could not finalize imported STT model folder.")
            }
            clearOtherSlotEntries(ModelSlot.STT, keep = targetDir)

            return ImportedModel(
                path = targetDir.absolutePath,
                displayName = folderName,
                sizeBytes = totalBytes,
            )
        } catch (t: Throwable) {
            tmpDir.deleteRecursively()
            throw t
        }
    }

    /**
     * Imports a `sherpa-onnx` speaker diarization folder picked via `ACTION_OPEN_DOCUMENT_TREE`
     * containing a pyannote segmentation `.onnx` file and a speaker embedding `.onnx` file.
     */
    fun importDiarizationDirectory(treeUri: Uri): ImportedModel {
        val treeDocId = DocumentsContract.getTreeDocumentId(treeUri)
        val folderName = treeDocId.substringAfterLast('/').substringAfterLast(':').ifBlank { "diarization" }
        val safeFolder = sanitize(folderName)
        val targetDir = File(dir, "${ModelSlot.DIARIZATION.prefix}_$safeFolder")
        val tmpDir = File(dir, "${ModelSlot.DIARIZATION.prefix}_${safeFolder}.tmp")
        if (tmpDir.exists()) tmpDir.deleteRecursively()
        tmpDir.mkdirs()

        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, treeDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
        )

        var totalBytes = 0L
        try {
            val entries = ArrayList<Pair<String, String>>()
            appContext.contentResolver.query(childrenUri, projection, null, null, null)?.use { c ->
                while (c.moveToNext()) {
                    val docId = c.getString(0) ?: continue
                    val name = c.getString(1) ?: continue
                    val mime = c.getString(2).orEmpty()
                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) continue
                    if (name.lowercase().endsWith(".onnx")) {
                        entries += docId to name
                    }
                }
            }

            require(entries.size >= 2) {
                "Selected folder must contain both a segmentation .onnx and a speaker embedding .onnx model."
            }

            val names = entries.map { it.second }
            val hasFp32Seg = names.any {
                val l = it.lowercase()
                !l.contains("int8") && (l.contains("seg") || l.contains("pyannote") || l.contains("reverb") || l == "model.onnx")
            }

            for ((docId, name) in entries) {
                val l = name.lowercase()
                if (hasFp32Seg && l.contains("int8") && (l.contains("seg") || l.contains("pyannote") || l.contains("reverb") || l == "model.int8.onnx")) {
                    continue
                }
                val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId)
                val dest = File(tmpDir, sanitize(name))
                appContext.contentResolver.openInputStream(docUri)?.use { input ->
                    dest.outputStream().use { output ->
                        input.copyTo(output, bufferSize = 256 * 1024)
                    }
                } ?: error("Could not read $name from selected folder.")
                totalBytes += dest.length()
            }

            val descriptor = resolveDiarizationDescriptor(tmpDir.absolutePath)
            require(descriptor != null) {
                "Folder is missing required segmentation + speaker embedding .onnx files."
            }

            if (targetDir.exists()) targetDir.deleteRecursively()
            if (!tmpDir.renameTo(targetDir)) {
                error("Could not finalize imported diarization model folder.")
            }
            clearOtherSlotEntries(ModelSlot.DIARIZATION, keep = targetDir)

            return ImportedModel(
                path = targetDir.absolutePath,
                displayName = folderName,
                sizeBytes = totalBytes,
            )
        } catch (t: Throwable) {
            tmpDir.deleteRecursively()
            throw t
        }
    }

    /** Resolves an imported diarization folder path into a concrete [DiarizationModelDescriptor]. */
    fun resolveDiarizationDescriptor(path: String?): DiarizationModelDescriptor? {
        if (path.isNullOrBlank()) return null
        val f = File(path)
        if (!f.exists() || !f.isDirectory) return null
        val childNames = f.listFiles()?.filter { it.isFile }?.map { it.name }.orEmpty()
        return ModelFormatDetector.detectDiarizationModel(f.absolutePath, childNames)
    }

    /** Resolves an imported STT path (file or directory) into a concrete [SttModelDescriptor]. */
    fun resolveSttDescriptor(path: String?): SttModelDescriptor? {
        if (path.isNullOrBlank()) return null
        val f = File(path)
        if (!f.exists()) return null
        return if (f.isDirectory) {
            val childNames = f.listFiles()?.filter { it.isFile }?.map { it.name }.orEmpty()
            ModelFormatDetector.detectSttModel(f.absolutePath, childNames)
        } else {
            ModelFormatDetector.detectSttModel(f.absolutePath)
        }
    }

    fun deleteModel(path: String?) {
        if (path.isNullOrBlank()) return
        val file = File(path)
        if (file.exists() && file.parentFile?.canonicalPath == dir.canonicalPath) {
            if (file.isDirectory) file.deleteRecursively() else file.delete()
        }
    }

    fun sizeBytes(path: String?): Long {
        if (path.isNullOrBlank()) return 0L
        val file = File(path)
        if (!file.exists()) return 0L
        return if (file.isDirectory) {
            file.walkTopDown().filter { it.isFile }.sumOf { it.length() }
        } else {
            file.length()
        }
    }

    private fun clearOtherSlotEntries(slot: ModelSlot, keep: File) {
        dir.listFiles()?.forEach { existing ->
            if (existing.name.startsWith("${slot.prefix}_") && existing.absolutePath != keep.absolutePath) {
                if (existing.isDirectory) existing.deleteRecursively() else existing.delete()
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? = runCatching {
        appContext.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull()

    private fun sanitize(name: String): String =
        name.map { if (it.isLetterOrDigit() || it in "._-") it else '_' }
            .joinToString("")
            .take(80)
            .ifBlank { "model.bin" }
}

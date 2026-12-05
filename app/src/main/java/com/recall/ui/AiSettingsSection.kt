package com.recall.ui

import android.text.format.Formatter
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.AiCapabilities
import com.recall.ai.AiPowerConstraint
import com.recall.ai.LlmModelFormat
import com.recall.ai.ModelFormatDetector
import com.recall.ai.ModelSlot
import com.recall.ai.SttModelDescriptor
import com.recall.app
import com.recall.data.AiStatus
import com.recall.data.LlmBackendPreference
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun AiSettingsSection(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val app = context.app
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val aiState by app.aiCoordinator.state.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()

    var importingSlot by remember { mutableStateOf<ModelSlot?>(null) }

    val socModel = remember { AiCapabilities.deviceSocModel().ifBlank { "ARM64" } }
    val ramGb = remember(context) {
        val mb = AiCapabilities.totalRamMb(context)
        if (mb > 0L) "%.1f GB RAM".format(mb / 1024.0) else null
    }
    val hasTensorNpuDispatch = remember(context) { AiCapabilities.hasExtractedTensorNpuDispatch(context) }

    val sttDescriptor = remember(settings.sttModelPath) {
        app.modelManager.resolveSttDescriptor(settings.sttModelPath)
    }
    val sttSize = remember(settings.sttModelPath) { app.modelManager.sizeBytes(settings.sttModelPath) }
    val diarizationDescriptor = remember(settings.diarizationModelPath) {
        app.modelManager.resolveDiarizationDescriptor(settings.diarizationModelPath)
    }
    val diarizationSize = remember(settings.diarizationModelPath) {
        app.modelManager.sizeBytes(settings.diarizationModelPath)
    }
    val llmSize = remember(settings.llmModelPath) { app.modelManager.sizeBytes(settings.llmModelPath) }
    val embedSize = remember(settings.embedModelPath) { app.modelManager.sizeBytes(settings.embedModelPath) }

    val llmFormat = remember(settings.llmModelPath) {
        settings.llmModelPath?.let { ModelFormatDetector.detectLlmFormat(it) }
    }
    val llmNpuCompatible = remember(settings.llmModelPath, socModel) {
        val path = settings.llmModelPath ?: return@remember false
        AiCapabilities.isNpuAotCompatible(socModel, File(path).name)
    }

    val sttFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.STT
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { app.modelManager.importModelFile(ModelSlot.STT, uri) }
            }
            importingSlot = null
            result.onSuccess { imported ->
                app.settings.update {
                    it.copy(sttModelPath = imported.path, sttModelName = imported.displayName)
                }
                Toast.makeText(context, "STT model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    val sttFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.STT
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { app.modelManager.importSttDirectory(uri) }
            }
            importingSlot = null
            result.onSuccess { imported ->
                app.settings.update {
                    it.copy(sttModelPath = imported.path, sttModelName = imported.displayName)
                }
                Toast.makeText(context, "ONNX STT folder imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Folder import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    val diarizationFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.DIARIZATION
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { app.modelManager.importDiarizationDirectory(uri) }
            }
            importingSlot = null
            result.onSuccess { imported ->
                app.settings.update {
                    it.copy(diarizationModelPath = imported.path, diarizationModelName = imported.displayName)
                }
                Toast.makeText(context, "Speaker diarization folder imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Diarization import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    val llmFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.LLM
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { app.modelManager.importModelFile(ModelSlot.LLM, uri) }
            }
            importingSlot = null
            result.onSuccess { imported ->
                app.settings.update {
                    it.copy(llmModelPath = imported.path, llmModelName = imported.displayName)
                }
                Toast.makeText(context, "LLM model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    val embedFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.EMBED
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { app.modelManager.importModelFile(ModelSlot.EMBED, uri) }
            }
            importingSlot = null
            result.onSuccess { imported ->
                app.settings.update {
                    it.copy(embedModelPath = imported.path, embedModelName = imported.displayName)
                }
                Toast.makeText(context, "Embedding model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp),
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            // 1. Hardware capability header
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primaryContainer),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_sparkle),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(18.dp),
                    )
                }
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        text = "100% On-Device AI",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    val hwLine = listOfNotNull(
                        socModel,
                        ramGb,
                        if (hasTensorNpuDispatch && socModel.contains("G5", ignoreCase = true)) "Tensor NPU ready" else "CPU · OpenCL",
                    ).joinToString(" · ")
                    Text(
                        text = hwLine,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            AiDivider()

            // 2. Speech-to-Text model slot (supports ivrit.ai GGML .bin AND sherpa-onnx folders)
            val sttBadge = when (sttDescriptor) {
                is SttModelDescriptor.SherpaParakeet -> "Parakeet ONNX"
                is SttModelDescriptor.SherpaWhisper -> "Whisper ONNX"
                is SttModelDescriptor.WhisperGgml -> "Whisper GGML"
                null -> null
            }
            ModelSlotBlock(
                title = "Speech-to-Text",
                badge = sttBadge,
                modelName = settings.sttModelName,
                sizeBytes = sttSize,
                placeholder = "Import a Whisper GGML .bin file (e.g. ivrit.ai whisper-large-v3-turbo-ggml) or a sherpa-onnx folder (Parakeet / Whisper INT8).",
                importing = importingSlot == ModelSlot.STT,
                actions = {
                    FilledTonalButton(
                        enabled = importingSlot == null,
                        onClick = { sttFileLauncher.launch(arrayOf("*/*")) },
                    ) { Text("Import .bin") }
                    OutlinedButton(
                        enabled = importingSlot == null,
                        onClick = { sttFolderLauncher.launch(null) },
                    ) { Text("ONNX folder") }
                    if (settings.hasSttModel) {
                        TextButton(
                            enabled = importingSlot == null,
                            onClick = {
                                val old = settings.sttModelPath
                                app.settings.update { it.copy(sttModelPath = null, sttModelName = null) }
                                scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                            },
                        ) { Text("Remove") }
                    }
                },
            )

            // Transcription language quick selector (Hebrew first-class)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 16.dp, end = 16.dp, bottom = 12.dp),
            ) {
                Text(
                    text = "Spoken language",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(6.dp))
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    val presets = listOf(
                        "he" to "עברית (he)",
                        "auto" to "Auto-detect",
                        "en" to "English (en)",
                    )
                    for ((code, label) in presets) {
                        FilterChip(
                            selected = settings.sttLanguage == code,
                            onClick = { app.settings.update { it.copy(sttLanguage = code) } },
                            label = { Text(label) },
                        )
                    }
                }
            }

            AiDivider()

            // 2b. Speaker Separation (Diarization) slot (reverb/pyannote + TitaNet/WeSpeaker/3D-Speaker ONNX folder)
            val diarBadge = diarizationDescriptor?.let { d ->
                val segLabel = if (d.segmentationPath.lowercase().contains("reverb")) "reverb" else "pyannote"
                val embLower = d.embeddingPath.lowercase()
                val embLabel = when {
                    embLower.contains("titanet") -> "TitaNet"
                    embLower.contains("wespeaker") || embLower.contains("resnet") -> "WeSpeaker"
                    else -> "3D-Speaker"
                }
                "$segLabel · $embLabel · Auto"
            }
            ModelSlotBlock(
                title = "Speaker Separation",
                badge = diarBadge,
                modelName = settings.diarizationModelName,
                sizeBytes = diarizationSize,
                placeholder = "Optional: import a sherpa-onnx diarization folder (reverb / pyannote FP32 + TitaNet / WeSpeaker .onnx) to automatically identify every speaker in the call.",
                importing = importingSlot == ModelSlot.DIARIZATION,
                actions = {
                    FilledTonalButton(
                        enabled = importingSlot == null,
                        onClick = { diarizationFolderLauncher.launch(null) },
                    ) { Text(if (settings.hasDiarizationModel) "Change folder" else "Import folder") }
                    if (settings.hasDiarizationModel) {
                        TextButton(
                            enabled = importingSlot == null,
                            onClick = {
                                val old = settings.diarizationModelPath
                                app.settings.update {
                                    it.copy(diarizationModelPath = null, diarizationModelName = null)
                                }
                                scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                            },
                        ) { Text("Remove") }
                    }
                },
            )

            AiDivider()

            // 3. LLM Summarization slot (GGUF llama.cpp OR LiteRT-LM NPU/GPU/CPU)
            val llmBadge = when (llmFormat) {
                LlmModelFormat.LITERT_LM -> if (llmNpuCompatible) "LiteRT · NPU AOT" else "LiteRT-LM"
                LlmModelFormat.GGUF -> "GGUF · llama.cpp"
                null -> null
            }
            ModelSlotBlock(
                title = "Summarization LLM",
                badge = llmBadge,
                modelName = settings.llmModelName,
                sizeBytes = llmSize,
                placeholder = "Optional: import a .gguf (Qwen2.5 / Gemma) or .litertlm (Gemma 4 Tensor G5 NPU) model for call summaries and key points.",
                importing = importingSlot == ModelSlot.LLM,
                actions = {
                    FilledTonalButton(
                        enabled = importingSlot == null,
                        onClick = { llmFileLauncher.launch(arrayOf("*/*")) },
                    ) { Text(if (settings.hasLlmModel) "Change model" else "Import model") }
                    if (settings.hasLlmModel) {
                        TextButton(
                            enabled = importingSlot == null,
                            onClick = {
                                val old = settings.llmModelPath
                                app.settings.update { it.copy(llmModelPath = null, llmModelName = null) }
                                scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                            },
                        ) { Text("Remove") }
                    }
                },
            )

            AnimatedVisibility(visible = settings.hasLlmModel) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 16.dp, bottom = 12.dp),
                ) {
                    Text(
                        text = "Summary language",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val langChoices = listOf(
                            "auto" to "Match call",
                            "he" to "עברית",
                            "en" to "English",
                        )
                        for ((code, label) in langChoices) {
                            FilterChip(
                                selected = settings.summaryLanguage == code,
                                onClick = { app.settings.update { it.copy(summaryLanguage = code) } },
                                label = { Text(label) },
                            )
                        }
                    }
                }
            }

            AnimatedVisibility(visible = llmFormat == LlmModelFormat.LITERT_LM) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 16.dp, end = 16.dp, bottom = 12.dp),
                ) {
                    Text(
                        text = if (llmNpuCompatible) {
                            "LiteRT accelerator (Tensor NPU AOT matched for $socModel)"
                        } else {
                            "LiteRT accelerator (Auto uses CPU unless a matching Tensor G5+ AOT model is imported)"
                        },
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    Spacer(Modifier.height(6.dp))
                    Row(
                        modifier = Modifier.horizontalScroll(rememberScrollState()),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val choices = listOf(
                            LlmBackendPreference.AUTO to "Auto",
                            LlmBackendPreference.NPU to "NPU",
                            LlmBackendPreference.GPU to "GPU",
                            LlmBackendPreference.CPU to "CPU",
                        )
                        for ((pref, label) in choices) {
                            FilterChip(
                                selected = settings.llmBackend == pref,
                                onClick = { app.settings.update { it.copy(llmBackend = pref) } },
                                label = { Text(label) },
                            )
                        }
                    }
                }
            }

            AiDivider()

            // 4. Semantic Embeddings slot (optional GGUF)
            ModelSlotBlock(
                title = "Semantic Embeddings",
                badge = if (settings.hasEmbedModel) "GGUF · Vector Search" else null,
                modelName = settings.embedModelName,
                sizeBytes = embedSize,
                placeholder = "Optional: import nomic-embed-text-v1.5.Q4_K_M.gguf (~81 MB) for concept-based Smart Search.",
                importing = importingSlot == ModelSlot.EMBED,
                actions = {
                    FilledTonalButton(
                        enabled = importingSlot == null,
                        onClick = { embedFileLauncher.launch(arrayOf("*/*")) },
                    ) { Text(if (settings.hasEmbedModel) "Change" else "Import .gguf") }
                    if (settings.hasEmbedModel) {
                        OutlinedButton(
                            enabled = importingSlot == null && !aiState.isBusy,
                            onClick = {
                                scope.launch(Dispatchers.IO) {
                                    val count = app.aiCoordinator.reindexMissingEmbeddings()
                                    withContext(Dispatchers.Main) {
                                        val msg = if (count > 0) {
                                            "Queued $count call(s) to re-index"
                                        } else {
                                            "All transcripts are already indexed"
                                        }
                                        Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                                    }
                                }
                            },
                        ) { Text("Re-index") }
                        TextButton(
                            enabled = importingSlot == null,
                            onClick = {
                                val old = settings.embedModelPath
                                app.settings.update { it.copy(embedModelPath = null, embedModelName = null) }
                                scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                            },
                        ) { Text("Remove") }
                    }
                },
            )

            AiDivider()

            // 5. Processing controls & background WorkManager status
            AiSwitchRow(
                title = "Auto-process new recordings",
                description = "Queue newly synced calls for local transcription & summary automatically.",
                checked = settings.autoProcessNewCalls,
                onChange = { v -> app.settings.update { it.copy(autoProcessNewCalls = v) } },
            )
            AiSwitchRow(
                title = "Process only while charging",
                description = "Wait until the phone is plugged in before running background AI jobs.",
                checked = settings.processOnlyWhileCharging,
                onChange = { v -> app.settings.update { it.copy(processOnlyWhileCharging = v) } },
            )

            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 16.dp, end = 16.dp, top = 4.dp, bottom = 14.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val waitReason = if (aiState.isWaitingOnPower) aiState.waitingReason else null
                if (aiState.isBusy) {
                    if (waitReason != null) {
                        Surface(
                            shape = RoundedCornerShape(14.dp),
                            color = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Column(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                Text(
                                    text = AiPowerConstraint.waitingHeadline(waitReason),
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.SemiBold,
                                    color = MaterialTheme.colorScheme.onTertiaryContainer,
                                )
                                Text(
                                    text = AiPowerConstraint.waitingHint(waitReason, aiState.batteryPercent),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.85f),
                                )
                            }
                        }
                    } else {
                        val stageLabel = aiState.detailLabel?.takeIf { it.isNotBlank() } ?: when (aiState.activeStage) {
                            AiStatus.TRANSCRIBING -> "Transcribing on device…"
                            AiStatus.SUMMARIZING -> "Summarizing on device…"
                            AiStatus.INDEXING -> "Indexing for Smart Search…"
                            else -> "AI queue active (${aiState.pendingCount} pending)…"
                        }
                        val pctText = aiState.progress?.let { " · ${(it.coerceIn(0f, 1f) * 100f).toInt()}%" }.orEmpty()
                        Text(
                            text = "$stageLabel$pctText",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Medium,
                        )
                        val p = aiState.progress
                        if (p != null) {
                            LinearProgressIndicator(
                                progress = { p.coerceIn(0.02f, 1f) },
                                modifier = Modifier.fillMaxWidth(),
                            )
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    }
                }

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (waitReason != null) {
                        FilledTonalButton(
                            onClick = {
                                scope.launch(Dispatchers.IO) {
                                    app.aiCoordinator.processPendingNow()
                                }
                            },
                            colors = ButtonDefaults.filledTonalButtonColors(
                                containerColor = MaterialTheme.colorScheme.tertiary,
                                contentColor = MaterialTheme.colorScheme.onTertiary,
                            ),
                        ) { Text("Process now") }
                    } else {
                        FilledTonalButton(
                            enabled = (settings.hasSttModel || settings.hasLlmModel || settings.hasEmbedModel) && !aiState.isBusy,
                            onClick = {
                                scope.launch(Dispatchers.IO) {
                                    val count = app.aiCoordinator.enqueueAllUnprocessed()
                                    withContext(Dispatchers.Main) {
                                        val msg = if (count > 0) {
                                            "Queued $count unprocessed call(s)"
                                        } else {
                                            "All calls are already processed"
                                        }
                                        Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
                                    }
                                }
                            },
                        ) { Text("Process unprocessed") }
                    }
                    if (aiState.isBusy) {
                        OutlinedButton(
                            onClick = {
                                scope.launch(Dispatchers.IO) {
                                    app.aiCoordinator.cancelAll()
                                }
                            },
                        ) {
                            Text("Cancel queue")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelSlotBlock(
    title: String,
    badge: String?,
    modelName: String?,
    sizeBytes: Long,
    placeholder: String,
    importing: Boolean,
    actions: @Composable () -> Unit,
) {
    val context = LocalContext.current
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.Medium,
            )
            if (badge != null) {
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                ) {
                    Text(
                        text = badge,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                    )
                }
            }
            if (importing) {
                CircularProgressIndicator(
                    modifier = Modifier.size(16.dp),
                    strokeWidth = 2.dp,
                )
            }
        }
        val subtitle = if (!modelName.isNullOrBlank()) {
            val sizeText = if (sizeBytes > 0L) " · ${Formatter.formatShortFileSize(context, sizeBytes)}" else ""
            "$modelName$sizeText"
        } else {
            placeholder
        }
        Text(
            text = subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 3,
            overflow = TextOverflow.Ellipsis,
        )
        Spacer(Modifier.height(2.dp))
        Row(
            modifier = Modifier.horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            actions()
        }
    }
}

@Composable
private fun AiSwitchRow(title: String, description: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f).padding(end = 16.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(
                description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

@Composable
private fun AiDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 16.dp),
        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
    )
}

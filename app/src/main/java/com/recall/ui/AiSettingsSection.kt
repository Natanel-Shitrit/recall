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
import com.recall.ai.DownloadableModelId
import com.recall.ai.LlmModelFormat
import com.recall.ai.ModelCatalog
import com.recall.ai.ModelDownloadState
import com.recall.ai.ModelFormatDetector
import com.recall.ai.ModelSlot
import com.recall.ai.NetworkGuard
import com.recall.ai.NetworkStatus
import com.recall.ai.ProcessingState
import com.recall.ai.SttModelDescriptor
import com.recall.app
import com.recall.data.AiStatus
import com.recall.data.AppSettings
import com.recall.data.LlmBackendPreference
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

@Composable
fun AiSettingsSection(
    networkStatus: NetworkStatus,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    val app = context.app
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val aiState by app.aiCoordinator.state.collectAsStateWithLifecycle()
    val downloads by app.modelDownloader.states.collectAsStateWithLifecycle()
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

    val sttFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.STT
        scope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { app.modelManager.importSttDirectory(uri) } }
            importingSlot = null
            result.onSuccess { imp ->
                app.settings.update { it.copy(sttModelPath = imp.path, sttModelName = imp.displayName) }
                Toast.makeText(context, "ONNX STT folder imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }
    val diarFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.DIARIZATION
        scope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { app.modelManager.importDiarizationDirectory(uri) } }
            importingSlot = null
            result.onSuccess { imp ->
                app.settings.update { it.copy(diarizationModelPath = imp.path, diarizationModelName = imp.displayName) }
                Toast.makeText(context, "Speaker model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }
    val llmFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        importingSlot = ModelSlot.LLM
        scope.launch {
            val result = withContext(Dispatchers.IO) { runCatching { app.modelManager.importModelFile(ModelSlot.LLM, uri) } }
            importingSlot = null
            result.onSuccess { imp ->
                app.settings.update { it.copy(llmModelPath = imp.path, llmModelName = imp.displayName) }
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
            val result = withContext(Dispatchers.IO) { runCatching { app.modelManager.importModelFile(ModelSlot.EMBED, uri) } }
            importingSlot = null
            result.onSuccess { imp ->
                app.settings.update { it.copy(embedModelPath = imp.path, embedModelName = imp.displayName) }
                Toast.makeText(context, "Embedding model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    AiSettingsSectionContent(
        settings = settings,
        aiState = aiState,
        downloads = downloads,
        networkStatus = networkStatus,
        importingSlot = importingSlot,
        socModel = socModel,
        ramGb = ramGb,
        hasTensorNpuDispatch = hasTensorNpuDispatch,
        sttDescriptor = sttDescriptor,
        sttSize = sttSize,
        diarizationBadge = diarizationDescriptor?.let { d ->
            val segLabel = if (d.segmentationPath.lowercase().contains("reverb")) "reverb" else "pyannote"
            val embLower = d.embeddingPath.lowercase()
            val embLabel = when {
                embLower.contains("campplus") -> "CAM++"
                embLower.contains("titanet") -> "TitaNet"
                embLower.contains("wespeaker") || embLower.contains("resnet") -> "WeSpeaker"
                else -> "3D-Speaker"
            }
            "$segLabel · $embLabel"
        },
        diarizationSize = diarizationSize,
        llmSize = llmSize,
        embedSize = embedSize,
        onDownloadModel = { id, allowMetered -> app.modelDownloader.startDownload(id, allowMetered) },
        onCancelDownload = { id -> app.modelDownloader.cancelDownload(id) },
        onOpenNetworkSettings = { NetworkGuard.openAppNetworkSettings(context) },
        onImportSttFolder = { sttFolderLauncher.launch(null) },
        onImportDiarFolder = { diarFolderLauncher.launch(null) },
        onImportLlmFile = { llmFileLauncher.launch(arrayOf("*/*")) },
        onImportEmbedFile = { embedFileLauncher.launch(arrayOf("*/*")) },
        onRemoveSlot = { slot ->
            when (slot) {
                ModelSlot.STT -> {
                    val old = settings.sttModelPath
                    app.settings.update { it.copy(sttModelPath = null, sttModelName = null) }
                    scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                }
                ModelSlot.DIARIZATION -> {
                    val old = settings.diarizationModelPath
                    app.settings.update { it.copy(diarizationModelPath = null, diarizationModelName = null) }
                    scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                }
                ModelSlot.LLM -> {
                    val old = settings.llmModelPath
                    app.settings.update { it.copy(llmModelPath = null, llmModelName = null) }
                    scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                }
                ModelSlot.EMBED -> {
                    val old = settings.embedModelPath
                    app.settings.update { it.copy(embedModelPath = null, embedModelName = null) }
                    scope.launch(Dispatchers.IO) { app.modelManager.deleteModel(old) }
                }
            }
        },
        onUpdateSettings = { transform -> app.settings.update(transform) },
        onEnqueueAllUnprocessed = {
            val n = app.aiCoordinator.enqueueAllUnprocessed()
            Toast.makeText(
                context,
                if (n > 0) "Queued $n call(s) for AI processing" else "All calls are up to date",
                Toast.LENGTH_SHORT,
            ).show()
        },
        onProcessPendingNow = { app.aiCoordinator.processPendingNow() },
        onCancelAi = { app.aiCoordinator.cancelAll() },
        modifier = modifier,
    )
}

@Composable
fun AiSettingsSectionContent(
    settings: AppSettings,
    aiState: ProcessingState,
    downloads: Map<DownloadableModelId, ModelDownloadState>,
    networkStatus: NetworkStatus,
    importingSlot: ModelSlot?,
    socModel: String,
    ramGb: String?,
    hasTensorNpuDispatch: Boolean,
    sttDescriptor: SttModelDescriptor?,
    sttSize: Long,
    diarizationBadge: String?,
    diarizationSize: Long,
    llmSize: Long,
    embedSize: Long,
    onDownloadModel: (DownloadableModelId, Boolean) -> Unit,
    onCancelDownload: (DownloadableModelId) -> Unit,
    onOpenNetworkSettings: () -> Unit,
    onImportSttFolder: () -> Unit,
    onImportDiarFolder: () -> Unit,
    onImportLlmFile: () -> Unit,
    onImportEmbedFile: () -> Unit,
    onRemoveSlot: (ModelSlot) -> Unit,
    onUpdateSettings: ((AppSettings) -> AppSettings) -> Unit,
    onEnqueueAllUnprocessed: () -> Unit,
    onProcessPendingNow: () -> Unit,
    onCancelAi: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val llmFormat = remember(settings.llmModelPath) {
        settings.llmModelPath?.let { ModelFormatDetector.detectLlmFormat(it) }
    }
    val llmNpuCompatible = remember(settings.llmModelPath, socModel) {
        val path = settings.llmModelPath ?: return@remember false
        AiCapabilities.isNpuAotCompatible(socModel, File(path).name)
    }

    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = modifier.fillMaxWidth().padding(horizontal = 16.dp),
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            // Hardware summary
            Row(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp),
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
                    Text("On-Device AI Models", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                    val hwLine = listOfNotNull(
                        socModel,
                        ramGb,
                        if (hasTensorNpuDispatch && socModel.contains("G5", ignoreCase = true)) "Tensor NPU ready" else "CPU · Local",
                    ).joinToString(" · ")
                    Text(hwLine, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }

            AiDivider()

            // 1. Speech-to-Text
            val sttBadge = when (sttDescriptor) {
                is SttModelDescriptor.SherpaParakeet -> "Parakeet ONNX"
                is SttModelDescriptor.SherpaWhisper -> "Whisper ONNX"
                is SttModelDescriptor.WhisperGgml -> "Whisper GGML"
                null -> null
            }
            ModelSlotHeader(
                title = "Speech-to-Text",
                badge = sttBadge,
                modelName = settings.sttModelName,
                sizeBytes = sttSize,
                importing = importingSlot == ModelSlot.STT,
                onRemove = if (settings.hasSttModel) ({ onRemoveSlot(ModelSlot.STT) }) else null,
            )
            Column(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                DownloadModelRow(
                    spec = ModelCatalog.STT_HEBREW,
                    installed = settings.sttModelPath?.contains("ivrit") == true,
                    downloadState = downloads[DownloadableModelId.STT_HEBREW],
                    networkStatus = networkStatus,
                    onDownload = { onDownloadModel(DownloadableModelId.STT_HEBREW, it) },
                    onCancel = { onCancelDownload(DownloadableModelId.STT_HEBREW) },
                    onOpenNetworkSettings = onOpenNetworkSettings,
                )
                DownloadModelRow(
                    spec = ModelCatalog.STT_EUROPEAN,
                    installed = settings.sttModelPath?.contains("parakeet") == true,
                    downloadState = downloads[DownloadableModelId.STT_EUROPEAN],
                    networkStatus = networkStatus,
                    onDownload = { onDownloadModel(DownloadableModelId.STT_EUROPEAN, it) },
                    onCancel = { onCancelDownload(DownloadableModelId.STT_EUROPEAN) },
                    onOpenNetworkSettings = onOpenNetworkSettings,
                )
                TextButton(enabled = importingSlot == null, onClick = onImportSttFolder) {
                    Text("Import local ONNX folder…")
                }

                // Spoken language chips
                Text("Spoken language", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    for ((code, label) in listOf("he" to "עברית (he)", "auto" to "Auto-detect", "en" to "English (en)")) {
                        FilterChip(
                            selected = settings.sttLanguage == code,
                            onClick = { onUpdateSettings { it.copy(sttLanguage = code) } },
                            label = { Text(label) },
                        )
                    }
                }
                Spacer(Modifier.height(4.dp))
            }

            AiDivider()

            // 2. Speaker Separation
            ModelSlotHeader(
                title = "Speaker Separation",
                badge = diarizationBadge,
                modelName = settings.diarizationModelName,
                sizeBytes = diarizationSize,
                importing = importingSlot == ModelSlot.DIARIZATION,
                onRemove = if (settings.hasDiarizationModel) ({ onRemoveSlot(ModelSlot.DIARIZATION) }) else null,
            )
            Column(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                DownloadModelRow(
                    spec = ModelCatalog.DIARIZATION,
                    installed = settings.hasDiarizationModel,
                    downloadState = downloads[DownloadableModelId.DIARIZATION],
                    networkStatus = networkStatus,
                    onDownload = { onDownloadModel(DownloadableModelId.DIARIZATION, it) },
                    onCancel = { onCancelDownload(DownloadableModelId.DIARIZATION) },
                    onOpenNetworkSettings = onOpenNetworkSettings,
                )
                TextButton(enabled = importingSlot == null, onClick = onImportDiarFolder) {
                    Text("Import local diarization folder…")
                }
            }
            AiSwitchRow(
                title = "Split mid-turn speaker takeovers (VoiceSplit)",
                description = "Detects when another speaker cuts in during long turns using sliding voice embeddings.",
                checked = settings.enableVoiceSplit,
                onChange = { v -> onUpdateSettings { it.copy(enableVoiceSplit = v) } },
            )

            AiDivider()

            // 3. Call Summaries LLM
            val llmBadge = when (llmFormat) {
                LlmModelFormat.LITERT_LM -> if (llmNpuCompatible) "LiteRT · NPU AOT" else "LiteRT-LM"
                LlmModelFormat.GGUF -> "GGUF · llama.cpp"
                null -> null
            }
            ModelSlotHeader(
                title = "Call Summaries & Topics",
                badge = llmBadge,
                modelName = settings.llmModelName,
                sizeBytes = llmSize,
                importing = importingSlot == ModelSlot.LLM,
                onRemove = if (settings.hasLlmModel) ({ onRemoveSlot(ModelSlot.LLM) }) else null,
            )
            Column(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                DownloadModelRow(
                    spec = ModelCatalog.LLM_SUMMARY,
                    installed = settings.hasLlmModel,
                    downloadState = downloads[DownloadableModelId.LLM_SUMMARY],
                    networkStatus = networkStatus,
                    onDownload = { onDownloadModel(DownloadableModelId.LLM_SUMMARY, it) },
                    onCancel = { onCancelDownload(DownloadableModelId.LLM_SUMMARY) },
                    onOpenNetworkSettings = onOpenNetworkSettings,
                )
                TextButton(enabled = importingSlot == null, onClick = onImportLlmFile) {
                    Text("Import local GGUF / LiteRT model…")
                }

                AnimatedVisibility(visible = settings.hasLlmModel) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text("Summary language", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Row(
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            for ((code, label) in listOf("auto" to "Match call", "he" to "עברית", "en" to "English")) {
                                FilterChip(
                                    selected = settings.summaryLanguage == code,
                                    onClick = { onUpdateSettings { it.copy(summaryLanguage = code) } },
                                    label = { Text(label) },
                                )
                            }
                        }
                    }
                }

                AnimatedVisibility(visible = llmFormat == LlmModelFormat.LITERT_LM) {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text("LiteRT accelerator", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        Row(
                            modifier = Modifier.horizontalScroll(rememberScrollState()),
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            for ((pref, label) in listOf(
                                LlmBackendPreference.AUTO to "Auto",
                                LlmBackendPreference.NPU to "NPU",
                                LlmBackendPreference.GPU to "GPU",
                                LlmBackendPreference.CPU to "CPU",
                            )) {
                                FilterChip(
                                    selected = settings.llmBackend == pref,
                                    onClick = { onUpdateSettings { it.copy(llmBackend = pref) } },
                                    label = { Text(label) },
                                )
                            }
                        }
                    }
                }
            }

            AiDivider()

            // 4. Smart Search Embeddings
            ModelSlotHeader(
                title = "Smart Search Embeddings",
                badge = if (settings.hasEmbedModel) "Semantic" else null,
                modelName = settings.embedModelName,
                sizeBytes = embedSize,
                importing = importingSlot == ModelSlot.EMBED,
                onRemove = if (settings.hasEmbedModel) ({ onRemoveSlot(ModelSlot.EMBED) }) else null,
            )
            Column(
                modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 6.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                DownloadModelRow(
                    spec = ModelCatalog.EMBED_SEARCH,
                    installed = settings.hasEmbedModel,
                    downloadState = downloads[DownloadableModelId.EMBED_SEARCH],
                    networkStatus = networkStatus,
                    onDownload = { onDownloadModel(DownloadableModelId.EMBED_SEARCH, it) },
                    onCancel = { onCancelDownload(DownloadableModelId.EMBED_SEARCH) },
                    onOpenNetworkSettings = onOpenNetworkSettings,
                )
                TextButton(enabled = importingSlot == null, onClick = onImportEmbedFile) {
                    Text("Import local embedding GGUF…")
                }
            }

            AiDivider()

            // 5. Automation & Batch Processing
            AiSwitchRow(
                title = "Auto-process new recordings",
                description = "Automatically queue newly discovered calls for on-device transcription & summary.",
                checked = settings.autoProcessNewCalls,
                onChange = { v -> onUpdateSettings { it.copy(autoProcessNewCalls = v) } },
            )
            AiSwitchRow(
                title = "Process only while charging",
                description = "Wait for a charger before starting background batches (you can always override with Process now).",
                checked = settings.processOnlyWhileCharging,
                onChange = { v -> onUpdateSettings { it.copy(processOnlyWhileCharging = v) } },
            )

            // Batch queue action / live status
            if (settings.hasAnyAiModel) {
                Column(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (aiState.isBusy) {
                        val label = when {
                            aiState.isWaitingOnPower && aiState.waitingReason != null ->
                                AiPowerConstraint.waitingCompactHint(aiState.waitingReason, aiState.batteryPercent)
                            aiState.detailLabel != null -> aiState.detailLabel
                            aiState.activeStage == AiStatus.TRANSCRIBING -> "Transcribing…"
                            aiState.activeStage == AiStatus.SUMMARIZING -> "Summarizing…"
                            else -> "Queued (${aiState.pendingCount})"
                        }
                        Text(label, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.primary)
                        if (!aiState.isWaitingOnPower) {
                            val p = aiState.progress
                            if (p != null) {
                                LinearProgressIndicator(progress = { p }, modifier = Modifier.fillMaxWidth())
                            } else {
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (aiState.isWaitingOnPower) {
                                FilledTonalButton(onClick = onProcessPendingNow) { Text("Process now") }
                            }
                            OutlinedButton(
                                onClick = onCancelAi,
                                colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
                            ) { Text("Cancel") }
                        }
                    } else {
                        FilledTonalButton(onClick = onEnqueueAllUnprocessed) {
                            Text("Process all untranscribed calls")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelSlotHeader(
    title: String,
    badge: String?,
    modelName: String?,
    sizeBytes: Long,
    importing: Boolean,
    onRemove: (() -> Unit)?,
) {
    val context = LocalContext.current
    Row(
        modifier = Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 12.dp, bottom = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(Modifier.weight(1f)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(title, style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.SemiBold)
                if (badge != null) {
                    Surface(shape = RoundedCornerShape(999.dp), color = MaterialTheme.colorScheme.secondaryContainer) {
                        Text(
                            text = badge,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSecondaryContainer,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        )
                    }
                }
            }
            if (!modelName.isNullOrBlank()) {
                val sizeStr = if (sizeBytes > 0L) " · ${Formatter.formatShortFileSize(context, sizeBytes)}" else ""
                Text(
                    text = "$modelName$sizeStr",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.primary,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }
        if (importing) {
            CircularProgressIndicator(strokeWidth = 2.dp, modifier = Modifier.padding(end = 10.dp).size(18.dp))
        } else if (onRemove != null) {
            TextButton(onClick = onRemove) { Text("Remove") }
        }
    }
}

@Composable
private fun AiDivider() {
    HorizontalDivider(
        modifier = Modifier.padding(horizontal = 16.dp),
        color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
    )
}

@Composable
private fun AiSwitchRow(
    title: String,
    description: String,
    checked: Boolean,
    onChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable { onChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f).padding(end = 16.dp)) {
            Text(title, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
            Text(description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

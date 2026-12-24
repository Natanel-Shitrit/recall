package com.recall.ui

import android.Manifest
import android.os.Build
import android.os.SystemClock
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.DownloadableModelId
import com.recall.ai.DownloadableModelSpec
import com.recall.ai.ModelCatalog
import com.recall.ai.ModelDownloadPhase
import com.recall.ai.ModelDownloadState
import com.recall.ai.ModelSlot
import com.recall.ai.NetworkGuard
import com.recall.ai.NetworkStatus
import com.recall.app
import com.recall.data.AppSettings
import com.recall.data.CallRecordingsScanner
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private val SETUP_CALL_PERMISSIONS = arrayOf(
    Manifest.permission.READ_CALL_LOG,
    Manifest.permission.READ_CONTACTS,
)

private fun setupAudioPermission(): String =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        Manifest.permission.READ_MEDIA_AUDIO
    } else {
        Manifest.permission.READ_EXTERNAL_STORAGE
    }

/**
 * Longhand-inspired guided first-run Setup screen with numbered steps, offline-by-default
 * GrapheneOS Network toggle workflow, and independent SHA-256-verified model downloads.
 */
@Composable
fun SetupScreen(
    status: SetupStatus,
    networkStatus: NetworkStatus,
    onStatusChanged: () -> Unit,
    onFinishSetup: () -> Unit,
) {
    val context = LocalContext.current
    val app = context.app
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val downloads by app.modelDownloader.states.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()
    var requestedAt by remember { mutableLongStateOf(0L) }

    val folderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            persistFolderTree(context, uri)
            onStatusChanged()
        }
    }
    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        val instantDenial = result.values.any { !it } && SystemClock.elapsedRealtime() - requestedAt < 350
        if (instantDenial) NetworkGuard.openAppNetworkSettings(context)
        onStatusChanged()
    }
    val sttFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val res = withContext(Dispatchers.IO) { runCatching { app.modelManager.importSttDirectory(uri) } }
            res.onSuccess { imp ->
                app.settings.update { it.copy(sttModelPath = imp.path, sttModelName = imp.displayName) }
                Toast.makeText(context, "Speech model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }
    val diarFolderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val res = withContext(Dispatchers.IO) { runCatching { app.modelManager.importDiarizationDirectory(uri) } }
            res.onSuccess { imp ->
                app.settings.update { it.copy(diarizationModelPath = imp.path, diarizationModelName = imp.displayName) }
                Toast.makeText(context, "Speaker model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }
    val llmFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val res = withContext(Dispatchers.IO) { runCatching { app.modelManager.importModelFile(ModelSlot.LLM, uri) } }
            res.onSuccess { imp ->
                app.settings.update { it.copy(llmModelPath = imp.path, llmModelName = imp.displayName) }
                Toast.makeText(context, "Summary model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }
    val embedFileLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        scope.launch {
            val res = withContext(Dispatchers.IO) { runCatching { app.modelManager.importModelFile(ModelSlot.EMBED, uri) } }
            res.onSuccess { imp ->
                app.settings.update { it.copy(embedModelPath = imp.path, embedModelName = imp.displayName) }
                Toast.makeText(context, "Search model imported", Toast.LENGTH_SHORT).show()
            }.onFailure { err ->
                Toast.makeText(context, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    SetupScreenContent(
        status = status,
        settings = settings,
        networkStatus = networkStatus,
        downloads = downloads,
        onChooseFolder = { folderLauncher.launch(CallRecordingsScanner.initialCallRecordingsTreeUri()) },
        onGrantAudio = {
            requestedAt = SystemClock.elapsedRealtime()
            permLauncher.launch(arrayOf(setupAudioPermission()))
        },
        onOpenNetworkSettings = { NetworkGuard.openAppNetworkSettings(context) },
        onDownloadModel = { modelId, allowMetered ->
            app.modelDownloader.startDownload(modelId, allowMetered = allowMetered)
        },
        onCancelDownload = { modelId -> app.modelDownloader.cancelDownload(modelId) },
        onImportStt = { sttFolderLauncher.launch(null) },
        onImportDiarization = { diarFolderLauncher.launch(null) },
        onImportLlm = { llmFileLauncher.launch(arrayOf("*/*")) },
        onImportEmbed = { embedFileLauncher.launch(arrayOf("*/*")) },
        onGrantCallDetails = {
            requestedAt = SystemClock.elapsedRealtime()
            val perms = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                SETUP_CALL_PERMISSIONS + Manifest.permission.POST_NOTIFICATIONS
            } else {
                SETUP_CALL_PERMISSIONS
            }
            permLauncher.launch(perms)
        },
        onStart = onFinishSetup,
    )
}

@Composable
fun SetupScreenContent(
    status: SetupStatus,
    settings: AppSettings,
    networkStatus: NetworkStatus,
    downloads: Map<DownloadableModelId, ModelDownloadState>,
    onChooseFolder: () -> Unit,
    onGrantAudio: () -> Unit,
    onOpenNetworkSettings: () -> Unit,
    onDownloadModel: (DownloadableModelId, Boolean) -> Unit,
    onCancelDownload: (DownloadableModelId) -> Unit,
    onImportStt: () -> Unit,
    onImportDiarization: () -> Unit,
    onImportLlm: () -> Unit,
    onImportEmbed: () -> Unit,
    onGrantCallDetails: () -> Unit,
    onStart: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val isAnyDownloading = downloads.values.any { it.isActive }
    val showDisableReminder = NetworkGuard.shouldRemindToDisableNetwork(networkStatus, settings, isAnyDownloading)

    Scaffold(
        modifier = modifier.fillMaxSize(),
        bottomBar = {
            Surface(
                tonalElevation = 3.dp,
                color = MaterialTheme.colorScheme.surfaceContainerLow,
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .navigationBarsPadding()
                        .padding(horizontal = 20.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (showDisableReminder) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Text(
                                text = "Models ready — turn Network back off in App Info for 100% offline use.",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.weight(1f),
                            )
                            Spacer(Modifier.width(8.dp))
                            TextButton(onClick = onOpenNetworkSettings) {
                                Text("Disable")
                            }
                        }
                    }
                    Button(
                        onClick = onStart,
                        enabled = status.hasRecordingsAccess,
                        modifier = Modifier.fillMaxWidth().height(50.dp),
                        shape = RoundedCornerShape(16.dp),
                    ) {
                        Text(
                            text = if (status.hasRecordingsAccess) "Start using Recall" else "Choose CallRecordings folder first",
                            style = MaterialTheme.typography.titleSmall,
                        )
                    }
                }
            }
        },
    ) { padding ->
        LazyColumn(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item(key = "header") {
                Column(
                    modifier = Modifier.padding(horizontal = 4.dp, vertical = 6.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Box(
                            modifier = Modifier
                                .size(40.dp)
                                .clip(RoundedCornerShape(12.dp))
                                .background(MaterialTheme.colorScheme.primaryContainer),
                            contentAlignment = Alignment.Center,
                        ) {
                            Icon(
                                painter = painterResource(R.drawable.ic_shield),
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.size(20.dp),
                            )
                        }
                        Column {
                            Text("Welcome to Recall", style = MaterialTheme.typography.headlineSmall)
                            Text(
                                text = "Private, on-device notes for GrapheneOS call recordings",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            // 01: Recordings folder (required)
            item(key = "step_01") {
                SetupNumberedCard(
                    number = "01",
                    title = "Recordings folder",
                    subtitle = settings.folderDisplayName
                        ?: "Point Recall at Recordings/CallRecordings. No broad storage access required.",
                    done = status.hasRecordingsAccess,
                    badge = "Required",
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = onChooseFolder) {
                            Text(if (status.folderSelected) "Change folder" else "Choose folder")
                        }
                        if (!status.mediaAudioGranted) {
                            OutlinedButton(onClick = onGrantAudio) {
                                Text("Storage Scopes")
                            }
                        }
                    }
                }
            }

            // 02: Offline-by-default Network access
            item(key = "step_02") {
                SetupNumberedCard(
                    number = "02",
                    title = "Network access for downloads",
                    subtitle = if (networkStatus.hasNetworkAccess) {
                        "Network is currently ON. Download any models you want below, then disable Network in App Info."
                    } else {
                        "100% Offline. Enable Recall’s Network permission in App Info only while downloading models, or import local files."
                    },
                    done = !networkStatus.hasNetworkAccess && settings.hasAnyAiModel,
                    badge = if (networkStatus.hasNetworkAccess) "Network On" else "Offline",
                    badgePositive = !networkStatus.hasNetworkAccess,
                ) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (networkStatus.hasNetworkAccess) {
                            FilledTonalButton(onClick = onOpenNetworkSettings) {
                                Text("Disable Network in App Info")
                            }
                        } else {
                            FilledTonalButton(onClick = onOpenNetworkSettings) {
                                Text("Enable Network in App Info")
                            }
                        }
                    }
                }
            }

            // 03: Speech-to-Text (independent choice: Hebrew ivrit.ai vs European Parakeet)
            item(key = "step_03") {
                SetupNumberedCard(
                    number = "03",
                    title = "Speech-to-Text",
                    subtitle = if (settings.hasSttModel) {
                        "Installed: ${settings.sttModelName ?: "Local model"}"
                    } else {
                        "Download a verified on-device speech model independently, or import one from storage."
                    },
                    done = settings.hasSttModel,
                    badge = if (settings.hasSttModel) "Ready" else "Recommended",
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        DownloadModelRow(
                            spec = ModelCatalog.STT_HEBREW,
                            installed = settings.sttModelPath?.contains("ivrit") == true,
                            downloadState = downloads[DownloadableModelId.STT_HEBREW],
                            networkStatus = networkStatus,
                            onDownload = { onDownloadModel(DownloadableModelId.STT_HEBREW, it) },
                            onCancel = { onCancelDownload(DownloadableModelId.STT_HEBREW) },
                            onOpenNetworkSettings = onOpenNetworkSettings,
                        )
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                        DownloadModelRow(
                            spec = ModelCatalog.STT_EUROPEAN,
                            installed = settings.sttModelPath?.contains("parakeet") == true,
                            downloadState = downloads[DownloadableModelId.STT_EUROPEAN],
                            networkStatus = networkStatus,
                            onDownload = { onDownloadModel(DownloadableModelId.STT_EUROPEAN, it) },
                            onCancel = { onCancelDownload(DownloadableModelId.STT_EUROPEAN) },
                            onOpenNetworkSettings = onOpenNetworkSettings,
                        )
                        TextButton(onClick = onImportStt) {
                            Text("Or import local ONNX folder…")
                        }
                    }
                }
            }

            // 04: Speaker Separation
            item(key = "step_04") {
                SetupNumberedCard(
                    number = "04",
                    title = "Speaker separation",
                    subtitle = if (settings.hasDiarizationModel) {
                        "Installed: ${settings.diarizationModelName ?: "Local model"}"
                    } else {
                        "Separates callers automatically and lets Recall recognize your voice (“You”)."
                    },
                    done = settings.hasDiarizationModel,
                    badge = if (settings.hasDiarizationModel) "Ready" else "Optional",
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        DownloadModelRow(
                            spec = ModelCatalog.DIARIZATION,
                            installed = settings.hasDiarizationModel,
                            downloadState = downloads[DownloadableModelId.DIARIZATION],
                            networkStatus = networkStatus,
                            onDownload = { onDownloadModel(DownloadableModelId.DIARIZATION, it) },
                            onCancel = { onCancelDownload(DownloadableModelId.DIARIZATION) },
                            onOpenNetworkSettings = onOpenNetworkSettings,
                        )
                        TextButton(onClick = onImportDiarization) {
                            Text("Or import local diarization folder…")
                        }
                    }
                }
            }

            // 05: Call Summaries & Topics
            item(key = "step_05") {
                SetupNumberedCard(
                    number = "05",
                    title = "Call summaries & topics",
                    subtitle = if (settings.hasLlmModel) {
                        "Installed: ${settings.llmModelName ?: "Local LLM"}"
                    } else {
                        "Creates 2–5 word call topics, summaries, and bulleted key points on-device."
                    },
                    done = settings.hasLlmModel,
                    badge = if (settings.hasLlmModel) "Ready" else "Optional",
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        DownloadModelRow(
                            spec = ModelCatalog.LLM_SUMMARY,
                            installed = settings.hasLlmModel,
                            downloadState = downloads[DownloadableModelId.LLM_SUMMARY],
                            networkStatus = networkStatus,
                            onDownload = { onDownloadModel(DownloadableModelId.LLM_SUMMARY, it) },
                            onCancel = { onCancelDownload(DownloadableModelId.LLM_SUMMARY) },
                            onOpenNetworkSettings = onOpenNetworkSettings,
                        )
                        TextButton(onClick = onImportLlm) {
                            Text("Or import local GGUF / LiteRT model…")
                        }
                    }
                }
            }

            // 06: Smart Search Embeddings
            item(key = "step_06") {
                SetupNumberedCard(
                    number = "06",
                    title = "Smart Search embeddings",
                    subtitle = if (settings.hasEmbedModel) {
                        "Installed: ${settings.embedModelName ?: "Local embedding model"}"
                    } else {
                        "Enables meaning-based semantic search across Hebrew & English transcripts."
                    },
                    done = settings.hasEmbedModel,
                    badge = if (settings.hasEmbedModel) "Ready" else "Optional",
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        DownloadModelRow(
                            spec = ModelCatalog.EMBED_SEARCH,
                            installed = settings.hasEmbedModel,
                            downloadState = downloads[DownloadableModelId.EMBED_SEARCH],
                            networkStatus = networkStatus,
                            onDownload = { onDownloadModel(DownloadableModelId.EMBED_SEARCH, it) },
                            onCancel = { onCancelDownload(DownloadableModelId.EMBED_SEARCH) },
                            onOpenNetworkSettings = onOpenNetworkSettings,
                        )
                        TextButton(onClick = onImportEmbed) {
                            Text("Or import local embedding GGUF…")
                        }
                    }
                }
            }

            // 07: Caller names & notifications
            item(key = "step_07") {
                SetupNumberedCard(
                    number = "07",
                    title = "Caller names & notifications",
                    subtitle = if (status.callDetails) {
                        "Connected — calls show contact names and incoming/outgoing labels."
                    } else {
                        "Optional. Reads contacts & call log locally to label callers, plus background progress notifications."
                    },
                    done = status.callDetails,
                    badge = if (status.callDetails) "Ready" else "Optional",
                ) {
                    if (!status.callDetails) {
                        FilledTonalButton(onClick = onGrantCallDetails) {
                            Text("Allow caller names")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SetupNumberedCard(
    number: String,
    title: String,
    subtitle: String,
    done: Boolean,
    badge: String,
    badgePositive: Boolean = done,
    content: @Composable () -> Unit,
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                verticalAlignment = Alignment.Top,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(30.dp)
                        .clip(CircleShape)
                        .background(
                            if (done) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.primaryContainer
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    if (done) {
                        Icon(
                            painter = painterResource(R.drawable.ic_check),
                            contentDescription = "Done",
                            tint = MaterialTheme.colorScheme.onPrimary,
                            modifier = Modifier.size(16.dp),
                        )
                    } else {
                        Text(
                            text = number,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                        )
                    }
                }
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = title,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.weight(1f),
                        )
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = if (badgePositive) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.surfaceContainerHighest
                            },
                        ) {
                            Text(
                                text = badge,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (badgePositive) {
                                    MaterialTheme.colorScheme.onPrimaryContainer
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                },
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                            )
                        }
                    }
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
            content()
        }
    }
}

@Composable
internal fun DownloadModelRow(
    spec: DownloadableModelSpec,
    installed: Boolean,
    downloadState: ModelDownloadState?,
    networkStatus: NetworkStatus,
    onDownload: (allowMetered: Boolean) -> Unit,
    onCancel: () -> Unit,
    onOpenNetworkSettings: () -> Unit,
) {
    val active = downloadState?.isActive == true
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text(
                    text = spec.title,
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = "${ModelCatalog.formatSize(spec.totalSizeBytes)} · ${spec.subtitle}",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        if (downloadState != null && downloadState.isActive) {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                if (downloadState.phase == ModelDownloadPhase.DOWNLOADING) {
                    LinearProgressIndicator(
                        progress = { downloadState.progress },
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                        strokeCap = StrokeCap.Round,
                    )
                } else {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                        strokeCap = StrokeCap.Round,
                    )
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = buildString {
                            append(downloadState.detail ?: "Downloading…")
                            if (downloadState.bytesDownloaded > 0L) {
                                append(" (${ModelCatalog.formatSize(downloadState.bytesDownloaded)} / ${ModelCatalog.formatSize(downloadState.totalBytes)})")
                            }
                        },
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.weight(1f),
                    )
                    TextButton(onClick = onCancel) {
                        Text("Cancel")
                    }
                }
            }
        } else {
            if (downloadState?.error != null) {
                Text(
                    text = downloadState.error,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (installed) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = MaterialTheme.colorScheme.primaryContainer,
                    ) {
                        Text(
                            text = "Installed",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                } else if (!networkStatus.hasNetworkAccess) {
                    OutlinedButton(onClick = onOpenNetworkSettings) {
                        Text("Enable Network to download")
                    }
                } else if (!networkStatus.isUnmetered) {
                    FilledTonalButton(onClick = { onDownload(false) }) {
                        Text("Download on Wi-Fi")
                    }
                    TextButton(onClick = { onDownload(true) }) {
                        Text("Use mobile data")
                    }
                } else {
                    FilledTonalButton(onClick = { onDownload(false) }) {
                        Text("Download (${ModelCatalog.formatSize(spec.totalSizeBytes)})")
                    }
                }
            }
        }
    }
}

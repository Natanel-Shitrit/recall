package com.recall.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.NetworkGuard
import com.recall.ai.NetworkStatus
import com.recall.app
import com.recall.data.AppSettings
import com.recall.data.CallRecordingsScanner
import com.recall.data.DiagLog
import kotlinx.coroutines.launch

@Composable
fun SettingsScreen(
    status: SetupStatus,
    networkStatus: NetworkStatus,
    onStatusChanged: () -> Unit,
    onBack: () -> Unit,
    onOpenCorrections: () -> Unit,
    onOpenSetup: () -> Unit,
    onOpenDiagnostics: () -> Unit,
) {
    val context = LocalContext.current
    val app = context.app
    val store = app.settings
    val settings by store.flow.collectAsStateWithLifecycle()
    val myVoiceSamples by app.voiceProfile.sampleCount.collectAsStateWithLifecycle()
    val corrections by app.store.corrections.collectAsStateWithLifecycle()
    val scope = rememberCoroutineScope()

    val folderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            persistFolderTree(context, uri)
            onStatusChanged()
            Toast.makeText(context, "CallRecordings folder updated", Toast.LENGTH_SHORT).show()
        }
    }

    SettingsScreenContent(
        status = status,
        settings = settings,
        networkStatus = networkStatus,
        myVoiceSampleCount = myVoiceSamples,
        correctionRuleCount = corrections.size,
        onBack = onBack,
        onOpenNetworkSettings = { NetworkGuard.openAppNetworkSettings(context) },
        onChooseFolder = { folderLauncher.launch(CallRecordingsScanner.initialCallRecordingsTreeUri()) },
        onScanNow = {
            app.syncRecordingsAsync(force = true)
            Toast.makeText(context, "Scanning CallRecordings…", Toast.LENGTH_SHORT).show()
        },
        onToggleMediaStore = { v -> store.update { it.copy(useMediaStoreScan = v) } },
        onToggleDynamicColor = { v -> store.update { it.copy(useDynamicColor = v) } },
        onForgetMyVoice = {
            scope.launch {
                app.aiCoordinator.forgetMyVoice()
                Toast.makeText(context, "Voice profile cleared", Toast.LENGTH_SHORT).show()
            }
        },
        onOpenCorrections = onOpenCorrections,
        onOpenSetup = onOpenSetup,
        onOpenDiagnostics = onOpenDiagnostics,
        aiSection = { AiSettingsSection(networkStatus = networkStatus) },
    )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreenContent(
    status: SetupStatus,
    settings: AppSettings,
    networkStatus: NetworkStatus,
    myVoiceSampleCount: Int,
    correctionRuleCount: Int,
    onBack: () -> Unit,
    onOpenNetworkSettings: () -> Unit,
    onChooseFolder: () -> Unit,
    onScanNow: () -> Unit,
    onToggleMediaStore: (Boolean) -> Unit,
    onToggleDynamicColor: (Boolean) -> Unit,
    onForgetMyVoice: () -> Unit,
    onOpenCorrections: () -> Unit,
    onOpenSetup: () -> Unit,
    onOpenDiagnostics: () -> Unit,
    aiSection: @Composable () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scrollBehavior = TopAppBarDefaults.pinnedScrollBehavior()

    Scaffold(
        modifier = modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
                scrollBehavior = scrollBehavior,
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(painterResource(R.drawable.ic_back), contentDescription = "Back")
                    }
                },
            )
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .verticalScroll(rememberScrollState())
                .padding(bottom = 28.dp),
        ) {
            SectionTitle("Privacy & Network")
            PrivacyNetworkCard(
                networkStatus = networkStatus,
                onOpenNetworkSettings = onOpenNetworkSettings,
                modifier = Modifier.padding(horizontal = 16.dp),
            )

            SectionTitle("GrapheneOS CallRecordings")
            SettingsCard {
                Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            painter = painterResource(R.drawable.ic_folder),
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(20.dp),
                        )
                        Spacer(Modifier.width(12.dp))
                        Column(Modifier.weight(1f)) {
                            Text("Recordings folder", style = MaterialTheme.typography.bodyLarge)
                            Text(
                                text = settings.folderDisplayName
                                    ?: "Not selected yet. Choose Recordings/CallRecordings from device storage.",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    Spacer(Modifier.height(10.dp))
                    Row(
                        modifier = Modifier.padding(start = 32.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        FilledTonalButton(onClick = onChooseFolder) {
                            Text(if (settings.folderTreeUri == null) "Choose folder" else "Change folder")
                        }
                        TextButton(onClick = onScanNow) { Text("Scan now") }
                    }
                }
                HorizontalDivider(
                    modifier = Modifier.padding(horizontal = 16.dp),
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
                )
                SwitchRow(
                    title = "Also scan MediaStore / Storage Scopes",
                    description = "Fallback scan of Recordings/CallRecordings when Audio permission or Storage Scopes is granted.",
                    checked = settings.useMediaStoreScan,
                    onChange = onToggleMediaStore,
                )
            }

            SectionTitle("On-Device AI")
            aiSection()

            SectionTitle("Transcripts & Voice")
            SettingsCard {
                Column(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp)) {
                    Text("Your voice (“Me”)", style = MaterialTheme.typography.bodyLarge)
                    Text(
                        text = if (myVoiceSampleCount > 0) {
                            "Enrolled from $myVoiceSampleCount call sample(s) on-device to automatically label you as “You”."
                        } else {
                            "Not enrolled yet. Tap your speaker label inside any transcribed call and choose “This is me”."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (myVoiceSampleCount > 0) {
                        Spacer(Modifier.height(8.dp))
                        OutlinedButton(onClick = onForgetMyVoice) {
                            Text("Forget my voice")
                        }
                    }
                }
                HorizontalDivider(
                    modifier = Modifier.padding(horizontal = 16.dp),
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
                )
                NavigationRow(
                    iconRes = R.drawable.ic_sparkle,
                    title = "Common corrections",
                    subtitle = if (correctionRuleCount > 0) {
                        "$correctionRuleCount replacement rule(s) applied automatically"
                    } else {
                        "Auto-fix recurring misheard names, companies, or Hebrew/English words"
                    },
                    onClick = onOpenCorrections,
                )
            }

            SectionTitle("Appearance")
            SettingsCard {
                SwitchRow(
                    title = "Use wallpaper colors",
                    description = "Switch between Recall’s built-in sage palette and Material You dynamic colors.",
                    checked = settings.useDynamicColor,
                    onChange = onToggleDynamicColor,
                )
            }

            SectionTitle("Setup & Diagnostics")
            SettingsCard {
                NavigationRow(
                    iconRes = R.drawable.ic_folder,
                    title = "Guided setup & model downloads",
                    subtitle = if (status.ready) "Re-open numbered setup checklist" else "Finish connecting CallRecordings",
                    onClick = onOpenSetup,
                )
                HorizontalDivider(
                    modifier = Modifier.padding(horizontal = 16.dp),
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f),
                )
                NavigationRow(
                    iconRes = R.drawable.ic_terminal,
                    title = "Diagnostic log",
                    subtitle = "Technical sync & AI events only — zero personal info",
                    onClick = onOpenDiagnostics,
                )
            }
        }
    }
}

@Composable
private fun PrivacyNetworkCard(
    networkStatus: NetworkStatus,
    onOpenNetworkSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(38.dp)
                        .clip(CircleShape)
                        .background(
                            if (networkStatus.hasNetworkAccess) {
                                MaterialTheme.colorScheme.tertiaryContainer
                            } else {
                                MaterialTheme.colorScheme.primaryContainer
                            }
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_shield),
                        contentDescription = null,
                        tint = if (networkStatus.hasNetworkAccess) {
                            MaterialTheme.colorScheme.onTertiaryContainer
                        } else {
                            MaterialTheme.colorScheme.onPrimaryContainer
                        },
                        modifier = Modifier.size(19.dp),
                    )
                }
                Column(Modifier.weight(1f)) {
                    Text(
                        text = if (networkStatus.hasNetworkAccess) {
                            "Network access is ON"
                        } else {
                            "100% Offline · Network Off"
                        },
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = if (networkStatus.hasNetworkAccess) {
                            "Used strictly for model downloads you start. Turn off in App Info when finished."
                        } else {
                            "Recall stays offline by default. Temporarily enable Network in App Info only to download AI models."
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            FilledTonalButton(onClick = onOpenNetworkSettings) {
                Text(
                    if (networkStatus.hasNetworkAccess) "Disable Network in App Info"
                    else "Enable Network in App Info"
                )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
            PrivacyGuaranteeRow("Zero background traffic, telemetry, or cloud APIs")
            PrivacyGuaranteeRow("No microphone, recording, or accessibility permissions")
            PrivacyGuaranteeRow("All downloaded models are SHA-256 verified")
        }
    }
}

@Composable
private fun SettingsCard(content: @Composable () -> Unit) {
    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp),
    ) {
        Column { content() }
    }
}

@Composable
private fun PrivacyGuaranteeRow(text: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Icon(
            painter = painterResource(R.drawable.ic_check),
            contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(16.dp),
        )
        Spacer(Modifier.width(10.dp))
        Text(text = text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurface)
    }
}

@Composable
private fun NavigationRow(
    iconRes: Int,
    title: String,
    subtitle: String,
    onClick: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clickable(onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 14.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(20.dp),
        )
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Spacer(Modifier.width(8.dp))
        Icon(
            painter = painterResource(R.drawable.ic_chevron_right),
            contentDescription = null,
            tint = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.size(20.dp),
        )
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        style = MaterialTheme.typography.labelLarge,
        color = MaterialTheme.colorScheme.primary,
        modifier = Modifier.padding(start = 20.dp, end = 20.dp, top = 22.dp, bottom = 8.dp),
    )
}

@Composable
private fun SwitchRow(title: String, description: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        Modifier
            .fillMaxWidth()
            .clickable { onChange(!checked) }
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Column(Modifier.weight(1f).padding(end = 16.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge)
            Text(description, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Switch(checked = checked, onCheckedChange = onChange)
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DiagnosticsScreen(onBack: () -> Unit) {
    val context = LocalContext.current
    val lines by DiagLog.lines.collectAsStateWithLifecycle()
    val text = remember(lines) { lines.joinToString("\n") }
    val verticalScroll = rememberScrollState()
    var initialScrollDone by remember { mutableStateOf(false) }

    LaunchedEffect(lines.lastOrNull(), verticalScroll.maxValue) {
        if (lines.isEmpty() || verticalScroll.maxValue == 0) return@LaunchedEffect
        val nearBottom = !initialScrollDone || (verticalScroll.maxValue - verticalScroll.value) <= 200
        if (nearBottom) {
            verticalScroll.scrollTo(verticalScroll.maxValue)
            initialScrollDone = true
        }
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text("Diagnostic log")
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.primaryContainer,
                        ) {
                            Text(
                                text = "LIVE",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                            )
                        }
                    }
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(painterResource(R.drawable.ic_back), contentDescription = "Back")
                    }
                },
                actions = {
                    TextButton(
                        onClick = {
                            context.getSystemService(ClipboardManager::class.java)
                                .setPrimaryClip(ClipData.newPlainText("Recall log", text))
                            Toast.makeText(context, "Log copied", Toast.LENGTH_SHORT).show()
                        },
                        enabled = text.isNotEmpty(),
                    ) { Text("Copy") }
                    TextButton(onClick = { DiagLog.clear() }, enabled = text.isNotEmpty()) { Text("Clear") }
                },
            )
        },
    ) { padding ->
        Column(
            Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 16.dp)
                .padding(bottom = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = MaterialTheme.colorScheme.surfaceContainerLow,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_shield),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(16.dp),
                    )
                    Spacer(Modifier.width(10.dp))
                    Text(
                        "Technical sync & AI events only — updates live, never logs personal info.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            if (text.isEmpty()) {
                Box(modifier = Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    Text("Nothing logged yet", style = MaterialTheme.typography.titleSmall)
                }
            } else {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    modifier = Modifier.fillMaxSize(),
                ) {
                    Text(
                        text = text,
                        fontFamily = FontFamily.Monospace,
                        fontSize = 11.sp,
                        lineHeight = 16.sp,
                        softWrap = false,
                        modifier = Modifier
                            .fillMaxSize()
                            .verticalScroll(verticalScroll)
                            .horizontalScroll(rememberScrollState())
                            .padding(16.dp),
                    )
                }
            }
        }
    }
}

package com.recall.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.SystemClock
import android.provider.DocumentsContract
import android.provider.Settings
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.recall.R
import com.recall.app
import com.recall.data.CallRecordingsScanner

data class SetupStatus(
    val folderSelected: Boolean,
    val mediaAudioGranted: Boolean,
    val callDetails: Boolean,
) {
    val hasRecordingsAccess: Boolean get() = folderSelected || mediaAudioGranted
    val ready: Boolean get() = hasRecordingsAccess
    val complete: Boolean get() = hasRecordingsAccess && callDetails
}

private val CALL_DETAIL_PERMISSIONS = arrayOf(
    Manifest.permission.READ_CALL_LOG,
    Manifest.permission.READ_CONTACTS,
)

private fun audioPermission(): String =
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        Manifest.permission.READ_MEDIA_AUDIO
    } else {
        Manifest.permission.READ_EXTERNAL_STORAGE
    }

fun readSetupStatus(context: Context): SetupStatus {
    fun granted(p: String) = context.checkSelfPermission(p) == PackageManager.PERMISSION_GRANTED
    val settings = context.app.settings.flow.value
    return SetupStatus(
        folderSelected = CallRecordingsScanner.hasPersistedTreeAccess(context, settings.folderTreeUri),
        mediaAudioGranted = CallRecordingsScanner.hasMediaAudioPermission(context),
        callDetails = CALL_DETAIL_PERMISSIONS.all(::granted),
    )
}

fun persistFolderTree(context: Context, uri: Uri) {
    val resolver = context.contentResolver
    val rwFlags = Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
    val granted = runCatching { resolver.takePersistableUriPermission(uri, rwFlags) }.isSuccess
    if (!granted) {
        runCatching { resolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION) }
    }
    val label = runCatching {
        DocumentsContract.getTreeDocumentId(uri)
            .substringAfter(':', uri.lastPathSegment ?: "CallRecordings")
    }.getOrDefault("Recordings/CallRecordings")

    context.app.settings.update {
        it.copy(folderTreeUri = uri.toString(), folderDisplayName = label)
    }
}

private fun openAppSettings(context: Context) {
    context.startActivity(
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null))
    )
}

/**
 * Option 6A — Calm, welcoming first-run hero card when recordings access is not yet connected.
 */
@Composable
fun WelcomeHeroSetupCard(
    status: SetupStatus,
    onStatusChanged: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val context = LocalContext.current
    var requestedAt by remember { mutableLongStateOf(0L) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        val instantDenial = result.values.any { !it } && SystemClock.elapsedRealtime() - requestedAt < 350
        if (instantDenial) openAppSettings(context)
        onStatusChanged()
    }
    val folderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            persistFolderTree(context, uri)
            onStatusChanged()
        }
    }
    val requestPermissions = { permissions: Array<String> ->
        requestedAt = SystemClock.elapsedRealtime()
        permLauncher.launch(permissions)
    }

    Surface(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier.padding(20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(48.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(MaterialTheme.colorScheme.primaryContainer),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_folder),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(24.dp),
                    )
                }
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        text = "Welcome to Recall",
                        style = MaterialTheme.typography.titleLarge,
                    )
                    Text(
                        text = "Private, offline companion for GrapheneOS call recordings.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Surface(
                shape = RoundedCornerShape(18.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    HeroStepRow(
                        stepNumber = "1",
                        done = status.hasRecordingsAccess,
                        title = "Connect CallRecordings folder",
                        description = "Point Recall at Recordings/CallRecordings — no broad storage access needed.",
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Button(onClick = {
                                folderLauncher.launch(CallRecordingsScanner.initialCallRecordingsTreeUri())
                            }) {
                                Text("Choose folder")
                            }
                            if (!status.mediaAudioGranted) {
                                TextButton(onClick = { requestPermissions(arrayOf(audioPermission())) }) {
                                    Text("Storage Scopes")
                                }
                            }
                        }
                    }

                    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

                    HeroStepRow(
                        stepNumber = "2",
                        done = status.callDetails,
                        title = "Caller names & direction (optional)",
                        description = "Enrich recordings with contact names and incoming/outgoing labels.",
                    ) {
                        FilledTonalButton(onClick = { requestPermissions(CALL_DETAIL_PERMISSIONS) }) {
                            Text("Allow")
                        }
                    }
                }
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(
                    painter = painterResource(R.drawable.ic_shield),
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(16.dp),
                )
                Text(
                    text = "100% offline · Zero internet or microphone permissions",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun HeroStepRow(
    stepNumber: String,
    done: Boolean,
    title: String,
    description: String,
    actions: @Composable () -> Unit,
) {
    Row(verticalAlignment = Alignment.Top) {
        Box(
            modifier = Modifier
                .padding(top = 2.dp)
                .size(24.dp)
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
                    modifier = Modifier.size(15.dp),
                )
            } else {
                Text(
                    text = stepNumber,
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                )
            }
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Text(
                text = description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (!done) {
                Spacer(Modifier.height(4.dp))
                actions()
            }
        }
    }
}

/**
 * Option 6B (and Settings setup card) — Calm, compact inline setup card without harsh errorContainer red.
 */
@Composable
fun SetupCard(
    status: SetupStatus,
    onStatusChanged: () -> Unit,
    showCompleted: Boolean,
    modifier: Modifier = Modifier,
    onDismiss: (() -> Unit)? = null,
) {
    val context = LocalContext.current
    var requestedAt by remember { mutableLongStateOf(0L) }

    val permLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { result ->
        val instantDenial = result.values.any { !it } && SystemClock.elapsedRealtime() - requestedAt < 350
        if (instantDenial) openAppSettings(context)
        onStatusChanged()
    }
    val folderLauncher = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { uri ->
        if (uri != null) {
            persistFolderTree(context, uri)
            onStatusChanged()
        }
    }

    val requestPermissions = { permissions: Array<String> ->
        requestedAt = SystemClock.elapsedRealtime()
        permLauncher.launch(permissions)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(20.dp),
        colors = CardDefaults.cardColors(
            containerColor = if (status.ready) MaterialTheme.colorScheme.surfaceContainerLow
            else MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
        ),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Text(
                text = when {
                    !status.ready -> "Connect GrapheneOS CallRecordings"
                    !status.complete -> "Optional setup"
                    else -> "Setup complete"
                },
                style = MaterialTheme.typography.titleMedium,
            )

            if (showCompleted || !status.hasRecordingsAccess) {
                SetupRow(
                    done = status.hasRecordingsAccess,
                    required = true,
                    title = "Recordings/CallRecordings folder",
                    description = "Select the native GrapheneOS CallRecordings folder, or use Storage Scopes.",
                    action = "Choose folder",
                    onAction = { folderLauncher.launch(CallRecordingsScanner.initialCallRecordingsTreeUri()) },
                    secondaryAction = if (!status.mediaAudioGranted) "Storage Scopes" else null,
                    onSecondaryAction = { requestPermissions(arrayOf(audioPermission())) },
                )
            }

            if (showCompleted || !status.callDetails) {
                SetupRow(
                    done = status.callDetails,
                    required = false,
                    title = "Caller name & direction",
                    description = "Optional. Adds contact names and incoming/outgoing labels from your call log.",
                    action = "Allow",
                    onAction = { requestPermissions(CALL_DETAIL_PERMISSIONS) },
                )
            }

            if (onDismiss != null && status.ready && !status.complete) {
                TextButton(onClick = onDismiss, modifier = Modifier.align(Alignment.End)) { Text("Not now") }
            }
        }
    }
}

@Composable
private fun SetupRow(
    done: Boolean,
    required: Boolean,
    title: String,
    description: String,
    action: String,
    onAction: () -> Unit,
    secondaryAction: String? = null,
    onSecondaryAction: () -> Unit = {},
) {
    Row(verticalAlignment = Alignment.Top) {
        Box(Modifier.padding(top = 2.dp).size(20.dp), contentAlignment = Alignment.Center) {
            when {
                done -> Icon(
                    painterResource(R.drawable.ic_check),
                    contentDescription = "Done",
                    tint = MaterialTheme.colorScheme.primary,
                )
                required -> Box(
                    Modifier
                        .size(16.dp)
                        .border(2.dp, MaterialTheme.colorScheme.primary, CircleShape)
                )
                else -> Box(
                    Modifier
                        .size(16.dp)
                        .border(2.dp, MaterialTheme.colorScheme.outline, CircleShape)
                )
            }
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Text(
                text = description,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            if (!done) {
                Spacer(Modifier.height(8.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    FilledTonalButton(onClick = onAction) { Text(action) }
                    if (secondaryAction != null) {
                        Spacer(Modifier.width(8.dp))
                        TextButton(onClick = onSecondaryAction) { Text(secondaryAction) }
                    }
                }
            }
        }
    }
}

package com.recall.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.AiPowerConstraint
import com.recall.ai.ExportFormat
import com.recall.ai.ProcessingState
import com.recall.ai.TranscriptEditOps
import com.recall.ai.TranscriptExporter
import com.recall.ai.WordSeekEstimator
import com.recall.app
import com.recall.data.AiStatus
import com.recall.data.CallRecordingsScanner
import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.TranscriptSegment
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.DateFormat
import java.util.Date

private data class SpeakerTurnGroup(
    val speaker: Int?,
    val segmentIndices: List<Int>,
    val segments: List<TranscriptSegment>,
) {
    val startMs: Long get() = segments.first().startMs
    val endMs: Long get() = segments.last().endMs
    val overlapSpeakers: List<Int>
        get() = segments.flatMap { it.overlapSpeakers }.distinct().filter { it != speaker }
}

private fun isRtlText(text: String): Boolean {
    for (ch in text) {
        val dir = Character.getDirectionality(ch)
        if (dir == Character.DIRECTIONALITY_RIGHT_TO_LEFT || dir == Character.DIRECTIONALITY_RIGHT_TO_LEFT_ARABIC) {
            return true
        }
        if (dir == Character.DIRECTIONALITY_LEFT_TO_RIGHT) {
            return false
        }
    }
    return false
}

private fun groupSegmentsBySpeaker(segments: List<TranscriptSegment>): List<SpeakerTurnGroup> {
    if (segments.isEmpty()) return emptyList()
    val out = ArrayList<SpeakerTurnGroup>()
    var curSpeaker = segments.first().speaker
    var curIndices = ArrayList<Int>()
    var curSegs = ArrayList<TranscriptSegment>()
    for ((idx, seg) in segments.withIndex()) {
        if (curSegs.isNotEmpty() && seg.speaker != curSpeaker) {
            out += SpeakerTurnGroup(curSpeaker, curIndices, curSegs)
            curSpeaker = seg.speaker
            curIndices = ArrayList()
            curSegs = ArrayList()
        }
        curIndices += idx
        curSegs += seg
    }
    if (curSegs.isNotEmpty()) {
        out += SpeakerTurnGroup(curSpeaker, curIndices, curSegs)
    }
    return out
}

/**
 * Full-screen Call Detail view with immediate persistent bottom audio playback (even before
 * transcribing), always-visible Cancel during AI processing, speaker "Me" learning & renaming,
 * inline turn editing & splitting, and clean Markdown/text export.
 */
@Composable
fun CallDetailScreen(
    recordingId: Long,
    initialJumpMs: Long?,
    highlightQuery: String?,
    onBack: () -> Unit,
    onFilterByContact: (ContactFilter) -> Unit,
    onOpenSettings: () -> Unit,
) {
    val context = LocalContext.current
    val app = context.app
    val recordings by app.store.recordings.collectAsStateWithLifecycle()
    val allSpeakerNames by app.store.speakerNames.collectAsStateWithLifecycle()
    val customNames = remember(allSpeakerNames, recordingId) { allSpeakerNames[recordingId].orEmpty() }
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val aiState by app.aiCoordinator.state.collectAsStateWithLifecycle()
    val myVoiceSamples by app.voiceProfile.sampleCount.collectAsStateWithLifecycle()
    val player = app.player
    val scope = rememberCoroutineScope()

    val recording = remember(recordings, recordingId) { recordings.firstOrNull { it.id == recordingId } }
    if (recording == null) {
        LaunchedEffect(Unit) { onBack() }
        return
    }

    var showMetadataSheet by remember { mutableStateOf(false) }
    var showDeleteSheet by remember { mutableStateOf(false) }
    var pendingExportFormat by remember { mutableStateOf<ExportFormat?>(null) }

    val saveDocumentLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("text/*")
    ) { uri ->
        val fmt = pendingExportFormat
        pendingExportFormat = null
        if (uri == null || fmt == null) return@rememberLauncherForActivityResult
        scope.launch {
            val content = TranscriptExporter.format(recording, customNames, markdown = fmt.isMarkdown)
            val ok = withContext(Dispatchers.IO) {
                runCatching {
                    context.contentResolver.openOutputStream(uri)?.use { out ->
                        out.write(content.toByteArray(Charsets.UTF_8))
                    }
                    true
                }.getOrDefault(false)
            }
            Toast.makeText(
                context,
                if (ok) "Saved transcript (.${fmt.extension})" else "Could not save file",
                Toast.LENGTH_SHORT,
            ).show()
        }
    }

    val playerState = PlayerBarUiState.from(player, recording)

    CallDetailScreenContent(
        recording = recording,
        customNames = customNames,
        hasSttModel = settings.hasSttModel,
        hasLlmModel = settings.hasLlmModel,
        aiState = aiState,
        playerState = playerState,
        myVoiceSampleCount = myVoiceSamples,
        initialJumpMs = initialJumpMs,
        highlightQuery = highlightQuery,
        onBack = onBack,
        onToggleStar = {
            scope.launch(Dispatchers.IO) { app.store.setStarred(recording.id, !recording.starred) }
        },
        onTogglePlay = { player.toggle(id = recording.id, uri = recording.contentUri) },
        onSeekTo = { ms ->
            if (player.currentId == recording.id) {
                player.seekTo(recording.id, ms)
            } else {
                player.playFrom(id = recording.id, uri = recording.contentUri, seekMs = ms)
            }
        },
        onSkipBy = { delta ->
            player.skipBy(id = recording.id, uri = recording.contentUri, deltaMs = delta)
        },
        onCycleSpeed = { player.cycleSpeed() },
        onProcess = { force -> app.aiCoordinator.enqueueRecording(recording.id, force = force, skipConditioning = true) },
        onResummarize = { app.aiCoordinator.enqueueResummarize(recording.id) },
        onProcessNow = { app.aiCoordinator.processPendingNow(priorityRecordingId = recording.id) },
        onCancelAi = { app.aiCoordinator.cancelAll() },
        onOpenSettings = onOpenSettings,
        onMarkSpeakerAsMe = { speaker ->
            scope.launch {
                val matchedOthers = app.aiCoordinator.markSpeakerAsMe(recording.id, speaker)
                val msg = if (matchedOthers > 0) {
                    "Marked as You · recognized on $matchedOthers other call(s)"
                } else {
                    "Marked as You"
                }
                Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()
            }
        },
        onUnmarkSpeakerAsMe = {
            scope.launch { app.aiCoordinator.unmarkSpeakerAsMe(recording.id) }
        },
        onRenameSpeaker = { speaker, newName ->
            scope.launch(Dispatchers.IO) {
                app.store.setSpeakerName(recording.id, speaker, newName.orEmpty())
            }
        },
        onMergeSpeakers = { fromSpeaker, intoSpeaker ->
            scope.launch {
                val merged = TranscriptEditOps.mergeSpeakers(recording.segments, fromSpeaker, intoSpeaker)
                app.aiCoordinator.saveEditedSegments(
                    recordingId = recording.id,
                    segments = merged,
                    mergedFromSpeaker = fromSpeaker,
                    mergedIntoSpeaker = intoSpeaker,
                )
            }
        },
        onEditTurnText = { segmentIndices, newText ->
            scope.launch {
                val updated = TranscriptEditOps.editTurnText(recording.segments, segmentIndices, newText)
                app.aiCoordinator.saveEditedSegments(recording.id, updated)
            }
        },
        onSplitTurnAtWord = { segmentIndices, splitWordIndex, beforeSpeaker, afterSpeaker ->
            scope.launch {
                val updated = TranscriptEditOps.splitTurnAtWord(
                    segments = recording.segments,
                    segmentIndices = segmentIndices,
                    splitWordIndex = splitWordIndex,
                    beforeSpeaker = beforeSpeaker,
                    afterSpeaker = afterSpeaker,
                )
                app.aiCoordinator.saveEditedSegments(recording.id, updated)
            }
        },
        onReassignTurnSpeaker = { segmentIndices, newSpeaker ->
            scope.launch {
                val updated = TranscriptEditOps.reassignTurnSpeaker(recording.segments, segmentIndices, newSpeaker)
                app.aiCoordinator.saveEditedSegments(recording.id, updated)
            }
        },
        onCopyText = { label, text ->
            context.getSystemService(ClipboardManager::class.java)
                .setPrimaryClip(ClipData.newPlainText(label, text))
            Toast.makeText(context, "$label copied", Toast.LENGTH_SHORT).show()
        },
        onShareTranscript = {
            val md = TranscriptExporter.format(recording, customNames, markdown = true)
            val send = Intent(Intent.ACTION_SEND)
                .setType("text/plain")
                .putExtra(Intent.EXTRA_SUBJECT, recording.topic?.ifBlank { recording.title } ?: recording.title)
                .putExtra(Intent.EXTRA_TEXT, md)
            context.startActivity(Intent.createChooser(send, "Share transcript"))
        },
        onSaveExport = { fmt ->
            pendingExportFormat = fmt
            val baseName = (recording.topic?.ifBlank { recording.title } ?: recording.title)
                .replace(Regex("""[^\p{L}\p{N}_-]+"""), "_")
                .take(40)
                .ifBlank { "call_${recording.id}" }
            saveDocumentLauncher.launch("$baseName.${fmt.extension}")
        },
        onShareAudio = { shareAudioRecording(context, recording) },
        onCallBack = { dialNumber(context, recording.number) },
        onFilterByContact = { onFilterByContact(ContactFilter(recording.title, recording.number)) },
        onShowInfo = { showMetadataSheet = true },
        onRequestDelete = { showDeleteSheet = true },
    )

    if (showMetadataSheet) {
        RecordingMetadataSheet(recording = recording, onDismiss = { showMetadataSheet = false })
    }

    if (showDeleteSheet) {
        DeleteRecordingBottomSheet(
            recording = recording,
            onDeleteFile = {
                showDeleteSheet = false
                if (player.currentId == recording.id) player.release()
                scope.launch(Dispatchers.IO) {
                    CallRecordingsScanner.deleteRecordingFile(context, recording.contentUri)
                    app.store.delete(recording.id)
                    app.aiCoordinator.onRecordingsDeleted(listOf(recording.id))
                }
                onBack()
            },
            onRemoveOnly = {
                showDeleteSheet = false
                if (player.currentId == recording.id) player.release()
                scope.launch(Dispatchers.IO) {
                    app.store.delete(recording.id)
                    app.aiCoordinator.onRecordingsDeleted(listOf(recording.id))
                }
                onBack()
            },
            onDismiss = { showDeleteSheet = false },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalFoundationApi::class, ExperimentalLayoutApi::class)
@Composable
fun CallDetailScreenContent(
    recording: Recording,
    customNames: Map<Int, String>,
    hasSttModel: Boolean,
    hasLlmModel: Boolean,
    aiState: ProcessingState,
    playerState: PlayerBarUiState,
    myVoiceSampleCount: Int,
    initialJumpMs: Long?,
    highlightQuery: String?,
    onBack: () -> Unit,
    onToggleStar: () -> Unit,
    onTogglePlay: () -> Unit,
    onSeekTo: (Int) -> Unit,
    onSkipBy: (Int) -> Unit,
    onCycleSpeed: () -> Unit,
    onProcess: (force: Boolean) -> Unit,
    onResummarize: () -> Unit,
    onProcessNow: () -> Unit,
    onCancelAi: () -> Unit,
    onOpenSettings: () -> Unit,
    onMarkSpeakerAsMe: (Int) -> Unit,
    onUnmarkSpeakerAsMe: () -> Unit,
    onRenameSpeaker: (Int, String?) -> Unit,
    onMergeSpeakers: (fromSpeaker: Int, intoSpeaker: Int) -> Unit,
    onEditTurnText: (List<Int>, String) -> Unit,
    onSplitTurnAtWord: (segmentIndices: List<Int>, splitWordIndex: Int, beforeSpeaker: Int, afterSpeaker: Int) -> Unit,
    onReassignTurnSpeaker: (List<Int>, Int) -> Unit,
    onCopyText: (label: String, text: String) -> Unit,
    onShareTranscript: () -> Unit,
    onSaveExport: (ExportFormat) -> Unit,
    onShareAudio: () -> Unit,
    onCallBack: () -> Unit,
    onFilterByContact: () -> Unit,
    onShowInfo: () -> Unit,
    onRequestDelete: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scrollBehavior = TopAppBarDefaults.pinnedScrollBehavior()
    val listState = rememberLazyListState()

    var showShareMenu by remember { mutableStateOf(false) }
    var showOverflowMenu by remember { mutableStateOf(false) }
    var speakerDialogTarget by remember { mutableStateOf<Int?>(null) }
    var turnMenuTarget by remember { mutableStateOf<SpeakerTurnGroup?>(null) }
    var editTurnTarget by remember { mutableStateOf<SpeakerTurnGroup?>(null) }
    var splitTurnTarget by remember { mutableStateOf<SpeakerTurnGroup?>(null) }
    var reassignTurnTarget by remember { mutableStateOf<SpeakerTurnGroup?>(null) }

    val turnGroups = remember(recording.segments) { groupSegmentsBySpeaker(recording.segments) }
    val distinctSpeakers = remember(recording.segments) {
        recording.segments.mapNotNull { it.speaker }.distinct().sorted()
    }
    val distinctSpeakerSet = remember(distinctSpeakers) { distinctSpeakers.toSet() }
    val callerName = recording.name?.takeIf { it.isNotBlank() }
    fun labelFor(speaker: Int?): String = TranscriptExporter.speakerLabel(
        speaker = speaker,
        ownerSpeaker = recording.ownerSpeaker,
        customNames = customNames,
        callerName = callerName,
        distinctSpeakers = distinctSpeakerSet,
    )
    val hasTranscript = !recording.transcript.isNullOrBlank() || turnGroups.isNotEmpty()
    val isBusy = recording.aiStatus in setOf(
        AiStatus.QUEUED,
        AiStatus.TRANSCRIBING,
        AiStatus.SUMMARIZING,
        AiStatus.INDEXING,
    )
    val isActiveNow = aiState.activeRecordingId == recording.id
    val waitingReason = if (recording.aiStatus == AiStatus.QUEUED && aiState.isWaitingOnPower) {
        aiState.waitingReason
    } else {
        null
    }

    val highlightTerms = remember(highlightQuery) {
        highlightQuery?.trim()?.split(Regex("""\s+"""))?.filter { it.length >= 2 }.orEmpty()
    }

    // Auto-scroll to search hit timestamp when opened from Smart Search
    LaunchedEffect(initialJumpMs, turnGroups.size) {
        if (initialJumpMs != null && turnGroups.isNotEmpty()) {
            val matchIdx = turnGroups.indexOfFirst { initialJumpMs in it.startMs..it.endMs }
                .takeIf { it >= 0 }
                ?: turnGroups.indexOfFirst { it.startMs >= initialJumpMs }.takeIf { it >= 0 }
                ?: 0
            listState.animateScrollToItem((matchIdx + 2).coerceAtMost(turnGroups.size + 2))
        }
    }

    val recordedAtText = remember(recording.startedAt) {
        DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(recording.startedAt))
    }

    Scaffold(
        modifier = modifier
            .fillMaxSize()
            .nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            TopAppBar(
                scrollBehavior = scrollBehavior,
                title = {
                    Text(
                        text = recording.title,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(painterResource(R.drawable.ic_back), contentDescription = "Back")
                    }
                },
                actions = {
                    IconButton(onClick = onToggleStar) {
                        Icon(
                            painter = painterResource(
                                if (recording.starred) R.drawable.ic_star_filled else R.drawable.ic_star_outline
                            ),
                            contentDescription = if (recording.starred) "Unstar" else "Star",
                            tint = if (recording.starred) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Box {
                        IconButton(onClick = { showShareMenu = true }) {
                            Icon(painterResource(R.drawable.ic_share), contentDescription = "Export or share")
                        }
                        DropdownMenu(expanded = showShareMenu, onDismissRequest = { showShareMenu = false }) {
                            if (hasTranscript) {
                                DropdownMenuItem(
                                    text = { Text("Share transcript") },
                                    onClick = { showShareMenu = false; onShareTranscript() },
                                )
                                DropdownMenuItem(
                                    text = { Text("Save as Markdown (.md)") },
                                    onClick = { showShareMenu = false; onSaveExport(ExportFormat.MARKDOWN) },
                                )
                                DropdownMenuItem(
                                    text = { Text("Save as Plain Text (.txt)") },
                                    onClick = { showShareMenu = false; onSaveExport(ExportFormat.PLAIN_TEXT) },
                                )
                                HorizontalDivider()
                            }
                            DropdownMenuItem(
                                text = { Text("Share audio file") },
                                onClick = { showShareMenu = false; onShareAudio() },
                            )
                        }
                    }
                    Box {
                        IconButton(onClick = { showOverflowMenu = true }) {
                            Icon(painterResource(R.drawable.ic_info), contentDescription = "More options")
                        }
                        DropdownMenu(expanded = showOverflowMenu, onDismissRequest = { showOverflowMenu = false }) {
                            DropdownMenuItem(
                                text = { Text("Call info & audio details") },
                                onClick = { showOverflowMenu = false; onShowInfo() },
                            )
                            if (!recording.number.isNullOrBlank()) {
                                DropdownMenuItem(
                                    text = { Text("Call back") },
                                    onClick = { showOverflowMenu = false; onCallBack() },
                                )
                            }
                            DropdownMenuItem(
                                text = { Text("Calls with ${recording.title}") },
                                onClick = { showOverflowMenu = false; onFilterByContact() },
                            )
                            if (hasSttModel && !isBusy) {
                                HorizontalDivider()
                                DropdownMenuItem(
                                    text = { Text("Re-transcribe call") },
                                    onClick = { showOverflowMenu = false; onProcess(true) },
                                )
                            }
                            if (hasLlmModel && hasTranscript && !isBusy) {
                                DropdownMenuItem(
                                    text = { Text("Re-generate summary") },
                                    onClick = { showOverflowMenu = false; onResummarize() },
                                )
                            }
                            HorizontalDivider()
                            DropdownMenuItem(
                                text = { Text("Delete call", color = MaterialTheme.colorScheme.error) },
                                onClick = { showOverflowMenu = false; onRequestDelete() },
                            )
                        }
                    }
                },
            )
        },
        bottomBar = {
            DockedCallPlayerBar(
                state = playerState,
                onTogglePlay = onTogglePlay,
                onSeekTo = onSeekTo,
                onSkipBy = onSkipBy,
                onCycleSpeed = onCycleSpeed,
            )
        },
    ) { padding ->
        LazyColumn(
            state = listState,
            modifier = Modifier
                .fillMaxSize()
                .padding(padding),
            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            // Editorial Call Header (AI Topic + metadata pills)
            item(key = "header") {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    if (!recording.topic.isNullOrBlank()) {
                        Text(
                            text = recording.topic,
                            style = MaterialTheme.typography.headlineSmall.copy(textDirection = TextDirection.Content),
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        val dirLabel = when (recording.direction) {
                            Direction.INCOMING -> "Incoming"
                            Direction.OUTGOING -> "Outgoing"
                            Direction.UNKNOWN -> "Call"
                        }
                        Text(
                            text = "$dirLabel · $recordedAtText · ${RecordingsListBuilder.formatDurationFast(recording.durationMs)}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (recording.editedAt > 0L) {
                            Surface(
                                shape = RoundedCornerShape(999.dp),
                                color = MaterialTheme.colorScheme.secondaryContainer,
                            ) {
                                Text(
                                    text = "Edited",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                                )
                            }
                        }
                    }
                }
            }

            // Live Processing Card with always-visible Cancel
            if (isBusy) {
                item(key = "processing_card") {
                    DetailProcessingCard(
                        status = recording.aiStatus,
                        isActiveNow = isActiveNow,
                        detailLabel = if (isActiveNow) aiState.detailLabel else null,
                        progress = if (isActiveNow) aiState.progress else null,
                        waitingReason = waitingReason,
                        batteryPercent = aiState.batteryPercent,
                        onProcessNow = onProcessNow,
                        onCancel = onCancelAi,
                    )
                }
            } else if (recording.aiStatus == AiStatus.ERROR) {
                item(key = "error_card") {
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = MaterialTheme.colorScheme.errorContainer,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text(
                                text = "Processing failed",
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.onErrorContainer,
                            )
                            if (!recording.aiError.isNullOrBlank()) {
                                Text(
                                    text = recording.aiError,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onErrorContainer,
                                )
                            }
                            if (hasSttModel) {
                                FilledTonalButton(onClick = { onProcess(true) }) {
                                    Text("Try again")
                                }
                            }
                        }
                    }
                }
            } else if (!hasTranscript) {
                item(key = "not_transcribed") {
                    Surface(
                        shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(18.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Text("Not transcribed yet", style = MaterialTheme.typography.titleMedium)
                            Text(
                                text = if (hasSttModel) {
                                    "You can listen immediately with the player below, or transcribe & summarize this call on-device."
                                } else {
                                    "You can listen immediately below. Download or import a Speech-to-Text model in Settings to transcribe."
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            if (hasSttModel) {
                                Button(onClick = { onProcess(false) }) {
                                    Icon(
                                        painter = painterResource(R.drawable.ic_sparkle),
                                        contentDescription = null,
                                        modifier = Modifier.size(18.dp),
                                    )
                                    Spacer(Modifier.width(8.dp))
                                    Text(if (hasLlmModel) "Transcribe & Summarize" else "Transcribe call")
                                }
                            } else {
                                FilledTonalButton(onClick = onOpenSettings) {
                                    Text("Open AI model settings")
                                }
                            }
                        }
                    }
                }
            }

            // Summary & Key Points Card
            if (!recording.summary.isNullOrBlank() || recording.keyPoints.isNotEmpty()) {
                item(key = "summary_card") {
                    Surface(
                        shape = RoundedCornerShape(20.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(16.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    Icon(
                                        painter = painterResource(R.drawable.ic_sparkle),
                                        contentDescription = null,
                                        tint = MaterialTheme.colorScheme.primary,
                                        modifier = Modifier.size(16.dp),
                                    )
                                    Text(
                                        text = "Summary",
                                        style = MaterialTheme.typography.titleSmall,
                                        color = MaterialTheme.colorScheme.primary,
                                    )
                                }
                                TextButton(
                                    onClick = {
                                        val copy = buildString {
                                            if (!recording.summary.isNullOrBlank()) appendLine(recording.summary)
                                            for (p in recording.keyPoints) appendLine("• $p")
                                        }.trim()
                                        onCopyText("Summary", copy)
                                    },
                                    contentPadding = PaddingValues(horizontal = 8.dp),
                                ) {
                                    Text("Copy")
                                }
                            }
                            if (!recording.summary.isNullOrBlank()) {
                                Text(
                                    text = recording.summary,
                                    style = MaterialTheme.typography.bodyMedium.copy(textDirection = TextDirection.Content),
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            }
                            if (recording.keyPoints.isNotEmpty()) {
                                HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))
                                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                    for (point in recording.keyPoints) {
                                        val isRtl = isRtlText(point)
                                        CompositionLocalProvider(
                                            LocalLayoutDirection provides if (isRtl) LayoutDirection.Rtl else LayoutDirection.Ltr
                                        ) {
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalAlignment = Alignment.Top,
                                            ) {
                                                Text(
                                                    text = "•",
                                                    style = MaterialTheme.typography.bodyMedium,
                                                    color = MaterialTheme.colorScheme.primary,
                                                    fontWeight = FontWeight.Bold,
                                                )
                                                Text(
                                                    text = point,
                                                    style = MaterialTheme.typography.bodyMedium.copy(
                                                        textDirection = if (isRtl) TextDirection.Rtl else TextDirection.Ltr,
                                                    ),
                                                    modifier = Modifier.weight(1f),
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Transcript section header + "Me" voice enrollment tip
            if (hasTranscript) {
                item(key = "transcript_header") {
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Transcript",
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                            Text(
                                text = "Tap a word to jump · Hold a turn to edit",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        if (distinctSpeakers.size >= 2 && myVoiceSampleCount == 0 && recording.ownerSpeaker == null) {
                            Surface(
                                shape = RoundedCornerShape(14.dp),
                                color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.55f),
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text(
                                    text = "Tip: tap your speaker label and choose “This is me” so Recall labels you “You” automatically across calls.",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSecondaryContainer,
                                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                                )
                            }
                        }
                    }
                }
            }

            // Virtualized Transcript Turns
            if (turnGroups.isNotEmpty()) {
                val activePosMs = if (playerState.isCurrentRecording) playerState.positionMs.toLong() else -1L
                itemsIndexed(
                    items = turnGroups,
                    key = { idx, g -> "turn_${idx}_${g.startMs}" },
                ) { _, group ->
                    val speaker = group.speaker
                    val isOwner = speaker != null && speaker == recording.ownerSpeaker
                    val label = labelFor(speaker)
                    val isTurnActive = activePosMs >= group.startMs &&
                        (group.endMs <= group.startMs || activePosMs <= group.endMs)

                    SpeakerTurnBubble(
                        group = group,
                        speakerLabel = label,
                        isOwner = isOwner,
                        isActive = isTurnActive,
                        activePosMs = activePosMs,
                        highlightTerms = highlightTerms,
                        onTapSpeaker = { if (speaker != null) speakerDialogTarget = speaker },
                        onSeekMs = { ms -> onSeekTo(ms.toInt()) },
                        onLongPressTurn = { turnMenuTarget = group },
                    )
                }
            } else if (!recording.transcript.isNullOrBlank()) {
                item(key = "plain_transcript") {
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerLow,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = recording.transcript,
                            style = MaterialTheme.typography.bodyMedium.copy(textDirection = TextDirection.Content),
                            modifier = Modifier.fillMaxWidth().padding(16.dp),
                        )
                    }
                }
            }
        }
    }

    // Speaker action dialog: Mark as "Me", Rename, Merge with another speaker
    val targetSpeaker = speakerDialogTarget
    if (targetSpeaker != null) {
        val currentName = customNames[targetSpeaker].orEmpty()
        var nameInput by remember(targetSpeaker, currentName) { mutableStateOf(currentName) }
        val isOwner = recording.ownerSpeaker == targetSpeaker
        val otherSpeakers = distinctSpeakers.filter { it != targetSpeaker }

        AlertDialog(
            onDismissRequest = { speakerDialogTarget = null },
            title = { Text(labelFor(targetSpeaker)) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    if (isOwner) {
                        OutlinedButton(
                            onClick = {
                                onUnmarkSpeakerAsMe()
                                speakerDialogTarget = null
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text("That’s not me")
                        }
                    } else {
                        FilledTonalButton(
                            onClick = {
                                onMarkSpeakerAsMe(targetSpeaker)
                                speakerDialogTarget = null
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text("This is me (label as You)")
                        }
                    }

                    OutlinedTextField(
                        value = nameInput,
                        onValueChange = { nameInput = it },
                        label = { Text("Rename speaker (optional)") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )

                    if (otherSpeakers.isNotEmpty()) {
                        Text(
                            text = "Same person as…",
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            for (other in otherSpeakers) {
                                SuggestionChip(
                                    onClick = {
                                        onMergeSpeakers(targetSpeaker, other)
                                        speakerDialogTarget = null
                                    },
                                    label = { Text(labelFor(other)) },
                                )
                            }
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(
                    onClick = {
                        onRenameSpeaker(targetSpeaker, nameInput.trim().ifBlank { null })
                        speakerDialogTarget = null
                    },
                ) {
                    Text("Save name")
                }
            },
            dismissButton = {
                TextButton(onClick = { speakerDialogTarget = null }) { Text("Close") }
            },
        )
    }

    // Long-press Turn Action dialog (Edit, Split at word, Reassign speaker, Copy)
    val menuGroup = turnMenuTarget
    if (menuGroup != null) {
        val combinedText = menuGroup.segments.joinToString(" ") { it.text.trim() }.trim()
        val canSplit = TranscriptEditOps.wordsOf(combinedText).size >= 2

        AlertDialog(
            onDismissRequest = { turnMenuTarget = null },
            title = { Text("Edit turn") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    TextButton(
                        onClick = {
                            turnMenuTarget = null
                            editTurnTarget = menuGroup
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text("Edit text", modifier = Modifier.fillMaxWidth()) }

                    if (canSplit) {
                        TextButton(
                            onClick = {
                                turnMenuTarget = null
                                splitTurnTarget = menuGroup
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text("Split turn at a word…", modifier = Modifier.fillMaxWidth()) }
                    }

                    if (distinctSpeakers.size >= 2) {
                        TextButton(
                            onClick = {
                                turnMenuTarget = null
                                reassignTurnTarget = menuGroup
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) { Text("Someone else said this…", modifier = Modifier.fillMaxWidth()) }
                    }

                    TextButton(
                        onClick = {
                            turnMenuTarget = null
                            onCopyText("Turn", combinedText)
                        },
                        modifier = Modifier.fillMaxWidth(),
                    ) { Text("Copy text", modifier = Modifier.fillMaxWidth()) }
                }
            },
            confirmButton = {
                TextButton(onClick = { turnMenuTarget = null }) { Text("Cancel") }
            },
        )
    }

    // Edit Turn Text dialog
    val editGroup = editTurnTarget
    if (editGroup != null) {
        val initialText = editGroup.segments.joinToString(" ") { it.text.trim() }.trim()
        var draft by remember(editGroup) { mutableStateOf(initialText) }
        AlertDialog(
            onDismissRequest = { editTurnTarget = null },
            title = { Text("Edit transcript turn") },
            text = {
                OutlinedTextField(
                    value = draft,
                    onValueChange = { draft = it },
                    minLines = 3,
                    maxLines = 8,
                    textStyle = MaterialTheme.typography.bodyMedium.copy(textDirection = TextDirection.Content),
                    modifier = Modifier.fillMaxWidth(),
                )
            },
            confirmButton = {
                TextButton(
                    enabled = draft.trim().isNotEmpty(),
                    onClick = {
                        onEditTurnText(editGroup.segmentIndices, draft.trim())
                        editTurnTarget = null
                    },
                ) { Text("Save") }
            },
            dismissButton = {
                TextButton(onClick = { editTurnTarget = null }) { Text("Cancel") }
            },
        )
    }

    // Split Turn at Word bottom sheet (spacious, RTL-aware, live 2-speaker preview + audio preview)
    val splitGroup = splitTurnTarget
    if (splitGroup != null) {
        val combinedText = splitGroup.segments.joinToString(" ") { it.text.trim() }.trim()
        val words = remember(combinedText) { TranscriptEditOps.wordsOf(combinedText) }
        val initialBefore = splitGroup.speaker ?: 0
        val availableSpeakers = remember(distinctSpeakers, initialBefore) {
            val nextNew = (distinctSpeakers.maxOrNull() ?: initialBefore) + 1
            (distinctSpeakers + initialBefore + nextNew).distinct().sorted()
        }
        val initialAfter = distinctSpeakers.firstOrNull { it != initialBefore } ?: (initialBefore + 1)

        val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
        ModalBottomSheet(
            onDismissRequest = { splitTurnTarget = null },
            sheetState = sheetState,
            shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        ) {
            SplitTurnSheetContent(
                words = words,
                turnStartMs = splitGroup.startMs,
                turnEndMs = splitGroup.endMs,
                initialBeforeSpeaker = initialBefore,
                initialAfterSpeaker = initialAfter,
                availableSpeakers = availableSpeakers,
                labelFor = ::labelFor,
                onPreviewAudioMs = { ms -> onSeekTo(ms.toInt()) },
                onConfirmSplit = { splitWordIdx, beforeSpk, afterSpk ->
                    onSplitTurnAtWord(splitGroup.segmentIndices, splitWordIdx, beforeSpk, afterSpk)
                    splitTurnTarget = null
                },
                onDismiss = { splitTurnTarget = null },
            )
        }
    }

    // Reassign Speaker dialog
    val reassignGroup = reassignTurnTarget
    if (reassignGroup != null) {
        AlertDialog(
            onDismissRequest = { reassignTurnTarget = null },
            title = { Text("Who said this?") },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    for (spk in distinctSpeakers) {
                        TextButton(
                            onClick = {
                                onReassignTurnSpeaker(reassignGroup.segmentIndices, spk)
                                reassignTurnTarget = null
                            },
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                text = labelFor(spk),
                                modifier = Modifier.fillMaxWidth(),
                            )
                        }
                    }
                }
            },
            confirmButton = {
                TextButton(onClick = { reassignTurnTarget = null }) { Text("Cancel") }
            },
        )
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SplitTurnSheetContent(
    words: List<String>,
    turnStartMs: Long,
    turnEndMs: Long,
    initialBeforeSpeaker: Int,
    initialAfterSpeaker: Int,
    availableSpeakers: List<Int>,
    labelFor: (Int) -> String,
    onPreviewAudioMs: (Long) -> Unit,
    onConfirmSplit: (splitWordIndex: Int, beforeSpeaker: Int, afterSpeaker: Int) -> Unit,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
) {
    if (words.size < 2) return
    val isRtl = remember(words) { isRtlText(words.joinToString(" ")) }
    var splitIndex by remember(words) { mutableIntStateOf((words.size / 2).coerceIn(1, words.lastIndex)) }
    var beforeSpeaker by remember(initialBeforeSpeaker) { mutableIntStateOf(initialBeforeSpeaker) }
    var afterSpeaker by remember(initialAfterSpeaker) { mutableIntStateOf(initialAfterSpeaker) }
    var showBeforeMenu by remember { mutableStateOf(false) }
    var showAfterMenu by remember { mutableStateOf(false) }

    val splitTimeMs = remember(turnStartMs, turnEndMs, splitIndex, words.size) {
        val dur = (turnEndMs - turnStartMs).coerceAtLeast(0L)
        turnStartMs + (dur * splitIndex) / words.size
    }
    val part1Preview = remember(words, splitIndex) { words.subList(0, splitIndex).joinToString(" ") }
    val part2Preview = remember(words, splitIndex) { words.subList(splitIndex, words.size).joinToString(" ") }

    Column(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp)
            .padding(bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        // Header + Listen at split point
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(Modifier.weight(1f)) {
                Text("Split turn", style = MaterialTheme.typography.titleLarge)
                Text(
                    text = "Tap the word where ${labelFor(afterSpeaker)} starts speaking",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Spacer(Modifier.width(8.dp))
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = MaterialTheme.colorScheme.secondaryContainer,
                modifier = Modifier
                    .clip(RoundedCornerShape(999.dp))
                    .clickable { onPreviewAudioMs((splitTimeMs - 1_200L).coerceAtLeast(turnStartMs)) },
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_play),
                        contentDescription = "Listen at split",
                        tint = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.size(14.dp),
                    )
                    Text(
                        text = RecordingsListBuilder.formatDurationFast(splitTimeMs),
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                    )
                }
            }
        }

        // Scrollable, natural-reading-direction word picker showing BOTH halves color-coded
        Surface(
            shape = RoundedCornerShape(18.dp),
            color = MaterialTheme.colorScheme.surfaceContainer,
            modifier = Modifier
                .fillMaxWidth()
                .heightIn(max = 230.dp),
        ) {
            CompositionLocalProvider(
                LocalLayoutDirection provides if (isRtl) LayoutDirection.Rtl else LayoutDirection.Ltr
            ) {
                FlowRow(
                    modifier = Modifier
                        .fillMaxWidth()
                        .verticalScroll(rememberScrollState())
                        .padding(12.dp),
                    horizontalArrangement = Arrangement.spacedBy(5.dp),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    for (i in words.indices) {
                        val isSecondHalf = i >= splitIndex
                        val isSplitBoundary = i == splitIndex
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            if (isSplitBoundary) {
                                Box(
                                    modifier = Modifier
                                        .width(3.dp)
                                        .height(22.dp)
                                        .clip(RoundedCornerShape(999.dp))
                                        .background(MaterialTheme.colorScheme.tertiary),
                                )
                            }
                            Surface(
                                shape = RoundedCornerShape(10.dp),
                                color = when {
                                    isSplitBoundary -> MaterialTheme.colorScheme.tertiary
                                    isSecondHalf -> MaterialTheme.colorScheme.tertiaryContainer
                                    else -> MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f)
                                },
                                border = if (isSplitBoundary) {
                                    BorderStroke(1.5.dp, MaterialTheme.colorScheme.tertiary)
                                } else {
                                    null
                                },
                                modifier = Modifier
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable(enabled = i > 0) { splitIndex = i },
                            ) {
                                Text(
                                    text = words[i],
                                    style = MaterialTheme.typography.bodyMedium.copy(
                                        textDirection = if (isRtl) TextDirection.Rtl else TextDirection.Ltr,
                                    ),
                                    fontWeight = if (isSplitBoundary) FontWeight.SemiBold else FontWeight.Normal,
                                    color = when {
                                        isSplitBoundary -> MaterialTheme.colorScheme.onTertiary
                                        isSecondHalf -> MaterialTheme.colorScheme.onTertiaryContainer
                                        else -> MaterialTheme.colorScheme.onPrimaryContainer
                                    },
                                    modifier = Modifier.padding(horizontal = 9.dp, vertical = 5.dp),
                                )
                            }
                        }
                    }
                }
            }
        }

        // Live 2-bubble result preview with tappable speaker selectors + Swap button
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "Result preview",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.primary,
                )
                TextButton(
                    onClick = {
                        val tmp = beforeSpeaker
                        beforeSpeaker = afterSpeaker
                        afterSpeaker = tmp
                    },
                    contentPadding = PaddingValues(horizontal = 8.dp),
                ) {
                    Text("Swap speakers")
                }
            }

            // Part 1 preview card
            SplitPreviewBubble(
                speakerLabel = labelFor(beforeSpeaker),
                previewText = part1Preview,
                isRtl = isRtl,
                containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f),
                badgeBg = MaterialTheme.colorScheme.primary,
                badgeFg = MaterialTheme.colorScheme.onPrimary,
                availableSpeakers = availableSpeakers,
                labelFor = labelFor,
                menuExpanded = showBeforeMenu,
                onMenuExpandedChange = { showBeforeMenu = it },
                onSelectSpeaker = { beforeSpeaker = it },
            )

            // Part 2 preview card
            SplitPreviewBubble(
                speakerLabel = labelFor(afterSpeaker),
                previewText = part2Preview,
                isRtl = isRtl,
                containerColor = MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f),
                badgeBg = MaterialTheme.colorScheme.tertiary,
                badgeFg = MaterialTheme.colorScheme.onTertiary,
                availableSpeakers = availableSpeakers,
                labelFor = labelFor,
                menuExpanded = showAfterMenu,
                onMenuExpandedChange = { showAfterMenu = it },
                onSelectSpeaker = { afterSpeaker = it },
            )
        }

        // Bottom actions
        Row(
            modifier = Modifier.fillMaxWidth().padding(top = 2.dp),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            OutlinedButton(
                onClick = onDismiss,
                modifier = Modifier.weight(1f).height(46.dp),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Cancel")
            }
            Button(
                onClick = { onConfirmSplit(splitIndex, beforeSpeaker, afterSpeaker) },
                modifier = Modifier.weight(1.4f).height(46.dp),
                shape = RoundedCornerShape(14.dp),
            ) {
                Text("Split turn")
            }
        }
    }
}

@Composable
private fun SplitPreviewBubble(
    speakerLabel: String,
    previewText: String,
    isRtl: Boolean,
    containerColor: Color,
    badgeBg: Color,
    badgeFg: Color,
    availableSpeakers: List<Int>,
    labelFor: (Int) -> String,
    menuExpanded: Boolean,
    onMenuExpandedChange: (Boolean) -> Unit,
    onSelectSpeaker: (Int) -> Unit,
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = containerColor,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
            verticalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Box {
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = badgeBg,
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .clickable { onMenuExpandedChange(true) },
                ) {
                    Text(
                        text = "$speakerLabel ▾",
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = badgeFg,
                        modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                    )
                }
                DropdownMenu(
                    expanded = menuExpanded,
                    onDismissRequest = { onMenuExpandedChange(false) },
                ) {
                    for (spk in availableSpeakers) {
                        DropdownMenuItem(
                            text = { Text(labelFor(spk)) },
                            onClick = {
                                onMenuExpandedChange(false)
                                onSelectSpeaker(spk)
                            },
                        )
                    }
                }
            }
            Text(
                text = previewText,
                style = MaterialTheme.typography.bodySmall.copy(
                    textDirection = if (isRtl) TextDirection.Rtl else TextDirection.Ltr,
                ),
                color = MaterialTheme.colorScheme.onSurface,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.fillMaxWidth(),
            )
        }
    }
}

@Composable
private fun DetailProcessingCard(
    status: AiStatus,
    isActiveNow: Boolean,
    detailLabel: String?,
    progress: Float?,
    waitingReason: com.recall.ai.AiWaitReason?,
    batteryPercent: Int?,
    onProcessNow: () -> Unit,
    onCancel: () -> Unit,
) {
    val headline = when {
        waitingReason != null -> AiPowerConstraint.waitingHeadline(waitingReason)
        detailLabel != null -> detailLabel
        status == AiStatus.TRANSCRIBING -> "Transcribing on device…"
        status == AiStatus.SUMMARIZING -> "Summarizing on device…"
        status == AiStatus.INDEXING -> "Indexing for Smart Search…"
        else -> "Queued for on-device AI…"
    }

    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f),
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = headline,
                    style = MaterialTheme.typography.titleSmall,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                    modifier = Modifier.weight(1f),
                )
                if (progress != null && waitingReason == null) {
                    Text(
                        text = "${(progress * 100f).toInt().coerceIn(0, 100)}%",
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                    )
                }
            }

            if (waitingReason != null) {
                Text(
                    text = AiPowerConstraint.waitingHint(waitingReason, batteryPercent),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f),
                )
            } else {
                if (progress != null) {
                    LinearProgressIndicator(
                        progress = { progress.coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                        strokeCap = StrokeCap.Round,
                    )
                } else {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(6.dp),
                        strokeCap = StrokeCap.Round,
                    )
                }
            }

            // Stage pills: Transcribe -> Summarize -> Index
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                StagePill("Transcribe", active = status == AiStatus.TRANSCRIBING, done = status == AiStatus.SUMMARIZING || status == AiStatus.INDEXING)
                StagePill("Summarize", active = status == AiStatus.SUMMARIZING, done = status == AiStatus.INDEXING)
                StagePill("Index", active = status == AiStatus.INDEXING, done = false)
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                if (waitingReason != null || (!isActiveNow && status == AiStatus.QUEUED)) {
                    FilledTonalButton(onClick = onProcessNow) {
                        Text("Process now")
                    }
                    Spacer(Modifier.width(8.dp))
                }
                OutlinedButton(
                    onClick = onCancel,
                    colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
                ) {
                    Text("Cancel")
                }
            }
        }
    }
}

@Composable
private fun StagePill(label: String, active: Boolean, done: Boolean) {
    Surface(
        shape = RoundedCornerShape(999.dp),
        color = when {
            active -> MaterialTheme.colorScheme.primary
            done -> MaterialTheme.colorScheme.secondaryContainer
            else -> MaterialTheme.colorScheme.surface.copy(alpha = 0.6f)
        },
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            color = when {
                active -> MaterialTheme.colorScheme.onPrimary
                done -> MaterialTheme.colorScheme.onSecondaryContainer
                else -> MaterialTheme.colorScheme.onSurfaceVariant
            },
            modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
        )
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun SpeakerTurnBubble(
    group: SpeakerTurnGroup,
    speakerLabel: String,
    isOwner: Boolean,
    isActive: Boolean,
    activePosMs: Long,
    highlightTerms: List<String>,
    onTapSpeaker: () -> Unit,
    onSeekMs: (Long) -> Unit,
    onLongPressTurn: () -> Unit,
) {
    val containerColor = when {
        isActive -> MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f)
        isOwner -> MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.32f)
        else -> MaterialTheme.colorScheme.surfaceContainerLow
    }
    val badgeBg = when {
        isOwner -> MaterialTheme.colorScheme.primary
        (group.speaker ?: 0) % 2 == 0 -> MaterialTheme.colorScheme.secondaryContainer
        else -> MaterialTheme.colorScheme.tertiaryContainer
    }
    val badgeFg = when {
        isOwner -> MaterialTheme.colorScheme.onPrimary
        (group.speaker ?: 0) % 2 == 0 -> MaterialTheme.colorScheme.onSecondaryContainer
        else -> MaterialTheme.colorScheme.onTertiaryContainer
    }

    Surface(
        shape = RoundedCornerShape(18.dp),
        color = containerColor,
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(18.dp))
            .combinedClickable(
                onClick = { onSeekMs(group.startMs) },
                onLongClick = onLongPressTurn,
            ),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 11.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = badgeBg,
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .clickable(enabled = group.speaker != null, onClick = onTapSpeaker),
                    ) {
                        Text(
                            text = speakerLabel,
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = badgeFg,
                            modifier = Modifier.padding(horizontal = 9.dp, vertical = 3.dp),
                        )
                    }
                    if (group.overlapSpeakers.isNotEmpty()) {
                        val overlapStr = group.overlapSpeakers.joinToString(", ") { "Speaker ${it + 1}" }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerHighest,
                        ) {
                            Text(
                                text = "+ $overlapStr",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                            )
                        }
                    }
                }
                Text(
                    text = RecordingsListBuilder.formatDurationFast(group.startMs),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            for (seg in group.segments) {
                val segActive = activePosMs >= seg.startMs &&
                    (seg.endMs <= seg.startMs || activePosMs <= seg.endMs)
                WordSeekableTranscriptText(
                    segment = seg,
                    activePosMs = if (segActive) activePosMs else -1L,
                    highlightTerms = highlightTerms,
                    activeWordBg = MaterialTheme.colorScheme.primary.copy(alpha = 0.24f),
                    searchMatchBg = MaterialTheme.colorScheme.tertiaryContainer,
                    onSeekMs = onSeekMs,
                    onLongPress = onLongPressTurn,
                    modifier = Modifier.fillMaxWidth(),
                )
            }
        }
    }
}

@Composable
private fun WordSeekableTranscriptText(
    segment: TranscriptSegment,
    activePosMs: Long,
    highlightTerms: List<String>,
    activeWordBg: Color,
    searchMatchBg: Color,
    onSeekMs: (Long) -> Unit,
    onLongPress: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var layoutResult by remember(segment.text) { mutableStateOf<TextLayoutResult?>(null) }

    val activeRange = remember(segment.text, segment.startMs, segment.endMs, activePosMs) {
        if (activePosMs >= segment.startMs && segment.endMs > segment.startMs && activePosMs <= segment.endMs) {
            val frac = ((activePosMs - segment.startMs).toDouble() / (segment.endMs - segment.startMs).toDouble())
                .coerceIn(0.0, 0.999)
            val estChar = (segment.text.length * frac).toInt().coerceIn(0, (segment.text.length - 1).coerceAtLeast(0))
            val target = WordSeekEstimator.estimateForCharOffset(segment.text, estChar, segment.startMs, segment.endMs)
            target.wordStartChar until target.wordEndChar
        } else {
            null
        }
    }

    val annotated = remember(segment.text, activeRange, highlightTerms, activeWordBg, searchMatchBg) {
        buildAnnotatedString {
            append(segment.text)
            if (highlightTerms.isNotEmpty()) {
                val lower = segment.text.lowercase()
                for (term in highlightTerms) {
                    val tLower = term.lowercase()
                    var idx = lower.indexOf(tLower)
                    while (idx >= 0) {
                        addStyle(
                            style = SpanStyle(background = searchMatchBg, fontWeight = FontWeight.SemiBold),
                            start = idx,
                            end = (idx + tLower.length).coerceAtMost(segment.text.length),
                        )
                        idx = lower.indexOf(tLower, idx + tLower.length)
                    }
                }
            }
            if (activeRange != null && activeRange.first in segment.text.indices && activeRange.last < segment.text.length) {
                addStyle(
                    style = SpanStyle(background = activeWordBg, fontWeight = FontWeight.SemiBold),
                    start = activeRange.first,
                    end = activeRange.last + 1,
                )
            }
        }
    }

    Text(
        text = annotated,
        style = MaterialTheme.typography.bodyMedium.copy(textDirection = TextDirection.Content),
        color = MaterialTheme.colorScheme.onSurface,
        onTextLayout = { layoutResult = it },
        modifier = modifier.pointerInput(segment.text, segment.startMs, segment.endMs) {
            detectTapGestures(
                onTap = { offset ->
                    val layout = layoutResult
                    if (layout != null && segment.text.isNotEmpty()) {
                        val charOffset = layout.getOffsetForPosition(offset)
                        val target = WordSeekEstimator.estimateForCharOffset(
                            text = segment.text,
                            charOffset = charOffset,
                            startMs = segment.startMs,
                            endMs = segment.endMs,
                        )
                        onSeekMs(target.seekMs)
                    } else {
                        onSeekMs(segment.startMs)
                    }
                },
                onLongPress = { onLongPress() },
            )
        },
    )
}

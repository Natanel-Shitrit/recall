package com.recall.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.net.Uri
import android.widget.Toast
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.TextLayoutResult
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.recall.R
import com.recall.ai.AiPowerConstraint
import com.recall.ai.AudioWavDecoder
import com.recall.ai.MatchReason
import com.recall.ai.ProcessingState
import com.recall.ai.SearchHit
import com.recall.ai.WordSeekEstimator
import com.recall.data.AiStatus
import com.recall.data.Recording
import com.recall.data.TranscriptSegment
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AiNotesSheet(
    recording: Recording,
    hasSttModel: Boolean,
    aiState: ProcessingState,
    player: PlayerController,
    onProcess: (Recording, Boolean, Boolean) -> Unit,
    onProcessNow: (Recording) -> Unit,
    onCancelQueue: () -> Unit,
    onOpenSettings: () -> Unit,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var processedPreviewUri by remember(recording.id, recording.lastModified) { mutableStateOf<Uri?>(null) }
    var preparingProcessedPreview by remember(recording.id, recording.lastModified) { mutableStateOf(false) }
    val isCurrentInPlayer = player.currentId == recording.id
    val isListeningProcessed = isCurrentInPlayer && player.playingProcessed && processedPreviewUri != null

    fun ensureProcessedAndPlay(seekMs: Int? = null) {
        val cached = processedPreviewUri
        if (cached != null) {
            if (seekMs != null) {
                player.playFrom(context, recording.id, cached, seekMs, isProcessed = true)
            } else {
                player.switchSource(context, recording.id, cached, isProcessed = true)
            }
            return
        }
        if (preparingProcessedPreview) return
        preparingProcessedPreview = true
        scope.launch {
            val wavFile = runCatching {
                withContext(Dispatchers.IO) {
                    AudioWavDecoder.getOrCreateConditionedPreviewWav(
                        context = context,
                        recordingId = recording.id,
                        sourceUri = recording.contentUri,
                        sourceLastModified = recording.lastModified,
                    )
                }
            }.getOrNull()
            preparingProcessedPreview = false
            if (wavFile != null) {
                val uri = Uri.fromFile(wavFile)
                processedPreviewUri = uri
                if (seekMs != null) {
                    player.playFrom(context, recording.id, uri, seekMs, isProcessed = true)
                } else {
                    player.switchSource(context, recording.id, uri, isProcessed = true)
                }
            } else {
                Toast.makeText(context, "Could not prepare DSP audio preview", Toast.LENGTH_SHORT).show()
            }
        }
    }
    val isBusy = recording.aiStatus in setOf(
        AiStatus.QUEUED,
        AiStatus.TRANSCRIBING,
        AiStatus.SUMMARIZING,
        AiStatus.INDEXING,
    )
    val sheetWaitReason = if (recording.aiStatus == AiStatus.QUEUED && aiState.isWaitingOnPower) {
        aiState.waitingReason
    } else {
        null
    }

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
                .padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // Hero Header
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primaryContainer),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_sparkle),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(22.dp),
                    )
                }
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        text = recording.title,
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    val statusMeta = buildList {
                        add(
                            sheetWaitReason?.let { AiPowerConstraint.waitingHeadline(it) }
                                ?: aiStatusLabel(recording.aiStatus)
                        )
                        recording.language?.takeIf { it.isNotBlank() }?.let { add(it.uppercase()) }
                        if (recording.durationMs > 0L) {
                            add(RecordingsListBuilder.formatDurationFast(recording.durationMs))
                        }
                    }.joinToString(" · ")
                    Text(
                        text = statusMeta,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (recording.hasAiNotes) {
                    TextButton(
                        onClick = {
                            val copied = buildCopyableNotesText(recording)
                            context.getSystemService(ClipboardManager::class.java)
                                .setPrimaryClip(ClipData.newPlainText("Call AI Notes", copied))
                            Toast.makeText(context, "AI notes copied", Toast.LENGTH_SHORT).show()
                        },
                    ) { Text("Copy") }
                }
            }

            if (isBusy) {
                val isActiveHere = aiState.activeRecordingId == recording.id
                val waitReason = if (recording.aiStatus == AiStatus.QUEUED && aiState.isWaitingOnPower) {
                    aiState.waitingReason
                } else {
                    null
                }
                val progress = if (isActiveHere) aiState.progress else null
                val detail = if (isActiveHere) aiState.detailLabel else null
                val pct = progress?.let { "${(it.coerceIn(0f, 1f) * 100f).toInt()}%" }

                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = if (waitReason != null) {
                        MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f)
                    } else {
                        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f)
                    },
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Column(
                                modifier = Modifier.weight(1f),
                                verticalArrangement = Arrangement.spacedBy(2.dp),
                            ) {
                                Text(
                                    text = waitReason?.let { AiPowerConstraint.waitingHeadline(it) }
                                        ?: aiStatusLabel(recording.aiStatus),
                                    style = MaterialTheme.typography.labelLarge,
                                    fontWeight = FontWeight.SemiBold,
                                    color = if (waitReason != null) {
                                        MaterialTheme.colorScheme.onTertiaryContainer
                                    } else {
                                        MaterialTheme.colorScheme.primary
                                    },
                                )
                                if (waitReason != null) {
                                    Text(
                                        text = AiPowerConstraint.waitingHint(waitReason, aiState.batteryPercent),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.85f),
                                    )
                                } else if (!detail.isNullOrBlank()) {
                                    Text(
                                        text = detail,
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f),
                                    )
                                }
                            }
                            if (waitReason == null && pct != null) {
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.primary,
                                ) {
                                    Text(
                                        text = pct,
                                        style = MaterialTheme.typography.labelSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        color = MaterialTheme.colorScheme.onPrimary,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                    )
                                }
                            }
                        }

                        if (waitReason != null) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                FilledTonalButton(
                                    onClick = { onProcessNow(recording) },
                                    colors = ButtonDefaults.filledTonalButtonColors(
                                        containerColor = MaterialTheme.colorScheme.tertiary,
                                        contentColor = MaterialTheme.colorScheme.onTertiary,
                                    ),
                                ) {
                                    Text("Process now")
                                }
                                TextButton(onClick = onCancelQueue) {
                                    Text("Cancel")
                                }
                            }
                        } else if (progress != null) {
                            val animated by animateFloatAsState(
                                targetValue = progress.coerceIn(0.02f, 1f),
                                label = "ai-sheet-progress",
                            )
                            LinearProgressIndicator(
                                progress = { animated },
                                strokeCap = StrokeCap.Round,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp),
                            )
                        } else {
                            LinearProgressIndicator(
                                strokeCap = StrokeCap.Round,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(6.dp),
                            )
                        }

                        // Compact 3-stage pipeline indicator
                        val activeStep = when (recording.aiStatus) {
                            AiStatus.TRANSCRIBING -> 0
                            AiStatus.SUMMARIZING -> 1
                            AiStatus.INDEXING -> 2
                            else -> -1
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            val stages = listOf("Transcribe", "Summarize", "Index")
                            stages.forEachIndexed { idx, label ->
                                val completed = activeStep > idx
                                val current = activeStep == idx
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = when {
                                        current -> MaterialTheme.colorScheme.primary
                                        completed -> MaterialTheme.colorScheme.primary.copy(alpha = 0.22f)
                                        else -> MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.65f)
                                    },
                                    modifier = Modifier.weight(1f),
                                ) {
                                    Box(
                                        contentAlignment = Alignment.Center,
                                        modifier = Modifier.padding(vertical = 4.dp),
                                    ) {
                                        Text(
                                            text = if (completed) "✓ $label" else label,
                                            style = MaterialTheme.typography.labelSmall,
                                            fontWeight = if (current) FontWeight.SemiBold else FontWeight.Normal,
                                            color = when {
                                                current -> MaterialTheme.colorScheme.onPrimary
                                                completed -> MaterialTheme.colorScheme.primary
                                                else -> MaterialTheme.colorScheme.onSurfaceVariant
                                            },
                                            maxLines = 1,
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if (recording.aiStatus == AiStatus.ERROR && !recording.aiError.isNullOrBlank()) {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.errorContainer,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text(
                        text = recording.aiError,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.padding(14.dp),
                    )
                }
            }

            // Summary + Key Points Card
            val summary = recording.summary?.takeIf { it.isNotBlank() }
            if (summary != null || recording.keyPoints.isNotEmpty()) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(16.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Text(
                            text = "Summary",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        if (summary != null) {
                            Text(
                                text = summary,
                                style = MaterialTheme.typography.bodyMedium.copy(
                                    textDirection = TextDirection.Content,
                                ),
                                color = MaterialTheme.colorScheme.onSurface,
                                modifier = Modifier.fillMaxWidth(),
                            )
                        }
                        if (recording.keyPoints.isNotEmpty()) {
                            Spacer(Modifier.height(2.dp))
                            Text(
                                text = "Key points",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                for (point in recording.keyPoints) {
                                    Surface(
                                        shape = RoundedCornerShape(12.dp),
                                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                                        modifier = Modifier.fillMaxWidth(),
                                    ) {
                                        Text(
                                            text = "• $point",
                                            style = MaterialTheme.typography.bodySmall.copy(
                                                textDirection = TextDirection.Content,
                                            ),
                                            color = MaterialTheme.colorScheme.onSurface,
                                            modifier = Modifier
                                                .fillMaxWidth()
                                                .padding(horizontal = 12.dp, vertical = 8.dp),
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Interactive Tap-to-Seek Transcript
            if (recording.segments.isNotEmpty() || !recording.transcript.isNullOrBlank()) {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "Transcript",
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        if (recording.segments.isNotEmpty()) {
                            Text(
                                text = "Tap any word to jump audio",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    // A/B audio preview strip: lets you listen to Original vs DSP-conditioned AI input
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        FilterChip(
                            selected = !isListeningProcessed,
                            onClick = {
                                player.switchSource(context, recording.id, recording.contentUri, isProcessed = false)
                            },
                            label = { Text("Original audio") },
                        )
                        FilterChip(
                            selected = isListeningProcessed,
                            enabled = !preparingProcessedPreview,
                            onClick = { ensureProcessedAndPlay() },
                            label = {
                                Text(if (preparingProcessedPreview) "Preparing DSP…" else "AI-processed audio")
                            },
                        )
                        Spacer(Modifier.weight(1f))
                        if (isCurrentInPlayer && player.isPlaying) {
                            TextButton(onClick = { player.pause() }) { Text("Pause") }
                        }
                    }

                    if (recording.segments.isNotEmpty()) {
                        val activePosMs = if (player.currentId == recording.id) player.positionMs.toLong() else -1L
                        val hasSpeakers = recording.segments.any { it.speaker != null }
                        val seekAudio: (Long) -> Unit = { targetMs ->
                            val safeMs = targetMs.toInt().coerceAtLeast(0)
                            if (isListeningProcessed) {
                                ensureProcessedAndPlay(seekMs = safeMs)
                            } else {
                                player.playFrom(
                                    context = context,
                                    id = recording.id,
                                    uri = recording.contentUri,
                                    seekMs = safeMs,
                                    isProcessed = false,
                                )
                            }
                        }

                        if (hasSpeakers) {
                            val speakerGroups = remember(recording.segments) {
                                groupConsecutiveSpeakerSegments(recording.segments)
                            }
                            Column(
                                modifier = Modifier.fillMaxWidth(),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                for (group in speakerGroups) {
                                    SpeakerTurnBubble(
                                        group = group,
                                        activePosMs = activePosMs,
                                        onSeekMs = seekAudio,
                                    )
                                }
                            }
                        } else {
                            for (seg in recording.segments) {
                                val isActive = activePosMs >= seg.startMs &&
                                    (seg.endMs <= seg.startMs || activePosMs <= seg.endMs)
                                TranscriptSegmentRow(
                                    segment = seg,
                                    isActive = isActive,
                                    activePosMs = if (isActive) activePosMs else -1L,
                                    onSeekMs = seekAudio,
                                )
                            }
                        }
                    } else {
                        Surface(
                            shape = RoundedCornerShape(18.dp),
                            color = MaterialTheme.colorScheme.surfaceContainerLow,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                text = recording.transcript.orEmpty(),
                                style = MaterialTheme.typography.bodyMedium.copy(
                                    textDirection = TextDirection.Content,
                                ),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(14.dp),
                            )
                        }
                    }
                }
            } else if (!isBusy) {
                Surface(
                    shape = RoundedCornerShape(20.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLow,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Text(
                            text = if (hasSttModel) "Ready to transcribe offline" else "No AI model imported yet",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = if (hasSttModel) {
                                "Run local speech-to-text and summarization strictly on this device with zero internet access."
                            } else {
                                "Import a Whisper GGML model (such as ivrit.ai for Hebrew) or a sherpa-onnx folder in Settings to unlock offline AI notes and Smart Search."
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (hasSttModel) {
                            Row(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                FilledTonalButton(onClick = { onProcess(recording, false, false) }) {
                                    Text("Transcribe & Summarize")
                                }
                                OutlinedButton(onClick = { onProcess(recording, false, true) }) {
                                    Text("Raw (no DSP)")
                                }
                            }
                        } else {
                            FilledTonalButton(onClick = {
                                onDismiss()
                                onOpenSettings()
                            }) {
                                Text("Open AI Settings")
                            }
                        }
                    }
                }
            }

            // Re-run buttons when already processed (with DSP vs Raw without post-processing)
            if (recording.hasAiNotes && hasSttModel && !isBusy) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                ) {
                    OutlinedButton(onClick = { onProcess(recording, true, true) }) {
                        Text("Re-process raw")
                    }
                    OutlinedButton(onClick = { onProcess(recording, true, false) }) {
                        Text("Re-process")
                    }
                }
            }
        }
    }
}

private data class SpeakerTurnGroup(
    val speaker: Int,
    val segments: List<TranscriptSegment>,
) {
    val startMs: Long get() = segments.first().startMs
    val endMs: Long get() = segments.last().endMs
}

private fun groupConsecutiveSpeakerSegments(segments: List<TranscriptSegment>): List<SpeakerTurnGroup> {
    val groups = ArrayList<SpeakerTurnGroup>()
    for (seg in segments) {
        val sp = seg.speaker ?: 0
        val last = groups.lastOrNull()
        if (last != null && last.speaker == sp) {
            groups[groups.lastIndex] = last.copy(segments = last.segments + seg)
        } else {
            groups += SpeakerTurnGroup(speaker = sp, segments = listOf(seg))
        }
    }
    return groups
}

@Composable
private fun SpeakerTurnBubble(
    group: SpeakerTurnGroup,
    activePosMs: Long,
    onSeekMs: (Long) -> Unit,
) {
    val isRightAligned = group.speaker % 2 == 1
    val isTurnActive = activePosMs >= group.startMs &&
        (group.endMs <= group.startMs || activePosMs <= group.endMs)

    val containerColor = when (group.speaker % 3) {
        0 -> MaterialTheme.colorScheme.primaryContainer.copy(alpha = if (isTurnActive) 0.85f else 0.42f)
        1 -> MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = if (isTurnActive) 0.88f else 0.48f)
        else -> MaterialTheme.colorScheme.secondaryContainer.copy(alpha = if (isTurnActive) 0.85f else 0.45f)
    }
    val badgeBg = when (group.speaker % 3) {
        0 -> if (isTurnActive) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.primary.copy(alpha = 0.16f)
        1 -> if (isTurnActive) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.tertiary.copy(alpha = 0.16f)
        else -> if (isTurnActive) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.secondary.copy(alpha = 0.16f)
    }
    val badgeFg = when (group.speaker % 3) {
        0 -> if (isTurnActive) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.primary
        1 -> if (isTurnActive) MaterialTheme.colorScheme.onTertiary else MaterialTheme.colorScheme.tertiary
        else -> if (isTurnActive) MaterialTheme.colorScheme.onSecondary else MaterialTheme.colorScheme.secondary
    }
    val wordHighlightBg = when (group.speaker % 3) {
        0 -> MaterialTheme.colorScheme.primary.copy(alpha = 0.24f)
        1 -> MaterialTheme.colorScheme.tertiary.copy(alpha = 0.24f)
        else -> MaterialTheme.colorScheme.secondary.copy(alpha = 0.24f)
    }
    val bubbleShape = if (isRightAligned) {
        RoundedCornerShape(topStart = 18.dp, topEnd = 18.dp, bottomStart = 18.dp, bottomEnd = 6.dp)
    } else {
        RoundedCornerShape(topStart = 18.dp, topEnd = 18.dp, bottomEnd = 18.dp, bottomStart = 6.dp)
    }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(
                start = if (isRightAligned) 24.dp else 0.dp,
                end = if (isRightAligned) 0.dp else 24.dp,
            ),
        contentAlignment = if (isRightAligned) Alignment.CenterEnd else Alignment.CenterStart,
    ) {
        Surface(
            shape = bubbleShape,
            color = containerColor,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 13.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                // Header pill: Speaker N · MM:SS + optional overlap badge (tap to jump to turn start)
                val overlapIds = remember(group.segments) {
                    group.segments
                        .flatMap { it.overlapSpeakers }
                        .filter { it != group.speaker }
                        .distinct()
                        .sorted()
                }
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.clickable { onSeekMs(group.startMs) },
                ) {
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = badgeBg,
                    ) {
                        Text(
                            text = "Speaker ${group.speaker + 1}",
                            style = MaterialTheme.typography.labelSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = badgeFg,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                        )
                    }
                    if (overlapIds.isNotEmpty()) {
                        val overlapText = overlapIds.joinToString(", ") { "Speaker ${it + 1}" }
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.secondaryContainer.copy(alpha = 0.85f),
                        ) {
                            Text(
                                text = "+ $overlapText talking over",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                                modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                            )
                        }
                    }
                    Text(
                        text = RecordingsListBuilder.formatDurationFast(group.startMs),
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                // Sentences inside this turn — every word is tappable for fine-grained audio seeking.
                val showSubTimestamps = group.segments.size > 1
                for (seg in group.segments) {
                    val segActive = activePosMs >= seg.startMs &&
                        (seg.endMs <= seg.startMs || activePosMs <= seg.endMs)
                    val rowBg = if (segActive && showSubTimestamps) {
                        MaterialTheme.colorScheme.surface.copy(alpha = 0.50f)
                    } else {
                        Color.Transparent
                    }
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clip(RoundedCornerShape(10.dp))
                            .background(rowBg)
                            .padding(
                                horizontal = if (showSubTimestamps) 4.dp else 0.dp,
                                vertical = if (showSubTimestamps) 2.dp else 0.dp,
                            ),
                        verticalAlignment = Alignment.Top,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        if (showSubTimestamps) {
                            Text(
                                text = RecordingsListBuilder.formatDurationFast(seg.startMs),
                                style = MaterialTheme.typography.labelSmall,
                                color = if (segActive) {
                                    MaterialTheme.colorScheme.primary
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.75f)
                                },
                                modifier = Modifier
                                    .clickable { onSeekMs(seg.startMs) }
                                    .padding(top = 3.dp),
                            )
                        }
                        WordSeekableText(
                            segment = seg,
                            activePosMs = if (segActive) activePosMs else -1L,
                            highlightColor = wordHighlightBg,
                            onSeekMs = onSeekMs,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun WordSeekableText(
    segment: TranscriptSegment,
    activePosMs: Long,
    highlightColor: Color,
    onSeekMs: (Long) -> Unit,
    modifier: Modifier = Modifier,
) {
    var layoutResult by remember(segment.text) { mutableStateOf<TextLayoutResult?>(null) }
    var tappedRange by remember(segment.text) { mutableStateOf<IntRange?>(null) }

    // Highlight either the currently playing estimated word or the last tapped word.
    val activeRange = remember(segment.text, segment.startMs, segment.endMs, activePosMs, tappedRange) {
        if (activePosMs >= segment.startMs && segment.endMs > segment.startMs && activePosMs <= segment.endMs) {
            val frac = ((activePosMs - segment.startMs).toDouble() / (segment.endMs - segment.startMs).toDouble())
                .coerceIn(0.0, 0.999)
            val estChar = (segment.text.length * frac).toInt().coerceIn(0, (segment.text.length - 1).coerceAtLeast(0))
            val target = WordSeekEstimator.estimateForCharOffset(segment.text, estChar, segment.startMs, segment.endMs)
            target.wordStartChar until target.wordEndChar
        } else {
            tappedRange
        }
    }

    val annotated = remember(segment.text, activeRange, highlightColor) {
        buildAnnotatedString {
            append(segment.text)
            if (activeRange != null && activeRange.first in segment.text.indices && activeRange.last < segment.text.length) {
                addStyle(
                    style = SpanStyle(
                        background = highlightColor,
                        fontWeight = FontWeight.SemiBold,
                    ),
                    start = activeRange.first,
                    end = activeRange.last + 1,
                )
            }
        }
    }

    Text(
        text = annotated,
        style = MaterialTheme.typography.bodyMedium.copy(
            textDirection = TextDirection.Content,
        ),
        color = MaterialTheme.colorScheme.onSurface,
        onTextLayout = { layoutResult = it },
        modifier = modifier.pointerInput(segment.text, segment.startMs, segment.endMs) {
            detectTapGestures { offset ->
                val layout = layoutResult
                if (layout != null && segment.text.isNotEmpty()) {
                    val charOffset = layout.getOffsetForPosition(offset)
                    val target = WordSeekEstimator.estimateForCharOffset(
                        text = segment.text,
                        charOffset = charOffset,
                        startMs = segment.startMs,
                        endMs = segment.endMs,
                    )
                    tappedRange = target.wordStartChar until target.wordEndChar
                    onSeekMs(target.seekMs)
                } else {
                    onSeekMs(segment.startMs)
                }
            }
        },
    )
}

@Composable
private fun TranscriptSegmentRow(
    segment: TranscriptSegment,
    isActive: Boolean,
    activePosMs: Long,
    onSeekMs: (Long) -> Unit,
) {
    Surface(
        shape = RoundedCornerShape(14.dp),
        color = if (isActive) {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.65f)
        } else {
            MaterialTheme.colorScheme.surfaceContainerLow
        },
        modifier = Modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.Top,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = if (isActive) {
                    MaterialTheme.colorScheme.primary
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHighest
                },
                modifier = Modifier.clickable { onSeekMs(segment.startMs) },
            ) {
                Text(
                    text = RecordingsListBuilder.formatDurationFast(segment.startMs),
                    style = MaterialTheme.typography.labelSmall,
                    color = if (isActive) {
                        MaterialTheme.colorScheme.onPrimary
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    },
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                )
            }
            WordSeekableText(
                segment = segment,
                activePosMs = activePosMs,
                highlightColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.22f),
                onSeekMs = onSeekMs,
                modifier = Modifier.weight(1f),
            )
        }
    }
}

@Composable
fun SmartSearchHitCard(
    hit: SearchHit,
    onOpenNotes: (Recording) -> Unit,
    onPlayFrom: (Recording, Long) -> Unit,
    modifier: Modifier = Modifier,
) {
    val rec = hit.recording
    val reasonLabel = when (hit.reason) {
        MatchReason.CALLER -> "Caller"
        MatchReason.SUMMARY -> "Summary"
        MatchReason.TRANSCRIPT -> "Transcript"
        MatchReason.SEMANTIC -> "Semantic match"
    }

    Surface(
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 5.dp)
            .clickable { onOpenNotes(rec) },
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Text(
                    text = rec.title,
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.weight(1f),
                )
                Spacer(Modifier.width(8.dp))
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                ) {
                    Text(
                        text = reasonLabel,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                    )
                }
            }

            hit.snippet?.takeIf { it.isNotBlank() }?.let { snippet ->
                Text(
                    text = snippet,
                    style = MaterialTheme.typography.bodySmall.copy(
                        textDirection = TextDirection.Content,
                    ),
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 3,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.fillMaxWidth(),
                )
            }

            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                val jumpMs = hit.matchedTimestampMs
                if (jumpMs != null) {
                    FilledTonalButton(
                        onClick = { onPlayFrom(rec, jumpMs) },
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_play),
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Play ${RecordingsListBuilder.formatDurationFast(jumpMs)}")
                    }
                } else {
                    FilledTonalButton(onClick = { onPlayFrom(rec, 0L) }) {
                        Icon(
                            painter = painterResource(R.drawable.ic_play),
                            contentDescription = null,
                            modifier = Modifier.size(16.dp),
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Play")
                    }
                }
                TextButton(onClick = { onOpenNotes(rec) }) {
                    Text("Open AI Notes")
                }
            }
        }
    }
}

fun aiStatusLabel(status: AiStatus): String = when (status) {
    AiStatus.NONE -> "Not processed"
    AiStatus.QUEUED -> "Queued for AI…"
    AiStatus.TRANSCRIBING -> "Transcribing…"
    AiStatus.SUMMARIZING -> "Summarizing…"
    AiStatus.INDEXING -> "Indexing…"
    AiStatus.DONE -> "AI Notes ready"
    AiStatus.ERROR -> "AI processing failed"
}

private fun buildCopyableNotesText(rec: Recording): String = buildString {
    appendLine(rec.title)
    rec.summary?.takeIf { it.isNotBlank() }?.let {
        appendLine()
        appendLine("Summary:")
        appendLine(it)
    }
    if (rec.keyPoints.isNotEmpty()) {
        appendLine()
        appendLine("Key points:")
        for (p in rec.keyPoints) appendLine("- $p")
    }
    if (rec.segments.any { it.speaker != null }) {
        appendLine()
        appendLine("Transcript:")
        for (seg in rec.segments) {
            val ts = RecordingsListBuilder.formatDurationFast(seg.startMs)
            val sp = seg.speaker?.let { "Speaker ${it + 1}" } ?: "Speaker"
            appendLine("[$ts] $sp: ${seg.text}")
        }
    } else {
        rec.transcript?.takeIf { it.isNotBlank() }?.let {
            appendLine()
            appendLine("Transcript:")
            appendLine(it)
        }
    }
}.trim()

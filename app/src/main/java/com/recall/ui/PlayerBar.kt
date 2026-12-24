package com.recall.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.recall.R
import com.recall.data.Recording

/**
 * Snapshot of player state for a specific recording so [DockedCallPlayerBar] is pure and
 * testable in JVM Compose screenshot tests without instantiating `MediaPlayer`.
 */
data class PlayerBarUiState(
    val isCurrentRecording: Boolean,
    val isPlaying: Boolean,
    val isPreparing: Boolean,
    val positionMs: Int,
    val durationMs: Int,
    val speed: Float,
    val errorMessage: String? = null,
) {
    val speedLabel: String
        get() = when (speed) {
            1f -> "1x"
            1.25f -> "1.25x"
            1.5f -> "1.5x"
            2f -> "2x"
            else -> "${speed}x"
        }

    companion object {
        fun from(player: PlayerController, recording: Recording): PlayerBarUiState {
            val isCurrent = player.currentId == recording.id
            val effectiveDuration = if (isCurrent && player.durationMs > 0) {
                player.durationMs
            } else {
                recording.durationMs.toInt().coerceAtLeast(0)
            }
            return PlayerBarUiState(
                isCurrentRecording = isCurrent,
                isPlaying = isCurrent && player.isPlaying,
                isPreparing = isCurrent && player.isPreparing,
                positionMs = if (isCurrent) player.positionMs else 0,
                durationMs = effectiveDuration,
                speed = player.playbackSpeed,
                errorMessage = if (isCurrent) player.errorMessage else null,
            )
        }
    }
}

/**
 * Persistent bottom audio player bar for [CallDetailScreen]. Works immediately on any call,
 * whether or not it has been transcribed yet.
 */
@Composable
fun DockedCallPlayerBar(
    state: PlayerBarUiState,
    onTogglePlay: () -> Unit,
    onSeekTo: (Int) -> Unit,
    onSkipBy: (Int) -> Unit,
    onCycleSpeed: () -> Unit,
    modifier: Modifier = Modifier,
) {
    var dragging by remember { mutableStateOf(false) }
    var dragPos by remember { mutableFloatStateOf(0f) }

    val duration = state.durationMs.coerceAtLeast(1)
    val displayPos = if (dragging) dragPos.toInt() else state.positionMs.coerceIn(0, duration)

    Surface(
        modifier = modifier.fillMaxWidth(),
        tonalElevation = 4.dp,
        shadowElevation = 6.dp,
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            if (state.errorMessage != null) {
                Text(
                    text = state.errorMessage,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.error,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text(
                    text = RecordingsListBuilder.formatDurationFast(displayPos.toLong()),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Slider(
                    value = displayPos.toFloat().coerceIn(0f, duration.toFloat()),
                    onValueChange = {
                        dragging = true
                        dragPos = it
                    },
                    onValueChangeFinished = {
                        dragging = false
                        onSeekTo(dragPos.toInt())
                    },
                    valueRange = 0f..duration.toFloat(),
                    modifier = Modifier.weight(1f).height(28.dp),
                )
                Text(
                    text = RecordingsListBuilder.formatDurationFast(state.durationMs.toLong()),
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                // Playback speed pill
                Surface(
                    shape = RoundedCornerShape(999.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .clickable(onClick = onCycleSpeed),
                ) {
                    Text(
                        text = state.speedLabel,
                        style = MaterialTheme.typography.labelMedium,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    )
                }

                // Transport controls (-10s, Play/Pause, +10s)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    IconButton(onClick = { onSkipBy(-10_000) }) {
                        Icon(
                            painter = painterResource(R.drawable.ic_replay_10),
                            contentDescription = "Back 10 seconds",
                            modifier = Modifier.size(24.dp),
                        )
                    }

                    FilledIconButton(
                        onClick = onTogglePlay,
                        modifier = Modifier.size(48.dp),
                        colors = IconButtonDefaults.filledIconButtonColors(
                            containerColor = MaterialTheme.colorScheme.primary,
                            contentColor = MaterialTheme.colorScheme.onPrimary,
                        ),
                    ) {
                        if (state.isPreparing) {
                            CircularProgressIndicator(
                                strokeWidth = 2.dp,
                                color = MaterialTheme.colorScheme.onPrimary,
                                modifier = Modifier.size(20.dp),
                            )
                        } else {
                            Icon(
                                painter = painterResource(if (state.isPlaying) R.drawable.ic_pause else R.drawable.ic_play),
                                contentDescription = if (state.isPlaying) "Pause" else "Play",
                                modifier = Modifier.size(24.dp),
                            )
                        }
                    }

                    IconButton(onClick = { onSkipBy(10_000) }) {
                        Icon(
                            painter = painterResource(R.drawable.ic_forward_10),
                            contentDescription = "Forward 10 seconds",
                            modifier = Modifier.size(24.dp),
                        )
                    }
                }

                // Visual balance spacer matching speed pill width
                Spacer(Modifier.width(44.dp))
            }
        }
    }
}

/**
 * Compact floating mini-player shown on [CallsScreen] while audio is playing so the user can
 * browse calls without losing playback, and tap to jump straight into [CallDetailScreen].
 */
@Composable
fun FloatingMiniPlayer(
    recording: Recording,
    isPlaying: Boolean,
    positionMs: Int,
    durationMs: Int,
    onOpenCall: () -> Unit,
    onTogglePlay: () -> Unit,
    onStop: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val safeDuration = durationMs.coerceAtLeast(recording.durationMs.toInt()).coerceAtLeast(1)
    val progress = (positionMs.toFloat() / safeDuration.toFloat()).coerceIn(0f, 1f)

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 10.dp)
            .navigationBarsPadding(),
        shape = RoundedCornerShape(20.dp),
        tonalElevation = 6.dp,
        shadowElevation = 6.dp,
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
    ) {
        Column(modifier = Modifier.clickable(onClick = onOpenCall)) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 10.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(36.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.primaryContainer),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_graphic_eq),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(18.dp),
                    )
                }

                Column(Modifier.weight(1f)) {
                    Text(
                        text = recording.title,
                        style = MaterialTheme.typography.titleSmall,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "${RecordingsListBuilder.formatDurationFast(positionMs.toLong())} / ${RecordingsListBuilder.formatDurationFast(safeDuration.toLong())}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }

                IconButton(onClick = onTogglePlay) {
                    Icon(
                        painter = painterResource(if (isPlaying) R.drawable.ic_pause else R.drawable.ic_play),
                        contentDescription = if (isPlaying) "Pause" else "Play",
                        tint = MaterialTheme.colorScheme.primary,
                    )
                }
                IconButton(onClick = onStop) {
                    Icon(
                        painter = painterResource(R.drawable.ic_close),
                        contentDescription = "Stop playback",
                        modifier = Modifier.size(20.dp),
                    )
                }
            }
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier.fillMaxWidth().height(3.dp),
                trackColor = MaterialTheme.colorScheme.surfaceVariant,
            )
        }
    }
}

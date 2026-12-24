package com.recall.ui

import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectVerticalDragGestures
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.wrapContentWidth
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/**
 * Right-edge fast-scroll month scrubber for long call archives. Dragging jumps proportionally
 * through [listState] and displays a clean `MMM yyyy` Material 3 pill next to the thumb.
 */
@Composable
fun FastScroller(
    listState: LazyListState,
    itemCount: Int,
    monthLabelForIndex: (Int) -> String?,
    modifier: Modifier = Modifier,
    previewDragging: Boolean = false,
) {
    if (itemCount < 15) return

    val scope = rememberCoroutineScope()
    val density = LocalDensity.current
    var dragging by remember { mutableStateOf(previewDragging) }
    var dragFraction by remember { mutableFloatStateOf(if (previewDragging) 0.35f else 0f) }
    var recentlyScrolled by remember { mutableStateOf(previewDragging) }

    val scrollFraction by remember(listState, itemCount) {
        derivedStateOf {
            val total = (itemCount - 1).coerceAtLeast(1)
            (listState.firstVisibleItemIndex.toFloat() / total.toFloat()).coerceIn(0f, 1f)
        }
    }

    LaunchedEffect(listState.isScrollInProgress, dragging) {
        if (listState.isScrollInProgress || dragging) {
            recentlyScrolled = true
        } else {
            delay(1400)
            recentlyScrolled = false
        }
    }

    val activeFraction = if (dragging) dragFraction else scrollFraction
    val targetIndex = (activeFraction * (itemCount - 1)).roundToInt().coerceIn(0, itemCount - 1)
    val monthLabel = monthLabelForIndex(targetIndex)

    BoxWithConstraints(
        modifier = modifier
            .fillMaxSize()
            .padding(vertical = 12.dp),
        contentAlignment = Alignment.TopEnd,
    ) {
        val thumbHeightPx = with(density) { 44.dp.toPx() }
        val trackHeightPx = (constraints.maxHeight - thumbHeightPx).coerceAtLeast(1f)
        val thumbOffsetY = (activeFraction * trackHeightPx).roundToInt()

        // Horizontal month pill shown to the left of the thumb while dragging
        AnimatedVisibility(
            visible = dragging && !monthLabel.isNullOrBlank(),
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(end = 36.dp)
                .offset { IntOffset(x = 0, y = thumbOffsetY + with(density) { 6.dp.roundToPx() }) },
        ) {
            Surface(
                shape = RoundedCornerShape(999.dp),
                color = MaterialTheme.colorScheme.primaryContainer,
                tonalElevation = 4.dp,
                shadowElevation = 4.dp,
                modifier = Modifier.wrapContentWidth(),
            ) {
                Text(
                    text = monthLabel.orEmpty(),
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                    maxLines = 1,
                    softWrap = false,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                )
            }
        }

        // Draggable hit rail + subtle thumb on the right edge only
        Box(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .fillMaxHeight()
                .width(34.dp)
                .pointerInput(itemCount, trackHeightPx) {
                    detectVerticalDragGestures(
                        onDragStart = { offset ->
                            dragging = true
                            val f = ((offset.y - thumbHeightPx / 2f) / trackHeightPx).coerceIn(0f, 1f)
                            dragFraction = f
                            val idx = (f * (itemCount - 1)).roundToInt().coerceIn(0, itemCount - 1)
                            scope.launch { listState.scrollToItem(idx) }
                        },
                        onDragEnd = { dragging = false },
                        onDragCancel = { dragging = false },
                        onVerticalDrag = { change, _ ->
                            change.consume()
                            val f = ((change.position.y - thumbHeightPx / 2f) / trackHeightPx).coerceIn(0f, 1f)
                            dragFraction = f
                            val idx = (f * (itemCount - 1)).roundToInt().coerceIn(0, itemCount - 1)
                            scope.launch { listState.scrollToItem(idx) }
                        },
                    )
                },
        ) {
            AnimatedVisibility(
                visible = recentlyScrolled || dragging,
                enter = fadeIn(),
                exit = fadeOut(),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(end = 4.dp)
                    .offset { IntOffset(x = 0, y = thumbOffsetY) },
            ) {
                Box(
                    modifier = Modifier
                        .width(if (dragging) 8.dp else 5.dp)
                        .height(44.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .background(
                            if (dragging) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.outline.copy(alpha = 0.65f)
                        ),
                )
            }
        }
    }
}

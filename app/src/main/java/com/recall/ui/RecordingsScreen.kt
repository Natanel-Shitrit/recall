package com.recall.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.DocumentsContract
import android.text.format.DateFormat
import android.widget.Toast
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateContentSize
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LargeTopAppBar
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.TopAppBarState
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.translate
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.painter.Painter
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.AiPowerConstraint
import com.recall.ai.ProcessingState
import com.recall.ai.SearchHit
import com.recall.app
import com.recall.data.AiStatus
import com.recall.data.AudioTechnicalMetadata
import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.RecordingMetadataFormatter
import com.recall.data.RecordingMetadataReader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Date

private val CardShape = RoundedCornerShape(18.dp)
private val PillShape = RoundedCornerShape(999.dp)
private val MiniPlayerShape = RoundedCornerShape(22.dp)
private val SheetTopShape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)

private const val ASYNC_COMPUTE_THRESHOLD = 150

/**
 * All painters, color filters, colors, and pre-merged TextStyles hoisted once outside LazyColumn.
 * Dedicated VectorPainters per draw size prevent VectorPainter's bitmap cache from colliding
 * between different icon dimensions (20dp avatar, 13dp badges, 10dp corner badge).
 */
@Immutable
private class CallRowVisuals(
    val unknownPainter20: Painter,
    val playingPainter20: Painter,
    val incomingPainter10: Painter,
    val outgoingPainter10: Painter,
    val playingPainter13: Painter,
    val starPainter13: Painter,
    val sparklePainter13: Painter,
    val primaryFilter: ColorFilter,
    val onPrimaryFilter: ColorFilter,
    val onPrimaryContainerFilter: ColorFilter,
    val onTertiaryFilter: ColorFilter,
    val onTertiaryContainerFilter: ColorFilter,
    val onSurfaceVariantFilter: ColorFilter,
    val surface: Color,
    val primary: Color,
    val primaryContainer: Color,
    val tertiary: Color,
    val tertiaryContainer: Color,
    val surfaceContainerLow: Color,
    val surfaceContainerHigh: Color,
    val surfaceContainerHighest: Color,
    val badgeBg: Color,
    val dividerColor: Color,
    val titleStyle: TextStyle,
    val playingTitleStyle: TextStyle,
    val subtitleStyle: TextStyle,
    val durationStyle: TextStyle,
    val playingDurationStyle: TextStyle,
    val initialsInStyle: TextStyle,
    val initialsOutStyle: TextStyle,
    val initialsUnknownStyle: TextStyle,
    val dayHeaderStyle: TextStyle,
    val dayCountStyle: TextStyle,
)

@Composable
private fun rememberCallRowVisuals(): CallRowVisuals {
    val cs = MaterialTheme.colorScheme
    val ty = MaterialTheme.typography
    val phonePainter20 = painterResource(R.drawable.ic_phone)
    val eqPainter20 = painterResource(R.drawable.ic_graphic_eq)
    val inPainter10 = painterResource(R.drawable.ic_call_in)
    val outPainter10 = painterResource(R.drawable.ic_call_out)
    val eqPainter13 = painterResource(R.drawable.ic_graphic_eq)
    val starPainter13 = painterResource(R.drawable.ic_star_filled)
    val sparklePainter13 = painterResource(R.drawable.ic_sparkle)

    return remember(cs, ty, phonePainter20, eqPainter20, inPainter10, outPainter10, eqPainter13, starPainter13, sparklePainter13) {
        CallRowVisuals(
            unknownPainter20 = phonePainter20,
            playingPainter20 = eqPainter20,
            incomingPainter10 = inPainter10,
            outgoingPainter10 = outPainter10,
            playingPainter13 = eqPainter13,
            starPainter13 = starPainter13,
            sparklePainter13 = sparklePainter13,
            primaryFilter = ColorFilter.tint(cs.primary),
            onPrimaryFilter = ColorFilter.tint(cs.onPrimary),
            onPrimaryContainerFilter = ColorFilter.tint(cs.onPrimaryContainer),
            onTertiaryFilter = ColorFilter.tint(cs.onTertiary),
            onTertiaryContainerFilter = ColorFilter.tint(cs.onTertiaryContainer),
            onSurfaceVariantFilter = ColorFilter.tint(cs.onSurfaceVariant),
            surface = cs.surface,
            primary = cs.primary,
            primaryContainer = cs.primaryContainer,
            tertiary = cs.tertiary,
            tertiaryContainer = cs.tertiaryContainer,
            surfaceContainerLow = cs.surfaceContainerLow,
            surfaceContainerHigh = cs.surfaceContainerHigh,
            surfaceContainerHighest = cs.surfaceContainerHighest,
            badgeBg = cs.surfaceContainerHighest.copy(alpha = 0.7f),
            dividerColor = cs.outlineVariant.copy(alpha = 0.4f),
            titleStyle = ty.bodyLarge.copy(fontWeight = FontWeight.Medium, color = cs.onSurface),
            playingTitleStyle = ty.bodyLarge.copy(fontWeight = FontWeight.SemiBold, color = cs.primary),
            subtitleStyle = ty.bodySmall.copy(color = cs.onSurfaceVariant),
            durationStyle = ty.labelMedium.copy(color = cs.onSurfaceVariant),
            playingDurationStyle = ty.labelMedium.copy(color = cs.onPrimaryContainer),
            initialsInStyle = ty.titleSmall.copy(fontWeight = FontWeight.SemiBold, color = cs.onPrimaryContainer),
            initialsOutStyle = ty.titleSmall.copy(fontWeight = FontWeight.SemiBold, color = cs.onTertiaryContainer),
            initialsUnknownStyle = ty.titleSmall.copy(fontWeight = FontWeight.SemiBold, color = cs.onSurfaceVariant),
            dayHeaderStyle = ty.labelLarge.copy(color = cs.primary),
            dayCountStyle = ty.labelSmall.copy(color = cs.onSurfaceVariant),
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun RecordingsScreen(
    status: SetupStatus,
    onStatusChanged: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val app = context.app
    val scope = rememberCoroutineScope()
    val recordings by app.store.recordings.collectAsStateWithLifecycle()
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val scanning by app.scanning.collectAsStateWithLifecycle()
    val aiState by app.aiCoordinator.state.collectAsStateWithLifecycle()

    var query by rememberSaveable { mutableStateOf("") }
    var searching by rememberSaveable { mutableStateOf(false) }
    var directionFilter by rememberSaveable { mutableStateOf(DirectionFilter.ALL) }
    var expandedId by rememberSaveable { mutableStateOf<Long?>(null) }
    var pendingDelete by remember { mutableStateOf<Recording?>(null) }
    var inspectingMetadata by remember { mutableStateOf<Recording?>(null) }
    var inspectingAiNotesId by rememberSaveable { mutableStateOf<Long?>(null) }

    val hasAnyAiNotes = remember(recordings) { recordings.any { it.hasAiNotes } }
    val useSmartSearch = query.isNotBlank() && hasAnyAiNotes
    var smartSearchHits by remember { mutableStateOf<List<SearchHit>>(emptyList()) }
    var smartSearchLoading by remember { mutableStateOf(false) }
    LaunchedEffect(query, recordings, useSmartSearch) {
        if (!useSmartSearch) {
            smartSearchHits = emptyList()
            smartSearchLoading = false
            return@LaunchedEffect
        }
        smartSearchLoading = true
        delay(220)
        smartSearchHits = app.aiCoordinator.smartSearch(query)
        smartSearchLoading = false
    }

    val listState = rememberLazyListState()
    val player = remember { PlayerController() }
    DisposableEffect(Unit) { onDispose { player.release() } }
    LaunchedEffect(recordings) {
        val playing = player.currentId
        if (playing != null && recordings.none { it.id == playing }) player.release()
    }
    LaunchedEffect(player.isPlaying) {
        while (player.isPlaying) {
            player.tick()
            delay(150)
        }
    }

    // Precompute formatted display items & summary stats off the per-row composition path.
    val timeFormat = remember(context) { DateFormat.getTimeFormat(context) }
    val displayResult by produceState(
        initialValue = if (recordings.size <= ASYNC_COMPUTE_THRESHOLD) {
            RecordingsListBuilder.buildDisplayItems(recordings, timeFormat)
        } else {
            emptyList<RecordingDisplayItem>() to RecordingsSummaryStats()
        },
        key1 = recordings,
        key2 = timeFormat,
    ) {
        value = if (recordings.size <= ASYNC_COMPUTE_THRESHOLD) {
            RecordingsListBuilder.buildDisplayItems(recordings, timeFormat)
        } else {
            withContext(Dispatchers.Default) {
                RecordingsListBuilder.buildDisplayItems(recordings, timeFormat)
            }
        }
    }
    val displayItems = displayResult.first
    val summaryStats = displayResult.second

    LaunchedEffect(summaryStats.starredCount, summaryStats.incomingCount, summaryStats.outgoingCount) {
        when (directionFilter) {
            DirectionFilter.STARRED -> if (summaryStats.starredCount == 0) directionFilter = DirectionFilter.ALL
            DirectionFilter.INCOMING -> if (summaryStats.incomingCount == 0) directionFilter = DirectionFilter.ALL
            DirectionFilter.OUTGOING -> if (summaryStats.outgoingCount == 0) directionFilter = DirectionFilter.ALL
            DirectionFilter.ALL -> Unit
        }
    }

    val entries by produceState(
        initialValue = if (displayItems.size <= ASYNC_COMPUTE_THRESHOLD) {
            RecordingsListBuilder.buildEntries(displayItems, query, directionFilter)
        } else {
            emptyList()
        },
        key1 = displayItems,
        key2 = query,
        key3 = directionFilter,
    ) {
        value = if (displayItems.size <= ASYNC_COMPUTE_THRESHOLD) {
            RecordingsListBuilder.buildEntries(displayItems, query, directionFilter)
        } else {
            withContext(Dispatchers.Default) {
                RecordingsListBuilder.buildEntries(displayItems, query, directionFilter)
            }
        }
    }

    val currentPlayingId = player.currentId
    val isCurrentlyPlaying = player.isPlaying
    val currentPlayingRecording = remember(recordings, currentPlayingId) {
        currentPlayingId?.let { id -> recordings.firstOrNull { it.id == id } }
    }

    val showMiniPlayer by remember(currentPlayingId, expandedId, listState) {
        derivedStateOf {
            val id = currentPlayingId ?: return@derivedStateOf false
            if (expandedId != id) return@derivedStateOf true
            listState.layoutInfo.visibleItemsInfo.none { it.key == id }
        }
    }

    val rowVisuals = rememberCallRowVisuals()
    val scrollBehavior = TopAppBarDefaults.exitUntilCollapsedScrollBehavior()

    val performRefresh = remember(status.hasRecordingsAccess) {
        {
            if (status.hasRecordingsAccess) {
                app.syncRecordingsAsync(force = true)
            }
        }
    }

    val onRowClick = remember {
        { rec: Recording ->
            expandedId = if (expandedId == rec.id) null else rec.id
        }
    }
    val onRowLongClick = remember(context, haptics) {
        { rec: Recording ->
            val number = rec.number?.takeIf { it.isNotBlank() }
            if (number != null) {
                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                context.getSystemService(ClipboardManager::class.java)
                    .setPrimaryClip(ClipData.newPlainText("Phone number", number))
                Toast.makeText(context, "Phone number copied", Toast.LENGTH_SHORT).show()
            } else {
                Toast.makeText(context, "No phone number for this recording", Toast.LENGTH_SHORT).show()
            }
        }
    }
    val onCallBack = remember(context) { { rec: Recording -> dialNumber(context, rec.number) } }
    val onToggleStar = remember(app, scope) {
        { rec: Recording ->
            scope.launch(Dispatchers.IO) {
                app.store.setStarred(rec.id, !rec.starred)
            }
            Unit
        }
    }
    val onShowMetadata = remember { { rec: Recording -> inspectingMetadata = rec } }
    val onOpenAiNotes = remember { { rec: Recording -> inspectingAiNotesId = rec.id } }
    val onProcessAi = remember(app, scope) {
        { rec: Recording, force: Boolean, skipConditioning: Boolean ->
            scope.launch(Dispatchers.IO) {
                app.aiCoordinator.enqueueRecording(rec.id, force = force, skipConditioning = skipConditioning)
            }
            Unit
        }
    }
    val onProcessNow = remember(app, scope) {
        { rec: Recording? ->
            scope.launch(Dispatchers.IO) {
                app.aiCoordinator.processPendingNow(priorityRecordingId = rec?.id)
            }
            Unit
        }
    }
    val onCancelAiQueue = remember(app, scope) {
        {
            scope.launch(Dispatchers.IO) {
                app.aiCoordinator.cancelAll()
            }
            Unit
        }
    }
    val onShare = remember(context) { { rec: Recording -> shareRecording(context, rec) } }
    val onDelete = remember { { rec: Recording -> pendingDelete = rec } }

    Scaffold(
        modifier = Modifier.nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            LargeTopAppBar(
                scrollBehavior = scrollBehavior,
                title = {
                    if (searching) {
                        TopBarSearchPill(
                            query = query,
                            onQueryChange = { query = it },
                            onClose = { searching = false; query = "" },
                        )
                    } else {
                        CollapsingRecallTitle(
                            subtitle = summaryStats.headerSubtitle,
                            topAppBarState = scrollBehavior.state,
                        )
                    }
                },
                actions = {
                    if (!searching) {
                        if (recordings.isNotEmpty()) {
                            IconButton(onClick = { searching = true }) {
                                Icon(painterResource(R.drawable.ic_search), contentDescription = "Search")
                            }
                        }
                        IconButton(onClick = onOpenSettings) {
                            Icon(painterResource(R.drawable.ic_settings), contentDescription = "Settings")
                        }
                    }
                },
            )
        },
    ) { padding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding),
        ) {
            PullToRefreshBox(
                isRefreshing = scanning,
                onRefresh = performRefresh,
                modifier = Modifier.fillMaxSize(),
            ) {
                val showSetup = !status.ready || (!status.complete && !settings.hideSetupHints)
                val preparingLargeList = recordings.isNotEmpty() && displayItems.isEmpty()

                LazyColumn(
                    state = listState,
                    contentPadding = PaddingValues(
                        top = 4.dp,
                        bottom = if (showMiniPlayer) 96.dp else 28.dp,
                    ),
                    modifier = Modifier.fillMaxSize(),
                ) {
                    if (scanning) {
                        item(key = "scanning", contentType = "scanning") {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    }

                    if (aiState.isBusy) {
                        val activeRec = aiState.activeRecordingId?.let { id -> recordings.firstOrNull { it.id == id } }
                        item(key = "ai-banner", contentType = "ai-banner") {
                            AiProcessingBanner(
                                aiState = aiState,
                                activeTitle = activeRec?.title,
                                onOpenActive = activeRec?.let { rec -> { onOpenAiNotes(rec) } },
                                onProcessNow = { onProcessNow(null) },
                                onCancel = onCancelAiQueue,
                            )
                        }
                    }

                    if (!useSmartSearch && summaryStats.hasFilterChips) {
                        item(key = "filters", contentType = "filters") {
                            DirectionFilterRow(
                                selected = directionFilter,
                                totalCount = summaryStats.totalCount,
                                starredCount = summaryStats.starredCount,
                                incomingCount = summaryStats.incomingCount,
                                outgoingCount = summaryStats.outgoingCount,
                                onSelect = { directionFilter = it },
                            )
                        }
                    }

                    if (showSetup && !useSmartSearch) {
                        item(key = "setup", contentType = "setup") {
                            if (!status.ready) {
                                WelcomeHeroSetupCard(
                                    status = status,
                                    onStatusChanged = onStatusChanged,
                                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 12.dp),
                                )
                            } else {
                                SetupCard(
                                    status = status,
                                    onStatusChanged = onStatusChanged,
                                    showCompleted = false,
                                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                                    onDismiss = { app.settings.update { it.copy(hideSetupHints = true) } },
                                )
                            }
                        }
                    }

                    if (useSmartSearch) {
                        if (smartSearchLoading) {
                            item(key = "smart-loading", contentType = "smart-loading") {
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                            }
                        } else if (smartSearchHits.isEmpty()) {
                            item(key = "smart-empty", contentType = "empty") {
                                IllustratedEmptyState(
                                    iconRes = R.drawable.ic_search,
                                    title = "No matching calls",
                                    subtitle = "Nothing in your call titles, summaries, or transcripts matched “${query.trim()}”.",
                                    actionLabel = "Clear search",
                                    onAction = { query = ""; searching = false },
                                )
                            }
                        } else {
                            items(
                                items = smartSearchHits,
                                key = { hit -> "hit-${hit.recording.id}" },
                                contentType = { "smart_hit" },
                            ) { hit ->
                                SmartSearchHitCard(
                                    hit = hit,
                                    onOpenNotes = onOpenAiNotes,
                                    onPlayFrom = { rec, seekMs ->
                                        player.playFrom(context, rec.id, rec.contentUri, seekMs.toInt())
                                    },
                                )
                            }
                        }
                    } else if (entries.isEmpty() && status.ready && !preparingLargeList) {
                        item(key = "empty", contentType = "empty") {
                            when {
                                recordings.isNotEmpty() && query.isNotBlank() -> IllustratedEmptyState(
                                    iconRes = R.drawable.ic_search,
                                    title = "No matching calls",
                                    subtitle = "Nothing matched “${query.trim()}”.",
                                    actionLabel = "Clear search",
                                    onAction = { query = ""; searching = false },
                                )
                                recordings.isNotEmpty() && directionFilter != DirectionFilter.ALL -> IllustratedEmptyState(
                                    iconRes = R.drawable.ic_phone,
                                    title = "No ${directionFilter.label.lowercase()} calls",
                                    subtitle = "Switch back to All to see your other recordings.",
                                    actionLabel = "Show all calls",
                                    onAction = { directionFilter = DirectionFilter.ALL },
                                )
                                scanning -> IllustratedEmptyState(
                                    iconRes = R.drawable.ic_refresh,
                                    title = "Scanning recordings…",
                                    subtitle = "Looking inside Recordings/CallRecordings.",
                                )
                                else -> IllustratedEmptyState(
                                    iconRes = R.drawable.ic_graphic_eq,
                                    title = "No call recordings yet",
                                    subtitle = "Recordings made in GrapheneOS's Dialer will appear here automatically.",
                                    actionLabel = "Scan now",
                                    onAction = performRefresh,
                                )
                            }
                        }
                    }

                    if (!useSmartSearch) {
                        items(
                            items = entries,
                            key = { entry ->
                                when (entry) {
                                    is RecordingsListEntry.DayHeader -> "day-${entry.dayMs}"
                                    is RecordingsListEntry.CallItem -> entry.item.recording.id
                                }
                            },
                            contentType = { entry ->
                                when (entry) {
                                    is RecordingsListEntry.DayHeader -> "day"
                                    is RecordingsListEntry.CallItem -> {
                                        if (expandedId == entry.item.recording.id) "call_expanded" else "call"
                                    }
                                }
                            },
                        ) { entry ->
                            when (entry) {
                                is RecordingsListEntry.DayHeader -> {
                                    DayHeaderRow(
                                        label = entry.label,
                                        countLabel = entry.countLabel,
                                        visuals = rowVisuals,
                                    )
                                }

                                is RecordingsListEntry.CallItem -> {
                                    val rec = entry.item.recording
                                    val isExpanded = expandedId == rec.id
                                    val isPlayingRow = currentPlayingId == rec.id && isCurrentlyPlaying
                                    val isActiveAiRow = aiState.activeRecordingId == rec.id
                                    val isAiBusyRow = rec.aiStatus in setOf(
                                        AiStatus.QUEUED,
                                        AiStatus.TRANSCRIBING,
                                        AiStatus.SUMMARIZING,
                                        AiStatus.INDEXING,
                                    )
                                    val isAiPausedRow = rec.aiStatus == AiStatus.QUEUED && aiState.isWaitingOnPower
                                    val rowAiProgress = if (isActiveAiRow) aiState.progress else null
                                    val rowAiDetail = when {
                                        isActiveAiRow -> aiState.detailLabel ?: aiStatusLabel(rec.aiStatus)
                                        isAiPausedRow -> aiState.waitingReason?.let {
                                            AiPowerConstraint.waitingCompactHint(it, aiState.batteryPercent)
                                        } ?: aiStatusLabel(rec.aiStatus)
                                        isAiBusyRow -> aiStatusLabel(rec.aiStatus)
                                        else -> null
                                    }

                                    RecordingRow(
                                        item = entry.item,
                                        expanded = isExpanded,
                                        isPlaying = isPlayingRow,
                                        isFirstInGroup = entry.isFirstInGroup,
                                        isLastInGroup = entry.isLastInGroup,
                                        visuals = rowVisuals,
                                        aiBusy = isAiBusyRow,
                                        aiPaused = isAiPausedRow,
                                        aiDetailLabel = rowAiDetail,
                                        aiProgress = rowAiProgress,
                                        onRowClick = onRowClick,
                                        onRowLongClick = onRowLongClick,
                                        expandedContent = if (isExpanded) {
                                            {
                                                ExpandedCallControls(
                                                    recording = rec,
                                                    hasSttModel = settings.hasSttModel,
                                                    aiState = aiState,
                                                    player = player,
                                                    onOpenAiNotes = onOpenAiNotes,
                                                    onProcessAi = onProcessAi,
                                                    onProcessNow = { target -> onProcessNow(target) },
                                                    onOpenSettings = onOpenSettings,
                                                    onCallBack = onCallBack,
                                                    onToggleStar = onToggleStar,
                                                    onShowMetadata = onShowMetadata,
                                                    onShare = onShare,
                                                    onDelete = onDelete,
                                                )
                                            }
                                        } else null,
                                    )
                                }
                            }
                        }
                    }
                }
            }

            AnimatedVisibility(
                visible = showMiniPlayer && currentPlayingRecording != null,
                enter = fadeIn(tween(180)) + slideInVertically(
                    animationSpec = spring(dampingRatio = 0.85f, stiffness = Spring.StiffnessMediumLow),
                    initialOffsetY = { it },
                ),
                exit = fadeOut(tween(140)) + slideOutVertically(targetOffsetY = { it }),
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .navigationBarsPadding()
                    .padding(horizontal = 16.dp, vertical = 12.dp),
            ) {
                currentPlayingRecording?.let { playingRec ->
                    FloatingMiniPlayer(
                        recording = playingRec,
                        player = player,
                        onOpenRow = {
                            expandedId = playingRec.id
                            val targetIdx = entries.indexOfFirst {
                                it is RecordingsListEntry.CallItem && it.item.recording.id == playingRec.id
                            }
                            if (targetIdx >= 0) {
                                scope.launch { listState.animateScrollToItem(targetIdx) }
                            }
                        },
                        onClose = { player.release() },
                    )
                }
            }
        }
    }

    inspectingMetadata?.let { recording ->
        RecordingMetadataSheet(
            recording = recording,
            onDismiss = { inspectingMetadata = null },
        )
    }

    inspectingAiNotesId?.let { noteRecId ->
        val liveRecording = recordings.firstOrNull { it.id == noteRecId }
        if (liveRecording != null) {
            AiNotesSheet(
                recording = liveRecording,
                hasSttModel = settings.hasSttModel,
                aiState = aiState,
                player = player,
                onProcess = onProcessAi,
                onProcessNow = { target -> onProcessNow(target) },
                onCancelQueue = onCancelAiQueue,
                onOpenSettings = onOpenSettings,
                onDismiss = { inspectingAiNotesId = null },
            )
        } else {
            inspectingAiNotesId = null
        }
    }

    pendingDelete?.let { recording ->
        DeleteRecordingBottomSheet(
            recording = recording,
            onDeleteFile = {
                if (player.currentId == recording.id) player.release()
                scope.launch(Dispatchers.IO) {
                    runCatching { DocumentsContract.deleteDocument(context.contentResolver, recording.contentUri) }
                    app.store.delete(recording.id)
                    app.aiCoordinator.onRecordingsDeleted(listOf(recording.id))
                }
                pendingDelete = null
            },
            onRemoveOnly = {
                if (player.currentId == recording.id) player.release()
                scope.launch(Dispatchers.IO) {
                    app.store.delete(recording.id)
                    app.aiCoordinator.onRecordingsDeleted(listOf(recording.id))
                }
                pendingDelete = null
            },
            onDismiss = { pendingDelete = null },
        )
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun CollapsingRecallTitle(
    subtitle: String?,
    topAppBarState: TopAppBarState,
) {
    Column {
        Text("Recall")
        if (subtitle != null) {
            Text(
                text = subtitle,
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.graphicsLayer {
                    alpha = (1f - topAppBarState.collapsedFraction * 2.2f).coerceIn(0f, 1f)
                },
            )
        }
    }
}

@Composable
private fun DayHeaderRow(
    label: String,
    countLabel: String,
    visuals: CallRowVisuals,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(44.dp)
            .padding(start = 20.dp, end = 20.dp, top = 16.dp, bottom = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        BasicText(
            text = label,
            style = visuals.dayHeaderStyle,
            maxLines = 1,
        )
        BasicText(
            text = countLabel,
            style = visuals.dayCountStyle,
            maxLines = 1,
        )
    }
}

@Composable
private fun TopBarSearchPill(
    query: String,
    onQueryChange: (String) -> Unit,
    onClose: () -> Unit,
) {
    val focus = remember { FocusRequester() }
    LaunchedEffect(Unit) { focus.requestFocus() }

    Surface(
        shape = PillShape,
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = Modifier
            .fillMaxWidth()
            .padding(end = 12.dp)
            .height(44.dp),
    ) {
        Row(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_search),
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(20.dp),
            )
            Spacer(Modifier.width(10.dp))
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                if (query.isEmpty()) {
                    Text(
                        text = "Search name or number…",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                BasicTextField(
                    value = query,
                    onValueChange = onQueryChange,
                    singleLine = true,
                    textStyle = MaterialTheme.typography.bodyMedium.copy(
                        color = MaterialTheme.colorScheme.onSurface,
                    ),
                    cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                    modifier = Modifier
                        .fillMaxWidth()
                        .focusRequester(focus),
                )
            }
            IconButton(onClick = onClose, modifier = Modifier.size(32.dp)) {
                Icon(
                    painter = painterResource(R.drawable.ic_close),
                    contentDescription = "Close search",
                    modifier = Modifier.size(18.dp),
                )
            }
        }
    }
}

@Composable
private fun DirectionFilterRow(
    selected: DirectionFilter,
    totalCount: Int,
    starredCount: Int,
    incomingCount: Int,
    outgoingCount: Int,
    onSelect: (DirectionFilter) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        FilterChip(
            selected = selected == DirectionFilter.ALL,
            onClick = { onSelect(DirectionFilter.ALL) },
            label = { Text("All ($totalCount)") },
            colors = FilterChipDefaults.filterChipColors(
                selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer,
            ),
        )
        if (starredCount > 0) {
            FilterChip(
                selected = selected == DirectionFilter.STARRED,
                onClick = { onSelect(DirectionFilter.STARRED) },
                leadingIcon = {
                    Icon(
                        painter = painterResource(R.drawable.ic_star_filled),
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                },
                label = { Text("Starred ($starredCount)") },
                colors = FilterChipDefaults.filterChipColors(
                    selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                    selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                    selectedLeadingIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
                ),
            )
        }
        if (incomingCount > 0) {
            FilterChip(
                selected = selected == DirectionFilter.INCOMING,
                onClick = { onSelect(DirectionFilter.INCOMING) },
                leadingIcon = {
                    Icon(
                        painter = painterResource(R.drawable.ic_call_in),
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                },
                label = { Text("Incoming ($incomingCount)") },
                colors = FilterChipDefaults.filterChipColors(
                    selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                    selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                    selectedLeadingIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
                ),
            )
        }
        if (outgoingCount > 0) {
            FilterChip(
                selected = selected == DirectionFilter.OUTGOING,
                onClick = { onSelect(DirectionFilter.OUTGOING) },
                leadingIcon = {
                    Icon(
                        painter = painterResource(R.drawable.ic_call_out),
                        contentDescription = null,
                        modifier = Modifier.size(16.dp),
                    )
                },
                label = { Text("Outgoing ($outgoingCount)") },
                colors = FilterChipDefaults.filterChipColors(
                    selectedContainerColor = MaterialTheme.colorScheme.tertiaryContainer,
                    selectedLabelColor = MaterialTheme.colorScheme.onTertiaryContainer,
                    selectedLeadingIconColor = MaterialTheme.colorScheme.onTertiaryContainer,
                ),
            )
        }
    }
}

@Composable
private fun IllustratedEmptyState(
    iconRes: Int,
    title: String,
    subtitle: String,
    actionLabel: String? = null,
    onAction: (() -> Unit)? = null,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 32.dp, vertical = 56.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Box(
            modifier = Modifier
                .size(64.dp)
                .clip(CircleShape)
                .background(MaterialTheme.colorScheme.surfaceContainerHigh),
            contentAlignment = Alignment.Center,
        ) {
            Icon(
                painter = painterResource(iconRes),
                contentDescription = null,
                tint = MaterialTheme.colorScheme.primary,
                modifier = Modifier.size(28.dp),
            )
        }
        Spacer(Modifier.height(2.dp))
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium,
            textAlign = TextAlign.Center,
        )
        Text(
            text = subtitle,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
        if (actionLabel != null && onAction != null) {
            Spacer(Modifier.height(4.dp))
            FilledTonalButton(onClick = onAction) {
                Text(actionLabel)
            }
        }
    }
}

/**
 * Minimal-node, zero-clip, skippable grouped-card call row:
 * - Zero painterResource() / VectorPainter subcompositions per row
 * - Zero MaterialTheme / CompositionLocal / TextStyle.merge() reads per row (direct BasicText)
 * - Zero .clip() outline layers & zero HorizontalDivider child nodes (drawn in drawBehind)
 * - Tap to expand player; long-press to copy phone number
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun RecordingRow(
    item: RecordingDisplayItem,
    expanded: Boolean,
    isPlaying: Boolean,
    isFirstInGroup: Boolean,
    isLastInGroup: Boolean,
    visuals: CallRowVisuals,
    aiBusy: Boolean,
    aiPaused: Boolean = false,
    aiDetailLabel: String?,
    aiProgress: Float?,
    onRowClick: (Recording) -> Unit,
    onRowLongClick: (Recording) -> Unit,
    expandedContent: (@Composable () -> Unit)?,
) {
    val containerColor = if (expanded || isPlaying) visuals.surfaceContainerHigh else visuals.surfaceContainerLow

    val backgroundModifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 16.dp)
        .drawBehind {
            drawGroupedCardBackground(
                color = containerColor,
                isFirstInGroup = isFirstInGroup,
                isLastInGroup = isLastInGroup,
            )
            if (!isLastInGroup) {
                val stroke = 1.dp.toPx()
                val y = size.height - stroke * 0.5f
                drawLine(
                    color = visuals.dividerColor,
                    start = Offset(70.dp.toPx(), y),
                    end = Offset(size.width - 16.dp.toPx(), y),
                    strokeWidth = stroke,
                )
            }
        }

    if (expandedContent == null && !aiBusy) {
        Row(
            modifier = backgroundModifier
                .height(66.dp)
                .combinedClickable(
                    onClick = { onRowClick(item.recording) },
                    onLongClick = { onRowLongClick(item.recording) },
                )
                .padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            CallerAvatar(
                direction = item.recording.direction,
                initials = item.initials,
                isPlaying = isPlaying,
                visuals = visuals,
            )
            Column(
                modifier = Modifier
                    .weight(1f)
                    .padding(start = 14.dp, end = 10.dp),
            ) {
                BasicText(
                    text = item.title,
                    style = if (isPlaying) visuals.playingTitleStyle else visuals.titleStyle,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                BasicText(
                    text = item.subtitleText,
                    style = visuals.subtitleStyle,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.padding(top = 2.dp),
                )
            }
            if (item.recording.hasAiNotes) {
                Spacer(
                    modifier = Modifier
                        .padding(end = 6.dp)
                        .size(13.dp)
                        .drawBehind {
                            with(visuals.sparklePainter13) {
                                draw(size = size, colorFilter = visuals.primaryFilter)
                            }
                        },
                )
            }
            if (item.recording.starred) {
                Spacer(
                    modifier = Modifier
                        .padding(end = 6.dp)
                        .size(13.dp)
                        .drawBehind {
                            with(visuals.starPainter13) {
                                draw(size = size, colorFilter = visuals.primaryFilter)
                            }
                        },
                )
            }
            DurationBadge(
                durationText = item.durationText,
                isPlaying = isPlaying,
                visuals = visuals,
            )
        }
    } else {
        Column(
            modifier = backgroundModifier.animateContentSize(
                animationSpec = spring(dampingRatio = 0.86f, stiffness = Spring.StiffnessMediumLow),
            ),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(66.dp)
                    .combinedClickable(
                        onClick = { onRowClick(item.recording) },
                        onLongClick = { onRowLongClick(item.recording) },
                    )
                    .padding(horizontal = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                CallerAvatar(
                    direction = item.recording.direction,
                    initials = item.initials,
                    isPlaying = isPlaying,
                    visuals = visuals,
                )
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(start = 14.dp, end = 10.dp),
                ) {
                    BasicText(
                        text = item.title,
                        style = if (isPlaying) visuals.playingTitleStyle else visuals.titleStyle,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    if (aiBusy && !aiDetailLabel.isNullOrBlank()) {
                        val pctSuffix = aiProgress?.let { " · ${(it.coerceIn(0f, 1f) * 100f).toInt()}%" }.orEmpty()
                        Text(
                            text = "$aiDetailLabel$pctSuffix",
                            style = MaterialTheme.typography.bodySmall,
                            color = if (aiPaused) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(top = 2.dp),
                        )
                    } else {
                        BasicText(
                            text = item.subtitleText,
                            style = visuals.subtitleStyle,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.padding(top = 2.dp),
                        )
                    }
                }
                if (item.recording.hasAiNotes) {
                    Spacer(
                        modifier = Modifier
                            .padding(end = 6.dp)
                            .size(13.dp)
                            .drawBehind {
                                with(visuals.sparklePainter13) {
                                    draw(size = size, colorFilter = visuals.primaryFilter)
                                }
                            },
                    )
                }
                if (item.recording.starred) {
                    Spacer(
                        modifier = Modifier
                            .padding(end = 6.dp)
                            .size(13.dp)
                            .drawBehind {
                                with(visuals.starPainter13) {
                                    draw(size = size, colorFilter = visuals.primaryFilter)
                                }
                            },
                    )
                }
                DurationBadge(
                    durationText = item.durationText,
                    isPlaying = isPlaying,
                    visuals = visuals,
                )
            }
            if (aiBusy && !aiPaused && expandedContent == null) {
                if (aiProgress != null) {
                    val animated by animateFloatAsState(
                        targetValue = aiProgress.coerceIn(0.02f, 1f),
                        label = "row-ai-progress",
                    )
                    LinearProgressIndicator(
                        progress = { animated },
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 70.dp, end = 14.dp, bottom = 10.dp)
                            .height(3.dp),
                    )
                } else {
                    LinearProgressIndicator(
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(start = 70.dp, end = 14.dp, bottom = 10.dp)
                            .height(3.dp),
                    )
                }
            }
            expandedContent?.invoke()
        }
    }
}

private fun DrawScope.drawGroupedCardBackground(
    color: Color,
    isFirstInGroup: Boolean,
    isLastInGroup: Boolean,
) {
    val r = 20.dp.toPx()
    when {
        isFirstInGroup && isLastInGroup -> {
            drawRoundRect(color = color, cornerRadius = CornerRadius(r, r))
        }
        isFirstInGroup -> {
            drawRoundRect(color = color, cornerRadius = CornerRadius(r, r))
            val fillH = (size.height - r).coerceAtLeast(0f)
            if (fillH > 0f) drawRect(color = color, topLeft = Offset(0f, r), size = Size(size.width, fillH))
        }
        isLastInGroup -> {
            drawRoundRect(color = color, cornerRadius = CornerRadius(r, r))
            val fillH = (size.height - r).coerceAtLeast(0f)
            if (fillH > 0f) drawRect(color = color, topLeft = Offset.Zero, size = Size(size.width, fillH))
        }
        else -> {
            drawRect(color = color)
        }
    }
}

@Composable
private fun AiProcessingBanner(
    aiState: ProcessingState,
    activeTitle: String?,
    onOpenActive: (() -> Unit)?,
    onProcessNow: () -> Unit,
    onCancel: () -> Unit,
) {
    val waitReason = if (aiState.isWaitingOnPower) aiState.waitingReason else null
    val pct = aiState.progress?.let { "${(it.coerceIn(0f, 1f) * 100f).toInt()}%" }
    Surface(
        shape = RoundedCornerShape(18.dp),
        color = if (waitReason != null) {
            MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.65f)
        } else {
            MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
        },
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 6.dp)
            .then(if (onOpenActive != null) Modifier.clickable(onClick = onOpenActive) else Modifier),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            if (waitReason != null) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.Top,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_sparkle),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.tertiary,
                        modifier = Modifier
                            .padding(top = 2.dp)
                            .size(18.dp),
                    )
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(2.dp),
                    ) {
                        val queueSuffix = if (aiState.pendingCount > 1) " · ${aiState.pendingCount} queued" else ""
                        Text(
                            text = "${AiPowerConstraint.waitingHeadline(waitReason)}$queueSuffix",
                            style = MaterialTheme.typography.labelLarge,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onTertiaryContainer,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = AiPowerConstraint.waitingHint(waitReason, aiState.batteryPercent),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.85f),
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FilledTonalButton(
                        onClick = onProcessNow,
                        colors = ButtonDefaults.filledTonalButtonColors(
                            containerColor = MaterialTheme.colorScheme.tertiary,
                            contentColor = MaterialTheme.colorScheme.onTertiary,
                        ),
                    ) {
                        Text("Process now")
                    }
                    TextButton(onClick = onCancel) {
                        Text("Cancel")
                    }
                }
            } else {
                val effectiveStage = if (aiState.activeStage == AiStatus.NONE && aiState.pendingCount > 0) {
                    AiStatus.QUEUED
                } else {
                    aiState.activeStage
                }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_sparkle),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(18.dp),
                    )
                    Column(Modifier.weight(1f)) {
                        val heading = if (!activeTitle.isNullOrBlank()) {
                            "${aiStatusLabel(effectiveStage)} · $activeTitle"
                        } else {
                            aiStatusLabel(effectiveStage)
                        }
                        Text(
                            text = heading,
                            style = MaterialTheme.typography.labelLarge,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        val sub = buildList {
                            aiState.detailLabel?.takeIf { it.isNotBlank() }?.let { add(it) }
                            val remainingAfterActive = if (aiState.activeRecordingId != null) {
                                (aiState.pendingCount - 1).coerceAtLeast(0)
                            } else {
                                aiState.pendingCount
                            }
                            if (aiState.activeRecordingId != null && remainingAfterActive > 0) {
                                add("$remainingAfterActive more queued")
                            } else if (aiState.activeRecordingId == null && remainingAfterActive > 1) {
                                add("$remainingAfterActive calls queued")
                            }
                        }.joinToString(" · ")
                        if (sub.isNotBlank()) {
                            Text(
                                text = sub,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.85f),
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    if (pct != null) {
                        Text(
                            text = pct,
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                    TextButton(onClick = onCancel) {
                        Text("Cancel")
                    }
                }

                if (aiState.progress != null) {
                    val animated by animateFloatAsState(
                        targetValue = aiState.progress.coerceIn(0.02f, 1f),
                        label = "ai-banner-progress",
                    )
                    LinearProgressIndicator(
                        progress = { animated },
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp),
                    )
                } else {
                    LinearProgressIndicator(
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun ExpandedCallControls(
    recording: Recording,
    hasSttModel: Boolean,
    aiState: ProcessingState,
    player: PlayerController,
    onOpenAiNotes: (Recording) -> Unit,
    onProcessAi: (Recording, Boolean, Boolean) -> Unit,
    onProcessNow: (Recording) -> Unit,
    onOpenSettings: () -> Unit,
    onCallBack: (Recording) -> Unit,
    onToggleStar: (Recording) -> Unit,
    onShowMetadata: (Recording) -> Unit,
    onShare: (Recording) -> Unit,
    onDelete: (Recording) -> Unit,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 14.dp, end = 14.dp, bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f))
        SpaciousPlayerBar(recording = recording, player = player)
        AiNotesPreviewStrip(
            recording = recording,
            hasSttModel = hasSttModel,
            aiState = aiState,
            onOpenAiNotes = { onOpenAiNotes(recording) },
            onProcessAi = { onProcessAi(recording, false, false) },
            onProcessNow = { onProcessNow(recording) },
            onOpenSettings = onOpenSettings,
        )
        IconActionStrip(
            hasPhoneNumber = !recording.number.isNullOrBlank(),
            starred = recording.starred,
            onCallBack = { onCallBack(recording) },
            onToggleStar = { onToggleStar(recording) },
            onShowMetadata = { onShowMetadata(recording) },
            onShare = { onShare(recording) },
            onDelete = { onDelete(recording) },
        )
    }
}

@Composable
private fun AiNotesPreviewStrip(
    recording: Recording,
    hasSttModel: Boolean,
    aiState: ProcessingState,
    onOpenAiNotes: () -> Unit,
    onProcessAi: () -> Unit,
    onProcessNow: () -> Unit,
    onOpenSettings: () -> Unit,
) {
    val isBusy = recording.aiStatus in setOf(
        AiStatus.QUEUED,
        AiStatus.TRANSCRIBING,
        AiStatus.SUMMARIZING,
        AiStatus.INDEXING,
    )
    val isActiveHere = aiState.activeRecordingId == recording.id
    val waitReason = if (recording.aiStatus == AiStatus.QUEUED && aiState.isWaitingOnPower) {
        aiState.waitingReason
    } else {
        null
    }
    val progress = if (isActiveHere) aiState.progress else null
    val detail = if (isActiveHere) aiState.detailLabel else null

    Surface(
        shape = RoundedCornerShape(14.dp),
        color = when {
            waitReason != null -> MaterialTheme.colorScheme.tertiaryContainer.copy(alpha = 0.55f)
            isBusy -> MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.48f)
            else -> MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.55f)
        },
        modifier = Modifier
            .fillMaxWidth()
            .clickable {
                when {
                    recording.hasAiNotes || isBusy || recording.aiStatus == AiStatus.ERROR -> onOpenAiNotes()
                    hasSttModel -> onProcessAi()
                    else -> onOpenSettings()
                }
            },
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(
                    painter = painterResource(R.drawable.ic_sparkle),
                    contentDescription = null,
                    tint = if (waitReason != null) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(18.dp),
                )
                Column(Modifier.weight(1f)) {
                    val primaryText = when {
                        waitReason != null -> AiPowerConstraint.waitingHeadline(waitReason)
                        isBusy -> aiStatusLabel(recording.aiStatus)
                        !recording.summary.isNullOrBlank() -> recording.summary
                        !recording.transcript.isNullOrBlank() -> recording.transcript
                        recording.aiStatus == AiStatus.ERROR -> "AI processing failed — tap for details"
                        hasSttModel -> "Transcribe & summarize on device"
                        else -> "Set up offline AI notes in Settings"
                    }
                    Text(
                        text = primaryText,
                        style = MaterialTheme.typography.bodySmall.copy(
                            textDirection = androidx.compose.ui.text.style.TextDirection.Content,
                        ),
                        fontWeight = if (isBusy) FontWeight.SemiBold else FontWeight.Normal,
                        color = when {
                            waitReason != null -> MaterialTheme.colorScheme.onTertiaryContainer
                            isBusy -> MaterialTheme.colorScheme.primary
                            else -> MaterialTheme.colorScheme.onSurface
                        },
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    if (waitReason != null) {
                        Text(
                            text = AiPowerConstraint.waitingHint(waitReason, aiState.batteryPercent),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onTertiaryContainer.copy(alpha = 0.85f),
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    } else if (isBusy && !detail.isNullOrBlank()) {
                        Text(
                            text = detail,
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                if (isBusy && progress != null) {
                    Text(
                        text = "${(progress.coerceIn(0f, 1f) * 100f).toInt()}%",
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = MaterialTheme.colorScheme.primary,
                    )
                }
                Icon(
                    painter = painterResource(R.drawable.ic_chevron_right),
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(18.dp),
                )
            }

            if (waitReason != null) {
                FilledTonalButton(
                    onClick = onProcessNow,
                    colors = ButtonDefaults.filledTonalButtonColors(
                        containerColor = MaterialTheme.colorScheme.tertiary,
                        contentColor = MaterialTheme.colorScheme.onTertiary,
                    ),
                ) {
                    Text("Process now")
                }
            } else if (isBusy) {
                if (progress != null) {
                    val animated by animateFloatAsState(
                        targetValue = progress.coerceIn(0.02f, 1f),
                        label = "strip-ai-progress",
                    )
                    LinearProgressIndicator(
                        progress = { animated },
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp),
                    )
                } else {
                    LinearProgressIndicator(
                        strokeCap = StrokeCap.Round,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun CallerAvatar(
    direction: Direction,
    initials: String?,
    isPlaying: Boolean,
    visuals: CallRowVisuals,
) {
    val bgColor = when {
        isPlaying -> visuals.primary
        direction == Direction.INCOMING -> visuals.primaryContainer
        direction == Direction.OUTGOING -> visuals.tertiaryContainer
        else -> visuals.surfaceContainerHighest
    }
    val iconFilter = when {
        isPlaying -> visuals.onPrimaryFilter
        direction == Direction.INCOMING -> visuals.onPrimaryContainerFilter
        direction == Direction.OUTGOING -> visuals.onTertiaryContainerFilter
        else -> visuals.onSurfaceVariantFilter
    }

    if (isPlaying) {
        Spacer(
            modifier = Modifier
                .size(42.dp)
                .drawBehind {
                    drawCircle(color = bgColor)
                    val iconPx = 20.dp.toPx()
                    val offset = (size.width - iconPx) * 0.5f
                    translate(left = offset, top = offset) {
                        with(visuals.playingPainter20) {
                            draw(size = Size(iconPx, iconPx), colorFilter = iconFilter)
                        }
                    }
                },
        )
    } else {
        val initialsStyle = when (direction) {
            Direction.INCOMING -> visuals.initialsInStyle
            Direction.OUTGOING -> visuals.initialsOutStyle
            Direction.UNKNOWN -> visuals.initialsUnknownStyle
        }
        val badgeColor = if (direction == Direction.INCOMING) visuals.primary else visuals.tertiary
        val badgeFilter = if (direction == Direction.INCOMING) visuals.onPrimaryFilter else visuals.onTertiaryFilter
        val cornerPainter10 = if (direction == Direction.INCOMING) visuals.incomingPainter10 else visuals.outgoingPainter10

        Box(
            modifier = Modifier
                .size(42.dp)
                .drawBehind {
                    drawCircle(color = bgColor)
                    if (initials == null) {
                        val iconPx = 20.dp.toPx()
                        val offset = (size.width - iconPx) * 0.5f
                        translate(left = offset, top = offset) {
                            with(visuals.unknownPainter20) {
                                draw(size = Size(iconPx, iconPx), colorFilter = iconFilter)
                            }
                        }
                    }
                    if (direction != Direction.UNKNOWN) {
                        val outerR = 8.5.dp.toPx()
                        val innerR = 7.dp.toPx()
                        val center = Offset(size.width - outerR, size.height - outerR)
                        drawCircle(color = visuals.surface, radius = outerR, center = center)
                        drawCircle(color = badgeColor, radius = innerR, center = center)
                        val miniPx = 10.dp.toPx()
                        translate(left = center.x - miniPx * 0.5f, top = center.y - miniPx * 0.5f) {
                            with(cornerPainter10) {
                                draw(size = Size(miniPx, miniPx), colorFilter = badgeFilter)
                            }
                        }
                    }
                },
            contentAlignment = Alignment.Center,
        ) {
            if (initials != null) {
                BasicText(text = initials, style = initialsStyle, maxLines = 1)
            }
        }
    }
}

@Composable
private fun DurationBadge(
    durationText: String,
    isPlaying: Boolean,
    visuals: CallRowVisuals,
) {
    val bgColor = if (isPlaying) visuals.primaryContainer else visuals.badgeBg
    if (!isPlaying) {
        BasicText(
            text = durationText,
            style = visuals.durationStyle,
            maxLines = 1,
            modifier = Modifier
                .drawBehind {
                    val r = size.height * 0.5f
                    drawRoundRect(color = bgColor, cornerRadius = CornerRadius(r, r))
                }
                .padding(horizontal = 9.dp, vertical = 4.dp),
        )
    } else {
        Row(
            modifier = Modifier
                .drawBehind {
                    val r = size.height * 0.5f
                    drawRoundRect(color = bgColor, cornerRadius = CornerRadius(r, r))
                }
                .padding(horizontal = 9.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Spacer(
                modifier = Modifier
                    .size(13.dp)
                    .drawBehind {
                        with(visuals.playingPainter13) {
                            draw(size = size, colorFilter = visuals.onPrimaryContainerFilter)
                        }
                    },
            )
            BasicText(
                text = durationText,
                style = visuals.playingDurationStyle,
                maxLines = 1,
            )
        }
    }
}

@Composable
private fun SpaciousPlayerBar(
    recording: Recording,
    player: PlayerController,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val isCurrent = player.currentId == recording.id
    val playing = isCurrent && player.isPlaying
    val isProcessedActive = isCurrent && player.playingProcessed
    var processedUri by remember(recording.id, recording.lastModified) { mutableStateOf<Uri?>(null) }
    var preparingProcessed by remember(recording.id, recording.lastModified) { mutableStateOf(false) }

    val activeUri = if (isProcessedActive && processedUri != null) processedUri!! else recording.contentUri
    val activeProcessedFlag = isProcessedActive && processedUri != null

    val duration = (if (isCurrent && player.durationMs > 0) player.durationMs.toLong() else recording.durationMs)
        .coerceAtLeast(1L)
    var dragging by remember(recording.id) { mutableStateOf(false) }
    var dragValue by remember(recording.id) { mutableFloatStateOf(0f) }
    val position = when {
        dragging -> dragValue
        isCurrent -> player.positionMs.toFloat()
        else -> 0f
    }.coerceIn(0f, duration.toFloat())

    Column(
        modifier = Modifier.fillMaxWidth(),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Slider(
            value = position,
            valueRange = 0f..duration.toFloat(),
            onValueChange = {
                dragging = true
                dragValue = it
            },
            onValueChangeFinished = {
                val targetMs = dragValue.toInt()
                if (isCurrent) {
                    player.seekTo(recording.id, targetMs)
                } else {
                    player.playFrom(context, recording.id, activeUri, targetMs, isProcessed = activeProcessedFlag)
                }
                dragging = false
            },
            modifier = Modifier.fillMaxWidth(),
        )
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 4.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = RecordingsListBuilder.formatDurationFast(position.toLong()),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Text(
                text = RecordingsListBuilder.formatDurationFast(duration),
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        Spacer(Modifier.height(4.dp))
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            val speedLabel = if (player.playbackSpeed % 1f == 0f) {
                "${player.playbackSpeed.toInt()}x"
            } else {
                "${player.playbackSpeed}x"
            }
            Box(
                modifier = Modifier
                    .clip(PillShape)
                    .background(MaterialTheme.colorScheme.surfaceContainerHighest)
                    .clickable { player.cycleSpeed() }
                    .padding(horizontal = 12.dp, vertical = 7.dp),
            ) {
                Text(
                    text = speedLabel,
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                FilledTonalIconButton(
                    onClick = { player.skipBy(context, recording.id, activeUri, -10_000, isProcessed = activeProcessedFlag) },
                    modifier = Modifier.size(40.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_replay_10),
                        contentDescription = "Back 10 seconds",
                        modifier = Modifier.size(20.dp),
                    )
                }

                FilledIconButton(
                    onClick = { player.toggle(context, recording.id, activeUri, isProcessed = activeProcessedFlag) },
                    modifier = Modifier.size(50.dp),
                ) {
                    AnimatedContent(
                        targetState = playing,
                        transitionSpec = {
                            (fadeIn(tween(140)) + scaleIn(initialScale = 0.85f, animationSpec = tween(140))) togetherWith
                                (fadeOut(tween(100)) + scaleOut(targetScale = 0.85f, animationSpec = tween(100)))
                        },
                        label = "play-pause",
                    ) { isNowPlaying ->
                        Icon(
                            painter = painterResource(if (isNowPlaying) R.drawable.ic_pause else R.drawable.ic_play),
                            contentDescription = if (isNowPlaying) "Pause" else "Play",
                            modifier = Modifier.size(26.dp),
                        )
                    }
                }

                FilledTonalIconButton(
                    onClick = { player.skipBy(context, recording.id, activeUri, 10_000, isProcessed = activeProcessedFlag) },
                    modifier = Modifier.size(40.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_forward_10),
                        contentDescription = "Forward 10 seconds",
                        modifier = Modifier.size(20.dp),
                    )
                }
            }

            // A/B toggle between Original recording and DSP-conditioned 16 kHz audio fed to AI
            Box(
                modifier = Modifier
                    .clip(PillShape)
                    .background(
                        if (isProcessedActive) {
                            MaterialTheme.colorScheme.primaryContainer
                        } else {
                            MaterialTheme.colorScheme.surfaceContainerHighest
                        }
                    )
                    .clickable(enabled = !preparingProcessed) {
                        if (isProcessedActive) {
                            player.switchSource(context, recording.id, recording.contentUri, isProcessed = false)
                        } else {
                            val cached = processedUri
                            if (cached != null) {
                                player.switchSource(context, recording.id, cached, isProcessed = true)
                            } else {
                                preparingProcessed = true
                                scope.launch {
                                    val wavFile = runCatching {
                                        kotlinx.coroutines.withContext(Dispatchers.IO) {
                                            com.recall.ai.AudioWavDecoder.getOrCreateConditionedPreviewWav(
                                                context = context,
                                                recordingId = recording.id,
                                                sourceUri = recording.contentUri,
                                                sourceLastModified = recording.lastModified,
                                            )
                                        }
                                    }.getOrNull()
                                    preparingProcessed = false
                                    if (wavFile != null) {
                                        val uri = Uri.fromFile(wavFile)
                                        processedUri = uri
                                        player.switchSource(context, recording.id, uri, isProcessed = true)
                                    } else {
                                        Toast.makeText(context, "Could not prepare DSP audio preview", Toast.LENGTH_SHORT).show()
                                    }
                                }
                            }
                        }
                    }
                    .padding(horizontal = 10.dp, vertical = 7.dp),
            ) {
                Text(
                    text = when {
                        preparingProcessed -> "DSP…"
                        isProcessedActive -> "AI DSP"
                        else -> "Orig"
                    },
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = if (isProcessedActive) {
                        MaterialTheme.colorScheme.onPrimaryContainer
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    },
                )
            }
        }
    }
}

@Composable
private fun IconActionStrip(
    hasPhoneNumber: Boolean,
    starred: Boolean,
    onCallBack: () -> Unit,
    onToggleStar: () -> Unit,
    onShowMetadata: () -> Unit,
    onShare: () -> Unit,
    onDelete: () -> Unit,
) {
    val neutralColors = IconButtonDefaults.iconButtonColors(
        containerColor = MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.8f),
        contentColor = MaterialTheme.colorScheme.onSurface,
    )
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 4.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        if (hasPhoneNumber) {
            IconButton(
                onClick = onCallBack,
                colors = neutralColors,
                modifier = Modifier.size(40.dp),
            ) {
                Icon(
                    painter = painterResource(R.drawable.ic_phone),
                    contentDescription = "Call back",
                    modifier = Modifier.size(19.dp),
                )
            }
        }
        IconButton(
            onClick = onToggleStar,
            colors = if (starred) {
                IconButtonDefaults.iconButtonColors(
                    containerColor = MaterialTheme.colorScheme.primaryContainer,
                    contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                )
            } else {
                neutralColors
            },
            modifier = Modifier.size(40.dp),
        ) {
            Icon(
                painter = painterResource(if (starred) R.drawable.ic_star_filled else R.drawable.ic_star_outline),
                contentDescription = if (starred) "Unstar" else "Star",
                modifier = Modifier.size(19.dp),
            )
        }
        IconButton(
            onClick = onShowMetadata,
            colors = neutralColors,
            modifier = Modifier.size(40.dp),
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_info),
                contentDescription = "Recording info",
                modifier = Modifier.size(19.dp),
            )
        }
        IconButton(
            onClick = onShare,
            colors = neutralColors,
            modifier = Modifier.size(40.dp),
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_share),
                contentDescription = "Share",
                modifier = Modifier.size(19.dp),
            )
        }
        Spacer(Modifier.weight(1f))
        IconButton(
            onClick = onDelete,
            colors = IconButtonDefaults.iconButtonColors(
                containerColor = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.65f),
                contentColor = MaterialTheme.colorScheme.onErrorContainer,
            ),
            modifier = Modifier.size(40.dp),
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_delete),
                contentDescription = "Delete",
                modifier = Modifier.size(19.dp),
            )
        }
    }
}

@Composable
private fun FloatingMiniPlayer(
    recording: Recording,
    player: PlayerController,
    onOpenRow: () -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val duration = (if (player.durationMs > 0) player.durationMs.toLong() else recording.durationMs).coerceAtLeast(1L)
    val progress = (player.positionMs.toFloat() / duration.toFloat()).coerceIn(0f, 1f)

    Surface(
        shape = MiniPlayerShape,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
        tonalElevation = 6.dp,
        shadowElevation = 6.dp,
        modifier = Modifier
            .fillMaxWidth()
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f), MiniPlayerShape)
            .clip(MiniPlayerShape)
            .clickable(onClick = onOpenRow),
    ) {
        Column(Modifier.fillMaxWidth()) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(start = 14.dp, end = 8.dp, top = 10.dp, bottom = 10.dp),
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
                        painter = painterResource(R.drawable.ic_graphic_eq),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onPrimaryContainer,
                        modifier = Modifier.size(18.dp),
                    )
                }
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        text = recording.title,
                        style = MaterialTheme.typography.titleSmall,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    Text(
                        text = "${RecordingsListBuilder.formatDurationFast(player.positionMs.toLong())} / ${RecordingsListBuilder.formatDurationFast(duration)}",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                FilledIconButton(
                    onClick = { player.toggle(context, recording.id, recording.contentUri) },
                    modifier = Modifier.size(38.dp),
                ) {
                    AnimatedContent(targetState = player.isPlaying, label = "mini-play") { playing ->
                        Icon(
                            painter = painterResource(if (playing) R.drawable.ic_pause else R.drawable.ic_play),
                            contentDescription = if (playing) "Pause" else "Play",
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
                IconButton(onClick = onClose, modifier = Modifier.size(36.dp)) {
                    Icon(
                        painter = painterResource(R.drawable.ic_close),
                        contentDescription = "Stop playback",
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(3.dp),
                trackColor = MaterialTheme.colorScheme.surfaceContainer,
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun DeleteRecordingBottomSheet(
    recording: Recording,
    onDeleteFile: () -> Unit,
    onRemoveOnly: () -> Unit,
    onDismiss: () -> Unit,
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        shape = SheetTopShape,
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp)
                .padding(bottom = 22.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    modifier = Modifier
                        .size(44.dp)
                        .clip(CircleShape)
                        .background(MaterialTheme.colorScheme.errorContainer),
                    contentAlignment = Alignment.Center,
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_delete),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onErrorContainer,
                        modifier = Modifier.size(22.dp),
                    )
                }
                Spacer(Modifier.width(14.dp))
                Column(Modifier.weight(1f)) {
                    Text(
                        text = "Delete recording?",
                        style = MaterialTheme.typography.titleLarge,
                    )
                    Text(
                        text = recording.title,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
            }

            Spacer(Modifier.height(4.dp))

            Surface(
                shape = CardShape,
                color = MaterialTheme.colorScheme.errorContainer,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(CardShape)
                    .clickable(onClick = onDeleteFile),
            ) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "Delete audio file & entry",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onErrorContainer,
                    )
                    Text(
                        text = "Permanently deletes the file from Recordings/CallRecordings.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onErrorContainer.copy(alpha = 0.85f),
                    )
                }
            }

            Surface(
                shape = CardShape,
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(CardShape)
                    .clickable(onClick = onRemoveOnly),
            ) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "Remove from Recall only",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        text = "Keeps the audio file untouched on your device.",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            TextButton(
                onClick = onDismiss,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("Cancel")
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun RecordingMetadataSheet(
    recording: Recording,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    var tech by remember(recording.id) { mutableStateOf<AudioTechnicalMetadata?>(null) }
    var loading by remember(recording.id) { mutableStateOf(true) }

    var showHeader by remember(recording.id) { mutableStateOf(false) }
    var showGrid by remember(recording.id) { mutableStateOf(false) }
    var showFileCard by remember(recording.id) { mutableStateOf(false) }

    LaunchedEffect(recording.id) {
        showHeader = true
        delay(55)
        showGrid = true
        delay(65)
        showFileCard = true
    }

    LaunchedEffect(recording.id) {
        loading = true
        tech = withContext(Dispatchers.IO) { RecordingMetadataReader.read(context, recording) }
        loading = false
    }

    val fields = remember(recording, tech) {
        RecordingMetadataFormatter.buildFields(recording, tech)
    }
    val effectiveDuration = tech?.durationMs ?: recording.durationMs
    val extLabel = remember(recording.fileName) { RecordingMetadataFormatter.formatExtension(recording.fileName) }
    val codecShort = remember(tech) { RecordingMetadataFormatter.formatCodecShort(tech?.codecMime) }
    val directionLabel = when (recording.direction) {
        Direction.INCOMING -> "Incoming"
        Direction.OUTGOING -> "Outgoing"
        Direction.UNKNOWN -> null
    }
    val recordedAtText = remember(recording.startedAt) {
        java.text.DateFormat.getDateTimeInstance(
            java.text.DateFormat.MEDIUM,
            java.text.DateFormat.SHORT,
        ).format(Date(recording.startedAt))
    }

    val enterSpec = fadeIn(tween(240)) + slideInVertically(
        animationSpec = spring(dampingRatio = 0.82f, stiffness = Spring.StiffnessMediumLow),
        initialOffsetY = { it / 4 },
    )

    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = sheetState,
        shape = SheetTopShape,
        containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
                .padding(bottom = 20.dp),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            AnimatedVisibility(visible = showHeader, enter = enterSpec) {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(
                            modifier = Modifier
                                .size(48.dp)
                                .clip(CircleShape)
                                .background(MaterialTheme.colorScheme.primaryContainer),
                            contentAlignment = Alignment.Center,
                        ) {
                            Icon(
                                painter = painterResource(
                                    when (recording.direction) {
                                        Direction.INCOMING -> R.drawable.ic_call_in
                                        Direction.OUTGOING -> R.drawable.ic_call_out
                                        Direction.UNKNOWN -> R.drawable.ic_phone
                                    }
                                ),
                                contentDescription = directionLabel ?: "Call",
                                tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.size(24.dp),
                            )
                        }
                        Spacer(Modifier.width(14.dp))
                        Column(Modifier.weight(1f)) {
                            Text(
                                text = recording.title,
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = recordedAtText,
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (directionLabel != null) {
                            MetadataPill(
                                text = directionLabel,
                                containerColor = MaterialTheme.colorScheme.secondaryContainer,
                                contentColor = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
                        }
                        if (extLabel != null) {
                            MetadataPill(
                                text = extLabel,
                                containerColor = MaterialTheme.colorScheme.primaryContainer,
                                contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            )
                        }
                        AnimatedVisibility(visible = codecShort != null, enter = fadeIn(tween(220))) {
                            if (codecShort != null) {
                                MetadataPill(
                                    text = codecShort,
                                    containerColor = MaterialTheme.colorScheme.tertiaryContainer,
                                    contentColor = MaterialTheme.colorScheme.onTertiaryContainer,
                                )
                            }
                        }
                    }
                }
            }

            AnimatedVisibility(visible = showGrid, enter = enterSpec) {
                Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        MetadataStatTile(
                            label = "Duration",
                            value = RecordingsListBuilder.formatDurationFast(effectiveDuration),
                            caption = "Audio length",
                            modifier = Modifier.weight(1f),
                        )
                        MetadataStatTile(
                            label = "File size",
                            value = RecordingMetadataFormatter.formatSizeShort(recording.sizeBytes),
                            caption = RecordingMetadataFormatter.formatExactBytes(recording.sizeBytes) ?: "On device",
                            modifier = Modifier.weight(1f),
                        )
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        val bitrateText = when {
                            loading -> "…"
                            else -> RecordingMetadataFormatter.formatBitrate(tech?.bitrateBps) ?: "—"
                        }
                        val sampleRateText = when {
                            loading -> "…"
                            else -> RecordingMetadataFormatter.formatSampleRate(tech?.sampleRateHz) ?: "—"
                        }
                        val channelsCaption = when {
                            loading -> "Inspecting…"
                            else -> RecordingMetadataFormatter.formatChannels(tech?.channelCount) ?: "Audio stream"
                        }
                        MetadataStatTile(
                            label = "Bitrate",
                            value = bitrateText,
                            caption = "Average rate",
                            modifier = Modifier.weight(1f),
                        )
                        MetadataStatTile(
                            label = "Sample rate",
                            value = sampleRateText,
                            caption = channelsCaption,
                            modifier = Modifier.weight(1f),
                        )
                    }
                }
            }

            AnimatedVisibility(visible = showFileCard, enter = enterSpec) {
                Surface(
                    shape = CardShape,
                    color = MaterialTheme.colorScheme.surfaceContainer,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier.padding(14.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Text(
                            text = "FILE",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        Text(
                            text = recording.fileName,
                            style = MaterialTheme.typography.bodyMedium,
                            fontFamily = FontFamily.Monospace,
                        )
                        val formatDetails = RecordingMetadataFormatter.formatFormatSummary(
                            fileName = recording.fileName,
                            containerMime = tech?.containerMime ?: recording.mimeType,
                            codecMime = tech?.codecMime,
                        )
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "Container & codec",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Spacer(Modifier.width(12.dp))
                            Text(
                                text = formatDetails,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        if (recording.lastModified > 0L &&
                            kotlin.math.abs(recording.lastModified - recording.startedAt) > 60_000L
                        ) {
                            val modifiedText = remember(recording.lastModified) {
                                java.text.DateFormat.getDateTimeInstance(
                                    java.text.DateFormat.MEDIUM,
                                    java.text.DateFormat.SHORT,
                                ).format(Date(recording.lastModified))
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = "Last modified",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                Text(
                                    text = modifiedText,
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurface,
                                )
                            }
                        }
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                horizontalArrangement = Arrangement.End,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                TextButton(onClick = onDismiss) { Text("Close") }
                Spacer(Modifier.width(8.dp))
                FilledTonalButton(onClick = {
                    val plain = RecordingMetadataFormatter.formatAsPlainText(fields)
                    context.getSystemService(ClipboardManager::class.java)
                        .setPrimaryClip(ClipData.newPlainText("Recording metadata", plain))
                    Toast.makeText(context, "Metadata copied", Toast.LENGTH_SHORT).show()
                }) { Text("Copy details") }
            }
        }
    }
}

@Composable
private fun MetadataPill(
    text: String,
    containerColor: Color,
    contentColor: Color,
) {
    Surface(
        shape = PillShape,
        color = containerColor,
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelMedium,
            fontWeight = FontWeight.Medium,
            color = contentColor,
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
        )
    }
}

@Composable
private fun MetadataStatTile(
    label: String,
    value: String,
    caption: String,
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = CardShape,
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = modifier,
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(2.dp))
            AnimatedContent(
                targetState = value,
                transitionSpec = { fadeIn(tween(200)) togetherWith fadeOut(tween(140)) },
                label = "stat-$label",
            ) { displayValue ->
                Text(
                    text = displayValue,
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.SemiBold,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(
                text = caption,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

private fun dialNumber(context: Context, number: String?) {
    val cleaned = number?.takeIf { it.isNotBlank() } ?: return
    runCatching {
        context.startActivity(Intent(Intent.ACTION_DIAL, Uri.fromParts("tel", cleaned, null)))
    }.onFailure {
        Toast.makeText(context, "No dialer app available", Toast.LENGTH_SHORT).show()
    }
}

private fun shareRecording(context: Context, recording: Recording) {
    val send = Intent(Intent.ACTION_SEND)
        .setType(recording.mimeType.ifBlank { "audio/*" })
        .putExtra(Intent.EXTRA_STREAM, recording.contentUri)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    context.startActivity(Intent.createChooser(send, "Share recording"))
}

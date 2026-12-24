package com.recall.ui

import android.text.format.DateFormat as AndroidDateFormat
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.R
import com.recall.ai.AiPowerConstraint
import com.recall.ai.NetworkGuard
import com.recall.ai.NetworkStatus
import com.recall.ai.ProcessingState
import com.recall.ai.SearchHit
import com.recall.app
import com.recall.data.AiStatus
import com.recall.data.AppSettings
import com.recall.data.Direction
import com.recall.data.Recording
import kotlinx.coroutines.delay

@Composable
fun CallsScreen(
    status: SetupStatus,
    networkStatus: NetworkStatus,
    contactFilter: ContactFilter?,
    onContactFilterChange: (ContactFilter?) -> Unit,
    onOpenCall: (recordingId: Long, jumpMs: Long?, highlightQuery: String?) -> Unit,
    onOpenSettings: () -> Unit,
    onOpenSetup: () -> Unit,
) {
    val context = LocalContext.current
    val app = context.app
    val recordings by app.store.recordings.collectAsStateWithLifecycle()
    val settings by app.settings.flow.collectAsStateWithLifecycle()
    val scanning by app.scanning.collectAsStateWithLifecycle()
    val aiState by app.aiCoordinator.state.collectAsStateWithLifecycle()
    val downloads by app.modelDownloader.states.collectAsStateWithLifecycle()
    val player = app.player

    var query by remember { mutableStateOf("") }
    var filter by remember { mutableStateOf(DirectionFilter.ALL) }
    var searchHits by remember { mutableStateOf<List<SearchHit>?>(null) }
    var searching by remember { mutableStateOf(false) }

    LaunchedEffect(query, recordings) {
        val trimmed = query.trim()
        if (trimmed.isEmpty()) {
            searchHits = null
            searching = false
            return@LaunchedEffect
        }
        searching = true
        delay(220)
        searchHits = app.aiCoordinator.smartSearch(trimmed, useAiExpansion = false)
        searching = false
    }

    val timeFormat = remember(context) { AndroidDateFormat.getTimeFormat(context) }
    val (displayItems, stats) = remember(recordings, timeFormat) {
        RecordingsListBuilder.buildDisplayItems(recordings, timeFormat)
    }
    val entries = remember(displayItems, filter, contactFilter) {
        RecordingsListBuilder.buildEntries(
            displayItems = displayItems,
            query = "",
            directionFilter = filter,
            contactFilter = contactFilter,
        )
    }

    val activePlayerRec = remember(recordings, player.currentId) {
        player.currentId?.let { id -> recordings.firstOrNull { it.id == id } }
    }
    val showNetworkReminder = NetworkGuard.shouldRemindToDisableNetwork(
        status = networkStatus,
        settings = settings,
        isDownloading = downloads.values.any { it.isActive },
    )

    BackHandler(enabled = query.isNotBlank() || contactFilter != null) {
        if (query.isNotBlank()) {
            query = ""
        } else {
            onContactFilterChange(null)
        }
    }

    CallsScreenContent(
        status = status,
        settings = settings,
        stats = stats,
        entries = entries,
        query = query,
        onQueryChange = { query = it },
        directionFilter = filter,
        onDirectionFilterChange = { filter = it },
        contactFilter = contactFilter,
        onContactFilterChange = onContactFilterChange,
        searchHits = searchHits,
        searching = searching,
        scanning = scanning,
        aiState = aiState,
        networkStatus = networkStatus,
        showNetworkReminder = showNetworkReminder,
        activePlayerRecording = activePlayerRec,
        isPlayerPlaying = player.isPlaying,
        playerPositionMs = player.positionMs,
        playerDurationMs = player.durationMs,
        onRefresh = { app.syncRecordingsAsync(force = true) },
        onOpenCall = onOpenCall,
        onQuickPlay = { rec -> player.toggle(id = rec.id, uri = rec.contentUri) },
        onPlayFromSearch = { rec, ms ->
            player.playFrom(id = rec.id, uri = rec.contentUri, seekMs = ms.toInt())
            onOpenCall(rec.id, ms, query.trim().ifBlank { null })
        },
        onStopPlayer = { player.release() },
        onProcessPendingNow = { app.aiCoordinator.processPendingNow() },
        onCancelAi = { app.aiCoordinator.cancelAll() },
        onOpenNetworkSettings = { NetworkGuard.openAppNetworkSettings(context) },
        onOpenSettings = onOpenSettings,
        onOpenSetup = onOpenSetup,
    )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun CallsScreenContent(
    status: SetupStatus,
    settings: AppSettings,
    stats: RecordingsSummaryStats,
    entries: List<RecordingsListEntry>,
    query: String,
    onQueryChange: (String) -> Unit,
    directionFilter: DirectionFilter,
    onDirectionFilterChange: (DirectionFilter) -> Unit,
    contactFilter: ContactFilter?,
    onContactFilterChange: (ContactFilter?) -> Unit,
    searchHits: List<SearchHit>?,
    searching: Boolean,
    scanning: Boolean,
    aiState: ProcessingState,
    networkStatus: NetworkStatus,
    showNetworkReminder: Boolean,
    activePlayerRecording: Recording?,
    isPlayerPlaying: Boolean,
    playerPositionMs: Int,
    playerDurationMs: Int,
    onRefresh: () -> Unit,
    onOpenCall: (recordingId: Long, jumpMs: Long?, highlightQuery: String?) -> Unit,
    onQuickPlay: (Recording) -> Unit,
    onPlayFromSearch: (Recording, Long) -> Unit,
    onStopPlayer: () -> Unit,
    onProcessPendingNow: () -> Unit,
    onCancelAi: () -> Unit,
    onOpenNetworkSettings: () -> Unit,
    onOpenSettings: () -> Unit,
    onOpenSetup: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val scrollBehavior = TopAppBarDefaults.pinnedScrollBehavior()
    val listState = rememberLazyListState()
    val isSearchActive = query.trim().isNotEmpty()

    Scaffold(
        modifier = modifier
            .fillMaxSize()
            .nestedScroll(scrollBehavior.nestedScrollConnection),
        topBar = {
            TopAppBar(
                scrollBehavior = scrollBehavior,
                title = {
                    Column {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Text("Recall", style = MaterialTheme.typography.titleLarge)
                            if (!networkStatus.hasNetworkAccess) {
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f),
                                ) {
                                    Row(
                                        modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(3.dp),
                                    ) {
                                        Icon(
                                            painter = painterResource(R.drawable.ic_shield),
                                            contentDescription = "Offline",
                                            tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                            modifier = Modifier.size(11.dp),
                                        )
                                        Text(
                                            text = "Offline",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                                        )
                                    }
                                }
                            }
                        }
                        stats.headerSubtitle?.let { sub ->
                            Text(
                                text = sub,
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                },
                actions = {
                    IconButton(onClick = onOpenSettings) {
                        Icon(
                            painter = painterResource(R.drawable.ic_settings),
                            contentDescription = "Settings",
                        )
                    }
                },
            )
        },
        bottomBar = {
            if (activePlayerRecording != null) {
                FloatingMiniPlayer(
                    recording = activePlayerRecording,
                    isPlaying = isPlayerPlaying,
                    positionMs = playerPositionMs,
                    durationMs = playerDurationMs,
                    onOpenCall = { onOpenCall(activePlayerRecording.id, null, null) },
                    onTogglePlay = { onQuickPlay(activePlayerRecording) },
                    onStop = onStopPlayer,
                )
            }
        },
    ) { padding ->
        PullToRefreshBox(
            isRefreshing = scanning,
            onRefresh = onRefresh,
            modifier = Modifier
                .fillMaxSize()
                .padding(padding),
        ) {
            Box(Modifier.fillMaxSize()) {
                LazyColumn(
                    state = listState,
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(bottom = 24.dp),
                ) {
                    // Calm amber reminder to disable Network once models are downloaded
                    if (showNetworkReminder) {
                        item(key = "network_reminder") {
                            NetworkStillOnBanner(
                                onOpenNetworkSettings = onOpenNetworkSettings,
                                modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                            )
                        }
                    }

                    // Folder disconnected fallback card
                    if (!status.hasRecordingsAccess) {
                        item(key = "connect_folder") {
                            Surface(
                                shape = RoundedCornerShape(20.dp),
                                color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.7f),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 16.dp, vertical = 8.dp),
                            ) {
                                Row(
                                    modifier = Modifier.padding(16.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text("Connect CallRecordings", style = MaterialTheme.typography.titleSmall)
                                        Text(
                                            text = "Select your GrapheneOS CallRecordings folder to view calls.",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                                        )
                                    }
                                    Spacer(Modifier.width(12.dp))
                                    FilledTonalButton(onClick = onOpenSetup) {
                                        Text("Setup")
                                    }
                                }
                            }
                        }
                    }

                    // Prominent Smart Search Bar
                    item(key = "search_bar") {
                        SearchInputBar(
                            query = query,
                            onQueryChange = onQueryChange,
                            searching = searching,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp),
                        )
                    }

                    // Live AI Queue / Progress Banner with Cancel
                    if (aiState.isBusy) {
                        item(key = "ai_banner") {
                            AiQueueBanner(
                                state = aiState,
                                onProcessNow = onProcessPendingNow,
                                onCancel = onCancelAi,
                                modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
                            )
                        }
                    }

                    // Filter chips (including Transcribed & removable Contact filter)
                    if (!isSearchActive && (stats.hasFilterChips || contactFilter != null)) {
                        item(key = "filter_chips") {
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .horizontalScroll(rememberScrollState())
                                    .padding(horizontal = 16.dp, vertical = 4.dp),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                if (contactFilter != null) {
                                    FilterChip(
                                        selected = true,
                                        onClick = { onContactFilterChange(null) },
                                        label = { Text("Calls with ${contactFilter.displayName}") },
                                        trailingIcon = {
                                            Icon(
                                                painter = painterResource(R.drawable.ic_close),
                                                contentDescription = "Clear contact filter",
                                                modifier = Modifier.size(16.dp),
                                            )
                                        },
                                    )
                                }
                                for (chip in DirectionFilter.entries) {
                                    val count = when (chip) {
                                        DirectionFilter.ALL -> stats.totalCount
                                        DirectionFilter.TRANSCRIBED -> stats.transcribedCount
                                        DirectionFilter.STARRED -> stats.starredCount
                                        DirectionFilter.INCOMING -> stats.incomingCount
                                        DirectionFilter.OUTGOING -> stats.outgoingCount
                                    }
                                    if (chip == DirectionFilter.ALL || count > 0 || directionFilter == chip) {
                                        FilterChip(
                                            selected = directionFilter == chip,
                                            onClick = { onDirectionFilterChange(chip) },
                                            label = {
                                                Text(
                                                    if (chip == DirectionFilter.TRANSCRIBED && count > 0) {
                                                        "${chip.label} ($count)"
                                                    } else {
                                                        chip.label
                                                    }
                                                )
                                            },
                                        )
                                    }
                                }
                            }
                        }
                    }

                    // Search Results OR Grouped Calls Timeline
                    if (isSearchActive) {
                        val hits = searchHits.orEmpty()
                        if (searching && hits.isEmpty()) {
                            item(key = "searching_state") {
                                Box(
                                    modifier = Modifier.fillMaxWidth().padding(vertical = 40.dp),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    CircularProgressIndicator(modifier = Modifier.size(28.dp))
                                }
                            }
                        } else if (hits.isEmpty()) {
                            item(key = "no_search_hits") {
                                EmptyTimelineState(
                                    title = "No matching calls",
                                    subtitle = "Try another caller name, topic, or transcript phrase.",
                                )
                            }
                        } else {
                            items(hits, key = { "hit_${it.recording.id}" }) { hit ->
                                SmartSearchHitCard(
                                    hit = hit,
                                    onOpenCall = { rec, ts ->
                                        onOpenCall(rec.id, ts, query.trim())
                                    },
                                    onPlayFrom = onPlayFromSearch,
                                )
                            }
                        }
                    } else if (entries.isEmpty()) {
                        item(key = "empty_list") {
                            EmptyTimelineState(
                                title = if (contactFilter != null || directionFilter != DirectionFilter.ALL) {
                                    "No calls in this filter"
                                } else {
                                    "No recordings yet"
                                },
                                subtitle = if (status.hasRecordingsAccess) {
                                    "Pull down to scan Recordings/CallRecordings."
                                } else {
                                    "Finish Setup to connect your GrapheneOS CallRecordings folder."
                                },
                            )
                        }
                    } else {
                        items(
                            items = entries,
                            key = { entry ->
                                when (entry) {
                                    is RecordingsListEntry.DayHeader -> "day_${entry.dayMs}"
                                    is RecordingsListEntry.CallItem -> "call_${entry.item.recording.id}"
                                }
                            },
                            contentType = { entry ->
                                when (entry) {
                                    is RecordingsListEntry.DayHeader -> 0
                                    is RecordingsListEntry.CallItem -> 1
                                }
                            },
                        ) { entry ->
                            when (entry) {
                                is RecordingsListEntry.DayHeader -> DaySectionHeader(entry)
                                is RecordingsListEntry.CallItem -> CallTimelineRow(
                                    entry = entry,
                                    isPlayingThis = activePlayerRecording?.id == entry.item.recording.id && isPlayerPlaying,
                                    onOpenCall = { onOpenCall(entry.item.recording.id, null, null) },
                                    onTapAvatar = {
                                        val rec = entry.item.recording
                                        onContactFilterChange(ContactFilter(rec.title, rec.number))
                                    },
                                    onQuickPlay = { onQuickPlay(entry.item.recording) },
                                )
                            }
                        }
                    }
                }

                // Right-edge Month Scrubber (#8)
                if (!isSearchActive && entries.size >= 15) {
                    FastScroller(
                        listState = listState,
                        itemCount = entries.size,
                        monthLabelForIndex = { idx ->
                            when (val e = entries.getOrNull(idx)) {
                                is RecordingsListEntry.DayHeader -> e.monthLabel
                                is RecordingsListEntry.CallItem -> e.item.monthLabel
                                null -> null
                            }
                        },
                        modifier = Modifier.align(Alignment.CenterEnd),
                    )
                }
            }
        }
    }
}

@Composable
private fun NetworkStillOnBanner(
    onOpenNetworkSettings: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = MaterialTheme.colorScheme.tertiaryContainer,
        modifier = modifier.fillMaxWidth(),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_shield),
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onTertiaryContainer,
                modifier = Modifier.size(18.dp),
            )
            Spacer(Modifier.width(10.dp))
            Text(
                text = "Network is ON. Turn it back off in App Info for 100% offline use.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onTertiaryContainer,
                modifier = Modifier.weight(1f),
            )
            Spacer(Modifier.width(8.dp))
            TextButton(onClick = onOpenNetworkSettings) {
                Text("Disable")
            }
        }
    }
}

@Composable
private fun SearchInputBar(
    query: String,
    onQueryChange: (String) -> Unit,
    searching: Boolean,
    modifier: Modifier = Modifier,
) {
    Surface(
        shape = RoundedCornerShape(28.dp),
        color = MaterialTheme.colorScheme.surfaceContainerHigh,
        modifier = modifier.fillMaxWidth().height(48.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxSize().padding(horizontal = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Icon(
                painter = painterResource(R.drawable.ic_search),
                contentDescription = "Search",
                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.size(20.dp),
            )
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) {
                if (query.isEmpty()) {
                    Text(
                        text = "Search calls, topics, or transcripts…",
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                BasicTextField(
                    value = query,
                    onValueChange = onQueryChange,
                    singleLine = true,
                    textStyle = MaterialTheme.typography.bodyMedium.copy(
                        color = MaterialTheme.colorScheme.onSurface,
                        textDirection = TextDirection.Content,
                    ),
                    cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
                    modifier = Modifier.fillMaxWidth(),
                )
            }
            if (searching) {
                CircularProgressIndicator(strokeWidth = 2.dp, modifier = Modifier.size(16.dp))
            } else if (query.isNotEmpty()) {
                IconButton(onClick = { onQueryChange("") }, modifier = Modifier.size(28.dp)) {
                    Icon(
                        painter = painterResource(R.drawable.ic_close),
                        contentDescription = "Clear search",
                        modifier = Modifier.size(18.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun AiQueueBanner(
    state: ProcessingState,
    onProcessNow: () -> Unit,
    onCancel: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val headline = when {
        state.isWaitingOnPower && state.waitingReason != null ->
            AiPowerConstraint.waitingCompactHint(state.waitingReason, state.batteryPercent)
        state.detailLabel != null -> state.detailLabel
        state.activeStage == AiStatus.TRANSCRIBING -> "Transcribing on device…"
        state.activeStage == AiStatus.SUMMARIZING -> "Summarizing on device…"
        state.activeStage == AiStatus.INDEXING -> "Indexing for Smart Search…"
        else -> "Queued (${state.pendingCount})"
    }

    Surface(
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f),
        modifier = modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(
                    modifier = Modifier.weight(1f),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        painter = painterResource(R.drawable.ic_sparkle),
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.size(16.dp),
                    )
                    Text(
                        text = headline,
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                }
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    if (state.isWaitingOnPower) {
                        TextButton(onClick = onProcessNow, contentPadding = PaddingValues(horizontal = 8.dp)) {
                            Text("Process now")
                        }
                    }
                    TextButton(
                        onClick = onCancel,
                        colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        contentPadding = PaddingValues(horizontal = 8.dp),
                    ) {
                        Text("Cancel")
                    }
                }
            }
            if (!state.isWaitingOnPower) {
                val p = state.progress
                if (p != null) {
                    LinearProgressIndicator(
                        progress = { p.coerceIn(0f, 1f) },
                        modifier = Modifier.fillMaxWidth().height(4.dp),
                        strokeCap = StrokeCap.Round,
                    )
                } else {
                    LinearProgressIndicator(
                        modifier = Modifier.fillMaxWidth().height(4.dp),
                        strokeCap = StrokeCap.Round,
                    )
                }
            }
        }
    }
}

@Composable
private fun DaySectionHeader(header: RecordingsListEntry.DayHeader) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 20.dp, end = 20.dp, top = 16.dp, bottom = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = header.label,
            style = MaterialTheme.typography.labelLarge,
            color = MaterialTheme.colorScheme.primary,
        )
        Text(
            text = header.countLabel,
            style = MaterialTheme.typography.labelSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun CallTimelineRow(
    entry: RecordingsListEntry.CallItem,
    isPlayingThis: Boolean,
    onOpenCall: () -> Unit,
    onTapAvatar: () -> Unit,
    onQuickPlay: () -> Unit,
) {
    val item = entry.item
    val rec = item.recording
    val shape = RoundedCornerShape(
        topStart = if (entry.isFirstInGroup) 20.dp else 4.dp,
        topEnd = if (entry.isFirstInGroup) 20.dp else 4.dp,
        bottomStart = if (entry.isLastInGroup) 20.dp else 4.dp,
        bottomEnd = if (entry.isLastInGroup) 20.dp else 4.dp,
    )

    val isProcessing = rec.aiStatus in setOf(
        AiStatus.QUEUED,
        AiStatus.TRANSCRIBING,
        AiStatus.SUMMARIZING,
        AiStatus.INDEXING,
    )

    Surface(
        shape = shape,
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp)
            .clip(shape)
            .clickable(onClick = onOpenCall),
    ) {
        Column {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 14.dp, vertical = 13.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                // Avatar — tap to filter "Calls with <Person>"
                Box(
                    modifier = Modifier
                        .size(42.dp)
                        .clip(CircleShape)
                        .background(
                            if (item.hasTranscript) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.surfaceContainerHigh
                            }
                        )
                        .clickable(onClick = onTapAvatar),
                    contentAlignment = Alignment.Center,
                ) {
                    if (item.initials != null) {
                        Text(
                            text = item.initials,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = if (item.hasTranscript) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                        )
                    } else {
                        Icon(
                            painter = painterResource(
                                when (rec.direction) {
                                    Direction.INCOMING -> R.drawable.ic_call_in
                                    Direction.OUTGOING -> R.drawable.ic_call_out
                                    Direction.UNKNOWN -> R.drawable.ic_phone
                                }
                            ),
                            contentDescription = null,
                            tint = if (item.hasTranscript) {
                                MaterialTheme.colorScheme.onPrimaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            },
                            modifier = Modifier.size(18.dp),
                        )
                    }
                }

                // Main text column: Caller + unmistakable AI Topic / Transcribed vs Not transcribed
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Text(
                            text = item.title,
                            style = MaterialTheme.typography.titleSmall.copy(textDirection = TextDirection.Content),
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f, fill = false),
                        )
                        if (rec.starred) {
                            Icon(
                                painter = painterResource(R.drawable.ic_star_filled),
                                contentDescription = "Starred",
                                tint = MaterialTheme.colorScheme.primary,
                                modifier = Modifier.size(14.dp),
                            )
                        }
                    }

                    // Line 2: Clear unmistakable AI state
                    when {
                        isProcessing -> {
                            val stageText = when (rec.aiStatus) {
                                AiStatus.QUEUED -> "Queued for AI…"
                                AiStatus.TRANSCRIBING -> "Transcribing…"
                                AiStatus.SUMMARIZING -> "Summarizing…"
                                AiStatus.INDEXING -> "Indexing…"
                                else -> "Processing…"
                            }
                            Text(
                                text = stageText,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.primary,
                                fontWeight = FontWeight.Medium,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        item.hasTranscript -> {
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(6.dp),
                            ) {
                                Icon(
                                    painter = painterResource(R.drawable.ic_sparkle),
                                    contentDescription = "Transcribed",
                                    tint = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.size(13.dp),
                                )
                                Text(
                                    text = item.previewLine ?: "Transcribed",
                                    style = MaterialTheme.typography.bodySmall.copy(textDirection = TextDirection.Content),
                                    color = MaterialTheme.colorScheme.onSurface,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                        rec.aiStatus == AiStatus.ERROR -> {
                            Text(
                                text = "Transcription failed — tap to retry",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.error,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                        else -> {
                            Text(
                                text = "Not transcribed",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
                                maxLines = 1,
                            )
                        }
                    }

                    // Line 3: Time, direction icon & duration
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        if (rec.direction != Direction.UNKNOWN) {
                            Icon(
                                painter = painterResource(
                                    if (rec.direction == Direction.INCOMING) R.drawable.ic_call_in else R.drawable.ic_call_out
                                ),
                                contentDescription = rec.direction.name,
                                tint = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.size(12.dp),
                            )
                        }
                        Text(
                            text = "${item.subtitleText}  ·  ${item.durationText}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }

                // Right action: Unmistakable status pill + immediate Play button
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    if (item.hasTranscript) {
                        Surface(
                            shape = RoundedCornerShape(999.dp),
                            color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.75f),
                        ) {
                            Text(
                                text = "Notes",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                            )
                        }
                    }
                    IconButton(onClick = onQuickPlay, modifier = Modifier.size(36.dp)) {
                        Icon(
                            painter = painterResource(if (isPlayingThis) R.drawable.ic_pause else R.drawable.ic_play),
                            contentDescription = if (isPlayingThis) "Pause" else "Play",
                            tint = if (isPlayingThis) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.size(20.dp),
                        )
                    }
                }
            }

            if (!entry.isLastInGroup) {
                HorizontalDivider(
                    modifier = Modifier.padding(start = 68.dp, end = 16.dp),
                    color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.4f),
                )
            }
        }
    }
}

@Composable
private fun EmptyTimelineState(
    title: String,
    subtitle: String,
) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 32.dp, vertical = 56.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Text(title, style = MaterialTheme.typography.titleMedium)
        Text(
            text = subtitle,
            style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

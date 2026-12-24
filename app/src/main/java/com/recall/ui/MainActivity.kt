package com.recall.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.recall.ai.NetworkGuard
import com.recall.app
import kotlinx.coroutines.delay

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            AppRoot()
        }
    }
}

private enum class NavDestination { SETUP, CALLS, CALL_DETAIL, SETTINGS, CORRECTIONS, DIAGNOSTICS }

@Composable
private fun AppRoot() {
    val context = LocalContext.current
    val app = context.app
    val settings by app.settings.flow.collectAsStateWithLifecycle()

    var status by remember { mutableStateOf(readSetupStatus(context)) }
    var networkStatus by remember { mutableStateOf(NetworkGuard.readStatus(context)) }

    var destination by rememberSaveable {
        val initial = if (!settings.setupCompleted && !readSetupStatus(context).hasRecordingsAccess) {
            NavDestination.SETUP
        } else {
            NavDestination.CALLS
        }
        mutableStateOf(initial)
    }
    var detailRecordingId by rememberSaveable { mutableStateOf<Long?>(null) }
    var detailJumpMs by rememberSaveable { mutableStateOf<Long?>(null) }
    var detailHighlightQuery by rememberSaveable { mutableStateOf<String?>(null) }
    var contactFilter by remember { mutableStateOf<ContactFilter?>(null) }

    val stateHolder = rememberSaveableStateHolder()

    val refreshEnvironment = {
        status = readSetupStatus(context)
        networkStatus = NetworkGuard.readStatus(context)
    }

    // Hoisted player progress ticker survives navigation between Calls, Call Detail, and Settings.
    val player = app.player
    LaunchedEffect(player.isPlaying, player.currentId) {
        while (player.isPlaying) {
            player.tick()
            delay(200)
        }
    }

    LifecycleResumeEffect(Unit) {
        refreshEnvironment()
        if (readSetupStatus(context).hasRecordingsAccess) {
            app.syncRecordingsAsync(force = false)
        }
        onPauseOrDispose { }
    }

    RecallTheme(useDynamicColor = settings.useDynamicColor) {
        AnimatedContent(
            targetState = destination,
            transitionSpec = {
                val forward = targetState.ordinal > initialState.ordinal
                val slideOffset: (Int) -> Int = { fullWidth -> if (forward) fullWidth / 5 else -fullWidth / 5 }
                val exitOffset: (Int) -> Int = { fullWidth -> if (forward) -fullWidth / 6 else fullWidth / 6 }
                (fadeIn(tween(200)) + slideInHorizontally(tween(220), initialOffsetX = slideOffset)) togetherWith
                    (fadeOut(tween(150)) + slideOutHorizontally(tween(200), targetOffsetX = exitOffset))
            },
            label = "recall-nav",
        ) { activeScreen ->
            stateHolder.SaveableStateProvider(activeScreen.name) {
                when (activeScreen) {
                    NavDestination.SETUP -> {
                        if (settings.setupCompleted) {
                            BackHandler { destination = NavDestination.CALLS }
                        }
                        SetupScreen(
                            status = status,
                            networkStatus = networkStatus,
                            onStatusChanged = {
                                refreshEnvironment()
                                if (readSetupStatus(context).hasRecordingsAccess) {
                                    app.syncRecordingsAsync(force = true)
                                }
                            },
                            onFinishSetup = {
                                app.settings.update { it.copy(setupCompleted = true) }
                                if (readSetupStatus(context).hasRecordingsAccess) {
                                    app.syncRecordingsAsync(force = true)
                                }
                                destination = NavDestination.CALLS
                            },
                        )
                    }

                    NavDestination.CALLS -> {
                        CallsScreen(
                            status = status,
                            networkStatus = networkStatus,
                            contactFilter = contactFilter,
                            onContactFilterChange = { contactFilter = it },
                            onOpenCall = { id, jumpMs, highlight ->
                                detailRecordingId = id
                                detailJumpMs = jumpMs
                                detailHighlightQuery = highlight
                                destination = NavDestination.CALL_DETAIL
                            },
                            onOpenSettings = { destination = NavDestination.SETTINGS },
                            onOpenSetup = { destination = NavDestination.SETUP },
                        )
                    }

                    NavDestination.CALL_DETAIL -> {
                        BackHandler { destination = NavDestination.CALLS }
                        val recId = detailRecordingId
                        if (recId == null) {
                            destination = NavDestination.CALLS
                        } else {
                            CallDetailScreen(
                                recordingId = recId,
                                initialJumpMs = detailJumpMs,
                                highlightQuery = detailHighlightQuery,
                                onBack = { destination = NavDestination.CALLS },
                                onFilterByContact = { cf ->
                                    contactFilter = cf
                                    destination = NavDestination.CALLS
                                },
                                onOpenSettings = { destination = NavDestination.SETTINGS },
                            )
                        }
                    }

                    NavDestination.SETTINGS -> {
                        BackHandler { destination = NavDestination.CALLS }
                        SettingsScreen(
                            status = status,
                            networkStatus = networkStatus,
                            onStatusChanged = {
                                refreshEnvironment()
                                if (readSetupStatus(context).hasRecordingsAccess) {
                                    app.syncRecordingsAsync(force = true)
                                }
                            },
                            onBack = { destination = NavDestination.CALLS },
                            onOpenCorrections = { destination = NavDestination.CORRECTIONS },
                            onOpenSetup = { destination = NavDestination.SETUP },
                            onOpenDiagnostics = { destination = NavDestination.DIAGNOSTICS },
                        )
                    }

                    NavDestination.CORRECTIONS -> {
                        BackHandler { destination = NavDestination.SETTINGS }
                        CorrectionsScreen(onBack = { destination = NavDestination.SETTINGS })
                    }

                    NavDestination.DIAGNOSTICS -> {
                        BackHandler { destination = NavDestination.SETTINGS }
                        DiagnosticsScreen(onBack = { destination = NavDestination.SETTINGS })
                    }
                }
            }
        }
    }
}

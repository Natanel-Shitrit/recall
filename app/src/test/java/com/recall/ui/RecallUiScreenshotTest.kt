package com.recall.ui

import android.graphics.Bitmap
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.ui.graphics.asAndroidBitmap
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.junit4.createComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.onRoot
import androidx.compose.ui.test.performClick
import com.recall.ai.CorrectionRule
import com.recall.ai.DownloadableModelId
import com.recall.ai.ModelDownloadPhase
import com.recall.ai.ModelDownloadState
import com.recall.ai.NetworkStatus
import com.recall.ai.ProcessingState
import com.recall.data.AiStatus
import com.recall.data.AppSettings
import com.recall.data.Direction
import com.recall.data.Recording
import com.recall.data.TranscriptSegment
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Locale
import java.util.TimeZone

/**
 * Automated JVM Compose UI + PNG screenshot test suite.
 *
 * Renders every primary screen (Setup, Calls with Hebrew RTL, Call Detail untranscribed/processing/
 * transcribed, Settings offline, and Common Corrections) into `app/build/screenshots/` so agents
 * can visually inspect layout, RTL alignment, contrast, and interaction contracts without manual
 * phone testing.
 */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(sdk = [34], qualifiers = "w412dp-h915dp-xxhdpi")
class RecallUiScreenshotTest {

    @get:Rule
    val composeRule = createComposeRule()

    private val utc = TimeZone.getTimeZone("UTC")
    private val timeFmt = SimpleDateFormat("HH:mm", Locale.US).apply { timeZone = utc }

    private fun saveScreenshot(fileName: String) {
        composeRule.waitForIdle()
        val dir = File("build/screenshots").apply { mkdirs() }
        val bmp = composeRule.onRoot().captureToImage().asAndroidBitmap()
        FileOutputStream(File(dir, fileName)).use { out ->
            bmp.compress(Bitmap.CompressFormat.PNG, 100, out)
        }
    }

    private fun sampleHebrewTranscribedCall(): Recording = Recording(
        id = 101L,
        uri = "content://test/101",
        fileName = "CallRecording_101.ogg",
        mimeType = "audio/ogg",
        startedAt = 1_765_000_000_000L,
        durationMs = 185_000L,
        direction = Direction.INCOMING,
        number = "+972501234567",
        name = "דני כהן",
        sizeBytes = 310_000L,
        lastModified = 1_765_000_000_000L,
        starred = true,
        topic = "תיאום משלוח והתקנה למחר",
        summary = "דני אישר שהטכנאי יגיע מחר בין 10:00 ל-12:00 עם הציוד החדש ויתקשר חצי שעה לפני ההגעה.",
        keyPoints = listOf(
            "הטכנאי מגיע מחר בין 10:00 ל-12:00",
            "יתקשר 30 דקות לפני ההגעה",
            "להכין גישה לארון התקשורת",
        ),
        transcript = "היי דני, מתי הטכנאי מגיע מחר? מחר בין עשר לשתיים עשרה, נתקשר חצי שעה לפני.",
        segments = listOf(
            TranscriptSegment("היי דני, מתי הטכנאי מגיע מחר?", 0L, 4_200L, speaker = 0),
            TranscriptSegment("מחר בין עשר לשתיים עשרה, נתקשר חצי שעה לפני ההגעה.", 4_500L, 10_400L, speaker = 1),
            TranscriptSegment("מעולה, אשאיר גישה פתוחה לארון התקשורת. תודה!", 10_800L, 15_000L, speaker = 0),
        ),
        ownerSpeaker = 0,
        aiStatus = AiStatus.DONE,
    )

    private fun sampleUntranscribedCall(): Recording = Recording(
        id = 102L,
        uri = "content://test/102",
        fileName = "CallRecording_102.ogg",
        mimeType = "audio/ogg",
        startedAt = 1_764_995_000_000L,
        durationMs = 74_000L,
        direction = Direction.OUTGOING,
        number = "+972529876543",
        name = "Maya Levi",
        sizeBytes = 120_000L,
        lastModified = 1_764_995_000_000L,
        aiStatus = AiStatus.NONE,
    )

    @Test
    fun setupScreen_offlineStateAndStartGating() {
        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                SetupScreenContent(
                    status = SetupStatus(folderSelected = false, mediaAudioGranted = false, callDetails = false),
                    settings = AppSettings(),
                    networkStatus = NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false),
                    downloads = emptyMap(),
                    onChooseFolder = {},
                    onGrantAudio = {},
                    onOpenNetworkSettings = {},
                    onDownloadModel = { _, _ -> },
                    onCancelDownload = {},
                    onImportStt = {},
                    onImportDiarization = {},
                    onImportLlm = {},
                    onImportEmbed = {},
                    onGrantCallDetails = {},
                    onStart = {},
                )
            }
        }

        composeRule.onNodeWithText("Welcome to Recall").assertIsDisplayed()
        composeRule.onNodeWithText("Enable Network in App Info").assertIsDisplayed()
        composeRule.onNodeWithText("Choose CallRecordings folder first").assertIsNotEnabled()
        saveScreenshot("01_setup_offline.png")
    }

    @Test
    fun callsScreen_distinguishesTranscribedVsUntranscribedAndSupportsCancel() {
        val calls = listOf(
            sampleHebrewTranscribedCall(),
            sampleUntranscribedCall(),
            sampleUntranscribedCall().copy(
                id = 103L,
                name = "Dr. Avi Ben-David",
                startedAt = 1_764_900_000_000L,
                aiStatus = AiStatus.TRANSCRIBING,
            ),
        )
        val (displayItems, stats) = RecordingsListBuilder.buildDisplayItems(calls, timeFmt, utc, Locale.US)
        val entries = RecordingsListBuilder.buildEntries(displayItems, "", DirectionFilter.ALL, 1_765_001_000_000L, utc, Locale.US)
        var cancelled = false

        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                CallsScreenContent(
                    status = SetupStatus(folderSelected = true, mediaAudioGranted = false, callDetails = true),
                    settings = AppSettings(sttModelPath = "/models/stt_ivrit"),
                    stats = stats,
                    entries = entries,
                    query = "",
                    onQueryChange = {},
                    directionFilter = DirectionFilter.ALL,
                    onDirectionFilterChange = {},
                    contactFilter = null,
                    onContactFilterChange = {},
                    searchHits = null,
                    searching = false,
                    scanning = false,
                    aiState = ProcessingState(
                        activeRecordingId = 103L,
                        activeStage = AiStatus.TRANSCRIBING,
                        detailLabel = "Transcribing part 2 of 4…",
                        progress = 0.48f,
                        pendingCount = 1,
                    ),
                    networkStatus = NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false),
                    showNetworkReminder = false,
                    activePlayerRecording = null,
                    isPlayerPlaying = false,
                    playerPositionMs = 0,
                    playerDurationMs = 0,
                    onRefresh = {},
                    onOpenCall = { _, _, _ -> },
                    onQuickPlay = {},
                    onPlayFromSearch = { _, _ -> },
                    onStopPlayer = {},
                    onProcessPendingNow = {},
                    onCancelAi = { cancelled = true },
                    onOpenNetworkSettings = {},
                    onOpenSettings = {},
                    onOpenSetup = {},
                )
            }
        }

        composeRule.onNodeWithText("תיאום משלוח והתקנה למחר").assertIsDisplayed()
        composeRule.onNodeWithText("Notes").assertIsDisplayed()
        composeRule.onNodeWithText("Not transcribed").assertIsDisplayed()
        composeRule.onNodeWithText("Cancel").performClick()
        assertTrue(cancelled)
        saveScreenshot("02_calls_hebrew_rtl.png")
    }

    @Test
    fun callDetail_untranscribedAllowsImmediatePlayback() {
        var played = false
        val rec = sampleUntranscribedCall()

        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                CallDetailScreenContent(
                    recording = rec,
                    customNames = emptyMap(),
                    hasSttModel = true,
                    hasLlmModel = true,
                    aiState = ProcessingState(),
                    playerState = PlayerBarUiState(
                        isCurrentRecording = false,
                        isPlaying = false,
                        isPreparing = false,
                        positionMs = 0,
                        durationMs = rec.durationMs.toInt(),
                        speed = 1.0f,
                    ),
                    myVoiceSampleCount = 0,
                    initialJumpMs = null,
                    highlightQuery = null,
                    onBack = {},
                    onToggleStar = {},
                    onTogglePlay = { played = true },
                    onSeekTo = {},
                    onSkipBy = {},
                    onCycleSpeed = {},
                    onProcess = {},
                    onResummarize = {},
                    onProcessNow = {},
                    onCancelAi = {},
                    onOpenSettings = {},
                    onMarkSpeakerAsMe = {},
                    onUnmarkSpeakerAsMe = {},
                    onRenameSpeaker = { _, _ -> },
                    onMergeSpeakers = { _, _ -> },
                    onEditTurnText = { _, _ -> },
                    onSplitTurnAtWord = { _, _, _, _ -> },
                    onReassignTurnSpeaker = { _, _ -> },
                    onCopyText = { _, _ -> },
                    onShareTranscript = {},
                    onSaveExport = {},
                    onShareAudio = {},
                    onCallBack = {},
                    onFilterByContact = {},
                    onShowInfo = {},
                    onRequestDelete = {},
                )
            }
        }

        composeRule.onNodeWithText("Not transcribed yet").assertIsDisplayed()
        composeRule.onNodeWithText("Transcribe & Summarize").assertIsEnabled()
        composeRule.onNodeWithContentDescription("Play").assertIsDisplayed().performClick()
        assertTrue(played)
        saveScreenshot("03_detail_untranscribed_player.png")
    }

    @Test
    fun callDetail_processingShowsAlwaysAvailableCancel() {
        var cancelled = false
        val rec = sampleUntranscribedCall().copy(aiStatus = AiStatus.SUMMARIZING)

        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                CallDetailScreenContent(
                    recording = rec,
                    customNames = emptyMap(),
                    hasSttModel = true,
                    hasLlmModel = true,
                    aiState = ProcessingState(
                        activeRecordingId = rec.id,
                        activeStage = AiStatus.SUMMARIZING,
                        detailLabel = "Summarizing call & key points…",
                        progress = 0.82f,
                        pendingCount = 1,
                    ),
                    playerState = PlayerBarUiState(
                        isCurrentRecording = false,
                        isPlaying = false,
                        isPreparing = false,
                        positionMs = 0,
                        durationMs = rec.durationMs.toInt(),
                        speed = 1.25f,
                    ),
                    myVoiceSampleCount = 1,
                    initialJumpMs = null,
                    highlightQuery = null,
                    onBack = {},
                    onToggleStar = {},
                    onTogglePlay = {},
                    onSeekTo = {},
                    onSkipBy = {},
                    onCycleSpeed = {},
                    onProcess = {},
                    onResummarize = {},
                    onProcessNow = {},
                    onCancelAi = { cancelled = true },
                    onOpenSettings = {},
                    onMarkSpeakerAsMe = {},
                    onUnmarkSpeakerAsMe = {},
                    onRenameSpeaker = { _, _ -> },
                    onMergeSpeakers = { _, _ -> },
                    onEditTurnText = { _, _ -> },
                    onSplitTurnAtWord = { _, _, _, _ -> },
                    onReassignTurnSpeaker = { _, _ -> },
                    onCopyText = { _, _ -> },
                    onShareTranscript = {},
                    onSaveExport = {},
                    onShareAudio = {},
                    onCallBack = {},
                    onFilterByContact = {},
                    onShowInfo = {},
                    onRequestDelete = {},
                )
            }
        }

        composeRule.onNodeWithText("Summarizing call & key points…").assertIsDisplayed()
        composeRule.onNodeWithText("Cancel").assertIsDisplayed().performClick()
        assertTrue(cancelled)
        saveScreenshot("04_detail_processing_cancel.png")
    }

    @Test
    fun callDetail_hebrewTranscribedShowsTopicSummaryAndSpeakers() {
        val rec = sampleHebrewTranscribedCall()

        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                CallDetailScreenContent(
                    recording = rec,
                    customNames = emptyMap(),
                    hasSttModel = true,
                    hasLlmModel = true,
                    aiState = ProcessingState(),
                    playerState = PlayerBarUiState(
                        isCurrentRecording = true,
                        isPlaying = true,
                        isPreparing = false,
                        positionMs = 5_400,
                        durationMs = rec.durationMs.toInt(),
                        speed = 1.5f,
                    ),
                    myVoiceSampleCount = 2,
                    initialJumpMs = null,
                    highlightQuery = "הטכנאי",
                    onBack = {},
                    onToggleStar = {},
                    onTogglePlay = {},
                    onSeekTo = {},
                    onSkipBy = {},
                    onCycleSpeed = {},
                    onProcess = {},
                    onResummarize = {},
                    onProcessNow = {},
                    onCancelAi = {},
                    onOpenSettings = {},
                    onMarkSpeakerAsMe = {},
                    onUnmarkSpeakerAsMe = {},
                    onRenameSpeaker = { _, _ -> },
                    onMergeSpeakers = { _, _ -> },
                    onEditTurnText = { _, _ -> },
                    onSplitTurnAtWord = { _, _, _, _ -> },
                    onReassignTurnSpeaker = { _, _ -> },
                    onCopyText = { _, _ -> },
                    onShareTranscript = {},
                    onSaveExport = {},
                    onShareAudio = {},
                    onCallBack = {},
                    onFilterByContact = {},
                    onShowInfo = {},
                    onRequestDelete = {},
                )
            }
        }

        composeRule.onNodeWithText("תיאום משלוח והתקנה למחר").assertIsDisplayed()
        composeRule.onNodeWithText("Summary").assertIsDisplayed()
        composeRule.onNodeWithText("1.5x").assertIsDisplayed()
        saveScreenshot("05_detail_hebrew_transcribed.png")
    }

    @Test
    fun settingsAndCorrectionsRenderCleanly() {
        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                SettingsScreenContent(
                    status = SetupStatus(folderSelected = true, mediaAudioGranted = false, callDetails = true),
                    settings = AppSettings(
                        folderTreeUri = "content://tree/test",
                        folderDisplayName = "Recordings/CallRecordings",
                        sttModelPath = "/models/stt_ivrit-whisper-large-v3-turbo",
                        sttModelName = "ivrit.ai Whisper Large v3 Turbo",
                        llmModelPath = "/models/llm_gemma3.gguf",
                        llmModelName = "Gemma 3 4B IT (Q4_K_M)",
                    ),
                    networkStatus = NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false),
                    myVoiceSampleCount = 3,
                    correctionRuleCount = 4,
                    onBack = {},
                    onOpenNetworkSettings = {},
                    onChooseFolder = {},
                    onScanNow = {},
                    onToggleMediaStore = {},
                    onToggleDynamicColor = {},
                    onForgetMyVoice = {},
                    onOpenCorrections = {},
                    onOpenSetup = {},
                    onOpenDiagnostics = {},
                    aiSection = {
                        AiSettingsSectionContent(
                            settings = AppSettings(
                                sttModelPath = "/models/stt_ivrit-whisper-large-v3-turbo",
                                sttModelName = "ivrit.ai Whisper Large v3 Turbo",
                            ),
                            aiState = ProcessingState(),
                            downloads = mapOf(
                                DownloadableModelId.DIARIZATION to ModelDownloadState(
                                    phase = ModelDownloadPhase.DOWNLOADING,
                                    bytesDownloaded = 45_000_000L,
                                    totalBytes = 110_917_716L,
                                    detail = "Downloading file 2 of 2…",
                                )
                            ),
                            networkStatus = NetworkStatus(hasNetworkAccess = false, isWifi = false, isUnmetered = false),
                            importingSlot = null,
                            socModel = "Tensor G4",
                            ramGb = "16.0 GB RAM",
                            hasTensorNpuDispatch = false,
                            sttDescriptor = null,
                            sttSize = 994_000_000L,
                            diarizationBadge = null,
                            diarizationSize = 0L,
                            llmSize = 0L,
                            embedSize = 0L,
                            onDownloadModel = { _, _ -> },
                            onCancelDownload = {},
                            onOpenNetworkSettings = {},
                            onImportSttFolder = {},
                            onImportDiarFolder = {},
                            onImportLlmFile = {},
                            onImportEmbedFile = {},
                            onRemoveSlot = {},
                            onUpdateSettings = {},
                            onEnqueueAllUnprocessed = {},
                            onProcessPendingNow = {},
                            onCancelAi = {},
                        )
                    },
                )
            }
        }

        composeRule.onNodeWithText("100% Offline · Network Off").assertIsDisplayed()
        composeRule.onNodeWithText("Enable Network in App Info").assertIsDisplayed()
        saveScreenshot("06_settings_offline.png")
    }

    @Test
    fun correctionsScreenRendersHebrewAndEnglishRules() {
        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                CorrectionsScreenContent(
                    rules = listOf(
                        CorrectionRule(1L, "גוגל קלאוד", "Google Cloud"),
                        CorrectionRule(2L, "natan", "Natanel"),
                    ),
                    onBack = {},
                    onAddRule = { _, _, _ -> },
                    onDeleteRule = {},
                )
            }
        }

        composeRule.onNodeWithText("Common corrections").assertIsDisplayed()
        composeRule.onNodeWithText("→ Google Cloud").assertIsDisplayed()
        saveScreenshot("07_corrections.png")
    }

    @Test
    fun fastScrollerMonthPillRendersHorizontallyOnSingleLine() {
        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                val listState = androidx.compose.foundation.lazy.rememberLazyListState()
                androidx.compose.foundation.layout.Box(
                    modifier = androidx.compose.ui.Modifier.fillMaxSize()
                ) {
                    FastScroller(
                        listState = listState,
                        itemCount = 40,
                        monthLabelForIndex = { "Dec 2026" },
                        previewDragging = true,
                    )
                }
            }
        }

        val pillBounds = composeRule.onNodeWithText("Dec 2026")
            .assertIsDisplayed()
            .fetchSemanticsNode()
            .boundsInRoot
        assertTrue(
            "Expected horizontal month pill (width=${pillBounds.width}, height=${pillBounds.height})",
            pillBounds.width > pillBounds.height * 1.8f,
        )
        saveScreenshot("08_fast_scroller_pill.png")
    }

    @Test
    fun splitTurnSheetRendersHebrewRtlWithColorCodedPreview() {
        val words = listOf("היי", "דני", "מתי", "הטכנאי", "מגיע", "מחר", "בין", "עשר", "לשתיים", "עשרה")
        var confirmedSplit: Triple<Int, Int, Int>? = null

        composeRule.setContent {
            RecallTheme(useDynamicColor = false) {
                androidx.compose.material3.Surface(
                    color = androidx.compose.material3.MaterialTheme.colorScheme.surfaceContainerLow,
                ) {
                    SplitTurnSheetContent(
                        words = words,
                        turnStartMs = 4_000L,
                        turnEndMs = 14_000L,
                        initialBeforeSpeaker = 0,
                        initialAfterSpeaker = 1,
                        availableSpeakers = listOf(0, 1, 2),
                        labelFor = { sp -> if (sp == 0) "You" else if (sp == 1) "דני כהן" else "Speaker 3" },
                        onPreviewAudioMs = {},
                        onConfirmSplit = { idx, b, a -> confirmedSplit = Triple(idx, b, a) },
                        onDismiss = {},
                    )
                }
            }
        }

        composeRule.onNodeWithText("Result preview").assertIsDisplayed()
        // Tap "מחר" (index 5) and confirm split
        composeRule.onNodeWithText("מחר").performClick()
        saveScreenshot("09_split_turn_sheet.png")
        // Title is [0], confirm Button is [1]
        composeRule.onAllNodes(androidx.compose.ui.test.hasText("Split turn"))[1].performClick()
        assertTrue(confirmedSplit == Triple(5, 0, 1))
    }
}

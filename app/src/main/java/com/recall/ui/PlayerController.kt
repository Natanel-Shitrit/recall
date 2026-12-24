package com.recall.ui

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.media.MediaPlayer
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.ContextCompat
import com.recall.data.DiagLog

/**
 * Application-scoped audio player for call recordings (`content://` URIs):
 * - Survives navigation between Calls, Call Detail, Settings, and configuration changes.
 * - Uses non-blocking `prepareAsync()` so opening SAF URIs never janks the UI thread.
 * - Requests audio focus and immediately pauses on `ACTION_AUDIO_BECOMING_NOISY` (unplugging
 *   headphones/Bluetooth never leaks a private phone call onto speakerphone).
 */
class PlayerController(context: Context) {
    private val appContext = context.applicationContext
    private val audioManager = appContext.getSystemService(AudioManager::class.java)

    var currentId by mutableStateOf<Long?>(null)
        private set
    var isPlaying by mutableStateOf(false)
        private set
    var isPreparing by mutableStateOf(false)
        private set
    var positionMs by mutableIntStateOf(0)
        private set
    var durationMs by mutableIntStateOf(0)
        private set
    var playbackSpeed by mutableFloatStateOf(1.0f)
        private set
    var errorMessage by mutableStateOf<String?>(null)
        private set

    private var player: MediaPlayer? = null
    private var prepared: Boolean = false
    private var pendingSeekMs: Int = 0
    private var noisyReceiverRegistered: Boolean = false

    private val audioAttributes: AudioAttributes = AudioAttributes.Builder()
        .setUsage(AudioAttributes.USAGE_MEDIA)
        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
        .build()

    private val focusListener = AudioManager.OnAudioFocusChangeListener { change ->
        when (change) {
            AudioManager.AUDIOFOCUS_LOSS,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT,
            AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> pause()
        }
    }

    private val focusRequest: AudioFocusRequest = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
        .setAudioAttributes(audioAttributes)
        .setOnAudioFocusChangeListener(focusListener)
        .build()

    private val noisyReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) {
                pause()
            }
        }
    }

    fun toggle(context: Context = appContext, id: Long, uri: Uri) {
        if (currentId == id && player != null) {
            if (isPlaying) {
                pause()
            } else if (prepared) {
                resume()
            }
            return
        }
        start(context, id, uri, initialPositionMs = 0)
    }

    /** Starts or jumps playback of [id] directly to [seekMs] (used by scrubbing and tap-to-seek). */
    fun playFrom(context: Context = appContext, id: Long, uri: Uri, seekMs: Int) {
        val target = seekMs.coerceAtLeast(0)
        if (currentId == id && player != null) {
            if (prepared) {
                seekTo(id, target)
                if (!isPlaying) resume()
            } else {
                pendingSeekMs = target
                positionMs = target
            }
            return
        }
        start(context, id, uri, initialPositionMs = target)
    }

    private fun start(
        context: Context,
        id: Long,
        uri: Uri,
        initialPositionMs: Int,
    ) {
        release()
        errorMessage = null
        currentId = id
        pendingSeekMs = initialPositionMs.coerceAtLeast(0)
        positionMs = pendingSeekMs
        isPreparing = true
        try {
            val mp = MediaPlayer()
            mp.setAudioAttributes(audioAttributes)
            mp.setDataSource(context.applicationContext, uri)
            mp.setOnPreparedListener { readyMp ->
                if (player !== readyMp) return@setOnPreparedListener
                prepared = true
                isPreparing = false
                val safeDuration = readyMp.duration.coerceAtLeast(0)
                val safeSeek = pendingSeekMs.coerceIn(0, safeDuration)
                durationMs = safeDuration
                positionMs = safeSeek
                if (safeSeek > 0) readyMp.seekTo(safeSeek)
                applySpeed(readyMp, playbackSpeed)
                resume()
            }
            mp.setOnCompletionListener { completedMp ->
                if (player !== completedMp) return@setOnCompletionListener
                isPlaying = false
                positionMs = 0
                runCatching { completedMp.seekTo(0) }
                abandonFocusAndNoisy()
            }
            mp.setOnErrorListener { erroredMp, what, extra ->
                if (player !== erroredMp) return@setOnErrorListener true
                DiagLog.log("player: error what=$what extra=$extra")
                release()
                errorMessage = "Could not play this recording."
                true
            }
            player = mp
            mp.prepareAsync()
        } catch (e: Exception) {
            DiagLog.log("player: start failed (${e.javaClass.simpleName})")
            release()
            errorMessage = "Could not open this recording."
        }
    }

    fun seekTo(id: Long, ms: Int) {
        if (currentId != id) return
        val clamped = if (durationMs > 0) ms.coerceIn(0, durationMs) else ms.coerceAtLeast(0)
        if (prepared) {
            runCatching { player?.seekTo(clamped) }
        } else {
            pendingSeekMs = clamped
        }
        positionMs = clamped
    }

    fun skipBy(context: Context = appContext, id: Long, uri: Uri, deltaMs: Int) {
        if (currentId != id || player == null) {
            val target = deltaMs.coerceAtLeast(0)
            start(context, id, uri, target)
            return
        }
        seekTo(id, positionMs + deltaMs)
    }

    fun cycleSpeed() {
        val next = when {
            playbackSpeed < 1.2f -> 1.25f
            playbackSpeed < 1.45f -> 1.5f
            playbackSpeed < 1.9f -> 2.0f
            else -> 1.0f
        }
        playbackSpeed = next
        if (prepared) {
            player?.let { applySpeed(it, next) }
        }
    }

    private fun applySpeed(mp: MediaPlayer, speed: Float) {
        runCatching {
            val wasPlaying = mp.isPlaying
            mp.playbackParams = mp.playbackParams.setSpeed(speed)
            if (!wasPlaying && mp.isPlaying) mp.pause()
        }
    }

    fun pause() {
        if (prepared) {
            runCatching { player?.takeIf { it.isPlaying }?.pause() }
        }
        isPlaying = false
        abandonFocusAndNoisy()
    }

    private fun resume() {
        val mp = player ?: return
        if (!prepared) return
        requestFocusAndNoisy()
        runCatching { mp.start() }
        isPlaying = runCatching { mp.isPlaying }.getOrDefault(false)
    }

    private fun requestFocusAndNoisy() {
        runCatching { audioManager?.requestAudioFocus(focusRequest) }
        if (!noisyReceiverRegistered) {
            runCatching {
                ContextCompat.registerReceiver(
                    appContext,
                    noisyReceiver,
                    IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY),
                    ContextCompat.RECEIVER_NOT_EXPORTED,
                )
                noisyReceiverRegistered = true
            }
        }
    }

    private fun abandonFocusAndNoisy() {
        runCatching { audioManager?.abandonAudioFocusRequest(focusRequest) }
        if (noisyReceiverRegistered) {
            runCatching { appContext.unregisterReceiver(noisyReceiver) }
            noisyReceiverRegistered = false
        }
    }

    /** Called periodically while playing to refresh [positionMs]. */
    fun tick() {
        val mp = player ?: return
        if (prepared && isPlaying) {
            positionMs = runCatching { mp.currentPosition }.getOrDefault(positionMs)
        }
    }

    fun release() {
        abandonFocusAndNoisy()
        runCatching { player?.release() }
        player = null
        prepared = false
        isPreparing = false
        currentId = null
        isPlaying = false
        positionMs = 0
        durationMs = 0
        pendingSeekMs = 0
        errorMessage = null
    }
}

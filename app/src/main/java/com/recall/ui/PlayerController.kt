package com.recall.ui

import android.content.Context
import android.media.AudioAttributes
import android.media.MediaPlayer
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue

/** Plays one recording URI at a time with speed, skip, and seek support; state is observable from Compose. */
class PlayerController {
    var currentId by mutableStateOf<Long?>(null)
        private set
    var isPlaying by mutableStateOf(false)
        private set
    var positionMs by mutableIntStateOf(0)
        private set
    var durationMs by mutableIntStateOf(0)
        private set
    var playbackSpeed by mutableFloatStateOf(1.0f)
        private set
    var playingProcessed by mutableStateOf(false)
        private set

    private var player: MediaPlayer? = null

    fun toggle(context: Context, id: Long, uri: Uri, isProcessed: Boolean = false) {
        if (currentId == id && playingProcessed == isProcessed && player != null) {
            if (isPlaying) pause() else resume()
            return
        }
        val keepPos = if (currentId == id && player != null) positionMs else 0
        start(context, id, uri, keepPos, isProcessed)
    }

    /** Switches between original and DSP-processed audio for [id] at the same timestamp. */
    fun switchSource(context: Context, id: Long, uri: Uri, isProcessed: Boolean) {
        val keepPos = if (currentId == id && player != null) positionMs else 0
        if (currentId == id && playingProcessed == isProcessed && player != null) {
            if (!isPlaying) resume()
            return
        }
        start(context, id, uri, keepPos, isProcessed)
    }

    /** Starts or jumps playback of [id] directly to [seekMs] (used by scrubbing and tap-to-seek). */
    fun playFrom(context: Context, id: Long, uri: Uri, seekMs: Int, isProcessed: Boolean = false) {
        val target = seekMs.coerceAtLeast(0)
        if (currentId == id && playingProcessed == isProcessed && player != null) {
            seekTo(id, target)
            if (!isPlaying) resume()
            return
        }
        start(context, id, uri, target, isProcessed)
    }

    private fun start(
        context: Context,
        id: Long,
        uri: Uri,
        initialPositionMs: Int,
        isProcessed: Boolean,
    ) {
        release()
        try {
            val mp = MediaPlayer()
            mp.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
            )
            mp.setDataSource(context.applicationContext, uri)
            mp.prepare()
            mp.setOnCompletionListener {
                isPlaying = false
                positionMs = 0
                it.seekTo(0)
            }
            val safeDuration = mp.duration.coerceAtLeast(0)
            val safeSeek = initialPositionMs.coerceIn(0, safeDuration)
            if (safeSeek > 0) mp.seekTo(safeSeek)
            player = mp
            currentId = id
            playingProcessed = isProcessed
            durationMs = safeDuration
            positionMs = safeSeek
            applySpeed(mp, playbackSpeed)
            resume()
        } catch (_: Exception) {
            release()
        }
    }

    fun seekTo(id: Long, ms: Int) {
        if (currentId != id) return
        val clamped = ms.coerceIn(0, durationMs.coerceAtLeast(0))
        player?.seekTo(clamped)
        positionMs = clamped
    }

    fun skipBy(context: Context, id: Long, uri: Uri, deltaMs: Int, isProcessed: Boolean = false) {
        if (currentId != id || playingProcessed != isProcessed) {
            val base = if (currentId == id) positionMs else 0
            val target = (base + deltaMs).coerceAtLeast(0)
            start(context, id, uri, target, isProcessed)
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
        player?.let { applySpeed(it, next) }
    }

    private fun applySpeed(mp: MediaPlayer, speed: Float) {
        runCatching {
            val wasPlaying = mp.isPlaying
            mp.playbackParams = mp.playbackParams.setSpeed(speed)
            if (!wasPlaying && mp.isPlaying) mp.pause()
        }
    }

    fun pause() {
        player?.takeIf { it.isPlaying }?.pause()
        isPlaying = false
    }

    private fun resume() {
        player?.start()
        isPlaying = player != null
    }

    /** Called periodically while playing to refresh [positionMs]. */
    fun tick() {
        val mp = player ?: return
        if (isPlaying) positionMs = mp.currentPosition
    }

    fun release() {
        player?.release()
        player = null
        currentId = null
        playingProcessed = false
        isPlaying = false
        positionMs = 0
        durationMs = 0
    }
}

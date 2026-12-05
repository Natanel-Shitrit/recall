package com.recall.ai

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Pure Kotlin PCM helpers for converting decoded audio into 16 kHz mono 16-bit PCM WAV / float arrays. */
object PcmResampler {
    const val TARGET_SAMPLE_RATE = 16_000

    fun toMono(interleaved: ShortArray, channels: Int): ShortArray {
        if (channels <= 1 || interleaved.isEmpty()) return interleaved
        val frames = interleaved.size / channels
        val out = ShortArray(frames)
        for (f in 0 until frames) {
            var sum = 0
            val base = f * channels
            for (c in 0 until channels) sum += interleaved[base + c].toInt()
            out[f] = (sum / channels).coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }

    fun resampleTo16k(mono: ShortArray, sourceSampleRate: Int): ShortArray {
        if (mono.isEmpty() || sourceSampleRate <= 0 || sourceSampleRate == TARGET_SAMPLE_RATE) return mono
        val ratio = sourceSampleRate.toDouble() / TARGET_SAMPLE_RATE.toDouble()
        val outLen = ((mono.size.toDouble()) / ratio).toInt().coerceAtLeast(1)
        val out = ShortArray(outLen)
        val lastIdx = mono.size - 1
        for (i in 0 until outLen) {
            val srcPos = i * ratio
            val idx = srcPos.toInt().coerceAtMost(lastIdx)
            val nextIdx = (idx + 1).coerceAtMost(lastIdx)
            val frac = srcPos - idx
            val sample = mono[idx] * (1.0 - frac) + mono[nextIdx] * frac
            out[i] = sample.toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
        return out
    }

    fun buildWavHeader(pcmDataBytes: Long, sampleRate: Int = TARGET_SAMPLE_RATE, channels: Int = 1): ByteArray {
        val byteRate = sampleRate * channels * 2
        val blockAlign = channels * 2
        val chunkSize = (36L + pcmDataBytes).coerceAtMost(0xFFFFFFFFL).toInt()
        val dataSize = pcmDataBytes.coerceAtMost(0xFFFFFFFFL).toInt()
        return ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN).apply {
            put("RIFF".toByteArray(Charsets.US_ASCII))
            putInt(chunkSize)
            put("WAVE".toByteArray(Charsets.US_ASCII))
            put("fmt ".toByteArray(Charsets.US_ASCII))
            putInt(16) // PCM fmt chunk size
            putShort(1) // PCM audio format
            putShort(channels.toShort())
            putInt(sampleRate)
            putInt(byteRate)
            putShort(blockAlign.toShort())
            putShort(16) // bits per sample
            put("data".toByteArray(Charsets.US_ASCII))
            putInt(dataSize)
        }.array()
    }

    fun writePcm16(out: OutputStream, samples: ShortArray) {
        if (samples.isEmpty()) return
        val bytes = ByteArray(samples.size * 2)
        for (i in samples.indices) {
            val s = samples[i].toInt()
            bytes[i * 2] = (s and 0xFF).toByte()
            bytes[i * 2 + 1] = ((s ushr 8) and 0xFF).toByte()
        }
        out.write(bytes)
    }

    /** Parses a 16-bit PCM WAV byte array into normalized `[-1.0, 1.0]` floats for `sherpa-onnx`. */
    fun decodeWavBytesToFloat(wavBytes: ByteArray): FloatArray {
        require(wavBytes.size >= 44) { "WAV data too short (${wavBytes.size} bytes)." }
        var offset = 12
        while (offset + 8 <= wavBytes.size) {
            val id = String(wavBytes, offset, 4, Charsets.US_ASCII)
            val size = ByteBuffer.wrap(wavBytes, offset + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
            if (id == "data") {
                val start = offset + 8
                val available = (wavBytes.size - start).coerceAtLeast(0)
                val dataLen = if (size > 0) minOf(size, available) else available
                val sampleCount = dataLen / 2
                val out = FloatArray(sampleCount)
                val bb = ByteBuffer.wrap(wavBytes, start, sampleCount * 2).order(ByteOrder.LITTLE_ENDIAN)
                for (i in 0 until sampleCount) {
                    out[i] = bb.short / 32768.0f
                }
                return out
            }
            val step = 8L + size.coerceAtLeast(0).toLong()
            if (step <= 8L || offset + step > wavBytes.size) break
            offset += step.toInt()
        }
        error("No PCM 'data' chunk found in WAV file.")
    }
}

/**
 * Decodes any Android-supported audio recording URI (`.ogg`/Opus, `.m4a`/AAC, `.amr`, `.wav`,
 * `.mp3`, etc.) into a temporary 16 kHz mono PCM16 WAV file suitable for `sherpa-onnx` and
 * `whisper.cpp`.
 */
object AudioWavDecoder {

    fun decodeTo16kMonoWav(context: Context, sourceUri: Uri, outputWav: File) {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, sourceUri, null)
            var audioTrack = -1
            var inputFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrack = i
                    inputFormat = fmt
                    break
                }
            }
            require(audioTrack >= 0 && inputFormat != null) { "No audio track found in recording." }

            val mime = inputFormat.getString(MediaFormat.KEY_MIME)!!
            extractor.selectTrack(audioTrack)

            codec = MediaCodec.createDecoderByType(mime).apply {
                configure(inputFormat, null, null, 0)
                start()
            }

            var sampleRate = inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var channels = inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            var totalPcmBytes = 0L

            outputWav.parentFile?.mkdirs()
            BufferedOutputStream(FileOutputStream(outputWav), 64 * 1024).use { out ->
                // Placeholder header; overwritten once final PCM length is known.
                out.write(PcmResampler.buildWavHeader(0L))

                val info = MediaCodec.BufferInfo()
                var sawInputEos = false
                var sawOutputEos = false

                while (!sawOutputEos) {
                    if (!sawInputEos) {
                        val inIndex = codec.dequeueInputBuffer(10_000L)
                        if (inIndex >= 0) {
                            val inBuf = codec.getInputBuffer(inIndex)!!
                            val read = extractor.readSampleData(inBuf, 0)
                            if (read < 0) {
                                codec.queueInputBuffer(inIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                sawInputEos = true
                            } else {
                                codec.queueInputBuffer(inIndex, 0, read, extractor.sampleTime.coerceAtLeast(0L), 0)
                                extractor.advance()
                            }
                        }
                    }

                    val outIndex = codec.dequeueOutputBuffer(info, 10_000L)
                    when {
                        outIndex >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIndex)
                            if (outBuf != null && info.size > 0) {
                                outBuf.position(info.offset)
                                outBuf.limit(info.offset + info.size)
                                val shortCount = info.size / 2
                                val pcm = ShortArray(shortCount)
                                outBuf.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(pcm)
                                val mono = PcmResampler.toMono(pcm, channels)
                                val resampled = PcmResampler.resampleTo16k(mono, sampleRate)
                                PcmResampler.writePcm16(out, resampled)
                                totalPcmBytes += resampled.size * 2L
                            }
                            codec.releaseOutputBuffer(outIndex, false)
                            if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                                sawOutputEos = true
                            }
                        }
                        outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val newFmt = codec.outputFormat
                            if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                                sampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                            }
                            if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                                channels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                            }
                        }
                    }
                }
                out.flush()
            }

            require(totalPcmBytes > 0L) { "Decoded audio contains no PCM samples." }

            // Patch RIFF and data chunk sizes in place.
            RandomAccessFile(outputWav, "rw").use { raf ->
                raf.seek(0L)
                raf.write(PcmResampler.buildWavHeader(totalPcmBytes))
            }
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    fun readWavAsFloatArray(wavFile: File): FloatArray =
        PcmResampler.decodeWavBytesToFloat(wavFile.readBytes())
}

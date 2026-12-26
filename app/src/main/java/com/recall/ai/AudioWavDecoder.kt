package com.recall.ai

import android.content.Context
import android.media.AudioFormat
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
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Stateful polyphase Kaiser-windowed sinc resampler that eliminates aliasing when decimating
 * 48 kHz / 44.1 kHz call recordings to 16 kHz and preserves phase/filter history across streaming
 * `MediaCodec` buffers (preventing buffer-boundary clicks).
 */
class StatefulSincResampler(
    val sourceSampleRate: Int,
    val targetSampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
) {
    private val ratio: Double = if (sourceSampleRate > 0 && targetSampleRate > 0) {
        sourceSampleRate.toDouble() / targetSampleRate.toDouble()
    } else {
        1.0
    }
    private val passthrough: Boolean = sourceSampleRate <= 0 || targetSampleRate <= 0 || sourceSampleRate == targetSampleRate

    // Cutoff at 0.45 * target Nyquist in source-sample cycles cleanly removes >7.2 kHz energy before 3:1 decimation.
    private val halfTaps: Int = if (passthrough) 0 else max(10, ceil(10.0 * max(1.0, ratio)).toInt()).coerceAtMost(40)
    private val kernelSize: Int = 2 * halfTaps + 1
    private val phaseTable: Array<FloatArray> = if (passthrough) emptyArray() else buildPhaseTable()

    // Ring/tail buffer of recent input samples kept across MediaCodec buffers.
    private var history: FloatArray = FloatArray(0)
    private var nextSrcPos: Double = 0.0
    private var totalInputSamples: Long = 0L

    fun process(mono: ShortArray): ShortArray {
        if (mono.isEmpty()) return ShortArray(0)
        if (passthrough) return mono

        val histLen = history.size
        val combined = FloatArray(histLen + mono.size)
        if (histLen > 0) history.copyInto(combined, destinationOffset = 0)
        for (i in mono.indices) {
            combined[histLen + i] = mono[i].toFloat()
        }
        totalInputSamples += mono.size

        // We can safely emit every output sample whose right filter wing (idx + halfTaps) lies inside `combined`.
        val maxSafeCenter = combined.size - 1 - halfTaps
        val estimatedOut = if (maxSafeCenter >= nextSrcPos) {
            (((maxSafeCenter - nextSrcPos) / ratio).toInt() + 2).coerceAtLeast(0)
        } else {
            0
        }
        val out = ShortArray(estimatedOut)
        var outCount = 0

        val combinedLen = combined.size
        val lastIdx = combinedLen - 1
        val kSize = kernelSize
        val hTaps = halfTaps

        while (nextSrcPos <= maxSafeCenter) {
            val idx = nextSrcPos.toInt()
            val frac = nextSrcPos - idx
            val weights = phaseTable[(frac * PHASE_STEPS).toInt().coerceIn(0, PHASE_STEPS - 1)]
            val base = idx - hTaps
            var acc = 0.0f
            if (base >= 0 && base + kSize <= combinedLen) {
                var k = 0
                while (k < kSize) {
                    acc += combined[base + k] * weights[k]
                    k++
                }
            } else {
                var k = 0
                while (k < kSize) {
                    val sIdx = base + k
                    val s = if (sIdx < 0) combined[0] else if (sIdx > lastIdx) combined[lastIdx] else combined[sIdx]
                    acc += s * weights[k]
                    k++
                }
            }
            val sampleOut = acc.toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            if (outCount == out.size) {
                // Rare safety grow if rounding added one extra sample.
                val grown = out.copyOf(out.size + 16)
                grown[outCount++] = sampleOut
                nextSrcPos += ratio
                return finishProcess(combined, grown, outCount, maxSafeCenter)
            }
            out[outCount++] = sampleOut
            nextSrcPos += ratio
        }

        retainTail(combined)
        return if (outCount == out.size) out else out.copyOf(outCount)
    }

    private fun finishProcess(
        combined: FloatArray,
        initialOut: ShortArray,
        initialCount: Int,
        maxSafeCenter: Int,
    ): ShortArray {
        var out = initialOut
        var outCount = initialCount
        while (nextSrcPos <= maxSafeCenter) {
            val idx = nextSrcPos.toInt()
            val frac = nextSrcPos - idx
            val phase = (frac * PHASE_STEPS).toInt().coerceIn(0, PHASE_STEPS - 1)
            val weights = phaseTable[phase]
            var acc = 0.0f
            val base = idx - halfTaps
            for (k in 0 until kernelSize) {
                val sIdx = (base + k).coerceIn(0, combined.lastIndex)
                acc += combined[sIdx] * weights[k]
            }
            if (outCount == out.size) out = out.copyOf(out.size + 16)
            out[outCount++] = acc.toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            nextSrcPos += ratio
        }
        retainTail(combined)
        return if (outCount == out.size) out else out.copyOf(outCount)
    }

    /** Emits the final buffered tail samples at end-of-stream. */
    fun flush(): ShortArray {
        if (passthrough || history.isEmpty() || totalInputSamples == 0L) return ShortArray(0)
        val combined = history
        val maxEnd = combined.size - 1
        if (nextSrcPos > maxEnd) {
            history = FloatArray(0)
            return ShortArray(0)
        }
        val estimated = (((maxEnd - nextSrcPos) / ratio).toInt() + 2).coerceAtLeast(1)
        var out = ShortArray(estimated)
        var outCount = 0
        while (nextSrcPos <= maxEnd) {
            val idx = nextSrcPos.toInt()
            val frac = nextSrcPos - idx
            val phase = (frac * PHASE_STEPS).toInt().coerceIn(0, PHASE_STEPS - 1)
            val weights = phaseTable[phase]
            var acc = 0.0f
            val base = idx - halfTaps
            for (k in 0 until kernelSize) {
                val sIdx = (base + k).coerceIn(0, combined.lastIndex)
                acc += combined[sIdx] * weights[k]
            }
            if (outCount == out.size) out = out.copyOf(out.size + 16)
            out[outCount++] = acc.toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
            nextSrcPos += ratio
        }
        history = FloatArray(0)
        return if (outCount == out.size) out else out.copyOf(outCount)
    }

    private fun retainTail(combined: FloatArray) {
        val keepFrom = (nextSrcPos.toInt() - halfTaps).coerceIn(0, combined.size)
        history = if (keepFrom < combined.size) {
            combined.copyOfRange(keepFrom, combined.size)
        } else {
            FloatArray(0)
        }
        nextSrcPos -= keepFrom
    }

    private fun buildPhaseTable(): Array<FloatArray> {
        val cutoff = (0.45 / max(1.0, ratio)).coerceAtMost(0.45)
        val beta = 5.0
        val denomI0 = besselI0(beta)
        return Array(PHASE_STEPS) { p ->
            val frac = p.toDouble() / PHASE_STEPS.toDouble()
            val row = FloatArray(kernelSize)
            var sum = 0.0
            for (k in 0 until kernelSize) {
                val n = (k - halfTaps).toDouble() - frac
                val x = n / halfTaps.toDouble()
                val window = if (abs(x) <= 1.0) besselI0(beta * sqrt(1.0 - x * x)) / denomI0 else 0.0
                val arg = 2.0 * PI * cutoff * n
                val sinc = if (abs(arg) < 1e-9) 2.0 * cutoff else sin(arg) / (PI * n)
                val w = sinc * window
                row[k] = w.toFloat()
                sum += w
            }
            if (abs(sum) > 1e-9) {
                val inv = (1.0 / sum).toFloat()
                for (k in 0 until kernelSize) row[k] *= inv
            }
            row
        }
    }

    private fun besselI0(x: Double): Double {
        var sum = 1.0
        var term = 1.0
        val halfX = x * 0.5
        for (k in 1..18) {
            term *= (halfX / k) * (halfX / k)
            sum += term
            if (term < 1e-12 * sum) break
        }
        return sum
    }

    companion object {
        private const val PHASE_STEPS = 64
    }
}

/**
 * Lightweight telephony DSP conditioning for 16 kHz mono call recordings:
 * 1. 2nd-order Butterworth 90 Hz high-pass filter (removes DC offset, 50/60 Hz hum, and mic rumble).
 * 2. Noise-gated soft-knee syllabic AGC / DRC (lifts quiet far-end cellular voices closer to the
 *    near-end mic without amplifying dead silence, preventing Whisper's 30 s max-normalization from
 *    crushing quiet callers and improving speaker diarization sensitivity).
 * 3. Soft-knee peak limiter (prevents clipping).
 */
class TelephonyAudioConditioner(
    sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
    highPassCutoffHz: Double = 90.0,
) {
    // 2nd-order Butterworth HPF (Direct Form II Transposed)
    private val b0: Double
    private val b1: Double
    private val b2: Double
    private val a1: Double
    private val a2: Double
    private var z1: Double = 0.0
    private var z2: Double = 0.0

    // Envelope & gain-smoothing state
    private val envAttackCoeff: Double
    private val envReleaseCoeff: Double
    private val gainAttackCoeff: Double
    private val gainReleaseCoeff: Double
    private var env: Double = 0.0
    private var currentGainDb: Double = 0.0

    init {
        val sr = sampleRate.coerceAtLeast(1_000).toDouble()
        val w0 = 2.0 * PI * highPassCutoffHz / sr
        val cosW0 = cos(w0)
        val alpha = sin(w0) / (2.0 * 0.7071067811865476)
        val a0 = 1.0 + alpha
        b0 = ((1.0 + cosW0) * 0.5) / a0
        b1 = -(1.0 + cosW0) / a0
        b2 = ((1.0 + cosW0) * 0.5) / a0
        a1 = (-2.0 * cosW0) / a0
        a2 = (1.0 - alpha) / a0

        envAttackCoeff = exp(-1.0 / (sr * 0.012))   // 12 ms attack
        envReleaseCoeff = exp(-1.0 / (sr * 0.180))  // 180 ms release
        gainAttackCoeff = exp(-1.0 / (sr * 0.012))  // 12 ms fast gain reduction on loud peaks
        gainReleaseCoeff = exp(-1.0 / (sr * 0.220)) // 220 ms smooth gain recovery
    }

    fun processInPlace(samples: ShortArray) {
        if (samples.isEmpty()) return
        for (i in samples.indices) {
            val x = samples[i].toDouble() / 32768.0
            val y = processSample(x)
            samples[i] = (y * 32767.0).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
        }
    }

    fun processInPlace(samples: FloatArray) {
        if (samples.isEmpty()) return
        for (i in samples.indices) {
            samples[i] = processSample(samples[i].toDouble()).toFloat()
        }
    }

    private fun processSample(input: Double): Double {
        // 1. 90 Hz Butterworth high-pass filter
        val hp = b0 * input + z1
        z1 = b1 * input - a1 * hp + z2
        z2 = b2 * input - a2 * hp

        // 2. Syllabic envelope follower
        val absHp = abs(hp)
        val eCoeff = if (absHp > env) envAttackCoeff else envReleaseCoeff
        env = eCoeff * env + (1.0 - eCoeff) * absHp

        // 3. Soft-gated AGC / DRC target gain.
        // Uses a smooth ramp between NOISE_GATE_FLOOR (~-62 dB) and NOISE_GATE_FULL (~-50 dB) so
        // quiet far-end voices (-45 to -35 dBFS) get lifted cleanly while digital silence stays flat.
        val desiredGainDb = if (env > NOISE_GATE_FLOOR) {
            val envDb = 20.0 * log10(env.coerceAtLeast(1e-6))
            val rawGainDb = if (envDb < TARGET_LEVEL_DB) {
                ((TARGET_LEVEL_DB - envDb) * 0.78).coerceAtMost(MAX_BOOST_DB)
            } else {
                ((TARGET_LEVEL_DB - envDb) * 0.72).coerceAtLeast(MAX_CUT_DB)
            }
            val gateWeight = ((env - NOISE_GATE_FLOOR) / (NOISE_GATE_FULL - NOISE_GATE_FLOOR))
                .coerceIn(0.0, 1.0)
            if (rawGainDb > 0.0) rawGainDb * gateWeight else rawGainDb
        } else {
            // Below noise floor: decay smoothly back to unity so silence/hiss is never boosted
            0.0
        }

        val gCoeff = if (desiredGainDb < currentGainDb) gainAttackCoeff else gainReleaseCoeff
        currentGainDb = gCoeff * currentGainDb + (1.0 - gCoeff) * desiredGainDb

        val linearGain = 10.0.pow(currentGainDb / 20.0)
        val leveled = hp * linearGain

        // 4. Soft-knee peak limiter above 0.85 (-1.4 dBFS) with ceiling ~0.95
        val absOut = abs(leveled)
        return if (absOut <= SOFT_LIMIT_KNEE) {
            leveled
        } else {
            val sign = if (leveled >= 0.0) 1.0 else -1.0
            sign * (SOFT_LIMIT_KNEE + (1.0 - SOFT_LIMIT_KNEE) * tanh((absOut - SOFT_LIMIT_KNEE) / (1.0 - SOFT_LIMIT_KNEE)))
        }
    }

    companion object {
        // Smooth soft-gate between ~-64 dB and ~-54 dB (mean rectified envelope) so quiet far-end
        // callers (-53..-35 dBFS) get strong lift for STT without boosting -65 dB line hiss into VAD/diarization.
        private const val NOISE_GATE_FLOOR = 0.0006
        private const val NOISE_GATE_FULL = 0.0020
        private const val TARGET_LEVEL_DB = -16.0
        private const val MAX_BOOST_DB = 25.0
        private const val MAX_CUT_DB = -14.0
        private const val SOFT_LIMIT_KNEE = 0.85
    }
}

/**
 * Linear, time-invariant 2nd-order Butterworth 90 Hz high-pass filter.
 * Strips DC offset, 50/60 Hz hum, and handling rumble without dynamic gain pumping so speaker
 * embedding models (`TitaNet` / `WeSpeaker` / `CAM++`) retain undisturbed vocal-tract timbre.
 */
class HighPassFilter90Hz(
    sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE,
    cutoffHz: Double = 90.0,
) {
    private val b0: Double
    private val b1: Double
    private val b2: Double
    private val a1: Double
    private val a2: Double
    private var z1: Double = 0.0
    private var z2: Double = 0.0

    init {
        val sr = sampleRate.coerceAtLeast(1_000).toDouble()
        val w0 = 2.0 * PI * cutoffHz / sr
        val cosW0 = cos(w0)
        val alpha = sin(w0) / (2.0 * 0.7071067811865476)
        val a0 = 1.0 + alpha
        b0 = ((1.0 + cosW0) * 0.5) / a0
        b1 = -(1.0 + cosW0) / a0
        b2 = ((1.0 + cosW0) * 0.5) / a0
        a1 = (-2.0 * cosW0) / a0
        a2 = (1.0 - alpha) / a0
    }

    fun processInPlace(samples: FloatArray) {
        if (samples.isEmpty()) return
        for (i in samples.indices) {
            val x = samples[i].toDouble()
            val y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            samples[i] = y.toFloat()
        }
    }

    companion object {
        fun applyCopy(samples: FloatArray, sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE): FloatArray {
            val copy = samples.copyOf()
            HighPassFilter90Hz(sampleRate).processInPlace(copy)
            return copy
        }
    }
}

/** Zero-PII technical level summary of decoded 16 kHz audio for diagnosing quiet callers / clipping. */
data class AudioLevelSummary(
    val durationMs: Long,
    val p10Db: Int,
    val p50Db: Int,
    val p90Db: Int,
    val activeFramePercent: Int,
    /** Median 3.8–7.2 kHz / 0.3–3.4 kHz energy ratio across active frames (0..1000 permille) — distinguishes AMR-NB vs VoLTE. */
    val highBandPermilleP50: Int = 0,
    /** 90th-percentile >4.8 kHz energy permille across active fricative frames (0 for 8 kHz narrowband/AAC-8k upsampled to 16 kHz). */
    val ultraHighPermilleP90: Int = 0,
    /** 25th-percentile RMS dBFS across active speech frames only (`rms >= 0.002`), immune to silence ratio. */
    val activeP25Db: Int = Int.MIN_VALUE,
    /** 50th-percentile RMS dBFS across active speech frames only (`rms >= 0.002`), immune to silence ratio. */
    val activeP50Db: Int = Int.MIN_VALUE,
    /** 90th-percentile RMS dBFS across active speech frames only (`rms >= 0.002`), immune to silence ratio. */
    val activeP90Db: Int = Int.MIN_VALUE,
) {
    /** True when even the brightest fricative frames have virtually zero energy above 4.8 kHz (8 kHz narrowband / 12 kbps AAC). */
    val isNarrowband: Boolean
        get() = activeFramePercent >= 5 && ultraHighPermilleP90 == 0
    /**
     * Returns true when the recording has a large near-end vs far-end loudness imbalance or is
     * overall very quiet, so Whisper benefits from in-memory adaptive loudness leveling while
     * speaker embeddings remain on clean linear-HPF audio. Uses active-frame percentiles when
     * measured so silence percentage never biases the leveling decision.
     */
    fun needsAdaptiveLeveling(): Boolean =
        if (activeP25Db > Int.MIN_VALUE && activeP50Db > Int.MIN_VALUE && activeP90Db > Int.MIN_VALUE && activeFramePercent >= 5) {
            ((activeP90Db - activeP25Db) >= 15 && activeP25Db <= -32) || activeP50Db <= -26
        } else {
            ((p90Db - p50Db) >= 12 && p50Db <= -24) || p50Db <= -28
        }

    companion object {
        fun measure(samples: FloatArray, sampleRate: Int = PcmResampler.TARGET_SAMPLE_RATE): AudioLevelSummary {
            if (samples.isEmpty() || sampleRate <= 0) {
                return AudioLevelSummary(0L, -96, -96, -96, 0, 0)
            }
            val durationMs = (samples.size.toLong() * 1000L) / sampleRate
            val frameLen = (sampleRate / 10).coerceAtLeast(1) // 100 ms frames
            val frames = (samples.size / frameLen).coerceAtLeast(1)
            val dbs = FloatArray(frames)
            val activeDbs = ArrayList<Float>(frames)
            val hbRatios = ArrayList<Int>(frames)
            val uhbRatios = ArrayList<Int>(frames)
            var active = 0

            // 4th-order Butterworth HPF at 4.8 kHz (2 cascaded biquads: Q1=0.5412, Q2=1.3066)
            // suppresses <3.8 kHz speech by >40 dB so 8 kHz narrowband audio reads 0 permille even
            // at the 90th-percentile fricative frame, while wideband 16 kHz speech reads >= 1..25.
            val fc = 4_800.0
            val w0 = 2.0 * kotlin.math.PI * fc / sampleRate.toDouble()
            val cosw = kotlin.math.cos(w0)
            val sinw = kotlin.math.sin(w0)
            fun bq(q: Double): DoubleArray {
                val alpha = sinw / (2.0 * q)
                val a0 = 1.0 + alpha
                return doubleArrayOf(
                    ((1.0 + cosw) / 2.0) / a0,
                    (-(1.0 + cosw)) / a0,
                    ((1.0 + cosw) / 2.0) / a0,
                    (-2.0 * cosw) / a0,
                    (1.0 - alpha) / a0,
                )
            }
            val c1 = bq(0.5412)
            val c2 = bq(1.3066)
            var x1a = 0.0; var x2a = 0.0; var y1a = 0.0; var y2a = 0.0
            var x1b = 0.0; var x2b = 0.0; var y1b = 0.0; var y2b = 0.0

            // 1st-order diff approximates high-band energy; 4th-order 4.8 kHz HPF isolates wideband fricatives.
            for (f in 0 until frames) {
                val start = f * frameLen
                val end = minOf(samples.size, start + frameLen)
                var sumSq = 0.0
                var diffSq = 0.0
                var uhbSq = 0.0
                var n = 0
                for (i in start until end) {
                    val v = samples[i].toDouble()
                    val yA = c1[0] * v + c1[1] * x1a + c1[2] * x2a - c1[3] * y1a - c1[4] * y2a
                    x2a = x1a; x1a = v; y2a = y1a; y1a = yA
                    val yB = c2[0] * yA + c2[1] * x1b + c2[2] * x2b - c2[3] * y1b - c2[4] * y2b
                    x2b = x1b; x1b = yA; y2b = y1b; y1b = yB
                    if ((i - start) and 3 == 0) {
                        sumSq += v * v
                        if (i > start) {
                            val d = v - samples[i - 1].toDouble()
                            diffSq += d * d
                        }
                        uhbSq += yB * yB
                        n++
                    }
                }
                val rms = sqrt(sumSq / n.coerceAtLeast(1))
                val db = (20.0 * log10(rms.coerceAtLeast(1e-5))).toFloat()
                if (rms >= 0.002) {
                    active++
                    activeDbs += db
                    if (sumSq > 1e-9) {
                        hbRatios += ((diffSq / (4.0 * sumSq)) * 1000.0).toInt().coerceIn(0, 1000)
                        uhbRatios += ((uhbSq / sumSq) * 1000.0).toInt().coerceIn(0, 1000)
                    }
                }
                dbs[f] = db
            }
            dbs.sort()
            activeDbs.sort()
            hbRatios.sort()
            uhbRatios.sort()
            fun pct(p: Float): Int = dbs[(p * (frames - 1)).toInt().coerceIn(0, frames - 1)].toInt()
            fun activePct(p: Float): Int = if (activeDbs.isNotEmpty()) {
                activeDbs[(p * (activeDbs.size - 1)).toInt().coerceIn(0, activeDbs.size - 1)].toInt()
            } else {
                Int.MIN_VALUE
            }
            val hbP50 = if (hbRatios.isNotEmpty()) hbRatios[hbRatios.size / 2] else 0
            val uhbP90 = if (uhbRatios.isNotEmpty()) uhbRatios[(uhbRatios.size * 9) / 10] else 0
            return AudioLevelSummary(
                durationMs = durationMs,
                p10Db = pct(0.10f),
                p50Db = pct(0.50f),
                p90Db = pct(0.90f),
                activeFramePercent = ((active * 100) / frames).coerceIn(0, 100),
                highBandPermilleP50 = hbP50,
                ultraHighPermilleP90 = uhbP90,
                activeP25Db = activePct(0.25f),
                activeP50Db = activePct(0.50f),
                activeP90Db = activePct(0.90f),
            )
        }
    }
}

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
        val resampler = StatefulSincResampler(sourceSampleRate, TARGET_SAMPLE_RATE)
        val main = resampler.process(mono)
        val tail = resampler.flush()
        if (tail.isEmpty()) return main
        if (main.isEmpty()) return tail
        val combined = ShortArray(main.size + tail.size)
        main.copyInto(combined, destinationOffset = 0)
        tail.copyInto(combined, destinationOffset = main.size)
        return combined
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

    private const val ENCODING_PCM_24BIT_PACKED_COMPAT = 21
    private const val ENCODING_PCM_32BIT_COMPAT = 22
    private const val MAX_POST_EOS_STALL_POLLS = 3_000

    fun decodeTo16kMonoWav(
        context: Context,
        sourceUri: Uri,
        outputWav: File,
        applyConditioning: Boolean = true,
    ) {
        try {
            decodeTo16kMonoWavOnce(context, sourceUri, outputWav, applyConditioning)
        } catch (ce: MediaCodec.CodecException) {
            if (!ce.isTransient) throw ce
            runCatching { outputWav.delete() }
            decodeTo16kMonoWavOnce(context, sourceUri, outputWav, applyConditioning)
        }
    }

    private fun decodeTo16kMonoWavOnce(
        context: Context,
        sourceUri: Uri,
        outputWav: File,
        applyConditioning: Boolean,
    ) {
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
            var pcmEncoding = if (inputFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                inputFormat.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else {
                AudioFormat.ENCODING_PCM_16BIT
            }
            var resampler = StatefulSincResampler(sampleRate, PcmResampler.TARGET_SAMPLE_RATE)
            val conditioner = if (applyConditioning) TelephonyAudioConditioner(PcmResampler.TARGET_SAMPLE_RATE) else null
            var totalPcmBytes = 0L

            outputWav.parentFile?.mkdirs()
            BufferedOutputStream(FileOutputStream(outputWav), 64 * 1024).use { out ->
                // Placeholder header; overwritten once final PCM length is known.
                out.write(PcmResampler.buildWavHeader(0L))

                val info = MediaCodec.BufferInfo()
                var sawInputEos = false
                var sawOutputEos = false
                var postEosStalls = 0

                while (!sawOutputEos) {
                    var progressed = false

                    // Feed all immediately available MediaCodec input buffers without sleeping.
                    while (!sawInputEos) {
                        val inIndex = codec.dequeueInputBuffer(0L)
                        if (inIndex < 0) break
                        progressed = true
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

                    // Drain all immediately available decoded output buffers without sleeping;
                    // only wait briefly (1 ms) when neither input nor output made progress.
                    while (!sawOutputEos) {
                        val waitUs = if (progressed) 0L else 1_000L
                        val outIndex = codec.dequeueOutputBuffer(info, waitUs)
                        when {
                            outIndex >= 0 -> {
                                progressed = true
                                postEosStalls = 0
                                val outBuf = codec.getOutputBuffer(outIndex)
                                if (outBuf != null && info.size > 0) {
                                    outBuf.position(info.offset)
                                    outBuf.limit(info.offset + info.size)
                                    val pcm = decodePcmToShorts(outBuf, info.size, pcmEncoding)
                                    val mono = PcmResampler.toMono(pcm, channels)
                                    val resampled = resampler.process(mono)
                                    if (resampled.isNotEmpty()) {
                                        conditioner?.processInPlace(resampled)
                                        PcmResampler.writePcm16(out, resampled)
                                        totalPcmBytes += resampled.size * 2L
                                    }
                                }
                                codec.releaseOutputBuffer(outIndex, false)
                                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                                    sawOutputEos = true
                                }
                            }
                            outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                                progressed = true
                                postEosStalls = 0
                                val newFmt = codec.outputFormat
                                val newSr = if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                                    newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                                } else {
                                    sampleRate
                                }
                                if (newSr != sampleRate) {
                                    val flushed = resampler.flush()
                                    if (flushed.isNotEmpty()) {
                                        conditioner?.processInPlace(flushed)
                                        PcmResampler.writePcm16(out, flushed)
                                        totalPcmBytes += flushed.size * 2L
                                    }
                                    sampleRate = newSr
                                    resampler = StatefulSincResampler(sampleRate, PcmResampler.TARGET_SAMPLE_RATE)
                                }
                                if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                                    channels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                                }
                                if (newFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                                    pcmEncoding = newFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                                }
                            }
                            else -> break
                        }
                    }

                    if (!progressed && sawInputEos && !sawOutputEos) {
                        postEosStalls++
                        if (postEosStalls >= MAX_POST_EOS_STALL_POLLS) {
                            break
                        }
                    }
                }
                val finalTail = resampler.flush()
                if (finalTail.isNotEmpty()) {
                    conditioner?.processInPlace(finalTail)
                    PcmResampler.writePcm16(out, finalTail)
                    totalPcmBytes += finalTail.size * 2L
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

    internal fun decodePcmToShorts(buf: ByteBuffer, byteCount: Int, pcmEncoding: Int): ShortArray {
        val le = buf.order(ByteOrder.LITTLE_ENDIAN)
        return when (pcmEncoding) {
            AudioFormat.ENCODING_PCM_FLOAT -> {
                val n = byteCount / 4
                val out = ShortArray(n)
                val fb = le.asFloatBuffer()
                for (i in 0 until n) {
                    out[i] = (fb.get().coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                }
                out
            }
            AudioFormat.ENCODING_PCM_8BIT -> {
                val out = ShortArray(byteCount)
                for (i in 0 until byteCount) {
                    val u = le.get().toInt() and 0xFF
                    out[i] = ((u - 128) shl 8).toShort()
                }
                out
            }
            ENCODING_PCM_24BIT_PACKED_COMPAT -> {
                val n = byteCount / 3
                val out = ShortArray(n)
                for (i in 0 until n) {
                    le.get() // discard least-significant byte
                    val mid = le.get().toInt() and 0xFF
                    val hi = le.get().toInt()
                    out[i] = ((hi shl 8) or mid).toShort()
                }
                out
            }
            ENCODING_PCM_32BIT_COMPAT -> {
                val n = byteCount / 4
                val out = ShortArray(n)
                val ib = le.asIntBuffer()
                for (i in 0 until n) {
                    out[i] = (ib.get() shr 16).toShort()
                }
                out
            }
            else -> {
                val n = byteCount / 2
                val out = ShortArray(n)
                le.asShortBuffer().get(out)
                out
            }
        }
    }

    /**
     * Generates (or returns a cached) 16 kHz DSP-conditioned WAV preview of [sourceUri] in
     * `cacheDir` so the user can A/B listen to the exact audio fed into Whisper & diarization.
     * Prunes older preview WAVs so cache stays bounded to the 3 most recent calls.
     */
    fun getOrCreateConditionedPreviewWav(
        context: Context,
        recordingId: Long,
        sourceUri: Uri,
        sourceLastModified: Long,
    ): File {
        val dir = File(context.applicationContext.cacheDir, "ai_audio_preview").apply { mkdirs() }
        val target = File(dir, "preview_${recordingId}_${sourceLastModified}.wav")
        if (target.exists() && target.length() > 44L) return target

        val tmp = File(dir, "preview_${recordingId}_${sourceLastModified}.tmp")
        try {
            decodeTo16kMonoWav(context, sourceUri, tmp, applyConditioning = true)
            if (target.exists()) target.delete()
            if (!tmp.renameTo(target)) {
                tmp.copyTo(target, overwrite = true)
                tmp.delete()
            }
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        }
        // Keep only the 3 newest preview WAVs in cacheDir.
        dir.listFiles { f -> f.isFile && f.name.endsWith(".wav") }
            ?.sortedByDescending { it.lastModified() }
            ?.drop(3)
            ?.forEach { it.delete() }
        return target
    }

    /**
     * Streams a 16-bit PCM WAV file directly into a single normalized `[-1.0, 1.0]` [FloatArray]
     * without loading an intermediate full-file [ByteArray] (prevents OOM on 20–60+ min calls).
     */
    fun readWavAsFloatArray(wavFile: File): FloatArray {
        val fileLen = wavFile.length()
        require(fileLen >= 44L) { "WAV data too short ($fileLen bytes)." }
        wavFile.inputStream().buffered().use { ins ->
            val riff = ByteArray(12)
            readFully(ins, riff, 12)
            var pos = 12L
            val chunkHdr = ByteArray(8)
            while (pos + 8L <= fileLen) {
                readFully(ins, chunkHdr, 8)
                pos += 8L
                val id = String(chunkHdr, 0, 4, Charsets.US_ASCII)
                val size = ByteBuffer.wrap(chunkHdr, 4, 4).order(ByteOrder.LITTLE_ENDIAN).int.toLong() and 0xFFFFFFFFL
                if (id == "data") {
                    val available = (fileLen - pos).coerceAtLeast(0L)
                    val dataLen = if (size > 0L) minOf(size, available) else available
                    val sampleCount = (dataLen / 2L).toInt()
                    val out = FloatArray(sampleCount)
                    val buf = ByteArray(65_536) // even-aligned 64 KB streaming buffer
                    var written = 0
                    while (written < sampleCount) {
                        val remainingBytes = (sampleCount - written) * 2
                        val toRead = minOf(buf.size, remainingBytes)
                        val n = ins.read(buf, 0, toRead)
                        if (n <= 0) break
                        var validBytes = n
                        // If a read landed on an odd byte boundary, fetch 1 more byte to complete the sample.
                        if ((validBytes and 1) == 1 && written * 2 + validBytes < sampleCount * 2) {
                            val extra = ins.read()
                            if (extra >= 0) {
                                buf[validBytes++] = extra.toByte()
                            }
                        }
                        val pairs = validBytes / 2
                        for (i in 0 until pairs) {
                            val lo = buf[i * 2].toInt() and 0xFF
                            val hi = buf[i * 2 + 1].toInt()
                            val s = (hi shl 8) or lo
                            out[written++] = s / 32768.0f
                        }
                    }
                    return out
                }
                val skipBytes = size + (size and 1L)
                var remaining = skipBytes
                while (remaining > 0L) {
                    val skipped = ins.skip(remaining)
                    if (skipped <= 0L) {
                        if (ins.read() < 0) break
                        remaining -= 1L
                    } else {
                        remaining -= skipped
                    }
                }
                pos += skipBytes
            }
        }
        throw IllegalArgumentException("WAV file missing PCM 'data' chunk.")
    }

    private fun readFully(ins: java.io.InputStream, buf: ByteArray, len: Int) {
        var off = 0
        while (off < len) {
            val n = ins.read(buf, off, len - off)
            if (n < 0) throw IllegalArgumentException("Unexpected EOF while reading WAV header.")
            off += n
        }
    }
}

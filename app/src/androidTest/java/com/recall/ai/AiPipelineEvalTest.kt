package com.recall.ai

import android.content.Context
import android.net.Uri
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.recall.data.DiagLog
import com.recall.data.RecordingStore
import com.recall.data.SettingsStore
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Automated on-device Stage 1+2 (Diarization + Transcription + Alignment) evaluation runner.
 *
 * Driven by `tools/eval_suite.py --mode device`:
 * - Reads `filesDir/eval_work/manifest.json` (isolated from the user's real calls & SQLite DB).
 * - Runs Recall's exact production [AudioWavDecoder] and [LocalAiRuntime.transcribe] pipeline.
 * - Writes `filesDir/eval_work/predictions.json` with segments, speakers, timing, peak PSS, and
 *   zero-PII [DiagLog] lines for objective offline scoring (WER / CER / cpWER / WDER / DER / JER).
 */
@RunWith(AndroidJUnit4::class)
class AiPipelineEvalTest {

    @Test
    fun runStage1And2Suite() = runBlocking {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val args = InstrumentationRegistry.getArguments()
        val appContext = instrumentation.targetContext.applicationContext

        val workDirName = args.getString("eval_dir", "eval_work")
        val workDir = File(appContext.filesDir, workDirName)
        val manifestFile = File(workDir, "manifest.json")
        assertTrue(
            "Eval manifest not found at ${manifestFile.absolutePath}. Run via tools/eval_suite.py.",
            manifestFile.isFile,
        )

        val manifest = JSONObject(manifestFile.readText(Charsets.UTF_8))
        val cfg = manifest.optJSONObject("config") ?: JSONObject()
        val items = manifest.optJSONArray("items") ?: JSONArray()

        val settings = SettingsStore(appContext).flow.value
        val modelManager = ModelManager(appContext)
        val runtime = (appContext as? com.recall.App)?.aiRuntime ?: LocalAiRuntime(appContext)
        val voiceProfile = VoiceProfileStore(appContext)

        val sttPathArg = cfg.optString("stt_model_path", "").trim()
        val sttPath = sttPathArg.ifEmpty { settings.sttModelPath.orEmpty() }
        val sttDescriptor = modelManager.resolveSttDescriptor(sttPath)
        assertTrue("No valid STT model resolved at '$sttPath'", sttDescriptor != null)

        val diarPathArg = cfg.optString("diar_model_path", "").trim()
        val diarDescriptor = when {
            diarPathArg.equals("none", ignoreCase = true) -> null
            diarPathArg.isNotEmpty() -> modelManager.resolveDiarizationDescriptor(diarPathArg)
            else -> modelManager.resolveDiarizationDescriptor(settings.diarizationModelPath)
        }

        val defaultLang = cfg.optString("language", settings.sttLanguage).ifBlank { "he" }
        val threadOverride = cfg.optInt("threads", settings.sttThreads)
        val enableVoiceSplit = cfg.optBoolean("enable_voice_split", settings.enableVoiceSplit)
        val useOwnerVoiceprint = cfg.optBoolean("use_owner_voiceprint", false)
        val decodeConditioning = cfg.optBoolean("decode_conditioning", false)
        val windowMode = cfg.optString("window_mode", "super-window").lowercase()
        val disableAdaptiveLeveling = cfg.optBoolean("disable_adaptive_leveling", false)
        val whisperMinSec = cfg.optInt("whisper_min_sec", runtime.evalWhisperMinSec)
        val whisperMaxSec = cfg.optInt("whisper_max_sec", runtime.evalWhisperMaxSec)
        val whisperLongSilenceMs = cfg.optLong("whisper_long_silence_ms", runtime.evalWhisperLongSilenceMs)
        val prevForcePerTurn = runtime.evalForcePerTurn
        val prevDisableAdaptive = runtime.evalDisableAdaptiveLeveling
        val prevWhisperMinSec = runtime.evalWhisperMinSec
        val prevWhisperMaxSec = runtime.evalWhisperMaxSec
        val prevWhisperLongSilenceMs = runtime.evalWhisperLongSilenceMs
        runtime.evalForcePerTurn = windowMode == "per-turn"
        runtime.evalDisableAdaptiveLeveling = disableAdaptiveLeveling
        runtime.evalWhisperMinSec = whisperMinSec
        runtime.evalWhisperMaxSec = whisperMaxSec
        runtime.evalWhisperLongSilenceMs = whisperLongSilenceMs
        val ownerVec = if (useOwnerVoiceprint) voiceProfile.load() else null

        val wakeLock = runCatching {
            val pm = appContext.getSystemService(Context.POWER_SERVICE) as PowerManager
            pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "recall:eval_suite").apply {
                setReferenceCounted(false)
                acquire(60L * 60L * 1000L)
            }
        }.getOrNull()

        val outFile = File(workDir, "predictions.json")
        val resultsArray = JSONArray()

        val metadataObj = JSONObject()
            .put("sttModel", sttDescriptor!!.rootPath.substringAfterLast('/'))
            .put("diarModel", diarDescriptor?.rootPath?.substringAfterLast('/') ?: "none")
            .put("windowMode", windowMode)
            .put("adaptiveLeveling", !disableAdaptiveLeveling)
            .put("enableVoiceSplit", enableVoiceSplit)
            .put("useOwnerVoiceprint", ownerVec != null)
            .put("decodeConditioning", decodeConditioning)
            .put("threads", threadOverride)
            .put("whisperWindowSec", "$whisperMinSec-$whisperMaxSec")
            .put("batchSingleLoad", true)

        val tempWavs = ArrayList<File>()
        try {
            // Decode all audio files up front (parallel to single-item behavior) so transcribeBatch
            // loads each native ONNX engine (Silero VAD, Pyannote, CAM++, STT) strictly ONCE across
            // the entire suite while preserving the single-native-model-in-RAM invariant.
            data class PreparedItem(
                val id: String,
                val batchItem: LocalAiRuntime.BatchTranscribeItem?,
                val durationMs: Long,
                val decodeElapsedMs: Long,
                val error: String? = null,
            )
            val prepared = ArrayList<PreparedItem>(items.length())
            for (i in 0 until items.length()) {
                val item = items.getJSONObject(i)
                val id = item.getString("id")
                val relAudio = item.getString("audio_file")
                val audioFile = File(workDir, relAudio)
                val lang = item.optString("language", defaultLang).ifBlank { defaultLang }
                if (!audioFile.isFile) {
                    prepared += PreparedItem(id, null, 0L, 0L, "Audio file missing: $relAudio")
                    continue
                }
                val tDec = SystemClock.elapsedRealtime()
                val tempWav = File(workDir, "tmp_${id}.wav")
                try {
                    val needsDecode = decodeConditioning || !isAlready16kMonoWav(audioFile)
                    val wavToUse = if (needsDecode) {
                        AudioWavDecoder.decodeTo16kMonoWav(
                            context = appContext,
                            sourceUri = Uri.fromFile(audioFile),
                            outputWav = tempWav,
                            applyConditioning = decodeConditioning,
                        )
                        tempWavs += tempWav
                        tempWav
                    } else {
                        audioFile
                    }
                    val durationMs = estimateWavDurationMs(wavToUse)
                    val decElapsed = (SystemClock.elapsedRealtime() - tDec).coerceAtLeast(0L)
                    prepared += PreparedItem(
                        id = id,
                        batchItem = LocalAiRuntime.BatchTranscribeItem(id = id, wavFile = wavToUse, languageCode = lang),
                        durationMs = durationMs,
                        decodeElapsedMs = decElapsed,
                    )
                } catch (t: Throwable) {
                    tempWav.delete()
                    prepared += PreparedItem(id, null, 0L, 0L, "${t.javaClass.simpleName}: ${t.message}")
                }
            }

            val validBatchItems = prepared.mapNotNull { it.batchItem }
            val precomputedWordsById = HashMap<String, List<SherpaTokenSegmenter.TimedWord>>()
            for (i in 0 until items.length()) {
                val item = items.getJSONObject(i)
                val cachedWordsArr = item.optJSONArray("cached_words") ?: continue
                val id = item.getString("id")
                val list = ArrayList<SherpaTokenSegmenter.TimedWord>(cachedWordsArr.length())
                for (wIdx in 0 until cachedWordsArr.length()) {
                    val wObj = cachedWordsArr.getJSONObject(wIdx)
                    list += SherpaTokenSegmenter.TimedWord(
                        text = wObj.getString("t"),
                        startMs = wObj.getLong("s"),
                        endMs = wObj.getLong("e"),
                    )
                }
                if (list.isNotEmpty()) precomputedWordsById[id] = list
            }
            if (precomputedWordsById.isNotEmpty()) {
                metadataObj.put("reusedSttItems", precomputedWordsById.size)
            }
            val tBatchStart = SystemClock.elapsedRealtime()
            val batchResultsById = if (validBatchItems.isNotEmpty()) {
                runtime.transcribeBatch(
                    items = validBatchItems,
                    model = sttDescriptor,
                    threadOverride = threadOverride,
                    diarization = diarDescriptor,
                    diarizationSpeakers = 2,
                    enableVoiceSplit = enableVoiceSplit,
                    ownerVoiceprint = ownerVec,
                    precomputedWordsById = precomputedWordsById,
                ).associateBy { it.id }
            } else {
                emptyMap()
            }
            val batchWallMs = (SystemClock.elapsedRealtime() - tBatchStart).coerceAtLeast(1L)
            metadataObj.put("batchWallMs", batchWallMs)
            val pssKb = Debug.getPss()

            for (prep in prepared) {
                val itemObj = JSONObject().put("id", prep.id)
                if (prep.error != null) {
                    itemObj.put("error", prep.error)
                    resultsArray.put(itemObj)
                    continue
                }
                val bRes = batchResultsById[prep.id]
                val out = bRes?.output
                if (bRes == null || bRes.error != null || out == null) {
                    itemObj.put("error", bRes?.error ?: "Missing batch result")
                    resultsArray.put(itemObj)
                    continue
                }
                val elapsedMs = (prep.decodeElapsedMs + bRes.elapsedMs).coerceAtLeast(1L)
                val matchedOwner = if (ownerVec != null && out.speakerVoices.isNotEmpty()) {
                    VoiceMatcher.pickOwner(ownerVec, out.speakerVoices, narrowband = out.isNarrowband)
                } else {
                    null
                }
                val segArr = JSONArray()
                for (seg in out.segments) {
                    val ovArr = JSONArray()
                    seg.overlapSpeakers.forEach { ovArr.put(it) }
                    segArr.put(
                        JSONObject()
                            .put("text", seg.text)
                            .put("startMs", seg.startMs)
                            .put("endMs", seg.endMs)
                            .put("speaker", seg.speaker ?: JSONObject.NULL)
                            .put("overlapSpeakers", ovArr)
                    )
                }
                val logArr = JSONArray()
                bRes.diagLogs.forEach { logArr.put(it) }
                val wordsArr = JSONArray()
                for (w in bRes.globalWords) {
                    wordsArr.put(JSONObject().put("t", w.text).put("s", w.startMs).put("e", w.endMs))
                }

                itemObj
                    .put("durationMs", prep.durationMs)
                    .put("elapsedMs", elapsedMs)
                    .put("rtf", if (prep.durationMs > 0L) elapsedMs.toDouble() / prep.durationMs.toDouble() else 0.0)
                    .put("pssKb", pssKb)
                    .put("language", out.language ?: JSONObject.NULL)
                    .put("ownerSpeaker", matchedOwner ?: JSONObject.NULL)
                    .put("speakerCount", out.segments.mapNotNull { it.speaker }.distinct().size)
                    .put("fullText", out.fullText)
                    .put("segments", segArr)
                    .put("words", wordsArr)
                    .put("diagLogs", logArr)
                resultsArray.put(itemObj)
            }

            outFile.writeText(
                JSONObject()
                    .put("meta", metadataObj)
                    .put("results", resultsArray)
                    .toString(2),
                Charsets.UTF_8,
            )
        } finally {
            tempWavs.forEach { runCatching { it.delete() } }
            runtime.evalForcePerTurn = prevForcePerTurn
            runtime.evalDisableAdaptiveLeveling = prevDisableAdaptive
            runtime.evalWhisperMinSec = prevWhisperMinSec
            runtime.evalWhisperMaxSec = prevWhisperMaxSec
            runtime.evalWhisperLongSilenceMs = prevWhisperLongSilenceMs
            runCatching { if (wakeLock?.isHeld == true) wakeLock.release() }
        }
    }

    /**
     * Exports starred recordings + user-corrected transcripts from Recall's local SQLite store via
     * Android's persisted SAF URIs into `filesDir/eval_export/` with anonymized IDs (`priv_01`,
     * `priv_02`, ...) and zero contact/number metadata for local git-ignored evaluation.
     */
    @Test
    fun exportStarredForEval() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val appContext = instrumentation.targetContext.applicationContext
        val store = (appContext as? com.recall.App)?.store ?: RecordingStore(appContext)
        store.ensureLoaded()
        val starred = store.recordings.value.filter { it.starred }.sortedBy { it.id }
        val namesMapAll = store.speakerNames.value

        val exportDir = File(appContext.filesDir, "eval_export").apply {
            deleteRecursively()
            mkdirs()
        }
        val itemsArr = JSONArray()
        for ((idx, rec) in starred.withIndex()) {
            val privId = "priv_%02d".format(java.util.Locale.US, idx + 1)
            val ext = rec.fileName.substringAfterLast('.', "").lowercase().takeIf { it.length in 2..5 } ?: "ogg"
            val audioName = "${privId}.$ext"
            val dstFile = File(exportDir, audioName)
            val copied = runCatching {
                appContext.contentResolver.openInputStream(rec.contentUri)?.use { ins ->
                    dstFile.outputStream().use { outs -> ins.copyTo(outs) }
                    true
                } ?: false
            }.getOrDefault(false)
            if (!copied || !dstFile.isFile || dstFile.length() <= 0L) continue

            val recNames = namesMapAll[rec.id].orEmpty()
            val ownerSp = rec.ownerSpeaker ?: recNames.entries.firstOrNull { (_, nm) ->
                nm.trim().lowercase() in setOf("you", "me", "אני")
            }?.key

            val labelMap = LinkedHashMap<Int, String>()
            var otherCount = 0
            val turnsArr = JSONArray()
            var lastLabel: String? = null
            var lastText = StringBuilder()

            fun flushTurn() {
                val lbl = lastLabel ?: return
                val t = lastText.toString().trim()
                if (t.isNotEmpty()) {
                    turnsArr.put(JSONObject().put("speaker", lbl).put("text", t))
                }
                lastLabel = null
                lastText = StringBuilder()
            }

            for (seg in rec.segments) {
                val txt = seg.text.trim()
                if (txt.isEmpty()) continue
                val sp = seg.speaker ?: 0
                val lbl = labelMap.getOrPut(sp) {
                    if (ownerSp != null && sp == ownerSp) {
                        "Me"
                    } else {
                        otherCount++
                        if (otherCount == 1) "Other" else "Other$otherCount"
                    }
                }
                if (lbl == lastLabel) {
                    if (lastText.isNotEmpty()) lastText.append(' ')
                    lastText.append(txt)
                } else {
                    flushTurn()
                    lastLabel = lbl
                    lastText.append(txt)
                }
            }
            flushTurn()
            if (turnsArr.length() == 0 && !rec.transcript.isNullOrBlank()) {
                turnsArr.put(JSONObject().put("speaker", "Spk0").put("text", rec.transcript.trim()))
            }

            itemsArr.put(
                JSONObject()
                    .put("id", privId)
                    .put("audio_file", audioName)
                    .put("duration_ms", rec.durationMs)
                    .put("language", rec.language?.takeIf { it.isNotBlank() } ?: "he")
                    .put("has_owner", labelMap.values.any { it == "Me" })
                    .put("expected_speakers", labelMap.size.coerceAtLeast(1))
                    .put("turns", turnsArr)
            )
        }
        File(exportDir, "starred_manifest.json").writeText(
            JSONObject().put("items", itemsArr).toString(2),
            Charsets.UTF_8,
        )
    }

    private fun isAlready16kMonoWav(file: File): Boolean {
        if (!file.name.lowercase().endsWith(".wav") || file.length() < 44L) return false
        return runCatching {
            file.inputStream().use { ins ->
                val hdr = ByteArray(44)
                if (ins.read(hdr) != 44) return false
                val riff = String(hdr, 0, 4, Charsets.US_ASCII)
                val wave = String(hdr, 8, 4, Charsets.US_ASCII)
                val fmt = String(hdr, 12, 4, Charsets.US_ASCII)
                val audioFmt = (hdr[20].toInt() and 0xFF) or ((hdr[21].toInt() and 0xFF) shl 8)
                val channels = (hdr[22].toInt() and 0xFF) or ((hdr[23].toInt() and 0xFF) shl 8)
                val sr = (hdr[24].toInt() and 0xFF) or
                    ((hdr[25].toInt() and 0xFF) shl 8) or
                    ((hdr[26].toInt() and 0xFF) shl 16) or
                    ((hdr[27].toInt() and 0xFF) shl 24)
                val bits = (hdr[34].toInt() and 0xFF) or ((hdr[35].toInt() and 0xFF) shl 8)
                riff == "RIFF" && wave == "WAVE" && fmt == "fmt " && audioFmt == 1 && channels == 1 && sr == 16_000 && bits == 16
            }
        }.getOrDefault(false)
    }

    private fun estimateWavDurationMs(wavFile: File): Long {
        val dataBytes = (wavFile.length() - 44L).coerceAtLeast(0L)
        return (dataBytes * 1000L) / (16_000L * 2L)
    }
}

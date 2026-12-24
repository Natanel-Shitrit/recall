package com.recall.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.net.Uri
import androidx.compose.runtime.Immutable
import com.recall.ai.CommonCorrectionsEngine
import com.recall.ai.CorrectionRule
import com.recall.ai.TranscriptEditOps
import com.recall.ai.VoiceMatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

enum class Direction { INCOMING, OUTGOING, UNKNOWN }

enum class AiStatus { NONE, QUEUED, TRANSCRIBING, SUMMARIZING, INDEXING, DONE, ERROR }

@Immutable
data class TranscriptSegment(
    val text: String,
    val startMs: Long,
    val endMs: Long,
    /** 0-based speaker cluster ID when diarization is available (`0` = Speaker 1, `1` = Speaker 2, ...). */
    val speaker: Int? = null,
    /** Additional 0-based speaker IDs detected talking simultaneously over this segment (mono overlap). */
    val overlapSpeakers: List<Int> = emptyList(),
)

data class TranscriptChunk(
    val id: Long = 0L,
    val recordingId: Long,
    val chunkIndex: Int,
    val startMs: Long,
    val endMs: Long,
    val text: String,
    val embedding: FloatArray? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is TranscriptChunk) return false
        return id == other.id &&
            recordingId == other.recordingId &&
            chunkIndex == other.chunkIndex &&
            startMs == other.startMs &&
            endMs == other.endMs &&
            text == other.text &&
            embedding.contentEquals(other.embedding)
    }

    override fun hashCode(): Int {
        var result = id.hashCode()
        result = 31 * result + recordingId.hashCode()
        result = 31 * result + chunkIndex
        result = 31 * result + startMs.hashCode()
        result = 31 * result + endMs.hashCode()
        result = 31 * result + text.hashCode()
        result = 31 * result + (embedding?.contentHashCode() ?: 0)
        return result
    }
}

/** Pure-Kotlin JSON codec for storing timestamped transcript segments in SQLite. */
object SegmentJson {
    fun encode(segments: List<TranscriptSegment>): String {
        val arr = JSONArray()
        for (seg in segments) {
            val obj = JSONObject()
                .put("t", seg.text)
                .put("s", seg.startMs)
                .put("e", seg.endMs)
            if (seg.speaker != null) obj.put("sp", seg.speaker)
            if (seg.overlapSpeakers.isNotEmpty()) {
                val ov = JSONArray()
                for (id in seg.overlapSpeakers) ov.put(id)
                obj.put("ov", ov)
            }
            arr.put(obj)
        }
        return arr.toString()
    }

    fun decode(raw: String?): List<TranscriptSegment> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            val out = ArrayList<TranscriptSegment>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.optJSONObject(i) ?: continue
                val text = o.optString("t", "").trim()
                if (text.isNotEmpty()) {
                    val s = o.optLong("s", 0L).coerceAtLeast(0L)
                    val e = o.optLong("e", s).coerceAtLeast(s)
                    val sp = if (o.has("sp") && !o.isNull("sp")) o.optInt("sp", -1).takeIf { it >= 0 } else null
                    val ovArr = o.optJSONArray("ov")
                    val overlap = if (ovArr != null && ovArr.length() > 0) {
                        val list = ArrayList<Int>(ovArr.length())
                        for (j in 0 until ovArr.length()) {
                            val id = ovArr.optInt(j, -1)
                            if (id >= 0 && id != sp && id !in list) list += id
                        }
                        list
                    } else {
                        emptyList()
                    }
                    out += TranscriptSegment(text = text, startMs = s, endMs = e, speaker = sp, overlapSpeakers = overlap)
                }
            }
            out
        }.getOrDefault(emptyList())
    }
}

/** Pure-Kotlin binary codec + cosine math for storing L2-normalized embedding vectors in SQLite BLOBs. */
object VectorCodec {
    fun l2Normalize(v: FloatArray): FloatArray {
        if (v.isEmpty()) return v
        var sumSq = 0.0
        for (x in v) sumSq += x * x
        if (sumSq <= 0.0) return v.copyOf()
        val inv = (1.0 / sqrt(sumSq)).toFloat()
        return FloatArray(v.size) { v[it] * inv }
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.isEmpty() || a.size != b.size) return 0f
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for (i in a.indices) {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        return if (na <= 0.0 || nb <= 0.0) 0f else (dot / (sqrt(na) * sqrt(nb))).toFloat()
    }

    fun encode(v: FloatArray): ByteArray {
        val bb = ByteBuffer.allocate(v.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (x in v) bb.putFloat(x)
        return bb.array()
    }

    fun decode(bytes: ByteArray?): FloatArray? {
        if (bytes == null || bytes.isEmpty() || bytes.size % 4 != 0) return null
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { bb.float }
    }
}

data class DiscoveredAudioFile(
    val uri: String,
    val fileName: String,
    val mimeType: String,
    val startedAt: Long,
    val durationMs: Long,
    val direction: Direction,
    val number: String?,
    val name: String?,
    val sizeBytes: Long,
    val lastModified: Long,
)

@Immutable
data class Recording(
    val id: Long,
    val uri: String,
    val fileName: String,
    val mimeType: String,
    val startedAt: Long,
    val durationMs: Long,
    val direction: Direction,
    val number: String?,
    val name: String?,
    val sizeBytes: Long,
    val lastModified: Long,
    val starred: Boolean = false,
    val transcript: String? = null,
    val segments: List<TranscriptSegment> = emptyList(),
    val language: String? = null,
    val summary: String? = null,
    val topic: String? = null,
    val keyPoints: List<String> = emptyList(),
    val aiStatus: AiStatus = AiStatus.NONE,
    val aiError: String? = null,
    val aiProcessedAt: Long = 0L,
    val ownerSpeaker: Int? = null,
    val ownerManual: Boolean = false,
    val editedAt: Long = 0L,
) {
    val contentUri: Uri get() = Uri.parse(uri)

    val title: String
        get() = name?.takeIf { it.isNotBlank() }
            ?: number?.takeIf { it.isNotBlank() }
            ?: fileName.substringBeforeLast('.')

    val hasAiNotes: Boolean
        get() = !transcript.isNullOrBlank() || !summary.isNullOrBlank()
}

/** Local SQLite index over GrapheneOS native call recordings and on-device AI transcripts/summaries/chunks. */
class RecordingStore(
    context: Context,
    eagerLoad: Boolean = false,
    dbName: String = "call_notes.db",
) {
    private val db = Db(context.applicationContext, dbName)
    private val _recordings = MutableStateFlow<List<Recording>>(emptyList())
    val recordings: StateFlow<List<Recording>> = _recordings

    private val _speakerNames = MutableStateFlow<Map<Long, Map<Int, String>>>(emptyMap())
    val speakerNames: StateFlow<Map<Long, Map<Int, String>>> = _speakerNames

    private val _corrections = MutableStateFlow<List<CorrectionRule>>(emptyList())
    val corrections: StateFlow<List<CorrectionRule>> = _corrections

    private val _loaded = MutableStateFlow(false)
    val loaded: StateFlow<Boolean> = _loaded

    @Volatile
    private var cachedChunks: List<TranscriptChunk>? = null

    init {
        if (eagerLoad) {
            ensureLoaded()
        }
    }

    /** Loads initial SQLite state off the main thread during app startup. */
    fun initAsync(scope: CoroutineScope) {
        scope.launch(Dispatchers.IO) {
            ensureLoaded()
        }
    }

    @Synchronized
    fun ensureLoaded() {
        if (_loaded.value) return
        db.writableDatabase
        reload()
        reloadSpeakerNames()
        reloadCorrections()
        _loaded.value = true
    }

    /** Returns an in-memory URI -> Recording snapshot for fast incremental scanning. */
    fun existingByUriSnapshot(): Map<String, Recording> {
        ensureLoaded()
        val current = _recordings.value
        val map = HashMap<String, Recording>(current.size * 2)
        for (rec in current) {
            map[rec.uri] = rec
        }
        return map
    }

    fun getById(id: Long): Recording? {
        ensureLoaded()
        return _recordings.value.firstOrNull { it.id == id }
    }

    /** Synchronizes the SQLite index with files currently discovered in `Recordings/CallRecordings`. */
    @Synchronized
    fun syncDiscovered(files: List<DiscoveredAudioFile>): List<Long> {
        val wdb = db.writableDatabase
        val existingByUri = HashMap<String, ExistingMeta>()
        wdb.rawQuery(
            "SELECT id, uri, last_modified, size_bytes, duration_ms, name, number, direction FROM $TABLE",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                existingByUri[c.getString(1)] = ExistingMeta(
                    id = c.getLong(0),
                    lastModified = c.getLong(2),
                    sizeBytes = c.getLong(3),
                    durationMs = c.getLong(4),
                    name = c.getString(5),
                    number = c.getString(6),
                    direction = runCatching { Direction.valueOf(c.getString(7)) }.getOrDefault(Direction.UNKNOWN),
                )
            }
        }

        val seenUris = HashSet<String>(files.size * 2)
        val newIds = ArrayList<Long>()
        var changed = false

        wdb.beginTransaction()
        try {
            for (file in files) {
                seenUris += file.uri
                val existing = existingByUri[file.uri]
                if (existing == null) {
                    val id = wdb.insertOrThrow(TABLE, null, ContentValues().apply {
                        put("uri", file.uri)
                        put("file_name", file.fileName)
                        put("mime_type", file.mimeType)
                        put("started_at", file.startedAt)
                        put("duration_ms", file.durationMs)
                        put("direction", file.direction.name)
                        put("number", file.number)
                        put("name", file.name)
                        put("size_bytes", file.sizeBytes)
                        put("last_modified", file.lastModified)
                    })
                    newIds += id
                    changed = true
                } else {
                    val contentChanged = existing.lastModified != file.lastModified || existing.sizeBytes != file.sizeBytes
                    val needsDurationFill = existing.durationMs <= 0L && file.durationMs > 0L
                    val needsMetadataFill = (existing.name.isNullOrBlank() && !file.name.isNullOrBlank()) ||
                        (existing.number.isNullOrBlank() && !file.number.isNullOrBlank()) ||
                        (existing.direction == Direction.UNKNOWN && file.direction != Direction.UNKNOWN)

                    if (contentChanged || needsDurationFill || needsMetadataFill) {
                        val cv = ContentValues().apply {
                            put("file_name", file.fileName)
                            put("mime_type", file.mimeType)
                            put("size_bytes", file.sizeBytes)
                            put("last_modified", file.lastModified)
                            if (file.durationMs > 0) put("duration_ms", file.durationMs)
                            if (existing.name.isNullOrBlank() && !file.name.isNullOrBlank()) put("name", file.name)
                            if (existing.number.isNullOrBlank() && !file.number.isNullOrBlank()) put("number", file.number)
                            if (existing.direction == Direction.UNKNOWN && file.direction != Direction.UNKNOWN) {
                                put("direction", file.direction.name)
                            }
                            if (contentChanged) {
                                // Underlying audio changed: clear stale AI notes so it can be re-processed cleanly.
                                put("started_at", file.startedAt)
                                putNull("transcript")
                                putNull("transcript_segments")
                                putNull("language")
                                putNull("topic")
                                putNull("summary")
                                putNull("key_points")
                                putNull("owner_speaker")
                                put("owner_manual", 0)
                                put("edited_at", 0L)
                                put("ai_status", AiStatus.NONE.name)
                                putNull("ai_error")
                                put("ai_processed_at", 0L)
                            }
                        }
                        wdb.update(TABLE, cv, "id = ?", arrayOf(existing.id.toString()))
                        if (contentChanged) {
                            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(existing.id.toString()))
                            wdb.delete(SPEAKER_VOICES_TABLE, "recording_id = ?", arrayOf(existing.id.toString()))
                            deleteFtsRow(wdb, existing.id)
                            cachedChunks = null
                        }
                        changed = true
                    }
                }
            }

            for ((uri, meta) in existingByUri) {
                if (uri !in seenUris) {
                    wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(meta.id.toString()))
                    wdb.delete(SPEAKER_NAMES_TABLE, "recording_id = ?", arrayOf(meta.id.toString()))
                    wdb.delete(SPEAKER_VOICES_TABLE, "recording_id = ?", arrayOf(meta.id.toString()))
                    deleteFtsRow(wdb, meta.id)
                    wdb.delete(TABLE, "id = ?", arrayOf(meta.id.toString()))
                    cachedChunks = null
                    changed = true
                }
            }

            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        if (changed) {
            reload()
            reloadSpeakerNames()
        }
        return newIds
    }

    /** Batch-updates probed audio durations (in ms) for newly discovered files without a full DB reload. */
    @Synchronized
    fun updateDurations(durationsById: Map<Long, Long>) {
        if (durationsById.isEmpty()) return
        val wdb = db.writableDatabase
        var updatedAny = false
        wdb.beginTransaction()
        try {
            val cv = ContentValues(1)
            for ((id, durationMs) in durationsById) {
                if (durationMs <= 0L) continue
                cv.put("duration_ms", durationMs)
                wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
                updatedAny = true
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        if (!updatedAny) return
        val current = _recordings.value
        val patched = ArrayList<Recording>(current.size)
        for (rec in current) {
            val dur = durationsById[rec.id]
            patched += if (dur != null && dur > 0L) rec.copy(durationMs = dur) else rec
        }
        _recordings.value = patched
    }

    /** Toggles favorite/star status for [id] and updates the in-memory snapshot immediately. */
    @Synchronized
    fun setStarred(id: Long, starred: Boolean) {
        val cv = ContentValues(1).apply { put("starred", if (starred) 1 else 0) }
        db.writableDatabase.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
        patchRecordingInMemory(id) { it.copy(starred = starred) }
    }

    @Synchronized
    fun setAiStatus(id: Long, status: AiStatus, error: String? = null) {
        val cv = ContentValues(2).apply {
            put("ai_status", status.name)
            if (error == null) putNull("ai_error") else put("ai_error", error.take(400))
        }
        db.writableDatabase.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
        patchRecordingInMemory(id) { it.copy(aiStatus = status, aiError = error?.take(400)) }
    }

    /** Batch-updates [ai_status] for multiple recordings in a single SQLite transaction. */
    @Synchronized
    fun setAiStatusBatch(ids: Collection<Long>, status: AiStatus) {
        if (ids.isEmpty()) return
        val idSet = ids.toHashSet()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(2).apply {
                put("ai_status", status.name)
                putNull("ai_error")
            }
            for (id in idSet) {
                wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        val current = _recordings.value
        val patched = ArrayList<Recording>(current.size)
        for (rec in current) {
            patched += if (rec.id in idSet) rec.copy(aiStatus = status, aiError = null) else rec
        }
        _recordings.value = patched
    }

    /**
     * Resets all recordings currently in [statuses] in a single transaction. Recordings whose IDs
     * are in [overrideToQueuedIds] are restored to [AiStatus.QUEUED] (e.g. crashed mid-run while
     * WorkManager still has them queued); all others fall back to [AiStatus.DONE] or [AiStatus.NONE].
     */
    @Synchronized
    fun resetStatusesToFallback(
        statuses: Set<AiStatus>,
        overrideToQueuedIds: Set<Long> = emptySet(),
    ): Int {
        if (statuses.isEmpty()) return 0
        val current = _recordings.value
        val targets = current.filter { it.aiStatus in statuses }
        if (targets.isEmpty()) return 0

        val updates = HashMap<Long, AiStatus>(targets.size)
        for (rec in targets) {
            updates[rec.id] = when {
                rec.id in overrideToQueuedIds -> AiStatus.QUEUED
                rec.hasAiNotes -> AiStatus.DONE
                else -> AiStatus.NONE
            }
        }

        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(2)
            for ((id, nextStatus) in updates) {
                cv.clear()
                cv.put("ai_status", nextStatus.name)
                cv.putNull("ai_error")
                wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }

        val patched = ArrayList<Recording>(current.size)
        for (rec in current) {
            val next = updates[rec.id]
            patched += if (next != null) rec.copy(aiStatus = next, aiError = null) else rec
        }
        _recordings.value = patched
        return updates.size
    }

    /** Clears all saved AI notes, segments, chunks, and FTS entry for [id] before a forced re-process. */
    @Synchronized
    fun clearAiNotes(id: Long) {
        ensureLoaded()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(10).apply {
                putNull("transcript")
                putNull("transcript_segments")
                putNull("language")
                putNull("topic")
                putNull("summary")
                putNull("key_points")
                putNull("owner_speaker")
                put("owner_manual", 0)
                put("edited_at", 0L)
                putNull("ai_error")
            }
            wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(id.toString()))
            wdb.delete(SPEAKER_VOICES_TABLE, "recording_id = ?", arrayOf(id.toString()))
            deleteFtsRow(wdb, id)
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        cachedChunks = null
        patchRecordingInMemory(id) {
            it.copy(
                transcript = null,
                segments = emptyList(),
                language = null,
                topic = null,
                summary = null,
                keyPoints = emptyList(),
                ownerSpeaker = null,
                ownerManual = false,
                editedAt = 0L,
                aiError = null,
            )
        }
    }

    /** Saves transcription output (full text + timestamped segments + detected language). */
    @Synchronized
    fun saveTranscript(
        id: Long,
        transcript: String,
        segments: List<TranscriptSegment>,
        language: String?,
    ) {
        ensureLoaded()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(3).apply {
                put("transcript", transcript)
                put("transcript_segments", SegmentJson.encode(segments))
                if (language.isNullOrBlank()) putNull("language") else put("language", language)
            }
            val updated = wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            if (updated > 0) {
                upsertFtsRow(wdb, id, transcript = transcript, summary = getById(id)?.summary.orEmpty())
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) {
            it.copy(transcript = transcript, segments = segments, language = language)
        }
    }

    /** Saves LLM topic, summary, and bulleted key points. */
    @Synchronized
    fun saveSummary(
        id: Long,
        summary: String,
        keyPoints: List<String>,
        topic: String? = null,
    ) {
        ensureLoaded()
        val cleanTopic = topic?.trim()?.takeIf { it.isNotEmpty() }
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(3).apply {
                put("summary", summary)
                put("key_points", encodeKeyPoints(keyPoints))
                if (cleanTopic == null) putNull("topic") else put("topic", cleanTopic)
            }
            val updated = wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            if (updated > 0) {
                val rec = getById(id)
                upsertFtsRow(
                    wdb,
                    id,
                    transcript = rec?.transcript.orEmpty(),
                    summary = (listOfNotNull(cleanTopic, summary) + keyPoints).joinToString("\n"),
                )
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) { it.copy(topic = cleanTopic ?: it.topic, summary = summary, keyPoints = keyPoints) }
    }

    /** Saves per-speaker L2 voiceprints and optional matched owner speaker ("You") for [id]. */
    @Synchronized
    fun saveSpeakerVoices(
        id: Long,
        voices: Map<Int, FloatArray>,
        ownerSpeaker: Int? = null,
    ) {
        ensureLoaded()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            wdb.delete(SPEAKER_VOICES_TABLE, "recording_id = ?", arrayOf(id.toString()))
            for ((sp, vec) in voices) {
                if (vec.isEmpty()) continue
                val cv = ContentValues(3).apply {
                    put("recording_id", id)
                    put("speaker", sp)
                    put("embedding", VectorCodec.encode(VectorCodec.l2Normalize(vec)))
                }
                wdb.insertWithOnConflict(SPEAKER_VOICES_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
            }
            val rec = getById(id)
            if (rec != null && !rec.ownerManual) {
                val cv = ContentValues(1).apply {
                    if (ownerSpeaker == null) putNull("owner_speaker") else put("owner_speaker", ownerSpeaker)
                }
                wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) { rec ->
            if (rec.ownerManual) rec else rec.copy(ownerSpeaker = ownerSpeaker)
        }
    }

    /** Loads stored per-speaker L2 voiceprints for [id]. */
    fun loadSpeakerVoices(id: Long): Map<Int, FloatArray> {
        ensureLoaded()
        val out = LinkedHashMap<Int, FloatArray>()
        db.readableDatabase.rawQuery(
            "SELECT speaker, embedding FROM $SPEAKER_VOICES_TABLE WHERE recording_id = ?",
            arrayOf(id.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                val sp = c.getInt(0)
                val vec = VectorCodec.decode(c.getBlob(1))
                if (vec != null && vec.isNotEmpty()) out[sp] = vec
            }
        }
        return out
    }

    /** Marks [speaker] as the phone owner ("You") on [id] (or clears it when null). */
    @Synchronized
    fun setOwnerSpeaker(id: Long, speaker: Int?, manual: Boolean = true) {
        ensureLoaded()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(2).apply {
                if (speaker == null) putNull("owner_speaker") else put("owner_speaker", speaker)
                put("owner_manual", if (manual) 1 else 0)
            }
            wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            if (speaker != null) {
                wdb.delete(SPEAKER_NAMES_TABLE, "recording_id = ? AND speaker = ?", arrayOf(id.toString(), speaker.toString()))
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) { it.copy(ownerSpeaker = speaker, ownerManual = manual) }
        if (speaker != null) reloadSpeakerNames()
    }

    /** Runs [VoiceMatcher.pickOwner] against every non-manual recording with stored speaker voiceprints. */
    @Synchronized
    fun matchOwnerAcrossCalls(ownerProfile: FloatArray): Int {
        ensureLoaded()
        if (ownerProfile.isEmpty()) return 0
        val byRec = HashMap<Long, MutableMap<Int, FloatArray>>()
        db.readableDatabase.rawQuery(
            "SELECT recording_id, speaker, embedding FROM $SPEAKER_VOICES_TABLE",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                val recId = c.getLong(0)
                val sp = c.getInt(1)
                val vec = VectorCodec.decode(c.getBlob(2)) ?: continue
                byRec.getOrPut(recId) { LinkedHashMap() }[sp] = vec
            }
        }
        val updates = HashMap<Long, Int?>()
        for (rec in _recordings.value) {
            if (rec.ownerManual) continue
            val voices = byRec[rec.id] ?: continue
            val matched = VoiceMatcher.pickOwner(ownerProfile, voices)
            if (matched != rec.ownerSpeaker) {
                updates[rec.id] = matched
            }
        }
        if (updates.isEmpty()) return 0
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(1)
            for ((recId, sp) in updates) {
                cv.clear()
                if (sp == null) cv.putNull("owner_speaker") else cv.put("owner_speaker", sp)
                wdb.update(TABLE, cv, "id = ?", arrayOf(recId.toString()))
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        val patched = _recordings.value.map { rec ->
            if (rec.id in updates) rec.copy(ownerSpeaker = updates[rec.id]) else rec
        }
        _recordings.value = patched
        return updates.size
    }

    /** Clears all automatic (non-manual) owner labels when the user forgets their voiceprint. */
    @Synchronized
    fun clearAutoOwners() {
        ensureLoaded()
        val wdb = db.writableDatabase
        val cv = ContentValues(1).apply { putNull("owner_speaker") }
        wdb.update(TABLE, cv, "owner_manual = 0", null)
        _recordings.value = _recordings.value.map { rec ->
            if (rec.ownerManual) rec else rec.copy(ownerSpeaker = null)
        }
    }

    /** Renames [speaker] on [id] (blank removes the custom name). */
    @Synchronized
    fun setSpeakerName(id: Long, speaker: Int, name: String) {
        ensureLoaded()
        val clean = name.trim()
        val wdb = db.writableDatabase
        if (clean.isEmpty()) {
            wdb.delete(SPEAKER_NAMES_TABLE, "recording_id = ? AND speaker = ?", arrayOf(id.toString(), speaker.toString()))
        } else {
            val cv = ContentValues(3).apply {
                put("recording_id", id)
                put("speaker", speaker)
                put("name", clean)
            }
            wdb.insertWithOnConflict(SPEAKER_NAMES_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        }
        reloadSpeakerNames()
    }

    /** Updates edited transcript segments (edit text, split, reassign, or merge speakers) and marks [editedAt]. */
    @Synchronized
    fun updateSegments(
        id: Long,
        segments: List<TranscriptSegment>,
        edited: Boolean = true,
        mergedFromSpeaker: Int? = null,
        mergedIntoSpeaker: Int? = null,
    ) {
        ensureLoaded()
        val fullText = TranscriptEditOps.rebuildFullText(segments)
        val editedAtMs = if (edited) System.currentTimeMillis() else (getById(id)?.editedAt ?: 0L)
        val rec = getById(id)
        val newOwner = if (mergedFromSpeaker != null && mergedIntoSpeaker != null && rec?.ownerSpeaker == mergedFromSpeaker) {
            mergedIntoSpeaker
        } else {
            rec?.ownerSpeaker
        }
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(4).apply {
                put("transcript", fullText)
                put("transcript_segments", SegmentJson.encode(segments))
                put("edited_at", editedAtMs)
                if (newOwner == null) putNull("owner_speaker") else put("owner_speaker", newOwner)
            }
            wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            if (mergedFromSpeaker != null) {
                wdb.delete(SPEAKER_NAMES_TABLE, "recording_id = ? AND speaker = ?", arrayOf(id.toString(), mergedFromSpeaker.toString()))
            }
            upsertFtsRow(
                wdb,
                id,
                transcript = fullText,
                summary = (listOfNotNull(rec?.topic, rec?.summary) + rec?.keyPoints.orEmpty()).joinToString("\n"),
            )
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) {
            it.copy(transcript = fullText, segments = segments, editedAt = editedAtMs, ownerSpeaker = newOwner)
        }
        if (mergedFromSpeaker != null) reloadSpeakerNames()
    }

    /** Inserts or updates a Common Correction rule (`heard` -> `written`). */
    @Synchronized
    fun upsertCorrection(heard: String, written: String): CorrectionRule? {
        ensureLoaded()
        val cleanHeard = CommonCorrectionsEngine.normalize(heard)
        val cleanWritten = CommonCorrectionsEngine.normalize(written)
        if (cleanHeard.isEmpty() || cleanWritten.isEmpty()) return null
        val key = CommonCorrectionsEngine.keyOf(cleanHeard)
        val now = System.currentTimeMillis()
        val cv = ContentValues(4).apply {
            put("heard", cleanHeard)
            put("heard_key", key)
            put("written", cleanWritten)
            put("created_at", now)
        }
        db.writableDatabase.insertWithOnConflict(CORRECTIONS_TABLE, null, cv, SQLiteDatabase.CONFLICT_REPLACE)
        reloadCorrections()
        return _corrections.value.firstOrNull { it.heardKey == key }
    }

    @Synchronized
    fun deleteCorrection(id: Long) {
        ensureLoaded()
        db.writableDatabase.delete(CORRECTIONS_TABLE, "id = ?", arrayOf(id.toString()))
        reloadCorrections()
    }

    /** Applies [rules] retroactively across all already-transcribed recordings. Returns count changed. */
    @Synchronized
    fun applyCorrectionsToAllRecordings(rules: List<CorrectionRule>): Int {
        ensureLoaded()
        if (rules.isEmpty()) return 0
        var changedCount = 0
        for (rec in _recordings.value) {
            if (rec.segments.isEmpty() && rec.transcript.isNullOrBlank()) continue
            val updatedSegs = CommonCorrectionsEngine.applyToSegments(rec.segments, rules)
            val updatedText = if (updatedSegs.isNotEmpty()) {
                TranscriptEditOps.rebuildFullText(updatedSegs)
            } else {
                CommonCorrectionsEngine.apply(rec.transcript.orEmpty(), rules)
            }
            if (updatedSegs != rec.segments || updatedText != rec.transcript.orEmpty()) {
                saveTranscript(rec.id, updatedText, updatedSegs, rec.language)
                changedCount++
            }
        }
        return changedCount
    }

    /** Replaces all retrieval chunks & optional embeddings for [recordingId]. */
    @Synchronized
    fun replaceChunks(recordingId: Long, chunks: List<TranscriptChunk>) {
        if (getById(recordingId) == null) return
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(recordingId.toString()))
            for (chunk in chunks) {
                val cv = ContentValues(6).apply {
                    put("recording_id", recordingId)
                    put("chunk_index", chunk.chunkIndex)
                    put("start_ms", chunk.startMs)
                    put("end_ms", chunk.endMs)
                    put("text", chunk.text)
                    val emb = chunk.embedding
                    if (emb != null && emb.isNotEmpty()) {
                        put("embedding", VectorCodec.encode(VectorCodec.l2Normalize(emb)))
                    } else {
                        putNull("embedding")
                    }
                }
                wdb.insertOrThrow(CHUNKS_TABLE, null, cv)
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        cachedChunks = null
    }

    /** Marks AI processing finished for [id] and records the completion timestamp. */
    @Synchronized
    fun markAiDone(id: Long, processedAtMs: Long = System.currentTimeMillis()) {
        val cv = ContentValues(3).apply {
            put("ai_status", AiStatus.DONE.name)
            putNull("ai_error")
            put("ai_processed_at", processedAtMs)
        }
        db.writableDatabase.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
        patchRecordingInMemory(id) {
            it.copy(aiStatus = AiStatus.DONE, aiError = null, aiProcessedAt = processedAtMs)
        }
    }

    /** Loads all chunks across recordings with in-memory caching so Smart Search doesn't re-read SQLite BLOBs per keystroke. */
    fun loadAllChunks(): List<TranscriptChunk> {
        ensureLoaded()
        cachedChunks?.let { return it }
        val list = ArrayList<TranscriptChunk>()
        db.readableDatabase.rawQuery(
            "SELECT id, recording_id, chunk_index, start_ms, end_ms, text, embedding " +
                "FROM $CHUNKS_TABLE ORDER BY recording_id, chunk_index",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                list += TranscriptChunk(
                    id = c.getLong(0),
                    recordingId = c.getLong(1),
                    chunkIndex = c.getInt(2),
                    startMs = c.getLong(3),
                    endMs = c.getLong(4),
                    text = c.getString(5),
                    embedding = VectorCodec.decode(c.getBlob(6)),
                )
            }
        }
        cachedChunks = list
        return list
    }

    /** Loads chunks for a single recording. */
    fun loadChunksForRecording(recordingId: Long): List<TranscriptChunk> {
        val list = ArrayList<TranscriptChunk>()
        db.readableDatabase.rawQuery(
            "SELECT id, recording_id, chunk_index, start_ms, end_ms, text, embedding " +
                "FROM $CHUNKS_TABLE WHERE recording_id = ? ORDER BY chunk_index",
            arrayOf(recordingId.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                list += TranscriptChunk(
                    id = c.getLong(0),
                    recordingId = c.getLong(1),
                    chunkIndex = c.getInt(2),
                    startMs = c.getLong(3),
                    endMs = c.getLong(4),
                    text = c.getString(5),
                    embedding = VectorCodec.decode(c.getBlob(6)),
                )
            }
        }
        return list
    }

    /**
     * Returns recording IDs that already have a transcript/chunks but are missing vector embeddings
     * (e.g. when the user imports an embedding model after transcribing calls).
     */
    fun findRecordingIdsMissingEmbeddings(): List<Long> {
        val ids = ArrayList<Long>()
        db.readableDatabase.rawQuery(
            "SELECT DISTINCT r.id FROM $TABLE r " +
                "LEFT JOIN $CHUNKS_TABLE c ON c.recording_id = r.id " +
                "WHERE r.transcript IS NOT NULL AND LENGTH(TRIM(r.transcript)) > 0 " +
                "AND (c.id IS NULL OR c.embedding IS NULL) " +
                "ORDER BY r.started_at DESC",
            null,
        ).use { c ->
            while (c.moveToNext()) ids += c.getLong(0)
        }
        return ids
    }

    @Synchronized
    fun delete(id: Long) {
        ensureLoaded()
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(id.toString()))
            wdb.delete(SPEAKER_NAMES_TABLE, "recording_id = ?", arrayOf(id.toString()))
            wdb.delete(SPEAKER_VOICES_TABLE, "recording_id = ?", arrayOf(id.toString()))
            deleteFtsRow(wdb, id)
            wdb.delete(TABLE, "id = ?", arrayOf(id.toString()))
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        cachedChunks = null
        _recordings.value = _recordings.value.filterNot { it.id == id }
        if (id in _speakerNames.value) {
            _speakerNames.value = _speakerNames.value - id
        }
    }

    private fun patchRecordingInMemory(id: Long, transform: (Recording) -> Recording) {
        val current = _recordings.value
        val patched = ArrayList<Recording>(current.size)
        var found = false
        for (rec in current) {
            if (rec.id == id) {
                patched += transform(rec)
                found = true
            } else {
                patched += rec
            }
        }
        if (found) _recordings.value = patched
    }

    private fun upsertFtsRow(wdb: SQLiteDatabase, recordingId: Long, transcript: String, summary: String) {
        runCatching {
            wdb.delete(FTS_TABLE, "rowid = ?", arrayOf(recordingId.toString()))
            wdb.insert(
                FTS_TABLE,
                null,
                ContentValues(3).apply {
                    put("rowid", recordingId)
                    put("summary", summary)
                    put("transcript", transcript)
                },
            )
        }
    }

    private fun deleteFtsRow(wdb: SQLiteDatabase, recordingId: Long) {
        runCatching {
            wdb.delete(FTS_TABLE, "rowid = ?", arrayOf(recordingId.toString()))
        }
    }

    private fun reload() {
        val list = ArrayList<Recording>()
        db.readableDatabase.rawQuery(
            "SELECT id, uri, file_name, mime_type, started_at, duration_ms, direction, number, name, " +
                "size_bytes, last_modified, starred, transcript, transcript_segments, language, " +
                "summary, key_points, ai_status, ai_error, ai_processed_at, topic, owner_speaker, owner_manual, edited_at " +
                "FROM $TABLE ORDER BY started_at DESC",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                list += Recording(
                    id = c.getLong(0),
                    uri = c.getString(1),
                    fileName = c.getString(2),
                    mimeType = c.getString(3),
                    startedAt = c.getLong(4),
                    durationMs = c.getLong(5),
                    direction = runCatching { Direction.valueOf(c.getString(6)) }.getOrDefault(Direction.UNKNOWN),
                    number = c.getString(7),
                    name = c.getString(8),
                    sizeBytes = c.getLong(9),
                    lastModified = c.getLong(10),
                    starred = c.getInt(11) != 0,
                    transcript = c.getString(12),
                    segments = SegmentJson.decode(c.getString(13)),
                    language = c.getString(14),
                    summary = c.getString(15),
                    keyPoints = decodeKeyPoints(c.getString(16)),
                    aiStatus = runCatching {
                        AiStatus.valueOf(c.getString(17) ?: AiStatus.NONE.name)
                    }.getOrDefault(AiStatus.NONE),
                    aiError = c.getString(18),
                    aiProcessedAt = c.getLong(19),
                    topic = c.getString(20),
                    ownerSpeaker = if (c.isNull(21)) null else c.getInt(21),
                    ownerManual = c.getInt(22) != 0,
                    editedAt = c.getLong(23),
                )
            }
        }
        _recordings.value = list
    }

    private fun reloadSpeakerNames() {
        val map = LinkedHashMap<Long, LinkedHashMap<Int, String>>()
        db.readableDatabase.rawQuery(
            "SELECT recording_id, speaker, name FROM $SPEAKER_NAMES_TABLE",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                val recId = c.getLong(0)
                val sp = c.getInt(1)
                val name = c.getString(2)
                if (!name.isNullOrBlank()) {
                    map.getOrPut(recId) { LinkedHashMap() }[sp] = name
                }
            }
        }
        _speakerNames.value = map
    }

    private fun reloadCorrections() {
        val list = ArrayList<CorrectionRule>()
        db.readableDatabase.rawQuery(
            "SELECT id, heard, written, created_at FROM $CORRECTIONS_TABLE ORDER BY created_at DESC",
            null,
        ).use { c ->
            while (c.moveToNext()) {
                list += CorrectionRule(
                    id = c.getLong(0),
                    heard = c.getString(1),
                    written = c.getString(2),
                    createdAt = c.getLong(3),
                )
            }
        }
        _corrections.value = list
    }

    private fun encodeKeyPoints(points: List<String>): String {
        val arr = JSONArray()
        for (p in points) arr.put(p)
        return arr.toString()
    }

    private fun decodeKeyPoints(raw: String?): List<String> {
        if (raw.isNullOrBlank()) return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            List(arr.length()) { arr.optString(it, "").trim() }.filter { it.isNotEmpty() }
        }.getOrDefault(emptyList())
    }

    private data class ExistingMeta(
        val id: Long,
        val lastModified: Long,
        val sizeBytes: Long,
        val durationMs: Long,
        val name: String?,
        val number: String?,
        val direction: Direction,
    )

    private class Db(context: Context, dbName: String) : SQLiteOpenHelper(context, dbName, null, 6) {
        override fun onConfigure(db: SQLiteDatabase) {
            super.onConfigure(db)
            db.setForeignKeyConstraintsEnabled(true)
            runCatching { db.enableWriteAheadLogging() }
        }

        override fun onCreate(db: SQLiteDatabase) {
            db.execSQL(
                "CREATE TABLE IF NOT EXISTS $TABLE (" +
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
                    "uri TEXT NOT NULL UNIQUE, " +
                    "file_name TEXT NOT NULL, " +
                    "mime_type TEXT NOT NULL DEFAULT 'audio/*', " +
                    "started_at INTEGER NOT NULL, " +
                    "duration_ms INTEGER NOT NULL DEFAULT 0, " +
                    "direction TEXT NOT NULL DEFAULT 'UNKNOWN', " +
                    "number TEXT, " +
                    "name TEXT, " +
                    "size_bytes INTEGER NOT NULL DEFAULT 0, " +
                    "last_modified INTEGER NOT NULL DEFAULT 0, " +
                    "starred INTEGER NOT NULL DEFAULT 0, " +
                    "transcript TEXT, " +
                    "transcript_segments TEXT, " +
                    "language TEXT, " +
                    "summary TEXT, " +
                    "key_points TEXT, " +
                    "ai_status TEXT NOT NULL DEFAULT 'NONE', " +
                    "ai_error TEXT, " +
                    "ai_processed_at INTEGER NOT NULL DEFAULT 0, " +
                    "topic TEXT, " +
                    "owner_speaker INTEGER, " +
                    "owner_manual INTEGER NOT NULL DEFAULT 0, " +
                    "edited_at INTEGER NOT NULL DEFAULT 0)"
            )
            db.execSQL("CREATE INDEX IF NOT EXISTS idx_recordings_started_at ON $TABLE(started_at DESC)")
            createAiTables(db)
            createV5Tables(db)
        }

        override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
            if (oldVersion < 2) {
                db.execSQL("CREATE INDEX IF NOT EXISTS idx_recordings_started_at ON $TABLE(started_at DESC)")
                db.execSQL(
                    "UPDATE $TABLE SET name = NULL WHERE LOWER(TRIM(name)) IN " +
                        "('record', 'recording', 'call', 'call record', 'callrecord', 'call recording', 'callrecording', 'unknown')"
                )
            }
            if (oldVersion < 3) {
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN starred INTEGER NOT NULL DEFAULT 0")
            }
            if (oldVersion < 4) {
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN transcript TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN transcript_segments TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN language TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN summary TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN key_points TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN ai_status TEXT NOT NULL DEFAULT 'NONE'")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN ai_error TEXT")
                db.execSQL("ALTER TABLE $TABLE ADD COLUMN ai_processed_at INTEGER NOT NULL DEFAULT 0")
                createAiTables(db)
            }
            if (oldVersion < 6) {
                ensureColumnExists(db, TABLE, "topic", "TEXT")
                ensureColumnExists(db, TABLE, "owner_speaker", "INTEGER")
                ensureColumnExists(db, TABLE, "owner_manual", "INTEGER NOT NULL DEFAULT 0")
                ensureColumnExists(db, TABLE, "edited_at", "INTEGER NOT NULL DEFAULT 0")
                createV5Tables(db)
            }
        }

        private fun ensureColumnExists(db: SQLiteDatabase, table: String, column: String, sqlType: String) {
            var exists = false
            db.rawQuery("PRAGMA table_info($table)", null).use { c ->
                val nameIdx = c.getColumnIndex("name")
                while (c.moveToNext()) {
                    if (nameIdx >= 0 && c.getString(nameIdx).equals(column, ignoreCase = true)) {
                        exists = true
                        break
                    }
                }
            }
            if (!exists) {
                db.execSQL("ALTER TABLE $table ADD COLUMN $column $sqlType")
            }
        }

        private fun createAiTables(db: SQLiteDatabase) {
            db.execSQL(
                "CREATE TABLE IF NOT EXISTS $CHUNKS_TABLE (" +
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
                    "recording_id INTEGER NOT NULL REFERENCES $TABLE(id) ON DELETE CASCADE, " +
                    "chunk_index INTEGER NOT NULL, " +
                    "start_ms INTEGER NOT NULL DEFAULT 0, " +
                    "end_ms INTEGER NOT NULL DEFAULT 0, " +
                    "text TEXT NOT NULL, " +
                    "embedding BLOB)"
            )
            db.execSQL("CREATE INDEX IF NOT EXISTS idx_chunks_recording ON $CHUNKS_TABLE(recording_id, chunk_index)")
            runCatching {
                db.execSQL(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS $FTS_TABLE " +
                        "USING fts5(summary, transcript, tokenize='unicode61')"
                )
            }
        }

        private fun createV5Tables(db: SQLiteDatabase) {
            db.execSQL(
                "CREATE TABLE IF NOT EXISTS $SPEAKER_NAMES_TABLE (" +
                    "recording_id INTEGER NOT NULL REFERENCES $TABLE(id) ON DELETE CASCADE, " +
                    "speaker INTEGER NOT NULL, " +
                    "name TEXT NOT NULL, " +
                    "PRIMARY KEY(recording_id, speaker))"
            )
            db.execSQL(
                "CREATE TABLE IF NOT EXISTS $SPEAKER_VOICES_TABLE (" +
                    "recording_id INTEGER NOT NULL REFERENCES $TABLE(id) ON DELETE CASCADE, " +
                    "speaker INTEGER NOT NULL, " +
                    "embedding BLOB NOT NULL, " +
                    "PRIMARY KEY(recording_id, speaker))"
            )
            db.execSQL(
                "CREATE TABLE IF NOT EXISTS $CORRECTIONS_TABLE (" +
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
                    "heard TEXT NOT NULL, " +
                    "heard_key TEXT NOT NULL UNIQUE, " +
                    "written TEXT NOT NULL, " +
                    "created_at INTEGER NOT NULL DEFAULT 0)"
            )
        }
    }

    private companion object {
        const val TABLE = "recordings"
        const val CHUNKS_TABLE = "transcript_chunks"
        const val FTS_TABLE = "recordings_fts"
        const val SPEAKER_NAMES_TABLE = "speaker_names"
        const val SPEAKER_VOICES_TABLE = "speaker_voices"
        const val CORRECTIONS_TABLE = "corrections"
    }
}

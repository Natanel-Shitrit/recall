package com.recall.data

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.net.Uri
import androidx.compose.runtime.Immutable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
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
    val keyPoints: List<String> = emptyList(),
    val aiStatus: AiStatus = AiStatus.NONE,
    val aiError: String? = null,
    val aiProcessedAt: Long = 0L,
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
class RecordingStore(context: Context) {
    private val db = Db(context.applicationContext)
    private val _recordings = MutableStateFlow<List<Recording>>(emptyList())
    val recordings: StateFlow<List<Recording>> = _recordings

    init {
        db.writableDatabase
        reload()
    }

    /** Returns an in-memory URI -> Recording snapshot for fast incremental scanning. */
    fun existingByUriSnapshot(): Map<String, Recording> {
        val current = _recordings.value
        val map = HashMap<String, Recording>(current.size * 2)
        for (rec in current) {
            map[rec.uri] = rec
        }
        return map
    }

    fun getById(id: Long): Recording? = _recordings.value.firstOrNull { it.id == id }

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
                                putNull("summary")
                                putNull("key_points")
                                put("ai_status", AiStatus.NONE.name)
                                putNull("ai_error")
                                put("ai_processed_at", 0L)
                            }
                        }
                        wdb.update(TABLE, cv, "id = ?", arrayOf(existing.id.toString()))
                        if (contentChanged) {
                            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(existing.id.toString()))
                            deleteFtsRow(wdb, existing.id)
                        }
                        changed = true
                    }
                }
            }

            for ((uri, meta) in existingByUri) {
                if (uri !in seenUris) {
                    wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(meta.id.toString()))
                    deleteFtsRow(wdb, meta.id)
                    wdb.delete(TABLE, "id = ?", arrayOf(meta.id.toString()))
                    changed = true
                }
            }

            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        if (changed) reload()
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
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(6).apply {
                putNull("transcript")
                putNull("transcript_segments")
                putNull("language")
                putNull("summary")
                putNull("key_points")
                putNull("ai_error")
            }
            wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(id.toString()))
            deleteFtsRow(wdb, id)
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) {
            it.copy(
                transcript = null,
                segments = emptyList(),
                language = null,
                summary = null,
                keyPoints = emptyList(),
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

    /** Saves LLM summary + bulleted key points. */
    @Synchronized
    fun saveSummary(id: Long, summary: String, keyPoints: List<String>) {
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            val cv = ContentValues(2).apply {
                put("summary", summary)
                put("key_points", encodeKeyPoints(keyPoints))
            }
            val updated = wdb.update(TABLE, cv, "id = ?", arrayOf(id.toString()))
            if (updated > 0) {
                val rec = getById(id)
                upsertFtsRow(
                    wdb,
                    id,
                    transcript = rec?.transcript.orEmpty(),
                    summary = (listOf(summary) + keyPoints).joinToString("\n"),
                )
            }
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        patchRecordingInMemory(id) { it.copy(summary = summary, keyPoints = keyPoints) }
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

    /** Loads all chunks across recordings (used by SmartSearchEngine). */
    fun loadAllChunks(): List<TranscriptChunk> {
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
        val wdb = db.writableDatabase
        wdb.beginTransaction()
        try {
            wdb.delete(CHUNKS_TABLE, "recording_id = ?", arrayOf(id.toString()))
            deleteFtsRow(wdb, id)
            wdb.delete(TABLE, "id = ?", arrayOf(id.toString()))
            wdb.setTransactionSuccessful()
        } finally {
            wdb.endTransaction()
        }
        reload()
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
                "summary, key_points, ai_status, ai_error, ai_processed_at " +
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
                )
            }
        }
        _recordings.value = list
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

    private class Db(context: Context) : SQLiteOpenHelper(context, "call_notes.db", null, 4) {
        override fun onConfigure(db: SQLiteDatabase) {
            super.onConfigure(db)
            db.setForeignKeyConstraintsEnabled(true)
        }

        override fun onCreate(db: SQLiteDatabase) {
            db.execSQL(
                "CREATE TABLE $TABLE (" +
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
                    "ai_processed_at INTEGER NOT NULL DEFAULT 0)"
            )
            db.execSQL("CREATE INDEX IF NOT EXISTS idx_recordings_started_at ON $TABLE(started_at DESC)")
            createAiTables(db)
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
    }

    private companion object {
        const val TABLE = "recordings"
        const val CHUNKS_TABLE = "transcript_chunks"
        const val FTS_TABLE = "recordings_fts"
    }
}

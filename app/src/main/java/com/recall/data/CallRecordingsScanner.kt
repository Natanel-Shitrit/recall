package com.recall.data

import android.Manifest
import android.content.ContentUris
import android.content.Context
import android.content.pm.PackageManager
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.provider.DocumentsContract
import android.provider.MediaStore
import com.recall.service.CallInfoResolver

/**
 * Discovers call recordings saved by GrapheneOS's native Dialer under `Recordings/CallRecordings`.
 *
 * Supports two GrapheneOS-friendly access paths:
 * 1. Persisted SAF directory tree URI (`ACTION_OPEN_DOCUMENT_TREE`) — requires zero storage permissions.
 * 2. MediaStore audio query (`RELATIVE_PATH LIKE 'Recordings/CallRecordings%'`) — works seamlessly
 *    with GrapheneOS Storage Scopes or standard `READ_MEDIA_AUDIO`.
 *
 * Performance:
 * - Reuses cached metadata from [existingByUri] for unchanged files (0 MediaMetadataRetriever / IPC calls).
 * - Batches CallLog lookups into a single query + caches contact name lookups for newly discovered files.
 * - Probes durations lazily via [probeDurationMs] so large folders show up immediately without blocking.
 */
object CallRecordingsScanner {

    /** Initial SAF URI hint pointing straight to `Internal Storage / Recordings / CallRecordings`. */
    fun initialCallRecordingsTreeUri(): Uri =
        DocumentsContract.buildDocumentUri(
            "com.android.externalstorage.documents",
            "primary:Recordings/CallRecordings",
        )

    fun hasMediaAudioPermission(context: Context): Boolean {
        val permission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Manifest.permission.READ_MEDIA_AUDIO
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }
        return context.checkSelfPermission(permission) == PackageManager.PERMISSION_GRANTED
    }

    fun hasPersistedTreeAccess(context: Context, treeUriString: String?): Boolean {
        if (treeUriString.isNullOrBlank()) return false
        val target = Uri.parse(treeUriString)
        return context.contentResolver.persistedUriPermissions.any { it.uri == target && it.isReadPermission }
    }

    /**
     * Scans the configured source(s) and returns all discovered recordings.
     *
     * For files already present in [existingByUri] with matching `lastModified` and `sizeBytes`,
     * cached duration and resolved caller metadata are reused without touching `MediaMetadataRetriever`
     * or `CallLog`. For new files, duration probing is deferred to [probeMissingDurations] unless
     * already available from MediaStore.
     */
    fun scan(
        context: Context,
        settings: AppSettings,
        existingByUri: Map<String, Recording> = emptyMap(),
    ): List<DiscoveredAudioFile> {
        val discovered = LinkedHashMap<String, RawEntry>()

        // 1. Primary: SAF tree selected by the user (e.g., Recordings/CallRecordings).
        val treeStr = settings.folderTreeUri
        if (!treeStr.isNullOrBlank() && hasPersistedTreeAccess(context, treeStr)) {
            scanDocumentTree(context, Uri.parse(treeStr), discovered)
        }

        // 2. Fallback / companion: MediaStore query scoped to Recordings/CallRecordings.
        if (discovered.isEmpty() && settings.useMediaStoreScan && hasMediaAudioPermission(context)) {
            scanMediaStore(context, discovered)
        }

        if (discovered.isEmpty()) return emptyList()

        val canEnrichCallLog = CallInfoResolver.hasCallLogPermission(context)
        val canEnrichContacts = CallInfoResolver.hasContactsPermission(context)

        // Partition into unchanged cached entries vs entries needing parsing / CallLog enrichment.
        val result = ArrayList<DiscoveredAudioFile>(discovered.size)
        val needsEnrichment = ArrayList<PendingEnrichment>()

        for (raw in discovered.values) {
            val cached = existingByUri[raw.uri]
            val unchanged = cached != null &&
                cached.lastModified == raw.lastModified &&
                cached.sizeBytes == raw.sizeBytes

            val missingEnrichableInfo = cached != null && (
                (canEnrichCallLog && cached.direction == Direction.UNKNOWN) ||
                    (canEnrichContacts && cached.name.isNullOrBlank() && !cached.number.isNullOrBlank())
                )

            if (unchanged && !missingEnrichableInfo) {
                val effectiveDuration = raw.durationMs.takeIf { it > 0L } ?: cached.durationMs
                result += DiscoveredAudioFile(
                    uri = raw.uri,
                    fileName = raw.fileName,
                    mimeType = raw.mimeType,
                    startedAt = cached.startedAt,
                    durationMs = effectiveDuration,
                    direction = cached.direction,
                    number = cached.number,
                    name = cached.name,
                    sizeBytes = raw.sizeBytes,
                    lastModified = raw.lastModified,
                )
            } else {
                val parsed = FilenameParser.parse(raw.fileName)
                val durationMs = raw.durationMs.takeIf { it > 0L }
                    ?: cached?.durationMs?.takeIf { unchanged && it > 0L }
                    ?: 0L
                val startedAt = parsed.startedAtMs
                    ?: raw.lastModified.takeIf { it > 0L }
                    ?: cached?.startedAt
                    ?: System.currentTimeMillis()
                needsEnrichment += PendingEnrichment(raw, parsed, startedAt, durationMs)
            }
        }

        if (needsEnrichment.isNotEmpty()) {
            // Single batched CallLog query + cached contact lookups for all new/needing-enrichment files!
            var minStart = Long.MAX_VALUE
            var maxEnd = Long.MIN_VALUE
            for (item in needsEnrichment) {
                if (item.startedAt < minStart) minStart = item.startedAt
                val end = item.startedAt + item.durationMs.coerceAtLeast(300_000L)
                if (end > maxEnd) maxEnd = end
            }
            val resolver = CallInfoResolver.createBatchResolver(context, minStart, maxEnd)

            for (item in needsEnrichment) {
                val endedAt = item.startedAt + item.durationMs
                val callInfo = resolver.lookup(item.startedAt, endedAt)
                val number = callInfo?.number ?: item.parsed.number
                val resolvedName = callInfo?.name
                    ?: number?.let { resolver.contactName(it) }
                    ?: item.parsed.contactHint
                val direction = when {
                    callInfo != null && callInfo.direction != Direction.UNKNOWN -> callInfo.direction
                    else -> item.parsed.direction
                }

                result += DiscoveredAudioFile(
                    uri = item.raw.uri,
                    fileName = item.raw.fileName,
                    mimeType = item.raw.mimeType,
                    startedAt = item.startedAt,
                    durationMs = item.durationMs,
                    direction = direction,
                    number = number,
                    name = resolvedName,
                    sizeBytes = item.raw.sizeBytes,
                    lastModified = item.raw.lastModified,
                )
            }
        }

        result.sortByDescending { it.startedAt }
        return result
    }

    /** Deletes a recording document via SAF (`DocumentsContract`) or MediaStore fallback. */
    fun deleteRecordingFile(context: Context, uri: Uri): Boolean {
        val resolver = context.contentResolver
        val docDeleted = runCatching { DocumentsContract.deleteDocument(resolver, uri) }.getOrDefault(false)
        if (docDeleted) return true
        return runCatching { resolver.delete(uri, null, null) > 0 }.getOrDefault(false)
    }

    /**
     * Probes audio duration for recordings that have `durationMs == 0` (typically newly discovered
     * SAF files), invoking [onBatch] periodically so UI duration pills fill in progressively.
     */
    fun probeDurationMs(context: Context, uri: Uri): Long {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, uri)
            retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
        } catch (_: Exception) {
            0L
        } finally {
            runCatching { retriever.release() }
        }
    }

    private fun scanDocumentTree(
        context: Context,
        treeUri: Uri,
        out: MutableMap<String, RawEntry>,
    ) {
        val rootDocId = runCatching { DocumentsContract.getTreeDocumentId(treeUri) }.getOrNull() ?: return
        scanTreeRecursive(context, treeUri, rootDocId, depth = 0, out = out)
    }

    private fun scanTreeRecursive(
        context: Context,
        treeUri: Uri,
        parentDocId: String,
        depth: Int,
        out: MutableMap<String, RawEntry>,
    ) {
        if (depth > 2) return
        val childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, parentDocId)
        val projection = arrayOf(
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE,
            DocumentsContract.Document.COLUMN_SIZE,
            DocumentsContract.Document.COLUMN_LAST_MODIFIED,
        )
        runCatching {
            context.contentResolver.query(childrenUri, projection, null, null, null)?.use { c ->
                val idIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DOCUMENT_ID)
                val nameIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_DISPLAY_NAME)
                val mimeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_MIME_TYPE)
                val sizeIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_SIZE)
                val modIdx = c.getColumnIndex(DocumentsContract.Document.COLUMN_LAST_MODIFIED)

                while (c.moveToNext()) {
                    val docId = if (idIdx >= 0) c.getString(idIdx) else continue
                    val displayName = if (nameIdx >= 0) c.getString(nameIdx) else continue
                    val mime = if (mimeIdx >= 0) c.getString(mimeIdx) ?: "audio/*" else "audio/*"
                    val size = if (sizeIdx >= 0 && !c.isNull(sizeIdx)) c.getLong(sizeIdx) else 0L
                    val lastMod = if (modIdx >= 0 && !c.isNull(modIdx)) c.getLong(modIdx) else 0L

                    if (mime == DocumentsContract.Document.MIME_TYPE_DIR) {
                        scanTreeRecursive(context, treeUri, docId, depth + 1, out)
                    } else if (FilenameParser.isAudioFile(displayName, mime) && size > 0L) {
                        val docUri = DocumentsContract.buildDocumentUriUsingTree(treeUri, docId).toString()
                        out[docUri] = RawEntry(
                            uri = docUri,
                            fileName = displayName,
                            mimeType = mime,
                            sizeBytes = size,
                            lastModified = lastMod,
                            durationMs = 0L,
                        )
                    }
                }
            }
        }.onFailure { e ->
            DiagLog.log("scan(SAF) failed: ${e.message}")
        }
    }

    private fun scanMediaStore(context: Context, out: MutableMap<String, RawEntry>) {
        val projection = arrayOf(
            MediaStore.Audio.Media._ID,
            MediaStore.Audio.Media.DISPLAY_NAME,
            MediaStore.Audio.Media.MIME_TYPE,
            MediaStore.Audio.Media.SIZE,
            MediaStore.Audio.Media.DATE_MODIFIED,
            MediaStore.Audio.Media.DURATION,
            MediaStore.Audio.Media.RELATIVE_PATH,
        )
        val selection = "${MediaStore.Audio.Media.RELATIVE_PATH} LIKE ? OR ${MediaStore.Audio.Media.RELATIVE_PATH} LIKE ?"
        val selectionArgs = arrayOf("Recordings/CallRecordings%", "Recordings/Call Recordings%")

        runCatching {
            context.contentResolver.query(
                MediaStore.Audio.Media.EXTERNAL_CONTENT_URI,
                projection,
                selection,
                selectionArgs,
                "${MediaStore.Audio.Media.DATE_MODIFIED} DESC",
            )?.use { c ->
                val idIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media._ID)
                val nameIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media.DISPLAY_NAME)
                val mimeIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media.MIME_TYPE)
                val sizeIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media.SIZE)
                val modIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media.DATE_MODIFIED)
                val durIdx = c.getColumnIndexOrThrow(MediaStore.Audio.Media.DURATION)

                while (c.moveToNext()) {
                    val id = c.getLong(idIdx)
                    val displayName = c.getString(nameIdx) ?: continue
                    val mime = c.getString(mimeIdx) ?: "audio/*"
                    val size = c.getLong(sizeIdx)
                    val lastModMs = c.getLong(modIdx) * 1000L
                    val durationMs = c.getLong(durIdx)
                    if (!FilenameParser.isAudioFile(displayName, mime) || size <= 0L) continue
                    val uri = ContentUris.withAppendedId(MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, id).toString()
                    out[uri] = RawEntry(
                        uri = uri,
                        fileName = displayName,
                        mimeType = mime,
                        sizeBytes = size,
                        lastModified = lastModMs,
                        durationMs = durationMs,
                    )
                }
            }
        }.onFailure { e ->
            DiagLog.log("scan(MediaStore) failed: ${e.message}")
        }
    }

    private data class RawEntry(
        val uri: String,
        val fileName: String,
        val mimeType: String,
        val sizeBytes: Long,
        val lastModified: Long,
        val durationMs: Long,
    )

    private data class PendingEnrichment(
        val raw: RawEntry,
        val parsed: ParsedRecordingName,
        val startedAt: Long,
        val durationMs: Long,
    )
}

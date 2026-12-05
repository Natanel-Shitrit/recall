package io.github.joroizin.callrecorder.data

import android.content.Context
import android.util.Log
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Small on-device event log (sync, audio, and AI pipeline stages) so issues can be diagnosed
 * without adb. Never contains phone numbers, contact names, transcripts, or summaries.
 */
object DiagLog {
    private const val TAG = "CallRec"
    private const val MAX_BYTES = 200 * 1024L
    private const val MAX_MEMORY_LINES = 500

    private var file: File? = null
    private var previous: File? = null
    private val stamp = SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US)
    private val buffer = ArrayDeque<String>(MAX_MEMORY_LINES)
    private val _lines = MutableStateFlow<List<String>>(emptyList())

    /** Live stream of recent diagnostic log lines for real-time display in [DiagnosticsScreen]. */
    val lines: StateFlow<List<String>> = _lines

    @Synchronized
    fun init(context: Context) {
        file = File(context.filesDir, "diag.log")
        previous = File(context.filesDir, "diag.1.log")
        buffer.clear()
        val loaded = readLinesFromDisk(MAX_MEMORY_LINES)
        buffer.addAll(loaded)
        _lines.value = loaded
    }

    @Synchronized
    fun log(message: String) {
        Log.i(TAG, message)
        val entry = "${stamp.format(Date())}  $message"
        if (buffer.size >= MAX_MEMORY_LINES) buffer.removeFirst()
        buffer.addLast(entry)
        _lines.value = buffer.toList()

        val f = file ?: return
        try {
            if (f.length() > MAX_BYTES) {
                previous?.delete()
                f.renameTo(previous!!)
            }
            f.appendText("$entry\n")
        } catch (_: IOException) {
        }
    }

    @Synchronized
    fun read(maxLines: Int = 400): String {
        val src = if (buffer.isNotEmpty()) buffer.toList() else readLinesFromDisk(maxLines)
        return src.takeLast(maxLines).joinToString("\n")
    }

    @Synchronized
    fun clear() {
        file?.delete()
        previous?.delete()
        buffer.clear()
        _lines.value = emptyList()
    }

    private fun readLinesFromDisk(maxLines: Int): List<String> {
        val out = ArrayList<String>()
        for (f in listOfNotNull(previous, file)) {
            try {
                if (f.exists()) out += f.readLines()
            } catch (_: IOException) {
            }
        }
        return out.takeLast(maxLines)
    }
}

package io.github.joroizin.callrecorder.ai

data class SummaryResult(
    val summary: String,
    val keyPoints: List<String>,
)

/**
 * Builds concise prompts for small on-device LLMs and parses their output into a short summary
 * plus bulleted key points, handling Markdown headings/bold formatting emitted by Qwen, Gemma,
 * and Llama models.
 */
object SummaryParser {
    const val SYSTEM_PROMPT =
        "You summarize a single phone call transcript accurately and concisely. " +
            "Always respond in the SAME language as the transcript. " +
            "Use ONLY facts explicitly stated in the provided transcript; never invent, assume, or borrow details from anywhere else. " +
            "Format your answer strictly as:\n" +
            "SUMMARY: <1-2 sentence overview>\n" +
            "KEY_POINTS:\n" +
            "- <key point, decision, date, price, or action item>"

    fun buildUserPrompt(callTitle: String): String =
        "Summarize this phone call with \"$callTitle\". " +
            "Include a brief SUMMARY and 2 to 5 concise KEY_POINTS (decisions, dates, numbers, or follow-ups)."

    /** Truncates very long transcripts cleanly (head + tail) so small on-device context windows don't overflow. */
    fun prepareContext(transcript: String, maxChars: Int = 9_000): String {
        val clean = transcript.trim()
        if (clean.length <= maxChars) return clean
        val headChars = (maxChars * 0.7).toInt()
        val tailChars = maxChars - headChars - 32
        return clean.take(headChars).trimEnd() + "\n[...]\n" + clean.takeLast(tailChars).trimStart()
    }

    fun parse(rawOutput: String): SummaryResult {
        val cleaned = rawOutput
            .replace(Regex("""<think>[\s\S]*?</think>""", RegexOption.IGNORE_CASE), "")
            .trim()
        if (cleaned.isEmpty()) return SummaryResult(summary = "", keyPoints = emptyList())

        val lines = cleaned.lines().map { it.trim() }.filter { it.isNotEmpty() }
        val summaryLines = ArrayList<String>()
        val points = ArrayList<String>()
        var inPoints = false

        for (rawLine in lines) {
            // Strip surrounding Markdown headings / bold wrappers (e.g. "**SUMMARY:**", "### Key Points:")
            // BEFORE checking bullet prefixes, since "**SUMMARY:**" starts with '*'.
            val headingNormalized = stripHeadingMarkup(rawLine)
            val lowerHeading = headingNormalized.lowercase()

            when {
                isSummaryHeader(lowerHeading) -> {
                    inPoints = false
                    val rest = stripInlineBold(headingNormalized.substringAfter(':', "")).trim()
                    if (rest.isNotEmpty()) summaryLines += rest
                }
                isKeyPointsHeader(lowerHeading) -> {
                    inPoints = true
                    val rest = stripInlineBold(headingNormalized.substringAfter(':', "")).trim()
                    if (rest.isNotEmpty()) points += stripBullet(rest)
                }
                isBulletLine(rawLine) -> {
                    inPoints = true
                    val point = cleanBulletContent(rawLine)
                    if (point.isNotEmpty()) points += point
                }
                inPoints -> {
                    val point = cleanBulletContent(rawLine)
                    if (point.isNotEmpty()) points += point
                }
                else -> {
                    val text = stripInlineBold(rawLine).trim()
                    if (text.isNotEmpty()) summaryLines += text
                }
            }
        }

        val summary = summaryLines.joinToString(" ").trim().ifEmpty {
            points.firstOrNull().orEmpty()
        }
        return SummaryResult(
            summary = summary.take(500),
            keyPoints = points.distinct().take(6),
        )
    }

    private fun stripHeadingMarkup(line: String): String {
        var s = line.trim()
        // Strip leading markdown heading hashes (e.g. "### Summary:")
        s = s.replace(Regex("""^#+\s*"""), "")
        // Strip wrapping **...** or __...__ around the whole line or just the label before ':'
        s = s.replace(Regex("""^\*\*(.+?)\*\*:?$"""), "$1")
        s = s.replace(Regex("""^__(.+?)__:?$"""), "$1")
        // Also handle "**SUMMARY:** rest of line" or "**Key Points**: rest"
        s = s.replace(Regex("""^\*\*([^*:]+:?)\*\*\s*:?\s*""")) { m ->
            val label = m.groupValues[1].trimEnd(':')
            "$label: "
        }
        s = s.replace(Regex("""^__([^_:]+:?)__\s*:?\s*""")) { m ->
            val label = m.groupValues[1].trimEnd(':')
            "$label: "
        }
        return s.trim()
    }

    private fun isSummaryHeader(lower: String): Boolean =
        lower == "summary" ||
            lower.startsWith("summary:") ||
            lower == "overview" ||
            lower.startsWith("overview:") ||
            lower == "סיכום" ||
            lower.startsWith("סיכום:") ||
            lower == "תקציר" ||
            lower.startsWith("תקציר:")

    private fun isKeyPointsHeader(lower: String): Boolean =
        lower == "key_points" ||
            lower.startsWith("key_points:") ||
            lower == "key points" ||
            lower.startsWith("key points:") ||
            lower == "takeaways" ||
            lower.startsWith("takeaways:") ||
            lower == "highlights" ||
            lower.startsWith("highlights:") ||
            lower == "נקודות עיקריות" ||
            lower.startsWith("נקודות עיקריות:") ||
            lower == "עיקרי הדברים" ||
            lower.startsWith("עיקרי הדברים:") ||
            lower == "נקודות מרכזיות" ||
            lower.startsWith("נקודות מרכזיות:") ||
            lower == "משימות" ||
            lower.startsWith("משימות:")

    private fun isBulletLine(line: String): Boolean =
        Regex("""^(?:[-•*]|\d+[.)])\s+""").containsMatchIn(line) ||
            (line.startsWith("-") && line.length > 1 && line[1] != '-') ||
            line.startsWith("•")

    private fun cleanBulletContent(line: String): String =
        stripInlineBold(stripBullet(line)).trim()

    private fun stripBullet(line: String): String =
        line.replace(Regex("""^(?:[-•*]|\d+[.)])\s*"""), "").trim()

    private fun stripInlineBold(text: String): String =
        text.replace(Regex("""\*\*(.+?)\*\*"""), "$1")
            .replace(Regex("""__(.+?)__"""), "$1")
            .trim()
}

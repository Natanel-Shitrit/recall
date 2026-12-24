package com.recall.ai

import com.recall.data.TranscriptSegment

data class SummaryResult(
    val summary: String,
    val keyPoints: List<String>,
    val topic: String = "",
)

enum class SummaryLanguage {
    HEBREW,
    ENGLISH,
    OTHER,
}

data class SummaryPromptBundle(
    val language: SummaryLanguage,
    val systemPrompt: String,
    val userPrompt: String,
    val retryReminder: String,
    val assistantPrefill: String,
)

/**
 * Resolves the target output language for summaries & key points from the user's setting
 * (`"auto"` = match call, `"he"` = Hebrew, `"en"` = English) plus transcript script ratios.
 */
object SummaryLanguageResolver {
    fun resolve(
        setting: String,
        transcript: String,
        sttLanguageHint: String? = null,
    ): SummaryLanguage {
        val normSetting = setting.trim().lowercase()
        if (normSetting == "he" || normSetting == "iw") return SummaryLanguage.HEBREW
        if (normSetting == "en") return SummaryLanguage.ENGLISH

        val counts = countScripts(transcript)
        val hebrew = counts.hebrew
        val latin = counts.latin
        val alphaTotal = hebrew + latin
        val hint = sttLanguageHint?.trim()?.lowercase()

        // A 15% Hebrew-letter threshold handles Israeli Hebrew calls peppered with English brand/tech words.
        if (hebrew >= 8 && alphaTotal > 0 && hebrew.toFloat() / alphaTotal.toFloat() >= 0.15f) {
            return SummaryLanguage.HEBREW
        }
        if ((hint == "he" || hint == "iw") && hebrew > 0) {
            return SummaryLanguage.HEBREW
        }
        if (latin >= 8 || hint == "en") {
            return SummaryLanguage.ENGLISH
        }
        return if (hebrew > 0) SummaryLanguage.HEBREW else SummaryLanguage.OTHER
    }

    internal data class ScriptCounts(val hebrew: Int, val latin: Int)

    internal fun countScripts(text: String): ScriptCounts {
        var hebrew = 0
        var latin = 0
        for (ch in text) {
            when {
                ch in '\u0590'..'\u05FF' -> hebrew++
                ch in 'A'..'Z' || ch in 'a'..'z' -> latin++
            }
        }
        return ScriptCounts(hebrew = hebrew, latin = latin)
    }
}

/**
 * Builds 100% language-native prompts and speaker-labeled transcripts so small on-device LLMs
 * (Gemma 3, Qwen, Llama) don't get pulled into English by English headers, `Speaker 1:` prefixes,
 * or raw ASCII filenames.
 */
object SummaryPromptBuilder {
    fun build(
        segments: List<TranscriptSegment>,
        fallbackTranscript: String,
        callTitle: String,
        detectedLanguage: String? = null,
        summaryLanguageSetting: String = "auto",
        maxContextChars: Int? = null,
    ): SummaryPromptBundle {
        val rawPlain = if (segments.isNotEmpty()) {
            segments.joinToString(" ") { it.text }
        } else {
            fallbackTranscript
        }
        val language = SummaryLanguageResolver.resolve(
            setting = summaryLanguageSetting,
            transcript = rawPlain,
            sttLanguageHint = detectedLanguage,
        )

        val formattedTranscript = formatTranscriptForLanguage(segments, fallbackTranscript, language)
        val defaultMaxChars = when (language) {
            SummaryLanguage.HEBREW -> 5_500
            else -> 7_500
        }
        val context = SummaryParser.prepareContext(formattedTranscript, maxChars = maxContextChars ?: defaultMaxChars)
        val safeTitle = cleanHumanCallTitle(callTitle, language)

        return when (language) {
            SummaryLanguage.HEBREW -> {
                val titleClause = if (safeTitle != null) " עם \"$safeTitle\"" else ""
                SummaryPromptBundle(
                    language = SummaryLanguage.HEBREW,
                    systemPrompt =
                        "אתה מסכם תמלול של שיחת טלפון אחת בצורה מדויקת, קצרה ועניינית בעברית בלבד.\n" +
                            "הסתמך אך ורק על עובדות שנאמרו במפורש בתמלול; אל תמציא ואל תשלים פרטים.\n" +
                            "כתוב את כל התשובה בעברית בלבד (ללא משפטים באנגלית), בפורמט הבא בדיוק:\n" +
                            "נושא: <2 עד 5 מילים המתארות את נושא השיחה>\n" +
                            "סיכום: <משפט אחד או שניים המסכמים את השיחה>\n" +
                            "נקודות עיקריות:\n" +
                            "- <נקודה מרכזית, החלטה, תאריך, מחיר או משימה>",
                    userPrompt =
                        "תמלול השיחה:\n$context\n\n" +
                            "סכם את שיחת הטלפון הזו$titleClause בעברית בלבד. " +
                            "כתוב \"נושא:\" קצר (2 עד 5 מילים), \"סיכום:\" קצר ו-2 עד 5 \"נקודות עיקריות:\" תמציתיות בעברית (החלטות, תאריכים, סכומים או משימות להמשך).",
                    retryReminder =
                        "\n\nחשוב מאוד: חובה לענות בעברית בלבד! אל תשתמש במילים באנגלית. התחל מיד ב\"נושא:\" ואחר כך \"סיכום:\" ו\"נקודות עיקריות:\".",
                    assistantPrefill = "נושא: ",
                )
            }
            SummaryLanguage.ENGLISH -> {
                val titleClause = if (safeTitle != null) " with \"$safeTitle\"" else ""
                SummaryPromptBundle(
                    language = SummaryLanguage.ENGLISH,
                    systemPrompt = SummaryParser.SYSTEM_PROMPT,
                    userPrompt =
                        "Call transcript:\n$context\n\n" +
                            "Summarize this phone call$titleClause in English only. " +
                            "Include a 2-to-5-word TOPIC, a brief SUMMARY, and 2 to 5 concise KEY_POINTS (decisions, dates, numbers, or follow-ups).",
                    retryReminder =
                        "\n\nIMPORTANT: Respond strictly in English only. Start immediately with \"TOPIC:\" followed by \"SUMMARY:\" and \"KEY_POINTS:\".",
                    assistantPrefill = "TOPIC: ",
                )
            }
            SummaryLanguage.OTHER -> {
                SummaryPromptBundle(
                    language = SummaryLanguage.OTHER,
                    systemPrompt =
                        "You summarize a single phone call transcript accurately and concisely. " +
                            "Write EVERY word strictly in the SAME language as the transcript. " +
                            "Use ONLY facts explicitly stated in the provided transcript; never invent details. " +
                            "Format your answer strictly as:\n" +
                            "SUMMARY: <1-2 sentence overview>\n" +
                            "KEY_POINTS:\n" +
                            "- <key point, decision, date, price, or action item>",
                    userPrompt =
                        "Transcript:\n$context\n\n" +
                            "Summarize this phone call in the SAME language as the transcript. " +
                            "Include a brief SUMMARY and 2 to 5 concise KEY_POINTS.",
                    retryReminder =
                        "\n\nIMPORTANT: Respond strictly in the same language as the transcript.",
                    assistantPrefill = "",
                )
            }
        }
    }

    internal fun formatTranscriptForLanguage(
        segments: List<TranscriptSegment>,
        fallbackTranscript: String,
        language: SummaryLanguage,
    ): String {
        if (segments.isEmpty() || segments.none { it.speaker != null }) {
            return fallbackTranscript.trim()
        }
        return segments.joinToString("\n") { seg ->
            val sp = seg.speaker
            val prefix = if (sp != null) {
                when (language) {
                    SummaryLanguage.HEBREW -> "דובר ${sp + 1}: "
                    SummaryLanguage.ENGLISH -> "Speaker ${sp + 1}: "
                    SummaryLanguage.OTHER -> "[${sp + 1}]: "
                }
            } else {
                ""
            }
            "$prefix${seg.text}"
        }
    }

    /** Filters out raw recording filenames, pure phone numbers, and ASCII names that bias Hebrew prompts into English. */
    private fun cleanHumanCallTitle(callTitle: String, language: SummaryLanguage): String? {
        val t = callTitle.trim()
        if (t.isEmpty()) return null
        val lower = t.lowercase()
        if (lower.startsWith("callrecording") || lower.startsWith("call_recording") || lower.startsWith("recording")) {
            return null
        }
        val counts = SummaryLanguageResolver.countScripts(t)
        if (counts.hebrew == 0 && counts.latin == 0) return null // Phone number / timestamp only
        if (language == SummaryLanguage.HEBREW && counts.hebrew == 0) return null
        return t
    }
}

/** Validates that the generated summary & key points match the expected script/language. */
object SummaryLanguageValidator {
    fun matches(result: SummaryResult, target: SummaryLanguage): Boolean {
        if (result.summary.isBlank()) return false
        return when (target) {
            SummaryLanguage.HEBREW -> {
                val sumCounts = SummaryLanguageResolver.countScripts(result.summary)
                val sumTotal = sumCounts.hebrew + sumCounts.latin
                if (sumCounts.hebrew < 4 || sumTotal == 0) return false
                if (sumCounts.hebrew.toFloat() / sumTotal.toFloat() < 0.55f) return false

                val alphaPoints = result.keyPoints.filter { p ->
                    val c = SummaryLanguageResolver.countScripts(p)
                    c.hebrew + c.latin >= 4
                }
                if (alphaPoints.isEmpty()) return true
                val hebrewPoints = alphaPoints.count { p ->
                    val c = SummaryLanguageResolver.countScripts(p)
                    c.hebrew.toFloat() / (c.hebrew + c.latin).toFloat() >= 0.50f
                }
                if (alphaPoints.size <= 2) hebrewPoints == alphaPoints.size
                else hebrewPoints.toFloat() / alphaPoints.size.toFloat() >= 0.80f
            }
            SummaryLanguage.ENGLISH -> {
                val sumCounts = SummaryLanguageResolver.countScripts(result.summary)
                val sumTotal = sumCounts.hebrew + sumCounts.latin
                if (sumCounts.latin < 4 || sumTotal == 0) return false
                if (sumCounts.latin.toFloat() / sumTotal.toFloat() < 0.65f) return false

                val alphaPoints = result.keyPoints.filter { p ->
                    val c = SummaryLanguageResolver.countScripts(p)
                    c.hebrew + c.latin >= 4
                }
                if (alphaPoints.isEmpty()) return true
                val englishPoints = alphaPoints.count { p ->
                    val c = SummaryLanguageResolver.countScripts(p)
                    c.latin.toFloat() / (c.hebrew + c.latin).toFloat() >= 0.65f
                }
                if (alphaPoints.size <= 2) englishPoints == alphaPoints.size
                else englishPoints.toFloat() / alphaPoints.size.toFloat() >= 0.80f
            }
            SummaryLanguage.OTHER -> true
        }
    }

    /** Higher is better when choosing between pass 1 and a retry pass. */
    fun targetScriptScore(result: SummaryResult, target: SummaryLanguage): Float {
        val combined = (listOf(result.summary) + result.keyPoints).joinToString(" ")
        val c = SummaryLanguageResolver.countScripts(combined)
        val total = c.hebrew + c.latin
        if (total == 0) return 0f
        return when (target) {
            SummaryLanguage.HEBREW -> c.hebrew.toFloat() / total.toFloat()
            SummaryLanguage.ENGLISH -> c.latin.toFloat() / total.toFloat()
            SummaryLanguage.OTHER -> if (result.summary.isNotBlank()) 1f else 0f
        }
    }
}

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
            "TOPIC: <2 to 5 word subject line>\n" +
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
        var topic = ""
        val summaryLines = ArrayList<String>()
        val points = ArrayList<String>()
        var inPoints = false
        var seenSummaryHeader = false

        for (rawLine in lines) {
            // Strip surrounding Markdown headings / bold wrappers (e.g. "**SUMMARY:**", "### Key Points:")
            // BEFORE checking bullet prefixes, since "**SUMMARY:**" starts with '*'.
            val headingNormalized = stripHeadingMarkup(rawLine)
            val lowerHeading = headingNormalized.lowercase()

            when {
                isTopicHeader(lowerHeading) -> {
                    val rest = stripInlineBold(headingNormalized.substringAfter(':', "")).trim().trimEnd('.')
                    if (rest.isNotEmpty() && topic.isEmpty()) topic = rest.take(80)
                    inPoints = false
                }
                isSummaryHeader(lowerHeading) -> {
                    // Discard short conversational preamble lines (e.g., "להלן סיכום השיחה:" / "Here is a summary:")
                    // that appeared before the first explicit summary heading.
                    if (!seenSummaryHeader && summaryLines.isNotEmpty()) {
                        summaryLines.clear()
                    }
                    seenSummaryHeader = true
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
            summary = summary.take(600),
            keyPoints = points.distinct().take(6),
            topic = topic,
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

    private fun isTopicHeader(lower: String): Boolean =
        lower == "topic" ||
            lower.startsWith("topic:") ||
            lower == "subject" ||
            lower.startsWith("subject:") ||
            lower == "נושא" ||
            lower.startsWith("נושא:") ||
            lower == "נושא השיחה" ||
            lower.startsWith("נושא השיחה:") ||
            lower == "כותרת" ||
            lower.startsWith("כותרת:")

    private fun isSummaryHeader(lower: String): Boolean =
        lower == "summary" ||
            lower.startsWith("summary:") ||
            lower == "overview" ||
            lower.startsWith("overview:") ||
            lower == "סיכום" ||
            lower.startsWith("סיכום:") ||
            lower == "סיכום השיחה" ||
            lower.startsWith("סיכום השיחה:") ||
            lower == "סיכום קצר" ||
            lower.startsWith("סיכום קצר:") ||
            lower == "תקציר" ||
            lower.startsWith("תקציר:") ||
            lower == "תקציר השיחה" ||
            lower.startsWith("תקציר השיחה:")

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
            lower == "עיקרי השיחה" ||
            lower.startsWith("עיקרי השיחה:") ||
            lower == "נקודות מרכזיות" ||
            lower.startsWith("נקודות מרכזיות:") ||
            lower == "נקודות חשובות" ||
            lower.startsWith("נקודות חשובות:") ||
            lower == "נקודות מפתח" ||
            lower.startsWith("נקודות מפתח:") ||
            lower == "פרטים חשובים" ||
            lower.startsWith("פרטים חשובים:") ||
            lower == "משימות" ||
            lower.startsWith("משימות:") ||
            lower == "משימות להמשך" ||
            lower.startsWith("משימות להמשך:") ||
            lower == "החלטות ומשימות" ||
            lower.startsWith("החלטות ומשימות:") ||
            lower == "פעולות נדרשות" ||
            lower.startsWith("פעולות נדרשות:")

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

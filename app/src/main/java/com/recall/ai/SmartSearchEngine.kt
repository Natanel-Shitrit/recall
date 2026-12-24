package com.recall.ai

import com.recall.data.Recording
import com.recall.data.TranscriptChunk
import com.recall.data.VectorCodec
import kotlin.math.min

enum class MatchReason { CALLER, SUMMARY, TRANSCRIPT, SEMANTIC }

data class SearchHit(
    val recording: Recording,
    val score: Double,
    val reason: MatchReason,
    val snippet: String?,
    val matchedTimestampMs: Long?,
)

/**
 * Pure-Kotlin hybrid Smart Search combining lexical scoring (caller, summary, key points,
 * transcript chunks with English + Hebrew stop-word filtering) and semantic cosine vector search
 * via Reciprocal Rank Fusion (RRF).
 */
object SmartSearchEngine {
    private const val RRF_K = 40.0
    private const val MIN_SEMANTIC_SIMILARITY = 0.28f

    private val STOP_WORDS = setOf(
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "with", "about", "from", "by",
        "i", "me", "my", "we", "you", "your", "he", "she", "they", "it", "this", "that",
        "did", "do", "does", "had", "has", "have", "what", "when", "where", "who", "which",
        "call", "calls", "phone", "recording", "talk", "talked", "said", "tell", "told",
        "and", "or", "but", "not", "so", "if", "then", "than", "into", "over",
        // Hebrew natural-language filler words
        "את", "של", "על", "עם", "אל", "מן", "זה", "זאת", "אלה", "הוא", "היא", "אני",
        "אנחנו", "אתה", "אתם", "מה", "מתי", "איפה", "מי", "איזה", "שיחה", "שיחות",
        "דיברתי", "דיברנו", "אמר", "אמרה", "לגבי", "אודות", "היה", "היתה",
    )

    fun search(
        query: String,
        recordings: List<Recording>,
        chunks: List<TranscriptChunk>,
        queryEmbedding: FloatArray? = null,
        expandedKeywords: List<String> = emptyList(),
        maxResults: Int = 30,
    ): List<SearchHit> {
        val rawQuery = query.trim()
        if (rawQuery.isEmpty() || recordings.isEmpty()) return emptyList()

        val recById = recordings.associateBy { it.id }
        val chunksByRec = chunks.groupBy { it.recordingId }

        val primaryTerms = tokenize(rawQuery, dropStopWords = true).ifEmpty {
            tokenize(rawQuery, dropStopWords = false)
        }
        val extraTerms = expandedKeywords
            .flatMap { tokenize(it, dropStopWords = true) }
            .filter { it !in primaryTerms }
            .distinct()

        // 1. Lexical / keyword ranking
        val lexicalMatches = ArrayList<Candidate>()
        for (rec in recordings) {
            val recChunks = chunksByRec[rec.id].orEmpty()
            val candidate = scoreLexical(rec, recChunks, rawQuery, primaryTerms, extraTerms)
            if (candidate != null) lexicalMatches += candidate
        }
        lexicalMatches.sortByDescending { it.score }

        // 2. Semantic vector ranking (when query embedding + chunk embeddings are available)
        val semanticMatches = ArrayList<Candidate>()
        if (queryEmbedding != null && queryEmbedding.isNotEmpty()) {
            val normalizedQuery = VectorCodec.l2Normalize(queryEmbedding)
            for ((recId, recChunks) in chunksByRec) {
                val rec = recById[recId] ?: continue
                var bestSim = -1f
                var bestChunk: TranscriptChunk? = null
                for (chunk in recChunks) {
                    val emb = chunk.embedding ?: continue
                    if (emb.size != normalizedQuery.size) continue
                    val sim = VectorCodec.cosineSimilarity(normalizedQuery, emb)
                    if (sim > bestSim) {
                        bestSim = sim
                        bestChunk = chunk
                    }
                }
                if (bestChunk != null && bestSim >= MIN_SEMANTIC_SIMILARITY) {
                    semanticMatches += Candidate(
                        recording = rec,
                        score = bestSim.toDouble(),
                        reason = MatchReason.SEMANTIC,
                        snippet = bestChunk.text.take(180),
                        timestampMs = bestChunk.startMs,
                    )
                }
            }
            semanticMatches.sortByDescending { it.score }
        }

        if (lexicalMatches.isEmpty() && semanticMatches.isEmpty()) return emptyList()

        // 3. Reciprocal Rank Fusion (RRF)
        val fusedScores = HashMap<Long, Double>()
        val bestDetail = HashMap<Long, Candidate>()

        lexicalMatches.forEachIndexed { idx, c ->
            val rrf = 1.0 / (RRF_K + idx + 1)
            fusedScores[c.recording.id] = (fusedScores[c.recording.id] ?: 0.0) + rrf * 1.15
            bestDetail[c.recording.id] = c
        }

        semanticMatches.forEachIndexed { idx, c ->
            val rrf = 1.0 / (RRF_K + idx + 1)
            fusedScores[c.recording.id] = (fusedScores[c.recording.id] ?: 0.0) + rrf * 1.25
            val existing = bestDetail[c.recording.id]
            if (existing == null || (existing.timestampMs == null && c.timestampMs != null)) {
                bestDetail[c.recording.id] = c
            }
        }

        return fusedScores.entries
            .sortedByDescending { it.value }
            .take(maxResults)
            .mapNotNull { (recId, score) ->
                val detail = bestDetail[recId] ?: return@mapNotNull null
                SearchHit(
                    recording = detail.recording,
                    score = score,
                    reason = detail.reason,
                    snippet = detail.snippet,
                    matchedTimestampMs = detail.timestampMs,
                )
            }
    }

    internal fun tokenize(text: String, dropStopWords: Boolean): List<String> {
        val tokens = ArrayList<String>()
        val current = StringBuilder()
        for (ch in text.lowercase()) {
            if (ch.isLetterOrDigit()) {
                current.append(ch)
            } else if (current.isNotEmpty()) {
                val tok = current.toString()
                if (tok.length >= 2 && (!dropStopWords || tok !in STOP_WORDS)) tokens += tok
                current.clear()
            }
        }
        if (current.isNotEmpty()) {
            val tok = current.toString()
            if (tok.length >= 2 && (!dropStopWords || tok !in STOP_WORDS)) tokens += tok
        }
        return tokens.distinct()
    }

    private fun scoreLexical(
        rec: Recording,
        chunks: List<TranscriptChunk>,
        rawQuery: String,
        primaryTerms: List<String>,
        extraTerms: List<String>,
    ): Candidate? {
        val qLower = rawQuery.lowercase()
        var total = 0.0
        var bestReason = MatchReason.CALLER
        var bestFieldScore = 0.0
        var snippet: String? = null
        var timestampMs: Long? = null

        val callerText = listOfNotNull(rec.name, rec.number, rec.fileName).joinToString(" ").lowercase()
        val callerScore = fieldScore(callerText, qLower, primaryTerms, extraTerms, weight = 3.0)
        if (callerScore > 0.0) {
            total += callerScore
            if (callerScore > bestFieldScore) {
                bestFieldScore = callerScore
                bestReason = MatchReason.CALLER
                snippet = rec.topic?.takeIf { it.isNotBlank() } ?: rec.summary ?: rec.number
            }
        }

        val topicText = rec.topic?.trim().orEmpty()
        if (topicText.isNotEmpty()) {
            val topicScore = fieldScore(topicText.lowercase(), qLower, primaryTerms, extraTerms, weight = 3.1)
            if (topicScore > 0.0) {
                total += topicScore
                if (topicScore > bestFieldScore) {
                    bestFieldScore = topicScore
                    bestReason = MatchReason.SUMMARY
                    snippet = topicText
                }
            }
        }

        val summaryCombined = (listOfNotNull(rec.summary) + rec.keyPoints).joinToString(" • ")
        if (summaryCombined.isNotBlank()) {
            val sumScore = fieldScore(summaryCombined.lowercase(), qLower, primaryTerms, extraTerms, weight = 2.6)
            if (sumScore > 0.0) {
                total += sumScore
                if (sumScore > bestFieldScore) {
                    bestFieldScore = sumScore
                    bestReason = MatchReason.SUMMARY
                    snippet = extractSnippet(summaryCombined, primaryTerms + extraTerms)
                }
            }
        }

        if (chunks.isNotEmpty()) {
            var bestChunkScore = 0.0
            var bestChunk: TranscriptChunk? = null
            for (chunk in chunks) {
                val s = fieldScore(chunk.text.lowercase(), qLower, primaryTerms, extraTerms, weight = 2.2)
                if (s > bestChunkScore) {
                    bestChunkScore = s
                    bestChunk = chunk
                }
            }
            if (bestChunk != null && bestChunkScore > 0.0) {
                total += bestChunkScore
                // Always preserve matchedTimestampMs even if summary scored higher overall.
                timestampMs = bestChunk.startMs
                if (bestChunkScore >= bestFieldScore || snippet == null) {
                    bestFieldScore = bestChunkScore
                    bestReason = MatchReason.TRANSCRIPT
                    snippet = extractSnippet(bestChunk.text, primaryTerms + extraTerms)
                }
            }
        } else if (!rec.transcript.isNullOrBlank()) {
            val tScore = fieldScore(rec.transcript.lowercase(), qLower, primaryTerms, extraTerms, weight = 2.0)
            if (tScore > 0.0) {
                total += tScore
                timestampMs = findSegmentTimestamp(rec, primaryTerms + extraTerms)
                if (tScore >= bestFieldScore || snippet == null) {
                    bestReason = MatchReason.TRANSCRIPT
                    snippet = extractSnippet(rec.transcript, primaryTerms + extraTerms)
                }
            }
        }

        if (total <= 0.0) return null
        return Candidate(
            recording = rec,
            score = total,
            reason = bestReason,
            snippet = snippet,
            timestampMs = timestampMs,
        )
    }

    private fun fieldScore(
        fieldLower: String,
        rawQueryLower: String,
        primaryTerms: List<String>,
        extraTerms: List<String>,
        weight: Double,
    ): Double {
        if (fieldLower.isEmpty()) return 0.0
        var score = 0.0
        if (rawQueryLower.length >= 3 && fieldLower.contains(rawQueryLower)) {
            score += 4.0 * weight
        }
        var matchedPrimary = 0
        for (term in primaryTerms) {
            if (fieldLower.contains(term)) {
                matchedPrimary++
                score += 1.6 * weight
            } else if (term.length >= 4 && fieldLower.contains(term.substring(0, min(term.length - 1, 5)))) {
                score += 0.6 * weight
            }
        }
        if (primaryTerms.size > 1 && matchedPrimary == primaryTerms.size) {
            score += 2.0 * weight
        }
        for (term in extraTerms) {
            if (fieldLower.contains(term)) {
                score += 0.9 * weight
            }
        }
        return score
    }

    private fun extractSnippet(text: String, terms: List<String>, maxLen: Int = 160): String {
        val clean = text.replace(Regex("""\s+"""), " ").trim()
        if (clean.length <= maxLen) return clean
        val lower = clean.lowercase()
        val firstHit = terms.mapNotNull { t -> lower.indexOf(t).takeIf { it >= 0 } }.minOrNull() ?: 0
        val start = (firstHit - 45).coerceAtLeast(0)
        val end = (start + maxLen).coerceAtMost(clean.length)
        val prefix = if (start > 0) "…" else ""
        val suffix = if (end < clean.length) "…" else ""
        return prefix + clean.substring(start, end).trim() + suffix
    }

    private fun findSegmentTimestamp(rec: Recording, terms: List<String>): Long? {
        for (seg in rec.segments) {
            val lower = seg.text.lowercase()
            if (terms.any { lower.contains(it) }) return seg.startMs
        }
        return null
    }

    private data class Candidate(
        val recording: Recording,
        val score: Double,
        val reason: MatchReason,
        val snippet: String?,
        val timestampMs: Long?,
    )
}

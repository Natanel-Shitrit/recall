package com.recall.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpectralSpeakerClustererTest {

    @Test
    fun detectsSingleSpeakerMonologueWithoutFalseSplit() {
        val base = floatArrayOf(0.95f, 0.2f, 0.1f, 0.1f)
        val turns = (0 until 6).map { i ->
            DiarizationTurn(i * 2_500L, i * 2_500L + 2_000L, speaker = i % 2)
        }
        // Mild natural pitch/volume drift of one speaker (all pairwise cosines > 0.75)
        val nodes = turns.mapIndexed { i, t ->
            val drift = (i - 2.5f) * 0.04f
            SpectralSpeakerClusterer.EmbeddingNode(
                turnIndex = i,
                startMs = t.startMs,
                endMs = t.endMs,
                embedding = floatArrayOf(base[0], base[1] + drift, base[2] - drift, base[3]),
            )
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes)
        assertEquals("Single-speaker monologue must stay 1 speaker", 1, res.speakerCount)
        assertEquals(1, res.speakerVoices.size)
    }

    @Test
    fun separatesTwoNoisyCellularSpeakersWithoutOverSplittingIntoPhantoms() {
        // Simulates a real 2-speaker phone call where Speaker 0 & Speaker 1 each have whisper/loud
        // intra-speaker variation (raw Stage 1 shattered them into 6 clusters!).
        val spk0A = floatArrayOf(0.85f, 0.40f, 0.25f, 0.10f)
        val spk0B = floatArrayOf(0.80f, -0.35f, 0.30f, 0.10f) // intra-speaker drift (cos ~ 0.61)
        val spk1A = floatArrayOf(-0.10f, 0.20f, 0.85f, 0.45f)
        val spk1B = floatArrayOf(-0.15f, -0.25f, 0.80f, 0.50f)

        val pattern = listOf(
            0 to spk0A, 1 to spk1A, 2 to spk0B, 3 to spk1B,
            4 to spk0A, 5 to spk1A, 0 to spk0B, 1 to spk1B,
        )
        val turns = pattern.mapIndexed { i, (rawSpk, _) ->
            DiarizationTurn(i * 3_000L, i * 3_000L + 2_500L, speaker = rawSpk)
        }
        val nodes = pattern.mapIndexed { i, (_, emb) ->
            SpectralSpeakerClusterer.EmbeddingNode(i, turns[i].startMs, turns[i].endMs, emb)
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes)
        assertEquals("Noisy 2-speaker call must resolve to exactly 2 speakers", 2, res.speakerCount)
        assertEquals(listOf(0, 1, 0, 1, 0, 1, 0, 1), res.turns.map { it.speaker })
    }

    @Test
    fun discoversThreeDistinctSpeakerphoneVoicesCleanly() {
        val e0 = floatArrayOf(1f, 0f, 0f, 0f)
        val e1 = floatArrayOf(0f, 1f, 0f, 0f)
        val e2 = floatArrayOf(0f, 0f, 1f, 0f)
        val pattern = listOf(e0, e1, e2, e0, e1, e2, e0, e1, e2)
        val turns = pattern.mapIndexed { i, _ ->
            DiarizationTurn(i * 3_000L, i * 3_000L + 2_400L, speaker = 0)
        }
        val nodes = pattern.mapIndexed { i, emb ->
            SpectralSpeakerClusterer.EmbeddingNode(i, turns[i].startMs, turns[i].endMs, emb)
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes)
        assertEquals("3 orthogonal speakerphone voices must resolve to 3 speakers", 3, res.speakerCount)
        assertEquals(listOf(0, 1, 2, 0, 1, 2, 0, 1, 2), res.turns.map { it.speaker })
        assertTrue(res.bestSilhouette > 0.8f)
    }

    @Test
    fun assignsUncoveredAndOverlappedTurnsUsingCentroids() {
        val e0 = floatArrayOf(1f, 0.05f, 0f, 0f)
        val e1 = floatArrayOf(0.05f, 1f, 0f, 0f)
        // Turn 1 (2200..4000) is completely nested inside Turn 0 (0..5400), so it has NO clean-span
        // spectral node; embedSpan must score it against the discovered centroids -> speaker 1.
        val turns = listOf(
            DiarizationTurn(0L, 5_400L, speaker = 0),
            DiarizationTurn(2_200L, 4_000L, speaker = 1),
            DiarizationTurn(6_000L, 12_000L, speaker = 0),
            DiarizationTurn(13_000L, 20_000L, speaker = 1),
            DiarizationTurn(21_000L, 28_000L, speaker = 0),
            DiarizationTurn(29_000L, 36_000L, speaker = 1),
        )
        val nodes = listOf(
            SpectralSpeakerClusterer.EmbeddingNode(0, 0L, 2_200L, e0),
            SpectralSpeakerClusterer.EmbeddingNode(2, 6_000L, 12_000L, e0),
            SpectralSpeakerClusterer.EmbeddingNode(3, 13_000L, 20_000L, e1),
            SpectralSpeakerClusterer.EmbeddingNode(4, 21_000L, 28_000L, e0),
            SpectralSpeakerClusterer.EmbeddingNode(5, 29_000L, 36_000L, e1),
        )
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes) { startMs, endMs ->
            if (startMs == 2_200L && endMs == 4_000L) e1 else null
        }
        assertEquals(2, res.speakerCount)
        val nested = res.turns.firstOrNull { it.startMs == 2_200L && it.endMs == 4_000L }
        assertEquals("Nested overlapped turn must be assigned to speaker 1, not overlapping speaker 0", 1, nested?.speaker)
    }

    @Test
    fun discoversThirdSpeakerSharingFarEndChannel() {
        // Near-end speaker (e0) is cleanly separated from two far-end speakerphone voices (e1, e2)
        // that share a mild cellular channel component (cos(e1, e2) ~ 0.30). K=2 has the largest
        // single eigengap (near vs far), yet K=3 forms a tight, distinct 3rd spectral block.
        val e0 = floatArrayOf(1.0f, 0.0f, 0.0f, 0.0f)
        val e1 = floatArrayOf(0.0f, 0.55f, 0.83f, 0.0f)
        val e2 = floatArrayOf(0.0f, 0.55f, 0.0f, 0.83f)
        val pattern = listOf(e0, e1, e2, e0, e1, e0, e2, e0, e1, e2, e0, e1)
        val turns = pattern.mapIndexed { i, _ ->
            DiarizationTurn(i * 3_000L, i * 3_000L + 2_200L, speaker = 0)
        }
        val nodes = pattern.mapIndexed { i, emb ->
            val j = (i % 3 - 1) * 0.03f
            SpectralSpeakerClusterer.EmbeddingNode(
                turnIndex = i,
                startMs = turns[i].startMs,
                endMs = turns[i].endMs,
                embedding = floatArrayOf(emb[0] + j, emb[1] - j, emb[2], emb[3]),
            )
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes)
        assertEquals("Speakerphone call with 2 distinct far-end voices must resolve to 3 speakers", 3, res.speakerCount)
        assertEquals(listOf(0, 1, 2, 0, 1, 0, 2, 0, 1, 2, 0, 1), res.turns.map { it.speaker })
    }

    @Test
    fun wave2MonologueGateDoesNotCollapseDistinctNoisyTwoSpeakerCall() {
        // Simulates a narrowband/noisy 2-speaker call (like priv_12) where each speaker has
        // wide intra-speaker variance in orthogonal noise dimensions (dragging silhouette below 0.27)
        // yet the two speaker centroids are clearly distinct (interCos ~ 0.15 < 0.40).
        val s0 = listOf(
            floatArrayOf(0.65f, 0.70f, 0.00f, 0.00f, 0.30f, 0.00f),
            floatArrayOf(0.65f, -0.70f, 0.00f, 0.00f, 0.30f, 0.00f),
            floatArrayOf(0.65f, 0.00f, 0.00f, 0.00f, -0.76f, 0.00f),
        )
        val s1 = listOf(
            floatArrayOf(0.10f, 0.00f, 0.65f, 0.70f, 0.00f, 0.28f),
            floatArrayOf(0.10f, 0.00f, 0.65f, -0.70f, 0.00f, 0.28f),
            floatArrayOf(0.10f, 0.00f, 0.65f, 0.00f, 0.00f, -0.75f),
        )
        val seq = listOf(s0[0], s1[0], s0[1], s1[1], s0[2], s1[2])
        val turns = seq.mapIndexed { i, _ -> DiarizationTurn(i * 2_000L, i * 2_000L + 1_600L, speaker = 0) }
        val nodes = seq.mapIndexed { i, emb ->
            SpectralSpeakerClusterer.EmbeddingNode(i, turns[i].startMs, turns[i].endMs, emb)
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes)
        assertEquals("Distinct 2-speaker call with noisy intra-cluster variance must not collapse to 1", 2, res.speakerCount)
        assertEquals(listOf(0, 1, 0, 1, 0, 1), res.turns.map { it.speaker })
    }

    @Test
    fun wave2CyclicJacobiScalesCleanlyToSixtyFourNodesAndScoresUncoveredConfidence() {
        val n = 64
        val turns = (0 until n).map { i -> DiarizationTurn(i * 2_000L, i * 2_000L + 1_500L, speaker = i % 5) }
        val nodes = (0 until n - 1).map { i ->
            val spk = i % 2
            val wobble = ((i % 7) - 3) * 0.04f
            val emb = if (spk == 0) {
                floatArrayOf(0.95f, wobble, 0.12f, -wobble)
            } else {
                floatArrayOf(0.10f, -wobble, 0.95f, wobble)
            }
            SpectralSpeakerClusterer.EmbeddingNode(i, turns[i].startMs, turns[i].endMs, emb)
        }
        // Leave the last turn uncovered so embedSpan assigns it and computes real Stage 2 confidence.
        val lastEmb = floatArrayOf(0.10f, 0.0f, 0.95f, 0.0f)
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes) { startMs, _ ->
            if (startMs == turns.last().startMs) lastEmb else null
        }
        assertEquals(2, res.speakerCount)
        assertEquals((0 until n).map { it % 2 }, res.turns.map { it.speaker })
        val lastConf = res.turns.last().confidence
        assertTrue("Uncovered turn assigned via embedSpan must carry positive Stage 2 confidence (was $lastConf)", lastConf >= 0.15f)
    }

    @Test
    fun wave2NarrowbandDetectionAndOwnerMatchingWorkAcrossCodecBandwidth() {
        val sr = 16_000
        // 8 kHz narrowband signal upsampled to 16 kHz: pure 1 kHz tone has zero energy > 4.8 kHz.
        val narrow = FloatArray(sr) { i -> (0.25 * kotlin.math.sin(2.0 * Math.PI * 1000.0 * i / sr)).toFloat() }
        val narrowStats = AudioLevelSummary.measure(narrow, sr)
        assertTrue("Pure 1 kHz tone should classify as narrowband (uhbP90=${narrowStats.ultraHighPermilleP90})", narrowStats.isNarrowband)

        // Wideband signal containing 1 kHz + 6 kHz energy must NOT classify as narrowband.
        val wide = FloatArray(sr) { i ->
            (0.20 * kotlin.math.sin(2.0 * Math.PI * 1000.0 * i / sr) +
                0.08 * kotlin.math.sin(2.0 * Math.PI * 6000.0 * i / sr)).toFloat()
        }
        val wideStats = AudioLevelSummary.measure(wide, sr)
        assertTrue("Signal with 6 kHz content must classify as wideband (uhbP90=${wideStats.ultraHighPermilleP90})", !wideStats.isNarrowband)

        // Cross-bandwidth owner similarity ~0.40 with clear +0.25 margin over speaker 1 (~0.15):
        // wideband mode rejects (<0.50), narrowband mode accepts (>=0.36 & margin >=0.16).
        val owner = floatArrayOf(1f, 0f, 0f, 0f)
        val spk0 = floatArrayOf(0.40f, 0.9165f, 0f, 0f)
        val spk1 = floatArrayOf(0.15f, 0f, 0.9887f, 0f)
        val voices = mapOf(0 to spk0, 1 to spk1)
        assertEquals(null, VoiceMatcher.pickOwner(owner, voices, narrowband = false))
        assertEquals(0, VoiceMatcher.pickOwner(owner, voices, narrowband = true))
    }

    @Test
    fun selfVerifyingNarrowbandMeanCenteringCancelsSharedCodecBiasWithoutOversplittingMonologue() {
        // Two speakers sharing a realistic +0.65 narrowband channel component across 12 nodes
        // (uncentered cross-speaker cosine ~0.48, matching real 8 kHz AAC calls like priv_13/14).
        val turns = (0 until 12).map { i -> DiarizationTurn(i * 2_000L, i * 2_000L + 1_600L, speaker = 0) }
        val nodes = (0 until 12).map { i ->
            val spk = i % 2
            val emb = if (spk == 0) {
                floatArrayOf(0.68f, 0.72f, 0.05f, 0.10f)
            } else {
                floatArrayOf(0.68f, -0.05f, 0.72f, 0.10f)
            }
            SpectralSpeakerClusterer.EmbeddingNode(i, turns[i].startMs, turns[i].endMs, emb)
        }
        val res = SpectralSpeakerClusterer.clusterTurns(turns, nodes, narrowband = true)
        assertEquals("Narrowband 2-speaker call with shared channel offset must separate into 2 speakers", 2, res.speakerCount)
        assertEquals((0 until 12).map { it % 2 }, res.turns.map { it.speaker })

        // Single-speaker narrowband monologue (all pairwise cosines > 0.90) must STILL stay 1 speaker!
        val monoNodes = (0 until 12).map { i ->
            val drift = (i - 5.5f) * 0.015f
            SpectralSpeakerClusterer.EmbeddingNode(
                i, turns[i].startMs, turns[i].endMs,
                floatArrayOf(0.95f, 0.25f + drift, 0.15f - drift, 0.05f),
            )
        }
        val monoRes = SpectralSpeakerClusterer.clusterTurns(turns, monoNodes, narrowband = true)
        assertEquals("Narrowband single-speaker monologue must NOT oversplit", 1, monoRes.speakerCount)
    }
}

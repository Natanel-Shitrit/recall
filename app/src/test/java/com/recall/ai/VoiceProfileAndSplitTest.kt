package com.recall.ai

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VoiceProfileAndSplitTest {

    @Test
    fun pickOwnerMatchesDistinctVoiceAndRejectsAmbiguousOrLowSim() {
        val owner = floatArrayOf(1f, 0f, 0f)
        val voices = mapOf(
            0 to floatArrayOf(0.95f, 0.31f, 0f), // cos ~0.95
            1 to floatArrayOf(0f, 1f, 0f),        // cos 0.0
        )
        assertEquals(0, VoiceMatcher.pickOwner(owner, voices))

        // Ambiguous: both speakers very close to owner -> margin < 0.15 -> null
        val ambiguous = mapOf(
            0 to floatArrayOf(0.82f, 0.57f, 0f),
            1 to floatArrayOf(0.76f, 0.65f, 0f),
        )
        assertNull(VoiceMatcher.pickOwner(owner, ambiguous))

        // Below threshold (< 0.50) -> null
        val weak = mapOf(
            0 to floatArrayOf(0.30f, 0.95f, 0f),
            1 to floatArrayOf(0f, 1f, 0f),
        )
        assertNull(VoiceMatcher.pickOwner(owner, weak))
    }

    @Test
    fun buildSpeakerVoiceprintsComputesDurationWeightedNormalizedCentroid() {
        val turns = listOf(
            DiarizationTurn(0L, 4_000L, speaker = 0),
            DiarizationTurn(4_000L, 5_000L, speaker = 0),
            DiarizationTurn(5_000L, 9_000L, speaker = 1),
        )
        val embs = mapOf(
            0 to floatArrayOf(1f, 0f),
            1 to floatArrayOf(0f, 1f),
            2 to floatArrayOf(0f, 1f),
        )
        val voices = VoiceMatcher.buildSpeakerVoiceprints(turns, embs)
        assertEquals(2, voices.size)
        // Speaker 0 weighted 4:1 toward [1,0]
        assertTrue(voices[0]!![0] > 0.95f)
        assertEquals(1f, voices[1]!![1], 1e-4f)
    }

    @Test
    fun voiceSplitterWindowStartsCoversLongTurnsAndSkipsShortOnes() {
        assertTrue(VoiceSplitter.windowStartsMs(0L, 2_500L).isEmpty())

        val starts = VoiceSplitter.windowStartsMs(1_000L, 6_000L)
        assertEquals(1_000L, starts.first())
        assertEquals(4_500L, starts.last())
        assertTrue(starts.size >= 5)
    }

    @Test
    fun voiceSplitterSplitsMidTurnTakeoverAndIgnoresBriefBlips() {
        val turns = listOf(
            DiarizationTurn(startMs = 0L, endMs = 6_000L, speaker = 0),
        )
        // First 3 seconds clearly speaker 0, last 3 seconds clearly speaker 1
        val split = VoiceSplitter.resplit(
            turns = turns,
            speakers = listOf(0, 1),
            scoreWindow = { winStartMs, winEndMs ->
                val mid = (winStartMs + winEndMs) / 2L
                if (mid < 3_000L) floatArrayOf(0.85f, 0.15f) else floatArrayOf(0.10f, 0.90f)
            },
        )
        assertEquals(2, split.size)
        assertEquals(0, split[0].speaker)
        assertEquals(1, split[1].speaker)
        assertTrue(split[0].endMs in 2_500L..3_500L)
        assertEquals(split[0].endMs, split[1].startMs)

        // Single brief window flip (< MIN_RUN_MS) should NOT split the turn
        val noSplit = VoiceSplitter.resplit(
            turns = turns,
            speakers = listOf(0, 1),
            scoreWindow = { winStartMs, _ ->
                if (winStartMs == 2_250L) floatArrayOf(0.40f, 0.55f) else floatArrayOf(0.85f, 0.15f)
            },
        )
        assertEquals(1, noSplit.size)
        assertEquals(0, noSplit.single().speaker)
    }

    @Test
    fun voiceSplitterSnapsMidTurnBoundaryToNearbyAudioPause() {
        val turns = listOf(DiarizationTurn(startMs = 0L, endMs = 6_000L, speaker = 0))
        val split = VoiceSplitter.resplit(
            turns = turns,
            speakers = listOf(0, 1),
            pauseTimestampsMs = listOf(3_180L),
            scoreWindow = { winStartMs, winEndMs ->
                val mid = (winStartMs + winEndMs) / 2L
                if (mid < 3_000L) floatArrayOf(0.85f, 0.15f) else floatArrayOf(0.10f, 0.90f)
            },
        )
        assertEquals(2, split.size)
        assertEquals(3_180L, split[0].endMs)
        assertEquals(3_180L, split[1].startMs)
    }

    @Test
    fun rescueCollapsedOwnerCallSplitsTwoPartyCallAndRejectsTrueMonologue() {
        val collapsed = listOf(DiarizationTurn(startMs = 0L, endMs = 8_000L, speaker = 0))
        // First 4 s is strongly "Me" (sim 0.80), next 4 s is clearly remote caller (sim 0.12), pause at 4_050 ms.
        val rescued = VoiceSplitter.rescueCollapsedOwnerCall(
            turns = collapsed,
            pauseTimestampsMs = listOf(4_050L),
            scoreOwnerWindow = { ws, we ->
                val mid = (ws + we) / 2L
                if (mid < 4_000L) 0.80f else 0.12f
            },
        )
        assertTrue("Expected collapsed 2-party call to be rescued into 2 turns", rescued != null && rescued.size == 2)
        assertEquals(0, rescued!![0].speaker)
        assertEquals(1, rescued[1].speaker)
        assertEquals(4_050L, rescued[0].endMs)
        assertEquals(4_050L, rescued[1].startMs)

        // True 1-speaker monologue (all windows strong owner) must return null.
        val monologue = VoiceSplitter.rescueCollapsedOwnerCall(
            turns = collapsed,
            scoreOwnerWindow = { _, _ -> 0.78f },
        )
        assertNull("True 1-speaker monologue should NOT be split", monologue)
    }
}

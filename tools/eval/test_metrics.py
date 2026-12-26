#!/usr/bin/env python3
"""Unit tests for Recall Stage 1+2 objective metrics engine (pure Python stdlib)."""

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.metrics import (  # noqa: E402
    GroundTruthItem,
    RefTurn,
    aggregate_report,
    compute_cpwer_and_mapping,
    compute_tail_recall,
    compute_timestamp_free_wder,
    format_scoreboard,
    normalize_text,
    parse_truth_yaml,
    score_item,
)


class MetricsTest(unittest.TestCase):
    def test_hebrew_normalization(self):
        # Strips niqqud, punctuation, maqaf, normalizes spacing
        self.assertEqual(
            normalize_text("שָׁלוֹם, דָּנִי! בְּסֵדֶר־גָּמוּר?"),
            "שלום דני בסדר גמור",
        )
        self.assertEqual(normalize_text("API-של Zoom."), "api של zoom")

    def test_cpwer_and_wder_detect_cross_speaker_word_bleed(self):
        # Perfect ASR words, but 2 words ("מה נשמע") bled from Other into Me!
        truth = GroundTruthItem(
            id="bleed_case",
            audio_file="audio.wav",
            expected_speakers=2,
            turns=[
                RefTurn("Me", "שלום דני"),
                RefTurn("Other", "היי מה נשמע הכל בסדר"),
                RefTurn("Me", "מצוין תודה רבה"),
            ],
        )
        pred = {
            "id": "bleed_case",
            "durationMs": 8000,
            "elapsedMs": 4000,
            "rtf": 0.5,
            "pssKb": 120000,
            "speakerCount": 2,
            "fullText": "שלום דני היי מה נשמע הכל בסדר מצוין תודה רבה",
            "segments": [
                {"text": "שלום דני היי מה נשמע", "startMs": 0, "endMs": 4000, "speaker": 0},
                {"text": "הכל בסדר", "startMs": 4000, "endMs": 6000, "speaker": 1},
                {"text": "מצוין תודה רבה", "startMs": 6000, "endMs": 8000, "speaker": 0},
            ],
        }
        sc = score_item(truth, pred)
        # WER is 0% (every single word was transcribed accurately!)
        self.assertAlmostEqual(sc["wer"], 0.0, places=4)
        # WDER must catch the 3 bled words ("היי מה נשמע") out of 10 words = 30%!
        self.assertAlmostEqual(sc["wder"], 0.3, places=4)
        # cpWER & delta_cpwer must be strictly > 0!
        self.assertGreater(sc["cpwer"], 0.5)
        self.assertAlmostEqual(sc["delta_cpwer"], sc["cpwer"], places=4)
        self.assertAlmostEqual(sc["tail_recall"], 1.0, places=4)

    def test_tail_recall_catches_truncated_ending(self):
        ref = ["שלום", "דני", "מתי", "ניפגש", "מחר", "בבוקר", "תודה", "רבה", "ביי"]
        hyp_full = ref[:]
        hyp_cut = ref[:-3]  # dropped "תודה רבה ביי"
        self.assertAlmostEqual(compute_tail_recall(ref, hyp_full), 1.0, places=4)
        self.assertAlmostEqual(compute_tail_recall(ref, hyp_cut), 0.0, places=4)

    def test_parse_truth_yaml_and_scoreboard(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "call_01"
            d.mkdir()
            (d / "audio.m4a").write_bytes(b"fake")
            (d / "truth.yaml").write_text(
                """
id: call_01
language: he
expected_speakers: 2
owner_speaker: Me
notes: "rapid opening"
transcript: |
  [Me]: שלום?
  [Other]: היי מה קורה?
  [Me]: הכל טוב תודה
""".strip()
                + "\n",
                encoding="utf-8",
            )
            item = parse_truth_yaml(d / "truth.yaml")
            self.assertEqual(item.id, "call_01")
            self.assertEqual(item.audio_file, "audio.m4a")
            self.assertEqual(item.expected_speakers, 2)
            self.assertEqual(item.owner_speaker, "Me")
            self.assertEqual(len(item.turns), 3)

            pred = {
                "id": "call_01",
                "durationMs": 5000,
                "elapsedMs": 2500,
                "rtf": 0.5,
                "pssKb": 95000,
                "speakerCount": 2,
                "ownerSpeaker": 0,
                "fullText": "שלום? היי מה קורה? הכל טוב תודה",
                "segments": [
                    {"text": "שלום?", "startMs": 0, "endMs": 1000, "speaker": 0},
                    {"text": "היי מה קורה?", "startMs": 1200, "endMs": 3000, "speaker": 1},
                    {"text": "הכל טוב תודה", "startMs": 3200, "endMs": 5000, "speaker": 0},
                ],
            }
            sc = score_item(item, pred)
            self.assertAlmostEqual(sc["wer"], 0.0, places=4)
            self.assertAlmostEqual(sc["cpwer"], 0.0, places=4)
            self.assertAlmostEqual(sc["wder"], 0.0, places=4)
            self.assertTrue(sc["owner_correct"])

            rep = aggregate_report([sc], meta={"sttModel": "ivrit", "diarModel": "pyannote"})
            board = format_scoreboard(rep)
            self.assertIn("cpWER (headline!)", board)
            self.assertIn("call_01", board)


if __name__ == "__main__":
    unittest.main()

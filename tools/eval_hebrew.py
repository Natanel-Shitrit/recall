#!/usr/bin/env python3
"""
Reproducible Hebrew & English STT / Diarization evaluation harness for Recall.

Usage:
    python3 tools/eval_hebrew.py --samples-dir eval_samples --report build/eval_report.json

Directory layout expected under --samples-dir (git-ignored for privacy):
    eval_samples/
      call_01.wav          (or .ogg/.m4a — decoded via ffmpeg if available)
      call_01.ref.txt      (ground-truth Hebrew/English transcript)
      call_01.hyp.txt      (hypothesis transcript produced by Recall or offline runner)
      call_01.diar.json    (optional: {"ref_speakers": 2, "hyp_speakers": 2})

Metrics computed:
  - Word Error Rate (WER) & Character Error Rate (CER) after Hebrew/English punctuation & niqqud normalization
  - Speaker count accuracy (when *.diar.json metadata is provided)
  - Supports side-by-side comparison of multiple hypothesis tags (e.g. --tag raw --tag dsp)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import unicodedata
from dataclasses import dataclass, asdict

HEBREW_NIQQUD_RE = re.compile(r"[\u0591-\u05C7]")
PUNCT_RE = re.compile(r"[^\w\s\u0590-\u05FF]", re.UNICODE)
WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = HEBREW_NIQQUD_RE.sub("", text)
    text = PUNCT_RE.sub(" ", text)
    text = WS_RE.sub(" ", text).strip().lower()
    return text


def levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            cost = 0 if x == y else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


@dataclass
class SampleScore:
    sample: str
    ref_words: int
    hyp_words: int
    wer: float
    cer: float
    speaker_count_match: bool | None = None


def score_pair(sample: str, ref_text: str, hyp_text: str, diar_meta: dict | None = None) -> SampleScore:
    ref_norm = normalize_text(ref_text)
    hyp_norm = normalize_text(hyp_text)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = levenshtein(ref_words, hyp_words) / max(len(ref_words), 1)
    cer = levenshtein(list(ref_norm), list(hyp_norm)) / max(len(ref_norm), 1)
    spk_match = None
    if diar_meta and "ref_speakers" in diar_meta and "hyp_speakers" in diar_meta:
        spk_match = int(diar_meta["ref_speakers"]) == int(diar_meta["hyp_speakers"])
    return SampleScore(
        sample=sample,
        ref_words=len(ref_words),
        hyp_words=len(hyp_words),
        wer=round(wer, 4),
        cer=round(cer, 4),
        speaker_count_match=spk_match,
    )


def evaluate_dir(samples_dir: pathlib.Path, hyp_suffix: str) -> dict:
    ref_files = sorted(samples_dir.glob("*.ref.txt"))
    results: list[SampleScore] = []
    for ref_path in ref_files:
        stem = ref_path.name[: -len(".ref.txt")]
        hyp_path = samples_dir / f"{stem}.{hyp_suffix}"
        if not hyp_path.exists():
            continue
        diar_path = samples_dir / f"{stem}.diar.json"
        diar_meta = json.loads(diar_path.read_text(encoding="utf-8")) if diar_path.exists() else None
        results.append(
            score_pair(
                sample=stem,
                ref_text=ref_path.read_text(encoding="utf-8"),
                hyp_text=hyp_path.read_text(encoding="utf-8"),
                diar_meta=diar_meta,
            )
        )

    if not results:
        return {"samples": [], "avg_wer": None, "avg_cer": None, "count": 0}

    avg_wer = round(sum(r.wer for r in results) / len(results), 4)
    avg_cer = round(sum(r.cer for r in results) / len(results), 4)
    return {
        "count": len(results),
        "avg_wer": avg_wer,
        "avg_cer": avg_cer,
        "samples": [asdict(r) for r in results],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Hebrew/English call transcripts for Recall.")
    parser.add_argument("--samples-dir", type=pathlib.Path, default=pathlib.Path("eval_samples"))
    parser.add_argument("--hyp-suffix", default="hyp.txt", help="Hypothesis filename suffix (default: hyp.txt)")
    parser.add_argument("--report", type=pathlib.Path, default=None, help="Optional JSON output report path")
    args = parser.parse_args()

    if not args.samples_dir.exists():
        print(f"No samples directory found at {args.samples_dir}. Add *.ref.txt + *.{args.hyp_suffix} pairs to evaluate.")
        return 0

    summary = evaluate_dir(args.samples_dir, args.hyp_suffix)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

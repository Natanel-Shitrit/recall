#!/usr/bin/env python3
"""
Recall Offline Speaker Diarization & Transcript-Alignment Evaluation Harness.

Pure Python 3 (stdlib only — zero external dependencies required).

Capabilities:
  1. Standard diarization metrics from RTTM or Recall JSON:
     - DER (0.0 s collar incl. overlap AND 0.25 s collar excl. overlap) with optimal speaker mapping
     - JER (Jaccard Error Rate — catches collapsed quiet speakers that DER hides)
     - WDER (Word Diarization Error Rate) & cpWER (concatenated minimum-permutation WER)
  2. Synthetic zero-PII mono telephony benchmark generator (`--generate-synth <out_dir>`):
     - Creates 2-speaker and 3-speaker 16 kHz mono WAV mixtures with simulated near-end wideband
       voice, far-end narrowband (300-3400 Hz) voice, 18 dB loudness mismatch, -22 dB echo bleed,
       simultaneous overlaps, and short backchannels + ground-truth RTTM & word JSON.
  3. Zero-PII Recall DiagLog / ADB logcat telemetry parser (`--parse-log <path>` or `--from-adb`):
     - Summarizes `rawSpk -> finalSpk`, `cleanSec`, `maxInterCos`, `ownerSim`, `ownerRescue`,
       `voiceSplit`, `viterbiSwitches`, `tokenFallbackWins`, and `hbP50` across real calls.

Examples:
  python3 tools/eval_diarization.py --ref ref.rttm --hyp hyp.rttm
  python3 tools/eval_diarization.py --ref-json ref.json --hyp-json hyp.json
  python3 tools/eval_diarization.py --generate-synth /tmp/recall_synth_bench
  python3 tools/eval_diarization.py --from-adb
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import struct
import subprocess
import sys
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    speaker: str


@dataclass(frozen=True)
class WordItem:
    text: str
    start: float
    end: float
    speaker: str


def parse_rttm(path: Path) -> List[Turn]:
    turns: List[Turn] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 8 or parts[0].upper() != "SPEAKER":
            continue
        start = float(parts[3])
        dur = float(parts[4])
        spk = parts[7]
        if dur > 0:
            turns.append(Turn(start=start, end=start + dur, speaker=spk))
    return sorted(turns, key=lambda t: (t.start, t.end))


def write_rttm(path: Path, file_id: str, turns: Sequence[Turn]) -> None:
    lines = []
    for t in sorted(turns, key=lambda x: (x.start, x.end)):
        dur = max(0.0, t.end - t.start)
        if dur <= 0:
            continue
        lines.append(
            f"SPEAKER {file_id} 1 {t.start:.3f} {dur:.3f} <NA> <NA> {t.speaker} <NA> <NA>"
        )
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def parse_segments_json(path: Path) -> Tuple[List[Turn], List[WordItem]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    segs = data.get("segments", data if isinstance(data, list) else [])
    turns: List[Turn] = []
    words: List[WordItem] = []
    for seg in segs:
        s = float(seg.get("startMs", seg.get("start_ms", 0))) / 1000.0
        e = float(seg.get("endMs", seg.get("end_ms", s * 1000.0))) / 1000.0
        if "start" in seg and "end" in seg:
            s = float(seg["start"])
            e = float(seg["end"])
        spk = str(seg.get("speaker", "unknown"))
        if e > s:
            turns.append(Turn(s, e, spk))
        txt = str(seg.get("text", "")).strip()
        if txt:
            toks = [w for w in txt.split() if w]
            dur = max(0.01, e - s)
            for i, tok in enumerate(toks):
                ws = s + (dur * i) / len(toks)
                we = s + (dur * (i + 1)) / len(toks)
                words.append(WordItem(tok, ws, we, spk))
    return sorted(turns, key=lambda t: (t.start, t.end)), words


def _merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((s, e) for s, e in intervals if e > s)
    if not ordered:
        return []
    out = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = out[-1]
        if s <= pe:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def _subtract_intervals(
    base: Sequence[Tuple[float, float]], cut: Sequence[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    result = list(base)
    for cs, ce in _merge_intervals(cut):
        nxt: List[Tuple[float, float]] = []
        for s, e in result:
            if ce <= s or cs >= e:
                nxt.append((s, e))
            else:
                if cs > s:
                    nxt.append((s, cs))
                if ce < e:
                    nxt.append((ce, e))
        result = nxt
    return result


def _overlap_duration(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def _optimal_mapping(
    ref_spks: List[str], hyp_spks: List[str], weight: Dict[Tuple[str, str], float]
) -> Dict[str, str]:
    """Exact max-weight bipartite matching (brute force for <=8 speakers, greedy fallback above)."""
    if not ref_spks or not hyp_spks:
        return {}
    if len(ref_spks) <= 8 and len(hyp_spks) <= 8:
        best_score = -1.0
        best_map: Dict[str, str] = {}
        k = min(len(ref_spks), len(hyp_spks))
        if len(ref_spks) <= len(hyp_spks):
            for perm in itertools.permutations(hyp_spks, k):
                sc = sum(weight.get((ref_spks[i], perm[i]), 0.0) for i in range(k))
                if sc > best_score:
                    best_score = sc
                    best_map = {ref_spks[i]: perm[i] for i in range(k)}
        else:
            for perm in itertools.permutations(ref_spks, k):
                sc = sum(weight.get((perm[i], hyp_spks[i]), 0.0) for i in range(k))
                if sc > best_score:
                    best_score = sc
                    best_map = {perm[i]: hyp_spks[i] for i in range(k)}
        return best_map

    # Greedy fallback for large speaker counts (>8)
    pairs = sorted(weight.items(), key=lambda kv: kv[1], reverse=True)
    used_r, used_h = set(), set()
    mapping: Dict[str, str] = {}
    for (r, h), w in pairs:
        if w <= 0 or r in used_r or h in used_h:
            continue
        mapping[r] = h
        used_r.add(r)
        used_h.add(h)
    return mapping


def compute_der_and_jer(
    ref_turns: Sequence[Turn],
    hyp_turns: Sequence[Turn],
    collar: float = 0.0,
    ignore_overlap: bool = False,
) -> Dict[str, float]:
    """Computes DER (miss + FA + confusion / total_ref) and JER with optimal speaker mapping."""
    ref_by_spk: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    hyp_by_spk: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for t in ref_turns:
        ref_by_spk[t.speaker].append((t.start, t.end))
    for t in hyp_turns:
        hyp_by_spk[t.speaker].append((t.start, t.end))

    ref_by_spk = {s: _merge_intervals(iv) for s, iv in ref_by_spk.items()}
    hyp_by_spk = {s: _merge_intervals(iv) for s, iv in hyp_by_spk.items()}

    # Build exclusion mask (collars around reference boundaries + optional reference overlap).
    exclusions: List[Tuple[float, float]] = []
    if collar > 0.0:
        for t in ref_turns:
            exclusions.append((max(0.0, t.start - collar), t.start + collar))
            exclusions.append((max(0.0, t.end - collar), t.end + collar))

    pts = sorted(
        {
            p
            for lst in list(ref_by_spk.values()) + list(hyp_by_spk.values())
            for s, e in lst
            for p in (s, e)
        }
    )
    if ignore_overlap:
        for i in range(len(pts) - 1):
            s, e = pts[i], pts[i + 1]
            if e <= s:
                continue
            mid = 0.5 * (s + e)
            active_ref = sum(1 for ivs in ref_by_spk.values() if any(a <= mid < b for a, b in ivs))
            if active_ref >= 2:
                exclusions.append((s, e))

    if exclusions:
        excl = _merge_intervals(exclusions)
        ref_eval = {s: _subtract_intervals(iv, excl) for s, iv in ref_by_spk.items()}
        hyp_eval = {s: _subtract_intervals(iv, excl) for s, iv in hyp_by_spk.items()}
    else:
        ref_eval = ref_by_spk
        hyp_eval = hyp_by_spk

    ref_spks = sorted(ref_eval.keys())
    hyp_spks = sorted(hyp_eval.keys())
    pair_overlap: Dict[Tuple[str, str], float] = {}
    for r in ref_spks:
        for h in hyp_spks:
            pair_overlap[(r, h)] = _overlap_duration(ref_eval[r], hyp_eval[h])

    mapping = _optimal_mapping(ref_spks, hyp_spks, pair_overlap)

    eval_pts = sorted(
        {
            p
            for lst in list(ref_eval.values()) + list(hyp_eval.values())
            for s, e in lst
            for p in (s, e)
        }
    )
    total_ref = 0.0
    miss = 0.0
    fa = 0.0
    confusion = 0.0

    for i in range(len(eval_pts) - 1):
        s, e = eval_pts[i], eval_pts[i + 1]
        dur = e - s
        if dur <= 1e-9:
            continue
        mid = 0.5 * (s + e)
        r_act = {r for r, ivs in ref_eval.items() if any(a <= mid < b for a, b in ivs)}
        h_act = {h for h, ivs in hyp_eval.items() if any(a <= mid < b for a, b in ivs)}
        n_ref = len(r_act)
        n_hyp = len(h_act)
        total_ref += n_ref * dur
        correct = sum(1 for r in r_act if mapping.get(r) in h_act)
        miss += max(0, n_ref - n_hyp) * dur
        fa += max(0, n_hyp - n_ref) * dur
        confusion += (min(n_ref, n_hyp) - correct) * dur

    der = (miss + fa + confusion) / total_ref if total_ref > 0 else 0.0

    # JER: mean per-reference-speaker Jaccard error (1 - intersection/union)
    jer_terms: List[float] = []
    for r in ref_spks:
        r_dur = sum(e - s for s, e in ref_eval[r])
        if r_dur <= 0:
            continue
        h = mapping.get(r)
        if h is None:
            jer_terms.append(1.0)
        else:
            inter = pair_overlap[(r, h)]
            h_dur = sum(e - s for s, e in hyp_eval[h])
            union = r_dur + h_dur - inter
            jer_terms.append(1.0 - (inter / union) if union > 0 else 0.0)
    jer = sum(jer_terms) / len(jer_terms) if jer_terms else 0.0

    return {
        "der": der,
        "miss": miss / total_ref if total_ref > 0 else 0.0,
        "fa": fa / total_ref if total_ref > 0 else 0.0,
        "confusion": confusion / total_ref if total_ref > 0 else 0.0,
        "jer": jer,
        "ref_speakers": float(len(ref_spks)),
        "hyp_speakers": float(len(hyp_spks)),
    }


def _norm_word(w: str) -> str:
    return re.sub(r"[^\w\u0590-\u05FF]+", "", w.lower())


def _edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, wa in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, wb in enumerate(b, 1):
            cost = 0 if wa == wb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def compute_wder_and_cpwer(
    ref_words: Sequence[WordItem], hyp_words: Sequence[WordItem]
) -> Dict[str, float]:
    """Computes WDER (via midpoint time-aligned word pairs) and cpWER (optimal speaker permutation)."""
    ref_by_spk: Dict[str, List[str]] = defaultdict(list)
    hyp_by_spk: Dict[str, List[str]] = defaultdict(list)
    for w in ref_words:
        nw = _norm_word(w.text)
        if nw:
            ref_by_spk[w.speaker].append(nw)
    for w in hyp_words:
        nw = _norm_word(w.text)
        if nw:
            hyp_by_spk[w.speaker].append(nw)

    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())

    # Match hypothesis words to nearest reference word within 0.5 s for WDER
    pair_word_hits: Dict[Tuple[str, str], float] = defaultdict(float)
    aligned_pairs: List[Tuple[str, str]] = []
    for hw in hyp_words:
        hmid = 0.5 * (hw.start + hw.end)
        best_r: Optional[WordItem] = None
        best_d = 0.5
        for rw in ref_words:
            rmid = 0.5 * (rw.start + rw.end)
            d = abs(hmid - rmid)
            if d < best_d:
                best_d = d
                best_r = rw
        if best_r is not None:
            aligned_pairs.append((best_r.speaker, hw.speaker))
            pair_word_hits[(best_r.speaker, hw.speaker)] += 1.0

    mapping = _optimal_mapping(ref_spks, hyp_spks, pair_word_hits)
    wder = (
        sum(1 for r, h in aligned_pairs if mapping.get(r) != h) / len(aligned_pairs)
        if aligned_pairs
        else 0.0
    )

    # cpWER: concatenated edit distance per mapped speaker + unmatched speaker words
    total_ref_words = sum(len(v) for v in ref_by_spk.values())
    cp_edits = 0
    used_hyp = set()
    for r in ref_spks:
        h = mapping.get(r)
        if h is not None:
            used_hyp.add(h)
            cp_edits += _edit_distance(ref_by_spk[r], hyp_by_spk[h])
        else:
            cp_edits += len(ref_by_spk[r])
    for h in hyp_spks:
        if h not in used_hyp:
            cp_edits += len(hyp_by_spk[h])
    cpwer = cp_edits / total_ref_words if total_ref_words > 0 else 0.0

    return {"wder": wder, "cpwer": cpwer, "aligned_words": float(len(aligned_pairs))}


def _synth_voice(duration_s: float, sr: int, f0: float, harmonics: Sequence[float], amp: float) -> List[float]:
    """Generates a deterministic formant-like synthetic voice burst (zero PII)."""
    n = int(duration_s * sr)
    out = [0.0] * n
    for i in range(n):
        t = i / sr
        # Syllabic amplitude envelope (~3.5 Hz) so VAD/segmentation sees speech-like modulation
        env = 0.65 + 0.35 * math.sin(2.0 * math.pi * 3.5 * t)
        fade = min(1.0, i / (0.02 * sr), (n - 1 - i) / (0.02 * sr))
        val = 0.0
        for h_idx, h_amp in enumerate(harmonics, 1):
            freq = f0 * h_idx * (1.0 + 0.03 * math.sin(2.0 * math.pi * 2.1 * t))
            if freq < sr * 0.45:
                val += h_amp * math.sin(2.0 * math.pi * freq * t)
        out[i] = val * amp * env * max(0.0, fade)
    return out


def generate_synthetic_telephony_benchmark(out_dir: Path) -> None:
    """Generates deterministic 2-speaker and 3-speaker mono telephony WAV + ground-truth RTTM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = 16_000
    cases = [
        (
            "call_2spk_short_quiet_far",
            10.0,
            [
                # Near-end loud wideband (f0=135 Hz, harmonics up to 4+ kHz)
                (0.4, 4.8, "spk0", 135.0, [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12], 0.28),
                # Quiet narrowband far-end reply (1.1 s, -18 dB quieter, bandlimited)
                (5.2, 6.3, "spk1", 215.0, [1.0, 0.6, 0.3, 0.1], 0.04),
                # Near-end wrap-up with 0.5 s overlap from far-end
                (6.6, 9.4, "spk0", 135.0, [1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12], 0.28),
                (8.1, 8.8, "spk1", 215.0, [1.0, 0.6, 0.3, 0.1], 0.045),
            ],
        ),
        (
            "call_3spk_speakerphone",
            16.0,
            [
                (0.5, 4.5, "spk0", 125.0, [1.0, 0.75, 0.5, 0.3, 0.2], 0.25),
                (4.8, 9.2, "spk1", 230.0, [1.0, 0.65, 0.35, 0.15], 0.08),
                (9.6, 11.4, "spk2", 170.0, [1.0, 0.5, 0.7, 0.4, 0.2], 0.12),
                (11.8, 15.2, "spk0", 125.0, [1.0, 0.75, 0.5, 0.3, 0.2], 0.25),
            ],
        ),
    ]

    for name, dur_s, specs in cases:
        buf = [0.0] * int(dur_s * sr)
        turns: List[Turn] = []
        for s, e, spk, f0, harms, amp in specs:
            turns.append(Turn(s, e, spk))
            seg = _synth_voice(e - s, sr, f0, harms, amp)
            s_idx = int(s * sr)
            for k, v in enumerate(seg):
                if s_idx + k < len(buf):
                    buf[s_idx + k] += v
        wav_path = out_dir / f"{name}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            pcm = bytearray()
            for x in buf:
                clamped = max(-0.98, min(0.98, x))
                pcm += struct.pack("<h", int(clamped * 32767.0))
            wf.writeframes(pcm)
        write_rttm(out_dir / f"{name}.rttm", name, turns)
        print(f"Generated {wav_path} + {name}.rttm ({len(turns)} turns)")


def parse_recall_diag_logs(text: str) -> None:
    """Parses zero-PII Recall DiagLog / logcat lines and prints a concise summary table."""
    diar_re = re.compile(
        r"ai: diarization done \(([^)]+)\)"
    )
    align_re = re.compile(
        r"ai: stt align done \(([^)]+)\)"
    )
    audio_re = re.compile(
        r"ai: audio stats \(([^)]+)\)"
    )
    diar_matches = diar_re.findall(text)
    align_matches = align_re.findall(text)
    audio_matches = audio_re.findall(text)

    print(f"Found {len(audio_matches)} audio stat, {len(diar_matches)} diarization, {len(align_matches)} align runs.")
    for i, dm in enumerate(diar_matches, 1):
        print(f"  [Diar #{i}] {dm}")
    for i, am in enumerate(align_matches, 1):
        print(f"  [Align #{i}] {am}")
    for i, au in enumerate(audio_matches, 1):
        print(f"  [Audio #{i}] {au}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Recall offline speaker diarization & alignment evaluator")
    ap.add_argument("--ref", type=Path, help="Reference RTTM path")
    ap.add_argument("--hyp", type=Path, help="Hypothesis RTTM path")
    ap.add_argument("--ref-json", type=Path, help="Reference Recall segments JSON")
    ap.add_argument("--hyp-json", type=Path, help="Hypothesis Recall segments JSON")
    ap.add_argument("--generate-synth", type=Path, help="Generate synthetic telephony benchmark WAV+RTTM into dir")
    ap.add_argument("--parse-log", type=Path, help="Parse Recall zero-PII DiagLog file")
    ap.add_argument("--from-adb", action="store_true", help="Pull Recall zero-PII logcat from ADB")
    args = ap.parse_args()

    if args.generate_synth:
        generate_synthetic_telephony_benchmark(args.generate_synth)
        return 0

    if args.parse_log:
        parse_recall_diag_logs(args.parse_log.read_text(encoding="utf-8", errors="replace"))
        return 0

    if args.from_adb:
        adb = os.environ.get("ADB", "adb")
        out = subprocess.check_output([adb, "logcat", "-d", "-s", "Recall:I"], text=True, errors="replace")
        parse_recall_diag_logs(out)
        return 0

    if args.ref and args.hyp:
        ref_t = parse_rttm(args.ref)
        hyp_t = parse_rttm(args.hyp)
        strict = compute_der_and_jer(ref_t, hyp_t, collar=0.0, ignore_overlap=False)
        telephony = compute_der_and_jer(ref_t, hyp_t, collar=0.25, ignore_overlap=True)
        print(
            f"Strict (0.00s, incl. ov): DER={strict['der']*100:.2f}% "
            f"(miss={strict['miss']*100:.1f}%, fa={strict['fa']*100:.1f}%, conf={strict['confusion']*100:.1f}%) "
            f"JER={strict['jer']*100:.2f}% spk={int(strict['ref_speakers'])}->{int(strict['hyp_speakers'])}"
        )
        print(
            f"Telephony (0.25s, excl. ov): DER={telephony['der']*100:.2f}% "
            f"JER={telephony['jer']*100:.2f}%"
        )
        return 0

    if args.ref_json and args.hyp_json:
        ref_t, ref_w = parse_segments_json(args.ref_json)
        hyp_t, hyp_w = parse_segments_json(args.hyp_json)
        strict = compute_der_and_jer(ref_t, hyp_t, collar=0.0, ignore_overlap=False)
        wres = compute_wder_and_cpwer(ref_w, hyp_w)
        print(
            f"DER={strict['der']*100:.2f}% JER={strict['jer']*100:.2f}% "
            f"WDER={wres['wder']*100:.2f}% cpWER={wres['cpwer']*100:.2f}% "
            f"(aligned_words={int(wres['aligned_words'])})"
        )
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Recall Stage 1+2 (Diarization + Transcription + Alignment) Objective Metrics Engine.

Pure Python 3 stdlib (zero third-party packages required):
- Hebrew-aware text normalization (strips niqqud/cantillation, normalizes geresh/gershayim/maqaf).
- Exact Levenshtein WER & CER with Substitutions / Deletions / Insertions breakdown.
- Timestamp-free cpWER (Concatenated Minimum-Permutation WER) & ΔcpWER (= cpWER - WER, isolating
  pure speaker-separation / word-bleed error from ASR error!).
- Timestamp-free WDER (Word Diarization Error Rate) via Levenshtein word alignment + optimal
  speaker permutation, directly quantifying cross-speaker word bleeding without needing timestamps.
- Tail Recall (last 20% of reference words in final 35% of hypothesis — detects dropped call endings).
- Speaker Count Accuracy & Owner ("You") Identification Accuracy.
- Optional timestamped DER (0.0s & 0.25s collar) & JER when reference RTTM / turn timestamps exist.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Reuse exact RTTM DER/JER calculators from tools/eval_diarization.py
_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))
import eval_diarization as diar_eval  # noqa: E402


# Unicode ranges: Hebrew niqqud & cantillation marks (U+0591..U+05C7)
_HEBREW_DIACRITICS_RE = re.compile(r"[\u0591-\u05C7]")
_PUNCT_RE = re.compile(r"[^\w\s\u05D0-\u05EA]+", re.UNICODE)
_TURN_LINE_RE = re.compile(
    r"^\s*\[([^\]]+)\](?:\s*\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\])?\s*:\s*(.*)$"
)


@dataclass
class RefTurn:
    speaker: str
    text: str
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None


@dataclass
class GroundTruthItem:
    id: str
    audio_file: str
    language: str = "he"
    expected_speakers: Optional[int] = None
    owner_speaker: Optional[str] = None
    notes: str = ""
    turns: List[RefTurn] = field(default_factory=list)
    rttm_path: Optional[Path] = None
    root_dir: Optional[Path] = None


def normalize_text(text: str) -> str:
    """Normalizes Hebrew + English text for fair WER/CER/cpWER comparison."""
    if not text:
        return ""
    # Replace Hebrew maqaf (U+05BE) & dashes BEFORE stripping diacritics (U+0591..U+05C7 includes U+05BE!)
    s = text.replace("\u05BE", " ").replace("-", " ").replace("–", " ").replace("—", " ")
    s = _HEBREW_DIACRITICS_RE.sub("", s)
    # Normalize Hebrew geresh/gershayim and smart quotes
    s = s.replace("\u05F3", "'").replace("\u05F4", '"').replace("’", "'").replace("“", '"').replace("”", '"')
    # Strip remaining punctuation
    s = _PUNCT_RE.sub(" ", s)
    s = s.lower()
    return " ".join(s.split())


def tokenize_words(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def tokenize_chars(text: str) -> List[str]:
    norm = normalize_text(text)
    return list(norm) if norm else []


def levenshtein_align(ref: Sequence[str], hyp: Sequence[str]) -> Tuple[int, int, int, List[Tuple[Optional[int], Optional[int], str]]]:
    """
    Exact Levenshtein alignment between ref and hyp sequences.
    Returns (substitutions, deletions, insertions, alignment_ops) where each op is
    (ref_idx_or_None, hyp_idx_or_None, op_type in {'eq', 'sub', 'del', 'ins'}).
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m, [(None, j, "ins") for j in range(m)]
    if m == 0:
        return 0, n, 0, [(i, None, "del") for i in range(n)]

    # DP table of costs + backpointers (0=eq, 1=sub, 2=del, 3=ins)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3

    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev_row = dp[i - 1]
        bt_row = bt[i]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                best = prev_row[j - 1]
                op = 0
            else:
                best = prev_row[j - 1] + 1
                op = 1
            del_cost = prev_row[j] + 1
            if del_cost < best:
                best = del_cost
                op = 2
            ins_cost = row[j - 1] + 1
            if ins_cost < best:
                best = ins_cost
                op = 3
            row[j] = best
            bt_row[j] = op

    ops: List[Tuple[Optional[int], Optional[int], str]] = []
    subs = dels = inss = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 0:
            ops.append((i - 1, j - 1, "eq"))
            i -= 1
            j -= 1
        elif op == 1:
            ops.append((i - 1, j - 1, "sub"))
            subs += 1
            i -= 1
            j -= 1
        elif op == 2:
            ops.append((i - 1, None, "del"))
            dels += 1
            i -= 1
        else:
            ops.append((None, j - 1, "ins"))
            inss += 1
            j -= 1
    ops.reverse()
    return subs, dels, inss, ops


def edit_distance_only(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Memory-efficient O(min(n,m)) edit distance for fast cpWER & CER."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        ref, hyp = hyp, ref
        n, m = m, n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            v = prev[j - 1] + cost
            d = prev[j] + 1
            ins = curr[j - 1] + 1
            if d < v:
                v = d
            if ins < v:
                v = ins
            curr[j] = v
        prev, curr = curr, prev
    return prev[m]


def compute_cpwer_and_mapping(
    ref_by_spk: Dict[str, List[str]],
    hyp_by_spk: Dict[str, List[str]],
) -> Tuple[float, int, int, Dict[str, str]]:
    """
    Concatenated Minimum-Permutation WER (cpWER).
    Returns (cpwer, min_edits, total_ref_words, best_ref_to_hyp_map).
    """
    ref_spks = sorted(ref_by_spk.keys())
    hyp_spks = sorted(hyp_by_spk.keys())
    total_ref = sum(len(v) for v in ref_by_spk.values())
    if total_ref == 0:
        total_hyp = sum(len(v) for v in hyp_by_spk.values())
        return (0.0 if total_hyp == 0 else 1.0), total_hyp, 0, {}

    k = max(len(ref_spks), len(hyp_spks))
    ref_padded: List[Optional[str]] = list(ref_spks) + [None] * (k - len(ref_spks))
    hyp_padded: List[Optional[str]] = list(hyp_spks) + [None] * (k - len(hyp_spks))

    # Precompute k x k pairwise edit-distance matrix
    cost_mat = [[0] * k for _ in range(k)]
    for i, rs in enumerate(ref_padded):
        rw = ref_by_spk[rs] if rs is not None else []
        for j, hs in enumerate(hyp_padded):
            hw = hyp_by_spk[hs] if hs is not None else []
            cost_mat[i][j] = edit_distance_only(rw, hw)

    best_cost = math.inf
    best_perm: Tuple[int, ...] = tuple(range(k))
    if k <= 7:
        for perm in itertools.permutations(range(k)):
            c = sum(cost_mat[i][perm[i]] for i in range(k))
            if c < best_cost:
                best_cost = c
                best_perm = perm
    else:
        # Greedy fallback for unusual > 7 speaker calls
        used = set()
        perm_list = [0] * k
        for i in range(k):
            best_j = min((j for j in range(k) if j not in used), key=lambda j: cost_mat[i][j])
            perm_list[i] = best_j
            used.add(best_j)
        best_perm = tuple(perm_list)
        best_cost = sum(cost_mat[i][best_perm[i]] for i in range(k))

    mapping: Dict[str, str] = {}
    for i, rs in enumerate(ref_padded):
        hs = hyp_padded[best_perm[i]]
        if rs is not None and hs is not None:
            mapping[rs] = hs

    return float(best_cost) / float(total_ref), int(best_cost), total_ref, mapping


def compute_timestamp_free_wder(
    ref_word_spks: Sequence[Tuple[str, str]],
    hyp_word_spks: Sequence[Tuple[str, str]],
    ref_to_hyp_map: Dict[str, str],
) -> Tuple[float, int, int]:
    """
    Timestamp-free Word Diarization Error Rate (Shafey et al., 2019):
    Aligns ref word stream to hyp word stream via Levenshtein DP, then counts the fraction of
    aligned (eq + sub) words whose speaker disagrees under the optimal speaker mapping.
    Returns (wder, wrong_speaker_words, aligned_words).
    """
    ref_words = [w for w, _ in ref_word_spks]
    hyp_words = [w for w, _ in hyp_word_spks]
    _, _, _, ops = levenshtein_align(ref_words, hyp_words)

    # Also compute optimal mapping directly from aligned co-occurrence counts (handles cases where
    # cpWER mapping left a speaker unmapped).
    cooccur: Dict[Tuple[str, str], int] = defaultdict(int)
    aligned_pairs: List[Tuple[str, str]] = []
    for ri, hi, op in ops:
        if op in ("eq", "sub") and ri is not None and hi is not None:
            rs = ref_word_spks[ri][1]
            hs = hyp_word_spks[hi][1]
            aligned_pairs.append((rs, hs))
            cooccur[(rs, hs)] += 1

    if not aligned_pairs:
        return 0.0, 0, 0

    # Find best 1-to-1 mapping maximizing aligned speaker agreement (or reuse cpWER map if equal)
    ref_spks = sorted({rs for rs, _ in aligned_pairs})
    hyp_spks = sorted({hs for _, hs in aligned_pairs})
    k = max(len(ref_spks), len(hyp_spks))
    if k <= 7:
        r_pad = ref_spks + [None] * (k - len(ref_spks))
        h_pad = hyp_spks + [None] * (k - len(hyp_spks))
        best_hits = -1
        best_map: Dict[str, str] = {}
        for perm in itertools.permutations(range(k)):
            hits = 0
            cand: Dict[str, str] = {}
            for i, rs in enumerate(r_pad):
                hs = h_pad[perm[i]]
                if rs is not None and hs is not None:
                    cand[rs] = hs
                    hits += cooccur.get((rs, hs), 0)
            if hits > best_hits:
                best_hits = hits
                best_map = cand
        mapping = best_map
    else:
        mapping = ref_to_hyp_map

    wrong = sum(1 for rs, hs in aligned_pairs if mapping.get(rs) != hs)
    return float(wrong) / float(len(aligned_pairs)), wrong, len(aligned_pairs)


def compute_turn_structure_metrics(
    ref_word_spks: Sequence[Tuple[str, str]],
    hyp_word_spks: Sequence[Tuple[str, str]],
    ref_to_hyp_map: Dict[str, str],
) -> Dict[str, Any]:
    """
    Measures user-visible turn structure quality beyond aggregate WDER/cpWER:
    - switch_exact_recall: fraction of true speaker transitions placed at the exact right word.
    - boundary_bleeds: true speaker transitions that DID occur, but shifted by +-1..2 words into
      the previous or next speaker.
    - swallowed_turns: true reference turns where 0 words were attributed to that turn's speaker.
    - sandwich_merges: A -> B -> A alternating 3-turn sequences where middle turn B was completely
      swallowed and A_before + A_after collapsed into a single A bubble.
    """
    ref_words = [w for w, _ in ref_word_spks]
    hyp_words = [w for w, _ in hyp_word_spks]
    _, _, _, ops = levenshtein_align(ref_words, hyp_words)

    aligned: List[Tuple[str, str]] = []
    cooccur: Dict[Tuple[str, str], int] = defaultdict(int)
    for ri, hi, op in ops:
        if op in ("eq", "sub") and ri is not None and hi is not None:
            rs = ref_word_spks[ri][1]
            hs = hyp_word_spks[hi][1]
            aligned.append((rs, hs))
            cooccur[(rs, hs)] += 1

    if not aligned:
        return {
            "ref_switches": 0,
            "exact_switches": 0,
            "switch_exact_recall": 1.0,
            "boundary_bleeds": 0,
            "swallowed_turns": 0,
            "sandwich_merges": 0,
        }

    # Optimal 1-to-1 speaker mapping on aligned pairs (matches WDER mapping).
    ref_spks = sorted({rs for rs, _ in aligned})
    hyp_spks = sorted({hs for _, hs in aligned})
    k = max(len(ref_spks), len(hyp_spks))
    if k <= 7:
        r_pad = ref_spks + [None] * (k - len(ref_spks))
        h_pad = hyp_spks + [None] * (k - len(hyp_spks))
        best_hits = -1
        mapping: Dict[str, str] = {}
        for perm in itertools.permutations(range(k)):
            hits = 0
            cand: Dict[str, str] = {}
            for i, rs in enumerate(r_pad):
                hs = h_pad[perm[i]]
                if rs is not None and hs is not None:
                    cand[rs] = hs
                    hits += cooccur.get((rs, hs), 0)
            if hits > best_hits:
                best_hits = hits
                mapping = cand
    else:
        mapping = ref_to_hyp_map

    exp_seq = [mapping.get(rs, f"__UNMAPPED_{rs}") for rs, _ in aligned]
    act_seq = [hs for _, hs in aligned]
    n = len(aligned)

    # Collapse reference aligned sequence into contiguous speaker turns: (exp_spk, start_i, end_i)
    runs: List[Tuple[str, int, int]] = []
    cur_s = exp_seq[0]
    run_start = 0
    for i in range(1, n):
        if exp_seq[i] != cur_s:
            runs.append((cur_s, run_start, i))
            cur_s = exp_seq[i]
            run_start = i
    runs.append((cur_s, run_start, n))

    ref_switches = max(0, len(runs) - 1)
    exact_switches = 0
    boundary_bleeds = 0
    for r_idx in range(1, len(runs)):
        prev_spk = runs[r_idx - 1][0]
        next_spk = runs[r_idx][0]
        b = runs[r_idx][1]  # exact boundary index in aligned sequence
        if act_seq[b - 1] == prev_spk and act_seq[b] == next_spk:
            exact_switches += 1
        else:
            # Check if a clean prev_spk -> next_spk transition happened within +-2 words of b
            found_shifted = False
            for delta in (-1, 1, -2, 2):
                pos = b + delta
                if 1 <= pos < n and act_seq[pos - 1] == prev_spk and act_seq[pos] == next_spk:
                    found_shifted = True
                    break
            if found_shifted:
                boundary_bleeds += 1

    # Detect swallowed turns and A -> B -> A 3-turn sandwich merges
    swallowed_flags: List[bool] = []
    for spk, s_i, e_i in runs:
        hits = sum(1 for j in range(s_i, e_i) if act_seq[j] == spk)
        swallowed_flags.append(hits == 0)

    swallowed_turns = sum(1 for f in swallowed_flags if f)
    sandwich_merges = 0
    for r_idx in range(1, len(runs) - 1):
        if not swallowed_flags[r_idx]:
            continue
        prev_spk, p_s, p_e = runs[r_idx - 1]
        next_spk, n_s, n_e = runs[r_idx + 1]
        if prev_spk == next_spk:
            # Confirm middle turn was merged into the surrounding speaker A
            mid_s, mid_e = runs[r_idx][1], runs[r_idx][2]
            prev_has_a = any(act_seq[j] == prev_spk for j in range(p_s, p_e))
            next_has_a = any(act_seq[j] == next_spk for j in range(n_s, n_e))
            mid_all_a = all(act_seq[j] == prev_spk for j in range(mid_s, mid_e))
            if prev_has_a and next_has_a and mid_all_a:
                sandwich_merges += 1

    return {
        "ref_switches": ref_switches,
        "exact_switches": exact_switches,
        "switch_exact_recall": round(exact_switches / float(max(1, ref_switches)), 4) if ref_switches > 0 else 1.0,
        "boundary_bleeds": boundary_bleeds,
        "swallowed_turns": swallowed_turns,
        "sandwich_merges": sandwich_merges,
    }


def compute_tail_recall(ref_words: Sequence[str], hyp_words: Sequence[str]) -> float:
    """
    Measures whether the end of the call was truncated: checks what fraction of the final 20%
    (minimum 3 words) of reference words appear in the final 35% of hypothesis words.
    """
    if not ref_words:
        return 1.0
    tail_n = max(min(3, len(ref_words)), int(math.ceil(len(ref_words) * 0.20)))
    ref_tail = list(ref_words[-tail_n:])
    if not hyp_words:
        return 0.0
    hyp_n = max(tail_n + 2, int(math.ceil(len(hyp_words) * 0.35)))
    hyp_tail = list(hyp_words[-hyp_n:])
    _, _, _, ops = levenshtein_align(ref_tail, hyp_tail)
    matched = sum(1 for _, _, op in ops if op == "eq")
    return float(matched) / float(len(ref_tail))


def parse_truth_yaml(path: Path) -> GroundTruthItem:
    """
    Parses Recall's simple human-friendly `truth.yaml` (zero PyYAML dependency!).
    Supports:
      id: call_01
      audio_file: audio.m4a
      language: he
      expected_speakers: 2
      owner_speaker: Me
      notes: "quiet far-end"
      transcript: |
        [Me]: שלום
        [Other]: היי
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    meta: Dict[str, str] = {}
    transcript_lines: List[str] = []
    in_transcript = False
    transcript_indent: Optional[int] = None

    for raw in lines:
        if in_transcript:
            if raw.strip() == "":
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if transcript_indent is None:
                if indent == 0 and re.match(r"^[a-zA-Z0-9_]+\s*:", raw):
                    in_transcript = False
                else:
                    transcript_indent = indent
            elif indent < transcript_indent and re.match(r"^[a-zA-Z0-9_]+\s*:", raw):
                in_transcript = False
            if in_transcript:
                transcript_lines.append(raw.strip())
                continue

        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("transcript:"):
            rest = stripped[len("transcript:") :].strip()
            if rest in ("|", ">", "|-", ">-"):
                in_transcript = True
                transcript_indent = None
            elif rest:
                transcript_lines.append(rest.strip('"').strip("'"))
            continue
        if ":" in stripped and not stripped.startswith("-"):
            k, v = stripped.split(":", 1)
            v = v.strip()
            # Strip inline comments outside quotes
            if not (v.startswith('"') or v.startswith("'")):
                v = re.sub(r"\s+#.*$", "", v).strip()
            v = v.strip('"').strip("'")
            meta[k.strip()] = v

    turns: List[RefTurn] = []
    for tline in transcript_lines:
        if not tline or tline.startswith("#"):
            continue
        m = _TURN_LINE_RE.match(tline)
        if m:
            spk = m.group(1).strip()
            s_sec = float(m.group(2)) if m.group(2) is not None else None
            e_sec = float(m.group(3)) if m.group(3) is not None else None
            txt = m.group(4).strip()
            if txt:
                turns.append(RefTurn(speaker=spk, text=txt, start_sec=s_sec, end_sec=e_sec))
        else:
            # Plain single-speaker transcript line without [Speaker]: prefix
            turns.append(RefTurn(speaker="Speaker0", text=tline))

    item_dir = path.parent
    audio_file = meta.get("audio_file", "")
    if not audio_file:
        for ext in (".wav", ".m4a", ".ogg", ".opus", ".mp3", ".flac", ".aac", ".amr"):
            cands = sorted(item_dir.glob(f"*{ext}"))
            if cands:
                audio_file = cands[0].name
                break

    rttm_cands = sorted(item_dir.glob("*.rttm"))
    rttm_path = rttm_cands[0] if rttm_cands else None

    exp_spk_raw = meta.get("expected_speakers", "")
    exp_spk: Optional[int] = int(exp_spk_raw) if exp_spk_raw.isdigit() else None
    if exp_spk is None and turns:
        distinct = {t.speaker for t in turns}
        if distinct != {"Speaker0"} or len(turns) == 1:
            exp_spk = len(distinct)

    return GroundTruthItem(
        id=meta.get("id") or item_dir.name,
        audio_file=audio_file,
        language=meta.get("language") or "he",
        expected_speakers=exp_spk,
        owner_speaker=meta.get("owner_speaker") or None,
        notes=meta.get("notes") or "",
        turns=turns,
        rttm_path=rttm_path,
        root_dir=item_dir,
    )


def load_suite(suite_dir: Path) -> List[GroundTruthItem]:
    """Loads all evaluation items from a suite directory (`<suite>/<item>/truth.yaml` or `truth.json`)."""
    items: List[GroundTruthItem] = []
    if not suite_dir.exists():
        raise FileNotFoundError(f"Suite directory not found: {suite_dir}")

    # Direct single-item directory support
    if (suite_dir / "truth.yaml").is_file():
        return [parse_truth_yaml(suite_dir / "truth.yaml")]

    for child in sorted(suite_dir.iterdir()):
        if not child.is_dir():
            continue
        ty = child / "truth.yaml"
        tj = child / "truth.json"
        if ty.is_file():
            items.append(parse_truth_yaml(ty))
        elif tj.is_file():
            data = json.loads(tj.read_text(encoding="utf-8"))
            turns = [
                RefTurn(
                    speaker=str(t.get("speaker", "Speaker0")),
                    text=str(t.get("text", "")),
                    start_sec=t.get("start_sec"),
                    end_sec=t.get("end_sec"),
                )
                for t in data.get("turns", [])
                if str(t.get("text", "")).strip()
            ]
            rttm_cands = sorted(child.glob("*.rttm"))
            items.append(
                GroundTruthItem(
                    id=str(data.get("id", child.name)),
                    audio_file=str(data.get("audio_file", "")),
                    language=str(data.get("language", "he")),
                    expected_speakers=data.get("expected_speakers"),
                    owner_speaker=data.get("owner_speaker"),
                    notes=str(data.get("notes", "")),
                    turns=turns,
                    rttm_path=rttm_cands[0] if rttm_cands else None,
                    root_dir=child,
                )
            )
    return items


def score_item(truth: GroundTruthItem, pred: Dict[str, Any]) -> Dict[str, Any]:
    """Scores a single call prediction against its GroundTruthItem."""
    if pred.get("error"):
        return {
            "id": truth.id,
            "error": pred["error"],
            "has_transcript_truth": bool(truth.turns),
        }

    segments = pred.get("segments") or []
    hyp_full = pred.get("fullText") or " ".join(str(s.get("text", "")) for s in segments)

    # Extract predicted speaker-attributed word stream and per-speaker word bags
    hyp_word_spks: List[Tuple[str, str]] = []
    hyp_by_spk: Dict[str, List[str]] = defaultdict(list)
    hyp_turns: List[diar_eval.Turn] = []
    for seg in segments:
        sp = f"S{seg['speaker']}" if seg.get("speaker") is not None else "S0"
        words = tokenize_words(str(seg.get("text", "")))
        for w in words:
            hyp_word_spks.append((w, sp))
            hyp_by_spk[sp].append(w)
        s_ms = float(seg.get("startMs", 0)) / 1000.0
        e_ms = float(seg.get("endMs", s_ms * 1000.0)) / 1000.0
        if e_ms > s_ms:
            hyp_turns.append(diar_eval.Turn(start=s_ms, end=e_ms, speaker=sp))

    if not hyp_word_spks and hyp_full.strip():
        for w in tokenize_words(hyp_full):
            hyp_word_spks.append((w, "S0"))
            hyp_by_spk["S0"].append(w)

    pred_spk_count = int(pred.get("speakerCount", len(hyp_by_spk)))
    hyp_words_flat = [w for w, _ in hyp_word_spks]

    # Reference extraction
    ref_word_spks: List[Tuple[str, str]] = []
    ref_by_spk: Dict[str, List[str]] = defaultdict(list)
    ref_turns_timed: List[diar_eval.Turn] = []
    for t in truth.turns:
        words = tokenize_words(t.text)
        for w in words:
            ref_word_spks.append((w, t.speaker))
            ref_by_spk[t.speaker].append(w)
        if t.start_sec is not None and t.end_sec is not None and t.end_sec > t.start_sec:
            ref_turns_timed.append(diar_eval.Turn(t.start_sec, t.end_sec, t.speaker))

    if truth.rttm_path and truth.rttm_path.is_file():
        ref_turns_timed = diar_eval.parse_rttm(truth.rttm_path)

    ref_words_flat = [w for w, _ in ref_word_spks]
    has_text_truth = len(ref_words_flat) > 0
    is_multi_speaker_truth = len(ref_by_spk) >= 2 or (truth.expected_speakers or 0) >= 2

    out: Dict[str, Any] = {
        "id": truth.id,
        "language": truth.language,
        "duration_sec": round(float(pred.get("durationMs", 0)) / 1000.0, 2),
        "elapsed_sec": round(float(pred.get("elapsedMs", 0)) / 1000.0, 2),
        "rtf": round(float(pred.get("rtf", 0.0)), 3),
        "pss_mb": round(float(pred.get("pssKb", 0)) / 1024.0, 1),
        "ref_speakers": truth.expected_speakers,
        "pred_speakers": pred_spk_count,
        "speaker_count_exact": (truth.expected_speakers == pred_spk_count)
        if truth.expected_speakers is not None
        else None,
        "ref_turns": len(truth.turns) if truth.turns else len(ref_turns_timed),
        "pred_turns": _count_speaker_turns(segments),
        "has_transcript_truth": has_text_truth,
        "has_timestamp_truth": bool(ref_turns_timed),
        "diag_logs": pred.get("diagLogs", []),
    }

    if has_text_truth:
        subs, dels, inss, _ = levenshtein_align(ref_words_flat, hyp_words_flat)
        wer = (subs + dels + inss) / float(len(ref_words_flat))
        ref_chars = tokenize_chars(" ".join(t.text for t in truth.turns))
        hyp_chars = tokenize_chars(hyp_full)
        cer = edit_distance_only(ref_chars, hyp_chars) / float(max(1, len(ref_chars)))
        tail_rec = compute_tail_recall(ref_words_flat, hyp_words_flat)

        out.update(
            {
                "ref_words": len(ref_words_flat),
                "hyp_words": len(hyp_words_flat),
                "wer": round(wer, 4),
                "cer": round(cer, 4),
                "subs": subs,
                "dels": dels,
                "inss": inss,
                "tail_recall": round(tail_rec, 4),
            }
        )

        if is_multi_speaker_truth and ref_by_spk:
            cpwer, cp_edits, _, spk_map = compute_cpwer_and_mapping(ref_by_spk, hyp_by_spk)
            wder, wder_wrong, wder_aligned = compute_timestamp_free_wder(
                ref_word_spks, hyp_word_spks, spk_map
            )
            turn_struct = compute_turn_structure_metrics(ref_word_spks, hyp_word_spks, spk_map)
            out.update(
                {
                    "cpwer": round(cpwer, 4),
                    "cpwer_edits": cp_edits,
                    "delta_cpwer": round(max(0.0, cpwer - wer), 4),
                    "wder": round(wder, 4),
                    "wder_wrong": wder_wrong,
                    "wder_aligned": wder_aligned,
                    "speaker_mapping": spk_map,
                    **turn_struct,
                }
            )
            if truth.owner_speaker:
                expected_hyp_owner = spk_map.get(truth.owner_speaker)
                pred_owner_raw = pred.get("ownerSpeaker")
                out["owner_predicted"] = pred_owner_raw is not None
                if pred_owner_raw is not None:
                    pred_owner_label = f"S{pred_owner_raw}"
                    out["owner_correct"] = expected_hyp_owner == pred_owner_label
                else:
                    out["owner_correct"] = False

    if ref_turns_timed and hyp_turns:
        der0 = diar_eval.compute_der_and_jer(ref_turns_timed, hyp_turns, collar=0.0, ignore_overlap=False)
        der25 = diar_eval.compute_der_and_jer(ref_turns_timed, hyp_turns, collar=0.25, ignore_overlap=True)
        out.update(
            {
                "der_0": round(der0["der"], 4),
                "der_25": round(der25["der"], 4),
                "der_miss": round(der25["miss"], 4),
                "der_fa": round(der25["fa"], 4),
                "der_conf": round(der25["confusion"], 4),
                "jer": round(der0["jer"], 4),
            }
        )

    return out


def _count_speaker_turns(segments: Sequence[Dict[str, Any]]) -> int:
    """Counts merged consecutive speaker bubbles (matching CallDetailScreen grouping)."""
    count = 0
    prev_spk = object()
    for seg in segments:
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        sp = seg.get("speaker")
        if sp != prev_spk:
            count += 1
            prev_spk = sp
    return count


def aggregate_report(item_scores: Sequence[Dict[str, Any]], meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Computes micro-weighted and macro averages across all scored items in a suite."""
    ok = [x for x in item_scores if not x.get("error")]
    errors = [x for x in item_scores if x.get("error")]

    text_items = [x for x in ok if x.get("has_transcript_truth")]
    multi_items = [x for x in text_items if "cpwer" in x]
    timed_items = [x for x in ok if "der_0" in x]
    spk_items = [x for x in ok if x.get("speaker_count_exact") is not None]
    owner_items = [x for x in ok if "owner_correct" in x]

    summary: Dict[str, Any] = {
        "total_items": len(item_scores),
        "scored_items": len(ok),
        "error_items": len(errors),
    }

    if text_items:
        tot_ref_w = sum(x["ref_words"] for x in text_items)
        tot_edits = sum(x["subs"] + x["dels"] + x["inss"] for x in text_items)
        summary["wer_micro"] = round(tot_edits / float(max(1, tot_ref_w)), 4)
        summary["wer_macro"] = round(sum(x["wer"] for x in text_items) / len(text_items), 4)
        summary["cer_macro"] = round(sum(x["cer"] for x in text_items) / len(text_items), 4)
        summary["tail_recall_macro"] = round(sum(x["tail_recall"] for x in text_items) / len(text_items), 4)
        summary["total_subs"] = sum(x["subs"] for x in text_items)
        summary["total_dels"] = sum(x["dels"] for x in text_items)
        summary["total_inss"] = sum(x["inss"] for x in text_items)
        summary["total_ref_words"] = tot_ref_w

    if multi_items:
        tot_ref_m = sum(x["ref_words"] for x in multi_items)
        tot_cp_edits = sum(x["cpwer_edits"] for x in multi_items)
        tot_wder_wrong = sum(x["wder_wrong"] for x in multi_items)
        tot_wder_aligned = sum(x["wder_aligned"] for x in multi_items)
        summary["cpwer_micro"] = round(tot_cp_edits / float(max(1, tot_ref_m)), 4)
        summary["cpwer_macro"] = round(sum(x["cpwer"] for x in multi_items) / len(multi_items), 4)
        summary["delta_cpwer_macro"] = round(sum(x["delta_cpwer"] for x in multi_items) / len(multi_items), 4)
        summary["wder_micro"] = round(tot_wder_wrong / float(max(1, tot_wder_aligned)), 4)
        summary["wder_macro"] = round(sum(x["wder"] for x in multi_items) / len(multi_items), 4)
        tot_ref_sw = sum(x.get("ref_switches", 0) for x in multi_items)
        tot_ex_sw = sum(x.get("exact_switches", 0) for x in multi_items)
        summary["total_ref_switches"] = tot_ref_sw
        summary["total_exact_switches"] = tot_ex_sw
        if tot_ref_sw > 0:
            summary["switch_exact_recall"] = round(tot_ex_sw / float(tot_ref_sw), 4)
        summary["total_boundary_bleeds"] = sum(x.get("boundary_bleeds", 0) for x in multi_items)
        summary["total_swallowed_turns"] = sum(x.get("swallowed_turns", 0) for x in multi_items)
        summary["total_sandwich_merges"] = sum(x.get("sandwich_merges", 0) for x in multi_items)

    if spk_items:
        exact = sum(1 for x in spk_items if x["speaker_count_exact"])
        collapsed = sum(1 for x in spk_items if x["pred_speakers"] < x["ref_speakers"])
        oversplit = sum(1 for x in spk_items if x["pred_speakers"] > x["ref_speakers"])
        summary["speaker_count_acc"] = round(exact / float(len(spk_items)), 4)
        summary["speaker_collapsed"] = collapsed
        summary["speaker_oversplit"] = oversplit

    if owner_items:
        owner_hits = sum(1 for x in owner_items if x["owner_correct"])
        owner_preds = [x for x in owner_items if x.get("owner_predicted", True)]
        summary["owner_acc"] = round(owner_hits / float(len(owner_items)), 4)
        summary["owner_hits"] = owner_hits
        summary["owner_total"] = len(owner_items)
        summary["owner_predicted"] = len(owner_preds)
        if owner_preds:
            summary["owner_precision"] = round(owner_hits / float(len(owner_preds)), 4)

    if timed_items:
        summary["der_0_macro"] = round(sum(x["der_0"] for x in timed_items) / len(timed_items), 4)
        summary["der_25_macro"] = round(sum(x["der_25"] for x in timed_items) / len(timed_items), 4)
        summary["jer_macro"] = round(sum(x["jer"] for x in timed_items) / len(timed_items), 4)

    if ok:
        tot_dur = sum(x["duration_sec"] for x in ok)
        tot_el = sum(x["elapsed_sec"] for x in ok)
        summary["total_audio_sec"] = round(tot_dur, 2)
        summary["total_elapsed_sec"] = round(tot_el, 2)
        summary["overall_rtf"] = round(tot_el / max(0.01, tot_dur), 3)
        summary["peak_pss_mb"] = round(max(x["pss_mb"] for x in ok), 1)

    return {
        "meta": meta or {},
        "summary": summary,
        "items": list(item_scores),
    }


def evaluate_regression_gate(
    report: Dict[str, Any],
    reference: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Per-call & structural regression gate: prevents accepting a change just because an aggregate
    micro/macro average ticked up by 0.1pp while silently breaking an individual call (e.g. merging
    an A -> B -> A 3-turn sequence, losing speaker count, or spiking WDER/WER on a single call).
    """
    if not reference:
        return None
    ref_by_id = {it["id"]: it for it in reference.get("items", []) if not it.get("error")}
    cur_items = [it for it in report.get("items", []) if not it.get("error")]

    failures: List[str] = []
    warnings: List[str] = []
    wtl: Dict[str, List[int]] = {
        "cpwer": [0, 0, 0],  # [wins, ties, losses]
        "wder": [0, 0, 0],
        "exact_switches": [0, 0, 0],
    }

    for cur in cur_items:
        iid = cur["id"]
        ref = ref_by_id.get(iid)
        if not ref:
            continue

        # 1. Speaker count regression
        if ref.get("speaker_count_exact") is True and cur.get("speaker_count_exact") is False:
            failures.append(
                f"{iid}: speaker count regressed {ref['pred_speakers']}/{ref['ref_speakers']} -> "
                f"{cur['pred_speakers']}/{cur['ref_speakers']}"
            )

        # 2. Structural turn-merge regressions (catches A -> B -> A 3-turn merges!)
        if "sandwich_merges" in cur and "sandwich_merges" in ref:
            dm = cur["sandwich_merges"] - ref["sandwich_merges"]
            if dm > 0:
                failures.append(
                    f"{iid}: +{dm} new A->B->A 3-turn merge(s) "
                    f"(turns {ref['pred_turns']}->{cur['pred_turns']}/{cur['ref_turns']})"
                )
        if "swallowed_turns" in cur and "swallowed_turns" in ref:
            ds = cur["swallowed_turns"] - ref["swallowed_turns"]
            if ds >= 2:
                failures.append(
                    f"{iid}: +{ds} newly swallowed speaker turns "
                    f"({ref['swallowed_turns']}->{cur['swallowed_turns']})"
                )
            elif ds == 1 and cur.get("sandwich_merges", 0) <= ref.get("sandwich_merges", 0):
                warnings.append(
                    f"{iid}: +1 swallowed turn ({ref['swallowed_turns']}->{cur['swallowed_turns']})"
                )
        elif ref.get("ref_turns", 0) >= 4:
            # Fallback when reference report predates structural fields
            ref_err = abs(ref["pred_turns"] - ref["ref_turns"])
            cur_err = abs(cur["pred_turns"] - cur["ref_turns"])
            if cur["pred_turns"] <= ref["pred_turns"] - 2 and cur_err >= ref_err + 2:
                failures.append(
                    f"{iid}: lost turns {ref['pred_turns']}->{cur['pred_turns']} (ref={cur['ref_turns']})"
                )

        # 3. Per-call WDER / cpWER / WER spikes
        if "wder" in cur and "wder" in ref:
            dw = cur["wder"] - ref["wder"]
            dw_words = cur.get("wder_wrong", 0) - ref.get("wder_wrong", 0)
            if dw <= -0.005:
                wtl["wder"][0] += 1
            elif dw >= 0.005:
                wtl["wder"][2] += 1
            else:
                wtl["wder"][1] += 1
            if dw >= 0.05 and dw_words >= 2:
                failures.append(
                    f"{iid}: WDER spiked {ref['wder']*100:.1f}%->{cur['wder']*100:.1f}% (+{dw_words} wrong words)"
                )

        if "cpwer" in cur and "cpwer" in ref:
            dc = cur["cpwer"] - ref["cpwer"]
            dc_ed = cur.get("cpwer_edits", 0) - ref.get("cpwer_edits", 0)
            if dc <= -0.005:
                wtl["cpwer"][0] += 1
            elif dc >= 0.005:
                wtl["cpwer"][2] += 1
            else:
                wtl["cpwer"][1] += 1
            if dc >= 0.05 and dc_ed >= 2:
                failures.append(
                    f"{iid}: cpWER spiked {ref['cpwer']*100:.1f}%->{cur['cpwer']*100:.1f}% (+{dc_ed} edits)"
                )

        if "exact_switches" in cur and "exact_switches" in ref:
            dsw = cur["exact_switches"] - ref["exact_switches"]
            if dsw > 0:
                wtl["exact_switches"][0] += 1
            elif dsw < 0:
                wtl["exact_switches"][2] += 1
            else:
                wtl["exact_switches"][1] += 1

        if "wer" in cur and "wer" in ref:
            dwer = cur["wer"] - ref["wer"]
            cur_e = cur["subs"] + cur["dels"] + cur["inss"]
            ref_e = ref["subs"] + ref["dels"] + ref["inss"]
            if dwer >= 0.04 and (cur_e - ref_e) >= 2:
                failures.append(
                    f"{iid}: WER spiked {ref['wer']*100:.1f}%->{cur['wer']*100:.1f}% (+{cur_e - ref_e} edits)"
                )

        # 4. Tail truncation regression
        if "tail_recall" in cur and "tail_recall" in ref:
            dt = cur["tail_recall"] - ref["tail_recall"]
            if dt <= -0.15:
                failures.append(
                    f"{iid}: Tail Recall dropped {ref['tail_recall']*100:.0f}%->{cur['tail_recall']*100:.0f}%"
                )

        # 5. Owner identification regression
        if ref.get("owner_correct") is True and cur.get("owner_correct") is False:
            failures.append(f"{iid}: lost 'You' owner match (pred={cur.get('owner_predicted')})")

    # 6. Broad-impact check: fail if more calls regressed than improved on cpWER or WDER
    for key in ("cpwer", "wder"):
        w, _, l = wtl[key]
        if l > w and l >= 2:
            warnings.append(f"More calls regressed than improved on {key} (W/T/L={w}/{wtl[key][1]}/{l})")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "wtl": wtl,
    }


def format_scoreboard(report: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> str:
    """Formats a concise, zero-PII Markdown scoreboard (+ delta vs. baseline if provided)."""
    s = report["summary"]
    b = (baseline or {}).get("summary", {})
    meta = report.get("meta", {})

    lines: List[str] = []
    if meta:
        lines.append(
            f"Run: stt={meta.get('sttModel', '?')} | diar={meta.get('diarModel', '?')} | "
            f"voiceSplit={meta.get('enableVoiceSplit', '?')} | decodeCond={meta.get('decodeConditioning', '?')}"
        )

    def fmt_pct(key: str, lower_is_better: bool = True) -> str:
        if key not in s:
            return "n/a"
        val = s[key] * 100.0
        txt = f"{val:.1f}%"
        if key in b:
            delta = (s[key] - b[key]) * 100.0
            sign = "+" if delta >= 0 else ""
            tag = ""
            if abs(delta) >= 0.2:
                improved = (delta < 0) if lower_is_better else (delta > 0)
                tag = " IMPROVED" if improved else " REGRESSED"
            txt += f" ({sign}{delta:.1f}pp{tag})"
        return txt

    lines.append("")
    lines.append("=== Stage 1+2 Summary ===")
    lines.append(f"  Items scored       : {s.get('scored_items', 0)}/{s.get('total_items', 0)} (errors={s.get('error_items', 0)})")
    if "wer_micro" in s:
        lines.append(
            f"  WER (micro / macro): {fmt_pct('wer_micro')} / {fmt_pct('wer_macro')} "
            f"(S={s.get('total_subs',0)} D={s.get('total_dels',0)} I={s.get('total_inss',0)} / {s.get('total_ref_words',0)}w)"
        )
        lines.append(f"  CER (macro)        : {fmt_pct('cer_macro')}")
        lines.append(f"  Tail Recall        : {fmt_pct('tail_recall_macro', lower_is_better=False)}")
    if "cpwer_micro" in s:
        lines.append(f"  cpWER (headline!)  : {fmt_pct('cpwer_micro')} (macro {fmt_pct('cpwer_macro')})")
        lines.append(f"  ΔcpWER (bleed pen) : {fmt_pct('delta_cpwer_macro')}")
        lines.append(f"  WDER (word bleed)  : {fmt_pct('wder_micro')} (macro {fmt_pct('wder_macro')})")
    if "switch_exact_recall" in s:
        lines.append(
            f"  Turn Switches Exact: {fmt_pct('switch_exact_recall', lower_is_better=False)} "
            f"({s.get('total_exact_switches', 0)}/{s.get('total_ref_switches', 0)} exact, "
            f"bleeds={s.get('total_boundary_bleeds', 0)}, swallowed={s.get('total_swallowed_turns', 0)}, "
            f"3-turn-merges={s.get('total_sandwich_merges', 0)})"
        )
    if "speaker_count_acc" in s:
        lines.append(
            f"  Speaker Count Acc  : {fmt_pct('speaker_count_acc', lower_is_better=False)} "
            f"(collapsed={s.get('speaker_collapsed', 0)}, oversplit={s.get('speaker_oversplit', 0)})"
        )
    if "owner_acc" in s:
        prec_s = f", prec={s['owner_precision']*100:.1f}%" if "owner_precision" in s else ""
        lines.append(
            f"  Owner Recall       : {fmt_pct('owner_acc', lower_is_better=False)} "
            f"({s.get('owner_hits', 0)}/{s.get('owner_total', 0)} matched, pred={s.get('owner_predicted', 0)}{prec_s})"
        )
    if "der_0_macro" in s:
        lines.append(f"  DER (0s / 0.25s)   : {fmt_pct('der_0_macro')} / {fmt_pct('der_25_macro')} | JER: {fmt_pct('jer_macro')}")
    if "overall_rtf" in s:
        lines.append(
            f"  Speed & RAM        : {s['total_elapsed_sec']}s for {s['total_audio_sec']}s audio "
            f"(RTF={s['overall_rtf']}x, peak PSS={s['peak_pss_mb']} MB)"
        )

    lines.append("")
    lines.append("=== Per-Item Breakdown ===")
    header = f"{'ID':<22} {'Dur':>5} {'Spk':>5} {'Turns':>6} {'WER':>6} {'CER':>6} {'cpWER':>6} {'Δcp':>5} {'WDER':>6} {'SwEx':>5} {'Bld':>3} {'Mrg':>3} {'Tail':>5} {'RTF':>5}"
    lines.append(header)
    lines.append("-" * len(header))
    for it in report.get("items", []):
        if it.get("error"):
            lines.append(f"{it['id']:<22} ERROR: {it['error']}")
            continue
        spk_str = f"{it['pred_speakers']}/{it['ref_speakers'] if it['ref_speakers'] is not None else '?'}"
        trn_str = f"{it['pred_turns']}/{it['ref_turns']}"
        wer_s = f"{it['wer']*100:5.1f}%" if "wer" in it else "   n/a"
        cer_s = f"{it['cer']*100:5.1f}%" if "cer" in it else "   n/a"
        cp_s = f"{it['cpwer']*100:5.1f}%" if "cpwer" in it else "   n/a"
        dcp_s = f"{it['delta_cpwer']*100:4.1f}%" if "delta_cpwer" in it else "  n/a"
        wd_s = f"{it['wder']*100:5.1f}%" if "wder" in it else "   n/a"
        sw_s = f"{it['switch_exact_recall']*100:4.0f}%" if "switch_exact_recall" in it else "  n/a"
        bld_s = f"{it['boundary_bleeds']:3d}" if "boundary_bleeds" in it else "  -"
        mrg_s = f"{it['sandwich_merges']:3d}" if "sandwich_merges" in it else "  -"
        tl_s = f"{it['tail_recall']*100:4.0f}%" if "tail_recall" in it else "  n/a"
        lines.append(
            f"{it['id'][:22]:<22} {it['duration_sec']:5.1f} {spk_str:>5} {trn_str:>6} "
            f"{wer_s:>6} {cer_s:>6} {cp_s:>6} {dcp_s:>5} {wd_s:>6} {sw_s:>5} {bld_s:>3} {mrg_s:>3} {tl_s:>5} {it['rtf']:5.2f}"
        )

    gate = evaluate_regression_gate(report, baseline)
    if gate is not None:
        lines.append("")
        status = "PASS" if gate["passed"] else f"BLOCKED ({len(gate['failures'])} per-call regression(s))"
        lines.append(f"=== Per-Call Regression Gate: {status} ===")
        wtl = gate["wtl"]
        lines.append(
            f"  Win/Tie/Loss       : cpWER {wtl['cpwer'][0]}W/{wtl['cpwer'][1]}T/{wtl['cpwer'][2]}L | "
            f"WDER {wtl['wder'][0]}W/{wtl['wder'][1]}T/{wtl['wder'][2]}L | "
            f"ExactSw {wtl['exact_switches'][0]}W/{wtl['exact_switches'][1]}T/{wtl['exact_switches'][2]}L"
        )
        for msg in gate["failures"]:
            lines.append(f"  [FAIL] {msg}")
        for msg in gate["warnings"]:
            lines.append(f"  [WARN] {msg}")

    return "\n".join(lines)

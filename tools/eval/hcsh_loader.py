#!/usr/bin/env python3
"""
Downloader & GAT2-PDF parser for the HUJI Corpus of Spoken Hebrew (HCSH) — CC BY 4.0.
https://huji-corpus.huji.ac.il/audio-archive

Downloads real, everyday Israeli Hebrew multi-speaker phone calls (.wav + .pdf) and converts
the GAT2 interactional linguistics transcripts into clean Recall `truth.yaml` files.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pypdf import PdfReader

BASE_URL = "https://huji-corpus.huji.ac.il"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def clean_gat2_text(raw: str) -> str:
    """Strips GAT2 prosodic/overlap/laughter markup while preserving spoken Hebrew & English words."""
    s = raw
    # Remove double-parenthesis comments like ((קליק)), ((צחוק)), ((EN "oh my god")), ((tanituax))
    s = re.sub(r"\(\([^)]*\)\)", " ", s)
    # Remove angle-bracket prosodic tags like <<מחויך> ... > or >>h, p, מאונפף< ... <
    s = re.sub(r"<<[^>]*>", " ", s)
    s = re.sub(r">>[^<]*<", " ", s)
    s = re.sub(r"[<>]", " ", s)
    # Remove pause durations like (0.5), (1.1), (.) or pypdf-reordered decimal pause markers
    s = re.sub(r"\(\s*\d+(?:\.\d+)?\s*\)", " ", s)
    s = re.sub(r"\(\s*\.\s*\)", " ", s)
    s = re.sub(r"(?<!\d)\d+\.\d+(?!\d)", " ", s)
    # Remove unintelligible placeholders (xxx) / xxx
    s = re.sub(r"\bxxx+\b", " ", s, flags=re.IGNORECASE)
    # Remove laughter (@), audible breaths (°ה / ºה / הº / h°), private-use Wingdings arrows (\uf000-\uf0ff)
    s = re.sub(r"@+", " ", s)
    s = re.sub(r"[\u00b0\u00ba]\s*ה|ה\s*[\u00b0\u00ba]", " ", s)
    s = re.sub(r"[\uf000-\uf0ff]", "", s)
    # Remove overlap brackets & vowel elongation colons WITHOUT splitting words (e.g. ר[קוב] -> רקוב, שלו::ם -> שלום)
    s = s.replace("[", "").replace("]", "").replace(":", "").replace("=", "")
    # Remove pitch/accent arrows & GAT2 symbols
    s = re.sub(r"[↑↓^`´ˆ˜~°º]", "", s)
    # Unwrap uncertain transcription parentheses: (עשיתי) -> עשיתי
    s = s.replace("(", " ").replace(")", " ")
    # Remove truncated false-start markers like מי--
    s = re.sub(r"--+", " ", s)
    # Remove standalone single-letter GAT2 prosodic cues (h, p, f, pp, dim, all, acc, rall)
    s = re.sub(r"\b(?:pp|all|acc|rall|dim|marcato|p|f|h)\b", " ", s)
    # Replace GAT2 semicolons with spaces, keep standard punctuation
    s = s.replace(";", " ")
    # Collapse whitespace
    return " ".join(s.split()).strip()


def extract_hcsh_speakers(page0_text: str) -> List[str]:
    """Extracts the 2–3 speaker names from the 'מגדר' metadata header line."""
    for ln in page0_text.splitlines():
        if "מגדר" in ln:
            # e.g. "מטה דאטה: מגדר  נועה – נ, הראל - נ" or "מגדר ניר - ז, דור - ז"
            after = ln.split("מגדר", 1)[1]
            names = re.findall(r"([\u05D0-\u05EA]+)\s*[-–—]\s*[זנ]", after)
            if names:
                return names
    return []


def parse_hcsh_pdf(pdf_path: Path) -> Tuple[List[Tuple[str, str]], Dict[str, str]]:
    """Parses a HUJI HCSH PDF into consecutive (speaker, clean_text) turns + metadata dict."""
    reader = PdfReader(str(pdf_path))
    full_lines: List[str] = []
    for pg in reader.pages:
        full_lines.extend(pg.extract_text().splitlines())

    page0 = reader.pages[0].extract_text()
    speakers = extract_hcsh_speakers(page0)
    meta: Dict[str, str] = {"speakers": ", ".join(speakers)}
    for ln in page0.splitlines()[:14]:
        for k in ("זמן", "הערות", "קשר"):
            if k in ln:
                meta[k] = ln.strip()

    # Build speaker pattern matching both "נועה:" and ":נועה" (pypdf RTL colon ordering varies)
    spk_alt = "|".join(re.escape(s) for s in speakers) if speakers else r"[\u05D0-\u05EA]{2,12}"
    spk_re = re.compile(rf"(?::\s*({spk_alt})|({spk_alt})\s*:)")

    turns: List[Tuple[str, str]] = []
    cur_spk: Optional[str] = None
    for raw in full_lines:
        ln = raw.strip()
        m_num = re.match(r"^(\d{3})\s+(.*)$", ln)
        if not m_num:
            continue
        body = m_num.group(2)
        if "xxxx" in body.lower():
            continue
        m_spk = spk_re.search(body)
        if m_spk:
            cur_spk = m_spk.group(1) or m_spk.group(2)
            body = body[: m_spk.start()] + " " + body[m_spk.end() :]
        if not cur_spk:
            continue
        clean = clean_gat2_text(body)
        if not clean:
            continue
        # Only keep lines containing at least one Hebrew or Latin letter
        if not re.search(r"[\u05D0-\u05EAa-zA-Z]", clean):
            continue
        if turns and turns[-1][0] == cur_spk:
            turns[-1] = (cur_spk, turns[-1][1] + " " + clean)
        else:
            turns.append((cur_spk, clean))

    return turns, meta


def fetch_hcsh(call_ids: List[str], out_dir: Path) -> int:
    html = subprocess.check_output(["curl", "-sL", f"{BASE_URL}/audio-archive"], text=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in call_ids:
        urls = [u.strip() for u in set(re.findall(rf"(/sites/default/files/[^\"]*{re.escape(cid)}[^\"]*)", html))]
        pdf_rel = next((u for u in urls if u.endswith(".pdf")), None)
        wav_rel = next((u for u in urls if u.endswith(".wav")), None)
        if not pdf_rel or not wav_rel:
            print(f"WARN: Missing wav or pdf for {cid} (found={urls})", file=sys.stderr)
            continue

        cdir = out_dir / cid.lower()
        cdir.mkdir(parents=True, exist_ok=True)
        pdf_p = cdir / f"{cid}.pdf"
        wav_p = cdir / "audio.wav"
        if not pdf_p.is_file():
            subprocess.check_call(["curl", "-sL", BASE_URL + pdf_rel, "-o", str(pdf_p)])
        if not wav_p.is_file():
            print(f"==> Downloading {cid}.wav...")
            subprocess.check_call(["curl", "-sL", BASE_URL + wav_rel, "-o", str(wav_p)])

        with wave.open(str(wav_p), "rb") as wf:
            dur = wf.getnframes() / float(wf.getframerate())
            sr, ch = wf.getframerate(), wf.getnchannels()

        turns, meta = parse_hcsh_pdf(pdf_p)
        spk_map: Dict[str, str] = {}
        yaml_lines = []
        for spk, txt in turns:
            norm_sp = spk_map.setdefault(spk, f"Spk{len(spk_map)}")
            yaml_lines.append(f"  [{norm_sp}]: {txt}")

        note = meta.get("הערות", meta.get("זמן", ""))
        (cdir / "truth.yaml").write_text(
            f"""id: {cid.lower()}
audio_file: audio.wav
language: he
expected_speakers: {len(spk_map)}
notes: "source=HUJI-HCSH ({cid}, dur={dur:.1f}s, {sr}Hz {ch}ch) {note}"
transcript: |
"""
            + "\n".join(yaml_lines)
            + "\n",
            encoding="utf-8",
        )
        tot_w = sum(len(t.split()) for _, t in turns)
        print(f"  Prepared {cid.lower()}: dur={dur:.1f}s ({sr}Hz {ch}ch), spks={len(spk_map)}, turns={len(turns)}, words={tot_w}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default="HCSH001,HCSH003,HCSH004")
    ap.add_argument("--out", default=str(REPO_ROOT / "eval_datasets/public/hcsh_calls"))
    args = ap.parse_args()
    return fetch_hcsh([c.strip() for c in args.calls.split(",") if c.strip()], Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())

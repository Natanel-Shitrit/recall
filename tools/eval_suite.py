#!/usr/bin/env python3
"""
Recall End-to-End AI Evaluation CLI (Stage 1+2: Diarization + Transcription + Alignment).

Commands:
  1. Run automated on-device evaluation using Recall's EXACT Android Kotlin + native ONNX runtime:
       python3 tools/eval_suite.py run --mode device --suite eval_datasets/public/fleurs_he_synth --save-baseline
       python3 tools/eval_suite.py run --mode device --suite eval_datasets/private --compare-baseline

     Optional A/B flags (zero APK recompile required!):
       --diar none | /data/user/10/com.recall/files/models/<dir>
       --stt /data/user/10/com.recall/files/models/<dir>
       --no-voice-split
       --decode-conditioning
       --use-owner
       --threads 4

  2. Re-score any saved predictions.json:
       python3 tools/eval_suite.py score --suite eval_datasets/private --predictions eval_results/run.json

  3. List recordings on connected Pixel (User 10) & pull chosen ones into eval_datasets/private/:
       python3 tools/eval_suite.py list-phone
       python3 tools/eval_suite.py pull-private --names "CallRecording_2026..."

  4. Fetch public benchmarks (ungated OR gated ivrit.ai with HF_TOKEN):
       python3 tools/eval_suite.py fetch-public --dataset fleurs-he-synth --limit 6
       python3 tools/eval_suite.py fetch-public --dataset ivrit-whatsapp --limit 25 --hf-token "$HF_TOKEN"
       python3 tools/eval_suite.py fetch-public --dataset ivrit-eval-d1 --limit 25 --hf-token "$HF_TOKEN"
       python3 tools/eval_suite.py fetch-public --dataset ivrit-knesset --limit 10 --hf-token "$HF_TOKEN"
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval.metrics import (  # noqa: E402
    GroundTruthItem,
    aggregate_report,
    evaluate_regression_gate,
    format_scoreboard,
    load_suite,
    score_item,
)

DEFAULT_ADB = os.environ.get("ADB", "/home/agent/Android/Sdk/platform-tools/adb")
DEFAULT_ADB_PORT = os.environ.get("ANDROID_ADB_SERVER_PORT", "15037")
DEFAULT_USER = os.environ.get("RECALL_ANDROID_USER", "10")
RESULTS_DIR = REPO_ROOT / "eval_results"


def _adb_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["ANDROID_ADB_SERVER_PORT"] = DEFAULT_ADB_PORT
    return env


def _run(cmd: Sequence[str], *, env: Optional[Dict[str, str]] = None, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        cwd=str(REPO_ROOT),
        env=env,
        check=check,
        text=True,
        capture_output=capture,
    )


def _adb(args: Sequence[str], *, check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    return _run([DEFAULT_ADB, *args], env=_adb_env(), check=check, capture=capture)


# ---------------------------------------------------------------------------
# On-device runner (`--mode device`)
# ---------------------------------------------------------------------------

def cmd_run(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite).resolve()
    items = load_suite(suite_dir)
    if not items:
        print(f"ERROR: No truth.yaml/truth.json items found under {suite_dir}", file=sys.stderr)
        return 1
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        items = [it for it in items if it.id in wanted]
        if not items:
            print(f"ERROR: --only matched 0 items in {suite_dir}", file=sys.stderr)
            return 1

    print(f"==> Loaded {len(items)} items from {suite_dir}")

    if args.mode != "device":
        print("ERROR: Currently --mode device is implemented for zero-drift Stage 1+2 eval.", file=sys.stderr)
        return 1

    debug_apk = REPO_ROOT / "app/build/outputs/apk/debug/app-debug.apk"
    test_apk = REPO_ROOT / "app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk"
    fast_release_apk = REPO_ROOT / "app/build/outputs/apk/fastRelease/app-fastRelease.apk"

    if not args.skip_build or not debug_apk.is_file() or not test_apk.is_file():
        print("==> Building debug + androidTest APKs...")
        _run(["./gradlew", ":app:assembleDebug", ":app:assembleDebugAndroidTest", "--max-workers=2"])

    print(f"==> Checking ADB device (port={DEFAULT_ADB_PORT}, user={DEFAULT_USER})...")
    state = _adb(["get-state"], capture=True, check=False)
    if state.returncode != 0:
        print(
            f"ERROR: No ADB device connected on port {DEFAULT_ADB_PORT}. "
            "Reconnect Wireless ADB / USB and re-run.",
            file=sys.stderr,
        )
        return 1

    if not args.skip_install:
        print("==> Installing debug + androidTest APKs on device...")
        _adb(["install", "-r", "-t", "--user", DEFAULT_USER, str(debug_apk)])
        _adb(["install", "-r", "-t", "--user", DEFAULT_USER, str(test_apk)])

    stage_tmp = "/data/local/tmp/recall_eval"
    work_rel = "eval_work"

    manifest_items = []
    manifest_cfg: Dict[str, Any] = {
        "enable_voice_split": not args.no_voice_split,
        "use_owner_voiceprint": bool(args.use_owner),
        "decode_conditioning": bool(args.decode_conditioning),
        "window_mode": args.window_mode,
        "disable_adaptive_leveling": bool(args.no_adaptive_leveling),
        "threads": int(args.threads),
    }
    if args.stt:
        manifest_cfg["stt_model_path"] = args.stt
    if args.diar:
        manifest_cfg["diar_model_path"] = args.diar
    if args.language:
        manifest_cfg["language"] = args.language

    try:
        cached_words_by_id: Dict[str, List[Dict[str, Any]]] = {}
        if getattr(args, "reuse_stt", ""):
            reuse_path = Path(args.reuse_stt).resolve()
            if reuse_path.is_file():
                reuse_data = json.loads(reuse_path.read_text(encoding="utf-8"))
                for r in reuse_data.get("results", []):
                    if r.get("words"):
                        cached_words_by_id[r["id"]] = r["words"]
                print(f"==> Reusing cached STT word timelines for {len(cached_words_by_id)} items from {reuse_path.name}")
            else:
                print(f"WARN: --reuse-stt file not found: {reuse_path}", file=sys.stderr)

        _adb(["shell", f"rm -rf {stage_tmp} && mkdir -p {stage_tmp}/audio"])
        for it in items:
            if not it.root_dir or not it.audio_file:
                print(f"WARN: Skipping {it.id} (missing audio_file)", file=sys.stderr)
                continue
            src = it.root_dir / it.audio_file
            if not src.is_file():
                print(f"WARN: Audio file missing for {it.id}: {src}", file=sys.stderr)
                continue
            ext = src.suffix.lower() or ".wav"
            rel_name = f"audio/{it.id}{ext}"
            _adb(["push", str(src), f"{stage_tmp}/{rel_name}"], capture=True)
            item_entry: Dict[str, Any] = {"id": it.id, "audio_file": rel_name, "language": it.language}
            if it.id in cached_words_by_id:
                item_entry["cached_words"] = cached_words_by_id[it.id]
            manifest_items.append(item_entry)

        if not manifest_items:
            print("ERROR: No valid audio files to evaluate.", file=sys.stderr)
            return 1

        manifest_local = RESULTS_DIR / "_tmp_manifest.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        manifest_local.write_text(
            json.dumps({"config": manifest_cfg, "items": manifest_items}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _adb(["push", str(manifest_local), f"{stage_tmp}/manifest.json"], capture=True)
        manifest_local.unlink(missing_ok=True)

        _adb(["shell", f"chmod -R a+rX {stage_tmp}"])
        _adb(["shell", f"am force-stop --user {DEFAULT_USER} com.recall"])
        _adb(
            [
                "shell",
                f"run-as com.recall --user {DEFAULT_USER} sh -c '"
                f"rm -rf files/{work_rel} && mkdir -p files/{work_rel}/audio && "
                f"cp {stage_tmp}/manifest.json files/{work_rel}/manifest.json && "
                f"cp {stage_tmp}/audio/* files/{work_rel}/audio/"
                f"'",
            ]
        )

        print(f"==> Running Recall on-device Stage 1+2 pipeline on {len(manifest_items)} items...")
        # Prevent Android Doze from throttling CPU cores 15-20x when screen turns off mid-benchmark.
        _adb(["shell", f"dumpsys deviceidle whitelist +com.recall && dumpsys deviceidle disable && cmd appops set --user {DEFAULT_USER} com.recall RUN_ANY_IN_BACKGROUND allow"], check=False, capture=True)
        inst = _adb(
            [
                "shell",
                "am",
                "instrument",
                "--user",
                DEFAULT_USER,
                "-w",
                "-e",
                "eval_dir",
                work_rel,
                "-e",
                "class",
                "com.recall.ai.AiPipelineEvalTest#runStage1And2Suite",
                "com.recall.test/androidx.test.runner.AndroidJUnitRunner",
            ],
            capture=True,
            check=False,
        )
        if inst.returncode != 0 or "OK (1 test)" not in inst.stdout:
            print("ERROR: Instrumentation run failed:", file=sys.stderr)
            print(inst.stdout, file=sys.stderr)
            print(inst.stderr, file=sys.stderr)
            return 1

        # Pull predictions.json via run-as -> /data/local/tmp -> host
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.tag or suite_dir.name)
        pred_local = RESULTS_DIR / f"{tag}_{ts}_predictions.json"
        _adb(
            [
                "shell",
                f"run-as com.recall --user {DEFAULT_USER} cat files/{work_rel}/predictions.json > {stage_tmp}/predictions.json",
            ]
        )
        _adb(["pull", f"{stage_tmp}/predictions.json", str(pred_local)], capture=True)
        print(f"==> Pulled predictions to {pred_local.relative_to(REPO_ROOT)}")

    finally:
        # Always clean up device temp files, restore Doze, and restore fastRelease APK so the phone stays fast!
        _adb(["shell", "dumpsys deviceidle enable"], check=False, capture=True)
        _adb(["shell", f"rm -rf {stage_tmp}"], check=False)
        _adb(
            ["shell", f"run-as com.recall --user {DEFAULT_USER} rm -rf files/{work_rel}"],
            check=False,
        )
        if not args.keep_debug and fast_release_apk.is_file():
            print("==> Restoring fastRelease APK on device...")
            _adb(["install", "-r", "--user", DEFAULT_USER, str(fast_release_apk)], check=False, capture=True)

    return _score_and_report(
        suite_dir=suite_dir,
        items=items,
        pred_path=pred_local,
        tag=tag,
        save_baseline=args.save_baseline,
        compare_baseline=args.compare_baseline,
        compare_path=args.compare,
        strict_gate=args.strict_gate,
        show_errors=args.show_errors,
    )


def cmd_score(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite).resolve()
    items = load_suite(suite_dir)
    pred_path = Path(args.predictions).resolve()
    return _score_and_report(
        suite_dir=suite_dir,
        items=items,
        pred_path=pred_path,
        tag=args.tag or suite_dir.name,
        save_baseline=args.save_baseline,
        compare_baseline=args.compare_baseline,
        compare_path=args.compare,
        strict_gate=args.strict_gate,
        show_errors=args.show_errors,
    )


def _score_and_report(
    *,
    suite_dir: Path,
    items: Sequence[GroundTruthItem],
    pred_path: Path,
    tag: str,
    save_baseline: bool,
    compare_baseline: bool,
    compare_path: str = "",
    strict_gate: bool = False,
    show_errors: bool = False,
) -> int:
    raw = json.loads(pred_path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in raw.get("results", [])}
    scores = []
    for it in items:
        if it.id in by_id:
            scores.append(score_item(it, by_id[it.id]))

    report = aggregate_report(scores, meta=raw.get("meta"))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = pred_path.with_name(pred_path.name.replace("_predictions.json", "_report.json"))
    if report_path == pred_path:
        report_path = RESULTS_DIR / f"{tag}_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_path = RESULTS_DIR / f"baseline_{suite_dir.name}.json"
    baseline_data = None
    if compare_path:
        cp = Path(compare_path).resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"--compare file not found: {cp}")
        ref_raw = json.loads(cp.read_text(encoding="utf-8"))
        if "results" in ref_raw and "summary" not in ref_raw:
            # Re-score raw predictions JSON with current metrics engine (includes structural fields!)
            ref_by_id = {r["id"]: r for r in ref_raw.get("results", [])}
            ref_scores = [score_item(it, ref_by_id[it.id]) for it in items if it.id in ref_by_id]
            baseline_data = aggregate_report(ref_scores, meta=ref_raw.get("meta"))
        else:
            baseline_data = ref_raw
    elif compare_baseline and baseline_path.is_file():
        baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    elif compare_baseline:
        print(f"WARN: No baseline found yet at {baseline_path.relative_to(REPO_ROOT)}", file=sys.stderr)

    print(format_scoreboard(report, baseline=baseline_data))

    if show_errors:
        print("\n=== Diagnostic Details (Local Only — Never Commit!) ===")
        for sc in sorted(scores, key=lambda x: x.get("cpwer", x.get("wer", 0.0)), reverse=True):
            if sc.get("error"):
                continue
            pred_r = by_id.get(sc["id"], {})
            truth_it = next((t for t in items if t.id == sc["id"]), None)
            print(f"\n--- {sc['id']} (WER={sc.get('wer','?')} cpWER={sc.get('cpwer','?')} WDER={sc.get('wder','?')}) ---")
            for lg in sc.get("diag_logs", []):
                if any(k in lg for k in ("audio stats", "diarization done", "stt per-turn", "stt align")):
                    print(f"  [diag] {lg}")
            if truth_it and truth_it.turns:
                print("  REF:")
                for t in truth_it.turns:
                    print(f"    [{t.speaker}]: {t.text}")
            print("  HYP:")
            for seg in pred_r.get("segments", []):
                sp = seg.get("speaker")
                s0 = seg.get("startMs", 0) / 1000.0
                s1 = seg.get("endMs", 0) / 1000.0
                print(f"    [S{sp} {s0:5.2f}-{s1:5.2f}s]: {seg.get('text','')}")

    if save_baseline:
        baseline_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n==> Saved baseline to {baseline_path.relative_to(REPO_ROOT)}")

    if strict_gate and baseline_data is not None:
        gate = evaluate_regression_gate(report, baseline_data)
        if gate is not None and not gate["passed"]:
            return 2

    return 0


# ---------------------------------------------------------------------------
# Private phone call listing & pulling (`list-phone` / `pull-private`)
# ---------------------------------------------------------------------------

def cmd_list_phone(args: argparse.Namespace) -> int:
    rec_dir = f"/storage/emulated/{DEFAULT_USER}/Recordings/CallRecordings"
    res = _adb(["shell", f"ls -lt '{rec_dir}' 2>/dev/null || ls -lt '/storage/emulated/{DEFAULT_USER}/Recordings/Call Recordings' 2>/dev/null"], capture=True, check=False)
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip() and not ln.startswith("total ")]
    if not lines:
        print(f"No recordings found in {rec_dir} (User {DEFAULT_USER}).")
        return 1
    print(f"Recordings on Pixel (User {DEFAULT_USER}, newest first):")
    for idx, ln in enumerate(lines[: args.limit], start=1):
        parts = ln.split()
        # ls -lt format: perms links owner group size date time filename...
        size_kb = int(parts[4]) // 1024 if len(parts) > 4 and parts[4].isdigit() else 0
        dt = f"{parts[5]} {parts[6]}" if len(parts) > 6 else ""
        fname = " ".join(parts[7:]) if len(parts) > 7 else ln
        print(f"  {idx:2d}. {fname}  ({size_kb} KB, {dt})")
    return 0


def cmd_pull_private(args: argparse.Namespace) -> int:
    rec_dir = f"/storage/emulated/{DEFAULT_USER}/Recordings/CallRecordings"
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    res = _adb(["shell", f"ls -1t '{rec_dir}'"], capture=True)
    all_files = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]

    selected: List[str] = []
    for token in [t.strip() for t in args.names.split(",") if t.strip()]:
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(all_files):
                selected.append(all_files[idx])
        else:
            matches = [f for f in all_files if token in f]
            selected.extend(matches[:1])

    if not selected:
        print("ERROR: No matching filenames found on device.", file=sys.stderr)
        return 1

    for i, fname in enumerate(selected, start=1):
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(fname).stem)[:32].strip("_") or f"call_{i:02d}"
        item_dir = out_root / slug
        item_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(fname).suffix or ".ogg"
        dest_audio = item_dir / f"audio{ext}"
        _adb(["pull", f"{rec_dir}/{fname}", str(dest_audio)], capture=True)
        truth_path = item_dir / "truth.yaml"
        if not truth_path.exists():
            truth_path.write_text(
                f"""id: {slug}
audio_file: {dest_audio.name}
language: he
expected_speakers: 2
owner_speaker: Me
notes: ""
transcript: |
  [Me]: 
  [Other]: 
""",
                encoding="utf-8",
            )
        print(f"  Pulled -> {item_dir.relative_to(REPO_ROOT)}/ ({dest_audio.name} + truth.yaml)")
    return 0


# ---------------------------------------------------------------------------
# Public dataset fetchers (`fetch-public`)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, hf_token: Optional[str] = None) -> Dict[str, Any]:
    headers = {"User-Agent": "recall-eval/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, dest: Path, hf_token: Optional[str] = None) -> None:
    headers = {"User-Agent": "recall-eval/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def _read_wav_mono_16k_float(path: Path) -> List[float]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n = wf.getnframes()
        raw = wf.readframes(n)
    if sw != 2:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    ints = struct.unpack(f"<{n * ch}h", raw)
    if ch > 1:
        mono = [sum(ints[i : i + ch]) / (ch * 32768.0) for i in range(0, len(ints), ch)]
    else:
        mono = [x / 32768.0 for x in ints]
    if sr == 16000:
        return mono
    # Simple linear resample for public clip synthesis
    out_len = max(1, int(round(len(mono) * 16000.0 / sr)))
    out = [0.0] * out_len
    ratio = sr / 16000.0
    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        frac = pos - idx
        if idx + 1 < len(mono):
            out[i] = mono[idx] * (1.0 - frac) + mono[idx + 1] * frac
        else:
            out[i] = mono[min(idx, len(mono) - 1)]
    return out


def _write_wav_mono_16k(path: Path, samples: Sequence[float]) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        clamped = [max(-32767, min(32767, int(round(s * 32767.0)))) for s in samples]
        wf.writeframes(struct.pack(f"<{len(clamped)}h", *clamped))


def _bandpass_telephony_300_3400(samples: Sequence[float], sr: int = 16000) -> List[float]:
    """Lightweight 1st-order 300 Hz HPF + 3400 Hz LPF simulating cellular narrowband far-end."""
    # High-pass @ 300 Hz
    dt = 1.0 / sr
    rc_hp = 1.0 / (2.0 * math.pi * 300.0)
    a_hp = rc_hp / (rc_hp + dt)
    hp = [0.0] * len(samples)
    prev_x = prev_y = 0.0
    for i, x in enumerate(samples):
        y = a_hp * (prev_y + x - prev_x)
        hp[i] = y
        prev_x, prev_y = x, y
    # Low-pass @ 3400 Hz
    rc_lp = 1.0 / (2.0 * math.pi * 3400.0)
    a_lp = dt / (rc_lp + dt)
    lp = [0.0] * len(hp)
    prev = 0.0
    for i, x in enumerate(hp):
        prev = prev + a_lp * (x - prev)
        lp[i] = prev
    return lp


def _rms_norm(samples: Sequence[float], target_db: float) -> List[float]:
    if not samples:
        return []
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    if rms < 1e-6:
        return list(samples)
    target = 10.0 ** (target_db / 20.0)
    gain = min(20.0, target / rms)
    return [max(-0.98, min(0.98, x * gain)) for x in samples]


def _fetch_hf_rows(dataset: str, config: str, split: str, limit: int, hf_token: Optional[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    offset = 0
    while len(rows) < limit:
        batch = min(100, limit - len(rows))
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": batch}
            )
        )
        data = _http_get_json(url, hf_token=hf_token)
        chunk = data.get("rows", [])
        if not chunk:
            break
        rows.extend(r["row"] for r in chunk)
        offset += len(chunk)
        if len(chunk) < batch:
            break
    return rows[:limit]


def _fetch_fleurs_he(out_dir: Path, limit: int) -> int:
    """
    100% ungated real-human-voice Hebrew ASR + single-speaker monologue benchmark!
    Streams real Hebrew utterances from `google/fleurs` (he_il dev split, CC-BY-4.0), measuring
    pure Hebrew WER / CER / Tail Recall AND verifying diarization does NOT falsely over-split
    single-speaker monologues.
    """
    print("==> Fetching google/fleurs he_il dev.tsv (ungated CC-BY-4.0)...")
    tsv_url = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/he_il/dev.tsv"
    tar_url = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/he_il/audio/dev.tar.gz"

    req = urllib.request.Request(tsv_url, headers={"User-Agent": "recall-eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        tsv_text = resp.read().decode("utf-8")

    selected: List[Tuple[str, str]] = []
    seen_texts = set()
    for line in tsv_text.splitlines():
        parts = line.split("\t")
        if len(parts) < 6:
            continue
        fname, raw_txt, num_samples_s = parts[1].strip(), parts[2].strip(), parts[5].strip()
        if not fname.endswith(".wav") or not raw_txt or raw_txt in seen_texts:
            continue
        if not num_samples_s.isdigit():
            continue
        ns = int(num_samples_s)
        if not (32_000 <= ns <= 240_000):  # 2 s .. 15 s
            continue
        seen_texts.add(raw_txt)
        selected.append((fname, raw_txt))
        if len(selected) >= limit:
            break

    if not selected:
        print("ERROR: No matching utterances found in google/fleurs dev.tsv", file=sys.stderr)
        return 1

    wanted_map = dict(selected)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: Dict[str, bytes] = {}
    print(f"==> Streaming {len(selected)} real Hebrew WAVs from google/fleurs dev.tar.gz...")
    req_tar = urllib.request.Request(tar_url, headers={"User-Agent": "recall-eval/1.0"})
    with urllib.request.urlopen(req_tar, timeout=180) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                base = Path(member.name).name
                if base in wanted_map and member.isfile():
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        extracted[base] = fobj.read()
                        if len(extracted) >= len(wanted_map):
                            break

    saved = 0
    for idx, (fname, raw_txt) in enumerate(selected, start=1):
        wav_bytes = extracted.get(fname)
        if not wav_bytes:
            continue
        item_id = f"fleurs_he_{idx:03d}"
        item_dir = out_dir / item_id
        item_dir.mkdir(parents=True, exist_ok=True)
        (item_dir / "audio.wav").write_bytes(wav_bytes)
        (item_dir / "truth.yaml").write_text(
            f"""id: {item_id}
audio_file: audio.wav
language: he
expected_speakers: 1
notes: "source=google/fleurs he_il dev ({fname})"
transcript: |
  [Speaker0]: {raw_txt}
""",
            encoding="utf-8",
        )
        saved += 1

    print(f"==> Saved {saved} real Hebrew clips in {out_dir.relative_to(REPO_ROOT)}")
    return 0


def _fetch_ivrit_dataset(dataset_id: str, out_dir: Path, limit: int, hf_token: Optional[str]) -> int:
    if not hf_token:
        print(
            f"ERROR: {dataset_id} is gated=auto on Hugging Face. Pass --hf-token or set HF_TOKEN env var.\n"
            f"Accept the free 1-click license first at: https://huggingface.co/datasets/{dataset_id}",
            file=sys.stderr,
        )
        return 1

    print(f"==> Querying splits for {dataset_id}...")
    splits_url = "https://datasets-server.huggingface.co/splits?" + urllib.parse.urlencode({"dataset": dataset_id})
    try:
        sp_info = _http_get_json(splits_url, hf_token=hf_token)
    except urllib.error.HTTPError as e:
        print(f"ERROR: HTTP {e.code} accessing {dataset_id}. Did you accept the dataset terms on Hugging Face?", file=sys.stderr)
        return 1

    splits = sp_info.get("splits", [])
    if not splits:
        print(f"ERROR: No splits found for {dataset_id}", file=sys.stderr)
        return 1
    chosen = next((s for s in splits if s["split"] in ("test", "eval", "validation")), splits[0])
    print(f"==> Fetching {limit} rows from {dataset_id} (config={chosen['config']}, split={chosen['split']})...")
    rows = _fetch_hf_rows(dataset_id, chosen["config"], chosen["split"], limit=limit, hf_token=hf_token)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for idx, row in enumerate(rows):
        audio_info = row.get("audio")
        if isinstance(audio_info, list) and audio_info:
            audio_info = audio_info[0]
        audio_url = audio_info.get("src") if isinstance(audio_info, dict) else None
        text = (
            row.get("text")
            or row.get("transcript")
            or row.get("transcription")
            or row.get("sentence")
            or ""
        )
        text = " ".join(str(text).split()).strip()
        if not audio_url or not text:
            continue
        item_id = f"{out_dir.name}_{idx + 1:03d}"
        item_dir = out_dir / item_id
        item_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(urllib.parse.urlparse(audio_url).path).suffix or ".wav"
        dest_audio = item_dir / f"audio{ext}"
        _http_download(audio_url, dest_audio, hf_token=hf_token)
        (item_dir / "truth.yaml").write_text(
            f"""id: {item_id}
audio_file: {dest_audio.name}
language: he
expected_speakers: 1
notes: "source={dataset_id}"
transcript: |
  [Speaker0]: {text}
""",
            encoding="utf-8",
        )
        saved += 1

    print(f"==> Saved {saved} clips from {dataset_id} into {out_dir.relative_to(REPO_ROOT)}")
    return 0


def cmd_fetch_public(args: argparse.Namespace) -> int:
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")
    base = REPO_ROOT / "eval_datasets" / "public"
    ds = args.dataset.lower()
    if ds == "fleurs-he":
        return _fetch_fleurs_he(base / "fleurs_he", limit=args.limit)
    if ds == "ivrit-whatsapp":
        return _fetch_ivrit_dataset("ivrit-ai/eval-whatsapp", base / "ivrit_whatsapp", limit=args.limit, hf_token=hf_token)
    if ds == "ivrit-eval-d1":
        return _fetch_ivrit_dataset("ivrit-ai/eval-d1", base / "ivrit_eval_d1", limit=args.limit, hf_token=hf_token)
    if ds == "ivrit-knesset":
        return _fetch_ivrit_dataset("ivrit-ai/knesset-committees", base / "ivrit_knesset", limit=args.limit, hf_token=hf_token)
    print(f"ERROR: Unknown dataset '{args.dataset}'", file=sys.stderr)
    return 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Recall Stage 1+2 AI Evaluation Suite")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run Recall's real AI pipeline on an eval suite")
    p_run.add_argument("--mode", choices=["device"], default="device")
    p_run.add_argument("--suite", required=True, help="Path to suite directory (e.g. eval_datasets/private)")
    p_run.add_argument("--only", default="", help="Comma-separated item IDs to run")
    p_run.add_argument("--tag", default="", help="Label for this run (e.g. pyannote_perturn)")
    p_run.add_argument("--stt", default="", help="Override STT model path on device")
    p_run.add_argument("--diar", default="", help="Override diarization model path on device, or 'none'")
    p_run.add_argument("--language", default="", help="Override default language")
    p_run.add_argument("--threads", type=int, default=0, help="Override thread count (0=auto)")
    p_run.add_argument("--no-voice-split", action="store_true", help="Disable VoiceSplit for A/B testing")
    p_run.add_argument("--decode-conditioning", action="store_true", help="Enable decode-time AGC conditioning")
    p_run.add_argument("--no-adaptive-leveling", action="store_true", help="Disable in-memory TelephonyAudioConditioner (raw+90Hz HPF only)")
    p_run.add_argument("--window-mode", choices=["super-window", "per-turn"], default="super-window", help="STT windowing strategy")
    p_run.add_argument("--use-owner", action="store_true", help="Use enrolled 'Me' voiceprint on device")
    p_run.add_argument("--reuse-stt", default="", help="Reuse cached timed words from a previous predictions.json (fast ~40s diarization-only eval)")
    p_run.add_argument("--skip-build", action="store_true", help="Reuse already-built debug + androidTest APKs")
    p_run.add_argument("--skip-install", action="store_true", help="Reuse already-installed debug + androidTest APKs on device")
    p_run.add_argument("--keep-debug", action="store_true", help="Do not reinstall fastRelease after run")
    p_run.add_argument("--save-baseline", action="store_true", help="Save this run as the suite baseline")
    p_run.add_argument("--compare-baseline", action="store_true", help="Compare against saved suite baseline")
    p_run.add_argument("--compare", default="", help="Compare & gate against a specific previous report or predictions JSON")
    p_run.add_argument("--strict-gate", action="store_true", help="Exit with code 2 if the per-call regression gate fails")
    p_run.add_argument("--show-errors", action="store_true", help="Print per-item REF vs HYP (local debug only!)")
    p_run.set_defaults(func=cmd_run)

    p_score = sub.add_parser("score", help="Re-score an existing predictions.json")
    p_score.add_argument("--suite", required=True)
    p_score.add_argument("--predictions", required=True)
    p_score.add_argument("--tag", default="")
    p_score.add_argument("--save-baseline", action="store_true")
    p_score.add_argument("--compare-baseline", action="store_true")
    p_score.add_argument("--compare", default="", help="Compare & gate against a specific previous report or predictions JSON")
    p_score.add_argument("--strict-gate", action="store_true", help="Exit with code 2 if the per-call regression gate fails")
    p_score.add_argument("--show-errors", action="store_true")
    p_score.set_defaults(func=cmd_score)

    p_list = sub.add_parser("list-phone", help="List recordings on connected Pixel (User 10)")
    p_list.add_argument("--limit", type=int, default=25)
    p_list.set_defaults(func=cmd_list_phone)

    p_pull = sub.add_parser("pull-private", help="Pull chosen recordings from Pixel into eval_datasets/private/")
    p_pull.add_argument("--names", required=True, help="Comma-separated indices (from list-phone) or filename substrings")
    p_pull.add_argument("--out", default=str(REPO_ROOT / "eval_datasets" / "private"))
    p_pull.set_defaults(func=cmd_pull_private)

    p_fetch = sub.add_parser("fetch-public", help="Fetch public Hebrew/multi-speaker eval datasets")
    p_fetch.add_argument("--dataset", required=True, choices=["fleurs-he", "ivrit-whatsapp", "ivrit-eval-d1", "ivrit-knesset"])
    p_fetch.add_argument("--limit", type=int, default=10)
    p_fetch.add_argument("--hf-token", default="", help="Hugging Face Read token (or set HF_TOKEN env var)")
    p_fetch.set_defaults(func=cmd_fetch_public)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

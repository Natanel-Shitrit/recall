# Speaker Detection, Diarization, Separation & Transcript-Speaker Alignment for Recall

> Deep technical audit, literature & ecosystem survey (2024–2026), alignment architecture analysis, and prioritized engineering roadmap for 100% offline mono cellular call speaker separation in **Recall** (Android `arm64-v8a`, GrapheneOS + hardware MTE, single native AI model in RAM at a time, Hebrew + English).
>
> Builds upon [ai-runtime-compatibility.md](ai-runtime-compatibility.md) (Pixel 6/9/10 runtime & MTE benchmarks) and [audio-stt-diarization-summary-quality.md](audio-stt-diarization-summary-quality.md) (PR #12 baseline DSP, hybrid `ivrit-ai` Whisper ONNX, and initial two-stage diarization).

---

## Executive Summary

Real-world testing of Recall on mono GrapheneOS Dialer call recordings (`.ogg`/Opus decoded to 16 kHz mono, primarily Hebrew + Hebrish) shows that while PR #12 improved speaker separation over stock `pyannote` INT8 + `FastClustering`, speaker attribution still lags what is achievable on-device.

A line-by-line audit of Recall's codebase (`AiEngines.kt`, `TranscriptChunker.kt`, `VoiceProfile.kt`, `CallProcessingCoordinator.kt`, `ModelCatalog.kt`), bytecode inspection of Recall's bundled `sherpa-onnx:2.0.3` AAR, comparison against sibling repo `longhand`, and a verified survey of 2024–2026 diarization research reveal **three core conclusions**:

1. **Recall is leaving major accuracy on the table due to concrete, fixable bugs in pure Kotlin — before changing any model.** We diagnosed **10 specific implementation defects/gaps**, including:
   - Exact `(startMs, endMs)` timestamp lookup in `AiEngines.kt` silently **dropping embeddings for every merged turn**, corrupting speaker voiceprints and silently disabling `VoiceSplitter` (`voices.size < 2`).
   - An unconditional `else` absorption branch in `SpeakerClusterConsolidator` (`TranscriptChunker.kt`) that **collapses `rawSpeakers=2 -> finalSpeakers=1`** whenever the quieter/shorter speaker has `< 2.0 s` clean speech and cosine similarity `>= 0.30` (very common on mono telephony).
   - `mergeOverlappingText` trimming leading words from `text` without trimming `result.tokens`/`result.timestamps` (`AiEngines.kt`), triggering proportional fallback in `SherpaTokenSegmenter` and **shifting word timestamps backward by up to 2 s** on overlapping windows.
   - The user's enrolled `"Me"` voiceprint (`VoiceProfileStore`) is **ignored during diarization and clustering**, only applied post-hoc after a quiet owner has already been swallowed into the remote caller.
   - `ModelCatalog.kt` currently downloads `Revai/reverb-diarization-v1`, which carries a **non-commercial research/evaluation license** (a licensing risk for MIT-licensed Recall).
2. **Modular segmentation + embedding + global probabilistic/anchored clustering + Viterbi word alignment remains the best on-device fit for 2026 mobile CPUs**, with **NVIDIA Streaming Sortformer v2.1** (`117.7M` params, `~129–142 MB` INT8 ONNX, recently added to `sherpa-onnx` upstream via PR #4032) as the strongest medium-term upgrade candidate for `<= 4`-speaker calls, and **ASR-guided phrase re-embedding** + **Viterbi HMM word-speaker decoding** as the biggest near-term reconciliation upgrade.
3. **Physical limits must be separated from software bugs.** On single-channel compressed cellular audio (narrowband/AMR-WB far-end + wideband near-end + handset echo cancellation + simultaneous crosstalk + `< 500 ms` backchannels like `"כן"` / `"אוקיי"`), even top cloud/research systems hit a practical **~8–15% DER** floor (and ~16–27% DER on zero-collar CALLHOME with overlaps). Full neural speech separation (`MossFormer2` / `SepFormer` / `TF-GridNet`) is **not** recommended on mobile CPU today due to compute cost and documented ASR degradation on non-overlapped speech.

---

## 1. Ground-Truth Audit of Recall's Current Pipeline

### 1.1 Current Dataflow in Recall

```mermaid
flowchart TD
    A["Call Audio URI (.ogg / .m4a)"] --> B["AudioWavDecoder.decodeTo16kMonoWav - StatefulSincResampler 16 kHz, skipConditioning=true"]
    B --> C["Silero VAD (silero_vad.onnx) - threshold=0.28f (released in finally)"]
    C --> D["Stage 1: OfflineSpeakerDiarization - reverb-diarization-v1 FP32 + TitaNet-Large, FastClustering"]
    D --> E["Stage 2: SpeakerEmbeddingExtractor - Re-embeds rawTurn without overlap excision + Centroid AHC"]
    E --> F["VoiceMatcher.buildSpeakerVoiceprints - BUG: exact (startMs,endMs) lookup drops merged turns"]
    F --> G["VoiceSplitter.resplit (turns >= 3s) - 1.5s win / 0.75s hop over overlapping turns"]
    G --> H["VadWindowBuilder.buildCoverageSafeWindows - 10-16s Whisper / 35-55s Parakeet"]
    H --> I["STT: OfflineRecognizer (ivrit-ai Whisper / Parakeet) - Per-window SherpaTokenSegmenter"]
    I --> J["Post-hoc VoiceMatcher.pickOwner - Matches 'Me' AFTER clustering already finished"]
```

### 1.2 Verified `sherpa-onnx:2.0.3` API Surface (Inspected via `javap` on Cached AAR)

Inspecting `classes.jar` inside Recall's cached `sherpa-onnx-2.0.3.aar` confirms the exact native capabilities already available with zero APK size increase — and the exact boundaries of the API:

| Class / API in `sherpa-onnx:2.0.3` | Verified Capabilities | Verified Limitations Relevant to Recall |
|---|---|---|
| `OfflineSpeakerDiarization` | `process(float[])`, `processWithCallback(...)`; wraps `OfflineSpeakerSegmentationPyannoteModelConfig(model, windowShiftRatio)`, `SpeakerEmbeddingExtractorConfig`, `FastClusteringConfig(numClusters, threshold, computeConfidence)`, `minDurationOn`, `minDurationOff`. Returns `OfflineSpeakerDiarizationSegment(start, end, speaker, confidence)`. | **Discards raw frame-level powerset posteriors** (17 ms resolution) and intermediate per-chunk embeddings; exposes only discrete segments after `fastcluster` C++ hierarchical clustering. No VBx, no PLDA, no speaker-prior/must-link constraints. **Does NOT include Sortformer / Nemotron-3-Diarization** (added later upstream in `sherpa-onnx` PR #4032). |
| `SpeakerEmbeddingExtractor` | `createStream()`, `acceptWaveform()`, `inputFinished()`, `isReady()`, `compute()`, `dim()`. Supports NeMo TitaNet, WeSpeaker (ResNet34/293, CAM++), and 3D-Speaker (CAM++, ERes2Net/V2) ONNX models. | Single-stream CPU extraction; no native batched GPU/NPU path in current AAR. |
| `SpeakerEmbeddingManager` | `add(name, vec / vec[])`, `remove`, `search(vec, threshold)`, `verify(name, vec, threshold)`. | Simple cosine lookup; Recall's pure-Kotlin `VoiceMatcher` already adds margin checking (`OWNER_MIN_MARGIN = 0.15f`), which `SpeakerEmbeddingManager` lacks. |
| `Vad` | Supports **both** `SileroVadModelConfig` AND `TenVadModelConfig` (`compute(float[])`, `acceptWaveform`, `flush`). | TEN VAD is already supported in `2.0.3` if we ever want to benchmark it against Silero VAD. |
| `ForcedAligner` | `ForcedAlignerConfig(modelDir, lexicon, options)` returning `ForcedAlignmentResult(duration, tiers, textGrid)`. | **Kaldi GMM/HMM MFA backend (`final.alimdl`, `tree`, `phones.txt`)**, NOT a neural Wav2Vec2/MMS CTC aligner. Requires a Hebrew MFA acoustic model + pronunciation lexicon. |
| `OfflineSpeechDenoiser` / `OnlineSpeechDenoiser` | `GTCRN`, `DPDFNet`, `VoxLock` single-channel denoisers. | Single-speaker enhancement only — **no multi-speaker source separation** (`MossFormer2` / `SepFormer`) API exists in `sherpa-onnx:2.0.3`. |
| `OfflineRecognizerResult` | `text`, `tokens[]`, `timestamps[]`, `durations[]`, `words[]`, `lang`, `emotion`, `event`. | For Whisper BPE in Hebrew, `tokens[i]` splits 2-byte UTF-8 letters across JNI (`U+FFFD`), while `text` is intact (already handled in `SherpaTokenSegmenter`). |

### 1.3 Ten Concrete Bugs, Gaps & Risks Diagnosed in Recall's Code

1. **Exact-span lookup silently drops embeddings for merged turns (`AiEngines.kt:426-437`) — HIGH SEVERITY BUG:**
   - `consolidateAndVoiceSplit` stores turn embeddings in `rawBySpan[rt.startMs to rt.endMs] = emb`.
   - Inside `SpeakerClusterConsolidator.consolidate(...)` (`TranscriptChunker.kt:1237-1241`), adjacent same-speaker turns with gaps `<= 300 ms` are merged (`endMs = maxOf(prev.endMs, t.endMs)`), changing their `(startMs, endMs)` keys.
   - When `AiEngines.kt:433-436` looks up `rawBySpan[ct.startMs to ct.endMs]`, **every merged turn misses the map**. Since long multi-sentence turns are the ones most likely to be merged across brief pauses, `VoiceMatcher.buildSpeakerVoiceprints` loses the highest-quality voiceprint audio — and if a speaker has *only* merged turns, their voiceprint is omitted entirely, leaving `voices.size < 2` and **silently skipping `VoiceSplitter`** (`AiEngines.kt:439`) as well as breaking `"Me"` detection!
2. **Short-call / quiet-caller collapse (`rawSpeakers=2 -> finalSpeakers=1`) (`TranscriptChunker.kt:1150-1180`) — HIGH SEVERITY BUG:**
   - A cluster only qualifies for `major` if `cleanMs >= 2_000L || anchorEmbCount >= 2` (`cleanMs` only counts turns `>= 600 ms` with `< 25%` overlap).
   - Any speaker below that bar enters `micro`. Promotion via `isDistinctRealSpeaker` requires `m.cleanMs >= 1_000L && bestMajor.second < 0.30f`. On mono cellular calls with `TitaNet-Large`, two genuinely distinct speakers (especially same gender or with mild handset echo) routinely score `0.30–0.48` cosine similarity.
   - Worse, the fallback branch at `TranscriptChunker.kt:1170-1173` **unconditionally absorbs every non-promoted micro-cluster**, even when `bestMajor.second < absorbMinSim (0.35f)` — `absorbMinSim` only chooses *which* major speaker absorbs it, never preventing absorption!
   - Additionally, Stage 1 AHC (`TranscriptChunker.kt:1127-1148`) computes `cosine(ci, cj)` between **L2-normalized centroids** rather than true average linkage (unnormalized mean of unit vectors, as used in Longhand's `SpeakerResolver.kt:160-182`). Normalizing centroids shrinks intra-cluster variance and inflates inter-cluster similarity, causing premature merges at `mergeSimThreshold = 0.58f`.
3. **`"Me"` voiceprint is post-hoc only, never anchoring diarization (`CallProcessingCoordinator.kt:539-546`) — HIGH IMPACT GAP:**
   - `LocalAiRuntime.transcribe(...)` does not accept `ownerVoiceprint: FloatArray?`. On calls where the user mostly listens (e.g., bank, doctor, customer service) and speaks only brief replies (`0.5–1.8 s`), `SpeakerClusterConsolidator` swallows the user's cluster into the remote caller *before* `VoiceMatcher.pickOwner` ever runs.
   - Contrast with sibling repo Longhand (`SpeakerResolver.kt:91-104`), which passes `owner: FloatArray?` directly into cluster resolution so any cluster matching the owner (`>= 0.50`, margin `>= 0.15` over non-owner anchors) is protected as its own speaker even with just `0.5 s` of clean speech.
4. **Overlap-contaminated turn embeddings & 10 s truncation (`AiEngines.kt:386-419`) — MEDIUM-HIGH IMPACT GAP:**
   - `consolidateAndVoiceSplit` extracts embeddings from raw `[t.startMs, t.endMs]` intervals **without excising regions where another speaker overlaps**. A turn with 20% crosstalk passes `isCleanAnchor` (`< 25%`) yet produces a hybrid embedding pulled toward the other caller, increasing false merges.
   - Furthermore, the sub-window loop caps at `count < 6` (`AiEngines.kt:399`), ignoring everything after the first `~10 s` of a long turn (e.g., if the start was muffled or overlapped). Compare Longhand's `SpeakerResolver.cleanParts(spans)` (`SpeakerResolver.kt:199-231`), which subtracts all overlapping spans geometrically and concatenates up to 15 s of the longest clean non-overlapping pieces.
5. **`VoiceSplitter` runs on overlapping turns without pause/word awareness (`VoiceProfile.kt:93-259`, `AiEngines.kt:439-454`) — MEDIUM IMPACT GAP:**
   - `SpeakerClusterConsolidator` preserves simultaneous overlapping turns from `reverb` powerset segmentation. `VoiceSplitter` then slides `1.5 s` windows (`0.75 s` hop, `0.25 s` cells) over every turn `>= 3 s` — including segments where another speaker is already marked as talking over that turn — potentially creating duplicate overlapping turns for the same speaker.
   - Its `1.5 s` window / `0.75 s` hop produces `±375–750 ms` quantization jitter on the detected switch point and does not snap to audio pauses or ASR word boundaries.
6. **Overlap-dedup word-timestamp shift bug (`AiEngines.kt:673-694`, `535-556` + `TranscriptChunker.kt:158-170`) — HIGH SEVERITY BUG:**
   - When an unbroken monologue exceeds `16 s` (Whisper) or `55 s` (Parakeet), `VadWindowBuilder` creates a `2 s` overlapping window. `AiEngines.kt:673-681` calls `TranscriptPostProcessor.mergeOverlappingText` and trims the duplicated *leading* words from `text` — **but passes the untrimmed `result.tokens` and `result.timestamps` to `SherpaTokenSegmenter.toSpeakerAttributedSegments`**.
   - Because `cleanWords.size < tokenSpans.size`, `alignWordsToTokenTimestamps` falls back to proportional index mapping `(i * nSpans) / nWords` (`TranscriptChunker.kt:163-168`), mapping the first *new* word onto `tokenSpans[0]` (up to **2 seconds too early**!) and linearly distorting every word timestamp in that window — directly corrupting speaker assignment and tap-to-seek!
7. **Per-window greedy alignment & punctuation over-weighting (`AiEngines.kt:687`, `TranscriptChunker.kt:268-485`) — MEDIUM-HIGH IMPACT GAP:**
   - `SherpaTokenSegmenter.toSpeakerAttributedSegments` runs independently on each `10–16 s` window, so 1-word hysteresis and `snapSpeakerTransitionsToBoundaries` are blind across window boundaries, and same-speaker speech split across a window seam cannot merge cleanly.
   - `boundaryScore` (`TranscriptChunker.kt:413-421`) assigns `100.0` to `.?!` vs a cap of `45.0` for real acoustic pauses. On Hebrew cellular audio, Whisper frequently omits `?`/`.` at fast speaker turns or inserts spurious periods mid-turn; over-weighting punctuation causes valid acoustic turn switches to snap onto wrong words.
   - `diarizationSpeakers` passed into `runSpeakerDiarization` is `@Suppress("UNUSED_PARAMETER")` (`AiEngines.kt:262`).
8. **Single WAV with `skipConditioning = true` by default conflates Diarization & STT audio needs (`CallProcessingCoordinator.kt:121, 168, 462`) — MEDIUM IMPACT GAP:**
   - Recall v2 defaults `skipConditioning = true` everywhere, disabling `TelephonyAudioConditioner` for both diarization and STT. As detailed in §2.3, heavy syllabic AGC (`+22 dB / -14 dB`) *should* stay off for speaker embeddings, whereas a gentle 90 Hz HPF is benign/helpful for both and mild loudness leveling can rescue quiet far-end voices (`-35 dBFS`) for Whisper's per-30s `-8.0` log-Mel clamp. Feeding one identical buffer to all stages prevents optimizing each stage's signal conditioning independently.
9. **Redundant native embedding extraction (`AiEngines.kt:272-313` vs `360-458`) — PERFORMANCE WASTE:**
   - `OfflineSpeakerDiarization` runs `TitaNet-Large` (101 MB) over every local segmentation window inside C++, throws away those embeddings, unloads `OfflineSpeakerDiarization`, then reloads `SpeakerEmbeddingExtractor` in Kotlin to re-run `TitaNet-Large` across every turn and every `VoiceSplitter` sliding window — roughly doubling diarization CPU time.
10. **Non-commercial model license in `ModelCatalog.kt` & evaluation harness blind spot (`ModelCatalog.kt:147`, `tools/eval_hebrew.py`) — COMPLIANCE & ENGINEERING RISK:**
    - `ModelCatalog.DIARIZATION` downloads `Revai/reverb-diarization-v1` (`csukuangfj/sherpa-onnx-reverb-diarization-v1`), whose upstream license is **Rev's Non-Commercial Research/Evaluation License** (restricting commercial distribution/SaaS without a separate license from Rev). Even though Recall is MIT-licensed and free, distributing/pointing users to non-commercial weights creates legal ambiguity compared to MIT (`pyannote/segmentation-3.0`) or CC-BY-4.0 (`pyannote/speaker-diarization-community-1`, `TitaNet`, `WeSpeaker`).
    - `tools/eval_hebrew.py` only evaluates WER/CER and boolean `ref_speakers == hyp_speakers`; it does **not** measure DER, JER, WDER, or cpWER, making threshold tuning guesswork.

---

## 2. Survey & Comparison of Speaker Detection, Diarization & Separation Paradigms (2024–2026)

### 2.1 Modular Segmentation + Embedding + Clustering Pipelines

Modular pipelines decompose diarization into (1) local neural segmentation (VAD + speaker change + overlap via powerset classes on 5–10 s sliding windows), (2) speaker embedding extraction on clean single-speaker sub-segments, and (3) global clustering across the full recording.

#### A. Local Neural Segmentation Models

| Model | Architecture & Params | ONNX Size | Verified Benchmarks (DER / WDER) | License | Mobile ONNX / `sherpa-onnx` Status |
|---|---|---|---|---|---|
| **`pyannote/segmentation-3.0`** ([HF](https://huggingface.co/pyannote/segmentation-3.0), [Plaquet & Bredin 2023](https://arxiv.org/abs/2305.11547)) | SincNet + 4× BiLSTM + 7-class powerset (up to 3 local speakers, 2 simultaneous); ~1.5M params | **5.99 MB** (FP32, verified in `longhand/Models.kt`) | Pipeline `3.1` DER (0 s collar, incl. overlap): AMI-SDM **22.7%**, AMI-IHM **18.8%**, CALLHOME Pt2 **28.5%**, VoxConverse **11.2%**, AISHELL-4 **12.2%**, AliMeeting **24.5%** ([pyannote card](https://huggingface.co/pyannote/speaker-diarization-community-1)) | **MIT** (gated HF download; `csukuangfj` mirror available) | **Native drop-in** in `sherpa-onnx:2.0.3`. Fast on mobile CPU. |
| **`Revai/reverb-diarization-v1`** ([HF](https://huggingface.co/Revai/reverb-diarization-v1), [arXiv:2410.03930](https://arxiv.org/abs/2410.03930)) | Identical to `pyannote/segmentation-3.0` (SincNet + BiLSTM, ~2.2M params) fine-tuned 17 epochs on **26,000 h** conversational audio | **9.51 MB** (FP32, verified in `ModelCatalog.kt`) | **16.5% relative WDER reduction** vs `pyannote 3.0`: Earnings21 WDER **0.047** (vs 0.051), Rev16 WDER **0.077** (vs 0.090) (English broadcast/earnings/podcast; telephony/Hebrew unverified) | **Rev Non-Commercial Research/Eval** | **Currently used in Recall** (`sherpa-onnx:2.0.3` drop-in). License caution! |
| **`Revai/reverb-diarization-v2`** ([arXiv:2410.03930](https://arxiv.org/abs/2410.03930)) | Replaces SincNet front-end with **WavLM** encoder | Not officially exported for `sherpa-onnx` (~300+ MB FP32 expected) | Higher accuracy than v1 in Reverb paper | **Rev Non-Commercial** | Not supported by `sherpa-onnx` pyannote loader; heavy on mobile CPU. |
| **`pyannote/speaker-diarization-community-1`** ([HF](https://huggingface.co/pyannote/speaker-diarization-community-1), `pyannote.audio 4.0`) | Upgraded powerset segmentation + WeSpeaker ResNet (256-dim, 80-bin fbank) + **PLDA + VBx** (`Fa=0.07, Fb=0.8, thr=0.6`) + **Exclusive Speaker Diarization** output | **~27 MB** total core PyTorch weights (unverified ONNX export size) | Zero-collar DER incl. overlap: AMI-SDM **19.9%** (-2.8), AMI-IHM **17.0%** (-1.8), CALLHOME Pt2 **26.7%** (-1.8), AliMeeting **20.3%** (-4.2), AISHELL-4 **11.7%**, VoxConverse **11.2%**, AVA-AVD **44.6%** (-5.1) | **CC-BY-4.0** (gated HF download; commercial use allowed w/ attribution) | Segmentation/embedding ONNX exportable, but `sherpa-onnx:2.0.3` lacks native VBx+PLDA & exclusive-track decoder (would need Kotlin VBx/PLDA or custom ORT). |
| **`BUTSpeechFIT/DiariZen`** (`diarizen-wavlm-large-s80-md` / `base-s80`) ([GitHub](https://github.com/BUTSpeechFIT/DiariZen), [HF](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md)) | Structurally pruned **WavLM-Large** (80% sparsity: 316.6M → **63.3M** params) + Conformer + powerset + WeSpeaker + **VBx** | Unverified ONNX (~250 MB FP32 / ~65 MB INT8 est.) | Zero-collar DER incl. overlap (`large-s80-md` / `v2`): AMI-SDM **14.0% / 13.9%**, AISHELL-4 **9.8% / 10.1%**, AliMeeting **12.5% / 10.8%**, DIHARD3 full **14.5%**, VoxConverse **9.2% / 9.1%**, MSDWild **15.6%** (No CALLHOME score published on model card) | Code **MIT**; **Weights CC-BY-NC-4.0** (non-commercial!) | Not supported by `sherpa-onnx`; 63M WavLM+Conformer is heavy on mobile CPU; **non-commercial weights** block commercial/permissive distribution. |

> **Critical Benchmark Caveat:** Almost all public benchmarks above are **English or Mandarin wideband/meeting/broadcast** datasets (AMI, VoxConverse, AISHELL-4, AliMeeting, Earnings21). Only **CALLHOME** (8 kHz narrowband telephony, multi-language) and **DIHARD III** (includes CTS telephone subset) directly reflect cellular telephony — and **no public benchmark evaluates Modern Hebrew cellular calls**. Notice how even `pyannote community-1` scores **26.7% DER** on zero-collar CALLHOME Part 2!

#### B. Speaker Embedding Models

| Model | Architecture & Params | Dim | Verified Vox1-O EER (Wideband English) | Telephony / Short-Utterance Notes | `sherpa-onnx` ONNX Size & Availability | License |
|---|---|---|---|---|---|---|
| **`NVIDIA TitaNet-Large`** (`nemo_en_titanet_large.onnx`) ([HF](https://huggingface.co/nvidia/speakerverification_en_titanet_large), [Koluguri et al. 2022](https://arxiv.org/abs/2110.04410)) | 1D Depthwise-Separable Conv + SE + Channel-Attention Stats Pooling; ~23–25M params | 192 | **~0.66%** | **Explicitly trained on telephony** (Switchboard, Fisher, NIST SRE 04–10) + VoxCeleb + RIR noise. Strong telephony domain match! | **101.4 MB** FP32 (verified in `ModelCatalog.kt`, currently used in Recall) | **CC-BY-4.0** |
| **`NVIDIA TitaNet-Small`** (`nemo_en_titanet_small.onnx`) | Scaled-down TitaNet; ~6.4M params | 192 | ~1.1% (lower than Large) | Same telephony training mix; ~2.5× faster & smaller (used by Longhand) | **40.3 MB** FP32 (verified in `longhand/Models.kt`) | **CC-BY-4.0** |
| **`WeSpeaker ResNet293-LM`** (`wespeaker_en_voxceleb_resnet293_LM.onnx`) ([HF](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM), [WeSpeaker](https://github.com/wenet-e2e/wespeaker)) | Deep 2D ResNet293 + TSTP + Large-Margin (LM) fine-tuning | 256 | **0.447%** (w/ AS-Norm) | Trained on VoxCeleb2 (wideband); LM excels on `> 3 s` turns and separates similar-pitch voices; **telephony narrowband untested vs TitaNet** | **~114 MB** FP32 (official `sherpa-onnx` release) | Code **Apache 2.0**; weights **CC-BY-4.0** |
| **`WeSpeaker ResNet34-LM`** (`wespeaker_en_voxceleb_resnet34_LM.onnx`) ([WeSpeaker](https://github.com/wenet-e2e/wespeaker)) | 2D ResNet34 + TSTP + LM (~6.6M params) | 256 | **0.723%** (w/ AS-Norm) | Fast & compact; backbone used inside `pyannote 3.1`/`community-1` | **~26.5 MB** FP32 (official `sherpa-onnx` release) | Code **Apache 2.0**; weights **CC-BY-4.0** |
| **`WeSpeaker SimAM-ResNet34`** ([WeSpeaker](https://github.com/wenet-e2e/wespeaker)) | ResNet34 + parameter-free 3D SimAM attention + ASP | 256 | **0.643–0.675%** | Parameter-free attention improves short/noisy frames | Not in default `sherpa-onnx` release (exportable) | Code **Apache 2.0**; weights **CC-BY-4.0** |
| **`3D-Speaker CAM++`** (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`) ([3D-Speaker](https://github.com/modelscope/3D-Speaker), [Wang et al. 2023](https://arxiv.org/abs/2303.00332)) | D-TDNN + Context-Aware Masking (CAM); **~7.2M params** | 192/512 | **0.65%** (Vox1-O cosine) | Very fast on CPU (2–3× faster than ResNet293/TitaNet-Large), strong accuracy-per-FLOP; VoxCeleb wideband trained | **~27 MB** FP32 (official `sherpa-onnx` release) | Code **Apache 2.0**; VoxCeleb weights CC |
| **`3D-Speaker ERes2NetV2`** ([3D-Speaker](https://github.com/modelscope/3D-Speaker), [Chen et al. 2024](https://arxiv.org/abs/2406.02167)) | Multi-scale bottom-up/top-down 2D Res2Net; **~17.8M params** | 192 | **0.61%** (Vox1-O; **0.98%** at 3 s, **1.48%** at 2 s) | Specifically engineered for **short utterances** (2–3 s), critical for rapid call turn-taking; note `sherpa-onnx` release mostly hosts `zh-cn` weights — check English/multilingual export! | Available in `sherpa-onnx` (`zh-cn`); English VoxCeleb export needs verification | Code **Apache 2.0**; weights per corpus |
| **`ReDimNet` / `ReDimNet2`** ([IDRnD/redimnet](https://github.com/IDRnD/redimnet), [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2)) | 2D↔1D dimension-reshaping network; **1.1M (B0)** to **12.3M (B6)** params (`0.33–13.05 GMACs`) | 192 | **B0: 1.04%**, **B3: 0.42%**, **B6-LM: 0.23–0.29%** (SOTA on VoxCeleb1!) | Best parameter-efficiency in 2025–2026; community ONNX exports exist (`redimnet2-b3-onnx`), but **NOT yet supported natively by `sherpa-onnx` `SpeakerEmbeddingExtractor`** (custom 2D↔1D ops + mel frontend needed) | Community ONNX only (not `sherpa-onnx` drop-in yet) | **MIT** |

> **Key Takeaway on Embeddings for Recall:** `TitaNet-Large` remains uniquely advantageous for cellular calls because it was explicitly trained on **Switchboard + Fisher + NIST SRE telephony**, not just clean YouTube VoxCeleb. However, **A/B testing `WeSpeaker ResNet293-LM` (114 MB) and `3D-Speaker CAM++ EN` (27 MB)** as drop-in `sherpa-onnx` replacements on real Hebrew cellular calls is zero-code-effort and high value. Long-term, **`ReDimNet2-B3` (MIT, 0.42% Vox1-O EER, ~5M params)** is the architecture to watch if `sherpa-onnx` adds support or if Recall ever calls ONNX Runtime directly.

#### C. Clustering Backends (Why Clustering Matters More Than Most Teams Realize)

1. **`sherpa-onnx` `FastClustering` (C++ `fastcluster`):**
   - Uses Daniel Müllner's `fastcluster` library (`sherpa-onnx/csrc/fast-clustering.cc`) for agglomerative hierarchical clustering (average linkage / UPGMA) on L2-normalized embeddings, cutting the dendrogram either at `num_clusters` or at distance `threshold`.
   - **Fatal flaw for real phone calls:** No `min_cluster_size` outlier absorption, no temporal transition continuity (treats turns as an unordered bag of vectors), no channel/variance modeling, and no support for enrolled-speaker constraints.
2. **True Average-Linkage AHC (Unnormalized Unit-Mean Dot Product):**
   - Used in Longhand's `SpeakerResolver.kt:160-182`. If each cluster stores the **unnormalized** weighted average $\bar{\mathbf{u}}_A = \frac{1}{W_A}\sum_{i \in A} w_i \hat{\mathbf{x}}_i$ of L2-normalized turn embeddings, then $\bar{\mathbf{u}}_A \cdot \bar{\mathbf{u}}_B$ equals the **exact weighted average pairwise cosine similarity** across all member pairs between $A$ and $B$!
   - By contrast, Recall's `SpeakerClusterConsolidator` L2-normalizes each cluster centroid (`l2Normalize(...)`), which divides by $\|\bar{\mathbf{u}}_A\| < 1$, artificially boosting inter-cluster similarity as clusters grow and causing false merges.
3. **VBx — Variational Bayes HMM Clustering over x-vectors ([Landini et al., *Computer Speech & Language* 2022](https://arxiv.org/abs/2012.14952)):**
   - Why `pyannote community-1`, `DiariZen`, and BUT Speech@FIT all switched from AHC to **VBx**: VBx models a conversation as a Bayesian Hidden Markov Model where each hidden state $s$ is a speaker with a latent speaker vector $\mathbf{y}_s \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, observations $\mathbf{x}_t$ follow a PLDA/diagonal-covariance Gaussian $\mathcal{N}(\mathbf{V}\mathbf{y}_s, \mathbf{I})$, and speaker switches incur a loop probability $P_{\text{loop}}$ (temporal smoothness). Crucially, VBx includes an **Automatic Relevance Determination (ARD)** speaker-prior weight $\pi_s$ (controlled by hyperparameters $F_a, F_b$, e.g. `Fa=0.07, Fb=0.8` in `community-1`) that **automatically prunes redundant phantom clusters to zero** without hard `min_cluster_size` heuristics!
   - **Can Recall implement VBx in pure Kotlin (~120–180 lines)? YES — with one important caveat:** Full PLDA-VBx requires a pretrained whitening + LDA + diagonalized PLDA matrix $(\mathbf{\mu}, \mathbf{W}, \boldsymbol{\Phi})$ trained on a large corpus of embeddings extracted by the *exact* same embedding model (e.g. TitaNet-Large). Without an offline-fitted PLDA matrix, you can still implement **Spherical / Isotropic VB-HMM** (equivalent to von Mises-Fisher / diagonal-covariance VBx with scalar within/between-speaker ratio $\phi$ calibrated on L2-normalized centered embeddings) in ~150 lines of pure Kotlin — getting both temporal HMM smoothness and Bayesian phantom-cluster pruning in `< 5 ms` per call! (Or, even better, fit a tiny `192×128` PLDA matrix offline on VoxCeleb/Switchboard `TitaNet-Large` embeddings — only ~100 KB — and bundle it as an asset!)
4. **Normalized Maximum Eigengap Spectral Clustering (NME-SC, [Park et al. 2019](https://arxiv.org/abs/1903.00561) / NeMo):**
   - Automatically picks the $p$-nearest-neighbor affinity sparsification parameter and estimates speaker count $K$ via the maximum eigengap of the normalized graph Laplacian. Works well for `K >= 2` on longer meetings (`>= 30` turns), but is **notoriously unreliable at distinguishing $K=1$ vs $K=2$** (eigengap is ill-defined for $K=1$) and noisy on short 15–45 s phone calls with only 4–10 turns. Therefore, **Anchored Average-Linkage AHC or Spherical/PLDA VB-HMM** is strictly better suited to mobile phone calls than NME-SC.

---

### 2.2 End-to-End Neural Diarization (EEND), Sortformer & NeMo MSDD

| Model / Architecture | Core Mechanism | Max Speakers | Params & ONNX Size | Verified Benchmarks (DER) | License | Mobile CPU Feasibility |
|---|---|---|---|---|---|---|
| **NVIDIA `diar_streaming_sortformer_4spk-v2` / `v2.1` & `Nemotron-3-Diarization`** ([arXiv:2409.06656](https://arxiv.org/abs/2409.06656), [arXiv:2507.18446](https://arxiv.org/abs/2507.18446), [HF Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1), [HF Nemotron-3](https://huggingface.co/nvidia/Nemotron-3-Diarization)) | Fast-Conformer + Transformer (or Nemotron-3 pure Transformer + 10 ms upsampler) + **Sort Loss / Arrival-Time Ordering (ATO)** + **Arrival-Order Speaker Cache (AOSC)** + FIFO queue. Maps audio directly to multi-speaker frame probabilities (handles overlap natively, zero clustering!). | **4 speakers** (`v2.1`) / **8 speakers** (`Nemotron-3`) | **117.7M params**; **469–492 MB** FP32 / **129–142 MB** INT8 ONNX | **CALLHOME Pt2 (0.25 s collar):** 2-spk **5.68–6.57%**, 3-spk **10.05–10.41%**, 4-spk **12.36–12.44%** (vs 26–28% for `pyannote`/`Reverb`!). **DIHARD III Eval (0.0 s collar, w/ overlap):** 1–4 spk **13.24%**, full **18.91%**. | **NVIDIA Open Model License / OpenMDW-1.1** (commercial use allowed w/ attribution) | **Top Tier B upgrade!** `~135 MB` INT8 fits Recall's single-model RAM budget. Open upstream PR **`k2-fsa/sherpa-onnx` #4032** adds `Nemotron-3-Diarization` (8-speaker Sortformer) C++/JNI support (or runnable via `onnxruntime-android` directly). |
| **NVIDIA NeMo MSDD** ([Park et al. 2022](https://arxiv.org/abs/2203.15974), [NeMo Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/models.html)) | VAD (MarbleNet) → 5-scale TitaNet embeddings (`[1.5, 1.25, 1.0, 0.75, 0.5] s`) → NME-SC init → **Dynamic Scale Weighting (DSW)** neural decoder predicting frame-level multi-speaker sigmoid probabilities. | Variable (initialized by clustering) | MarbleNet + TitaNet-Large (~101 MB) + MSDD decoder (~25 MB) | Strong telephony SOTA on CALLHOME & Fisher when paired with TitaNet; handles rapid turn-taking & overlaps cleanly. | **CC-BY-4.0 / Apache 2.0** (NeMo) | **Poor fit for mobile CPU:** Extracting 5 overlapping scales of TitaNet embeddings across the entire call multiplies embedding CPU time by **~5×** (`~20–40 s` per 3-min call on phone CPU), and no `sherpa-onnx` C++ runtime exists. |
| **EEND-EDA** ([Horiguchi et al. 2020](https://arxiv.org/abs/2005.09921)) / **EEND-VC** ([Kinoshita et al. 2021](https://arxiv.org/abs/2010.13366)) / **LS-EEND** ([Liang & Li 2024](https://arxiv.org/abs/2410.06670)) | EEND-EDA: LSTM attractors for variable speakers. EEND-VC: local EEND chunks + global clustering (architectural ancestor of pyannote 3.x). LS-EEND: linear-complexity Retention (RetNet) + online attractors for streaming up to 8+ speakers. | Variable (LS-EEND 8+) | Research PyTorch models (typically 5–20M params; no standard ONNX releases) | Strong on CALLHOME / DIHARD in academic papers, but sensitive to simulated→real domain shift. | Research repos (MIT / Apache / mixed; no production weights) | Academic reference only — `pyannote`/`Reverb` already operationalize EEND-VC, and `Sortformer v2.1` operationalizes streaming EEND at production scale. |
| **`pyannote/precision-2`** ([pyannoteAI](https://www.pyannote.ai/)) | Commercial closed-weight upgrade over `community-1` | Variable | Proprietary cloud/on-prem container | CALLHOME Pt2 **16.6%** (vs 26.7% `community-1`), AMI-SDM **15.6%**, VoxConverse **8.5%** | **Proprietary / Paid** | **Out of scope** for 100% offline MIT Recall (useful strictly as an upper-bound reference!). |

> **Why Sortformer v2.1 Is a Standout Future Option for Recall:** Phone calls are overwhelmingly **2 speakers** (occasionally 3–4 on speakerphone or call transfer), which sits squarely inside Sortformer's 4-speaker sweet spot (`6.57%` DER on 2-speaker CALLHOME!). Because `k2-fsa/sherpa-onnx` already merged Sortformer C++ support (PR #4032), upgrading Recall's `sherpa-onnx` AAR in a future PR will let us A/B test `diar_streaming_sortformer_4spk-v2.1` INT8 (`~135 MB`) directly on Pixel hardware — while keeping modular segmentation + embedding as the fallback (or pairing Sortformer turns with `TitaNet` *only* for `"Me"` voiceprint identification!).

---

### 2.3 Acoustic Channel & Telephony-Specific Cues (Mono Cellular Audio)

GrapheneOS's native Dialer records a **mono mix** combining two fundamentally different acoustic paths:
- **Near-end (phone owner):** Local MEMS microphone, wideband (`50–8000+ Hz`), close-talk SNR, relatively high peak level (`-12` to `-6 dBFS`).
- **Far-end (remote caller):** Cellular/VoLTE voice codec — either **AMR-NB (`300–3400 Hz`, 8 kHz effective)** or **AMR-WB / EVS (`50–7000 Hz`)** — plus carrier jitter/packet loss, handset Acoustic Echo Cancellation (AEC) ducking, and often **15–30 dB quieter** (`-35` to `-20 dBFS`).

#### Does Telephony DSP / AGC Help or Hurt Diarization vs. STT?

Verified speaker-recognition and telephony literature (e.g., research on AGC, DRC, and channel mismatch in x-vector/ECAPA-TDNN/TitaNet systems) reveals a **critical asymmetry** between STT and speaker diarization:

| Stage | Effect of Aggressive Syllabic AGC / DRC (`TelephonyAudioConditioner`: `+22 dB / -14 dB`, 12 ms attack) | Optimal Conditioning |
|---|---|---|
| **Speaker Embeddings (`TitaNet` / `WeSpeaker` / `CAM++`)** | **Often HURTS.** Non-linear dynamic gain tracking flattens formant transients, pumps background noise during quiet syllables, and changes spectral tilt depending on whether the speaker was loud or soft in the prior 180 ms — pushing *the same speaker's* turns apart in embedding space (causing over-segmentation / speaker splits) and shifting embeddings away from stored `"Me"` voiceprints. | **Raw 16 kHz sinc-resampled PCM + gentle 90 Hz Butterworth HPF ONLY** (linear, time-invariant; strips DC/hum without altering relative dynamics or vocal-tract timbre). |
| **Segmentation (`reverb` / `pyannote`) & Silero VAD** | **Mixed:** Loudness mismatch (`25–30 dB` gap) can make very quiet far-end callers (`< -35 dBFS`) drop below segmentation/VAD thresholds; however, fast syllabic AGC (`12 ms` attack) can boost comfort noise/bleed into false alarms and obscure the loudness jump that helps segmenters spot speaker transitions! | **Gentle global/slow-window peak/RMS normalization** (or raw + 90 Hz HPF when p50 > -30 dBFS; slow utterance-level boost only if very quiet). *Needs empirical A/B test on real calls.* |
| **Whisper STT (`ivrit-ai` Turbo)** | **Helps quiet far-end callers** because Whisper normalizes log-Mel spectrograms globally per 30 s window (`clamp(log10(mel), max - 8.0)`), so a `-6 dBFS` near-end voice crushes a `-32 dBFS` far-end caller into silence unless leveled. | **Soft-gated leveling ONLY when dynamic range spread (`p90Db - p50Db`) is large** or on quiet windows — never blindly distorting already well-leveled calls. |

**Architectural Implication:** Recall should decode **once** to raw 16 kHz sinc-resampled PCM (+ optional 90 Hz linear HPF) for **speaker embeddings**, and apply any adaptive loudness leveling strictly in-memory for **Whisper STT** (and optionally A/B test gentle normalization for segmentation). Never feed heavy syllabic DRC into `SpeakerEmbeddingExtractor`!

#### Can Bandwidth / Spectral-Tilt Cues Separate Near-End vs. Far-End?

- On classic AMR-NB calls (`300–3400 Hz`), the near-end voice contains significant fricative/harmonic energy in **`3.8–7.5 kHz`**, while the far-end voice drops by `20–40 dB` above `3.5 kHz`. Computing a lightweight per-turn **high-band energy ratio** $R_{\text{HB}} = E_{3.8\text{–}7.2\text{kHz}} / E_{0.3\text{–}3.4\text{kHz}}$ (in pure Kotlin via a 2-biquad filterbank, `< 2 ms` per call) can sharply distinguish near-end from far-end on narrowband calls.
- **Why this MUST be a weak auxiliary cue (NOT a hard rule):**
  1. Modern **VoLTE / EVS / WhatsApp-style wideband** calls carry `50–7000 Hz` on *both* ends, erasing the 3.5 kHz cliff.
  2. **Speakerphone** mixes near-end room reverberation and far-end acoustic playback on the same mic, blurring spectral tilt.
  3. **3+ speaker calls** (e.g., two people in the room on speakerphone, or a conference bridge) share the same channel bandwidth.
- **Safe use:** Log per-turn `highBandRatio` in zero-PII diagnostics first to measure how often real GrapheneOS calls are narrowband vs wideband; if strongly bimodal on narrowband calls, use it strictly as a tiny tie-breaker / cannot-link soft feature alongside voice embeddings (never overriding embedding cosine similarity).

---

### 2.4 Enrollment-Anchored & Target-Speaker Diarization (TS-VAD & Semi-Supervised Clustering)

In research literature, **Target-Speaker Voice Activity Detection (TS-VAD)** ([Medennikov et al., Interspeech 2020](https://arxiv.org/abs/2005.07272)) takes frame-level acoustic features plus enrolled speaker embeddings and predicts per-frame activity for each target speaker independently, natively resolving overlaps and dramatically lowering DER on CHiME-6/AMI. Running a full neural TS-VAD model requires an additional dedicated neural network trained specifically for the embedding space (not available in `sherpa-onnx`).

However, Recall **already has a huge real-world advantage** over generic meeting diarizers: **one of the callers on nearly every recording is the phone owner (`"Me"`)**, whose voiceprint is already stored locally in `VoiceProfileStore` (`filesDir/my_voiceprint.bin`)! Today Recall wastes this signal by using it only *after* clustering finishes.

Four high-leverage, pure-Kotlin ways to turn `"Me"` into an active diarization anchor:

1. **Owner-Protected Anchor Clustering (Proven in Longhand `SpeakerResolver.kt:91-104`):**
   - Pass `ownerVoiceprint: FloatArray?` directly into `SpeakerClusterConsolidator`.
   - Before major/micro absorption, score every fingerprinted raw cluster against `ownerVoiceprint`. If the best cluster scores `>= 0.50` and beats every non-owner-like anchor by `>= 0.15`, lock it (and any clusters similar to it) as a **protected anchor cluster** — even if the owner spoke for only `0.5 s` total! This completely eliminates the failure mode where a listening owner gets swallowed into the remote caller.
2. **Cannot-Link / Must-Link Constraints in Stage 2 AHC:**
   - **Cannot-Link:** Never merge a cluster strongly matching `"Me"` (`sim >= 0.55`) with a cluster strongly *not* matching `"Me"` (`sim <= 0.30`), even if their mutual centroid similarity sits near the boundary due to shared room echo or narrowband channel bias.
   - **Must-Link:** Two fragmented clusters that *both* score `>= 0.62` against `"Me"` (e.g., near-end whispered vs loud) can be safely merged even if their mutual similarity is slightly lower due to intra-call speaking-style variation.
3. **Single-Speaker Collapse Rescue via `"Me"` Sliding-Window Scoring:**
   - If Stage 1+2 collapses a call to **1 speaker** (`finalSpeakers == 1`), yet `"Me"` is enrolled and the recording is `>= 6 s`: slide `1.5 s` windows across active speech and score each window against `ownerVoiceprint`. If some windows score strongly `"Me"` (`>= 0.55`) and other windows score clearly non-`"Me"` (`<= 0.30`) for `>= 1.5 s` cumulative speech, **split the call into `"Me"` vs `"Speaker 2"` directly**! This directly rescues collapsed 2-party calls where `reverb` or `FastClustering` missed a speaker change.
4. **Quality-Gated Online Voiceprint Adaptation & Optional Contact Voiceprints:**
   - Guard `VoiceProfileStore.addSample(...)` against **voiceprint poisoning**: only incorporate embeddings extracted from clean, non-overlapping spans (`>= 3 s` clean speech) — never from a contaminated/collapsed cluster! Store individual confirmed samples (or capped EMA with outlier rejection `sim >= 0.45` against existing profile) rather than unbounded unweighted averaging.
   - **Per-contact voiceprints (already proven in Longhand `Voices.kt:47-67`):** Because Recall already resolves the caller's phone number / contact name via `CallInfoResolver`, storing an optional local voiceprint per contact lets Recall eventually anchor **both** `"Me"` AND frequent callers (partner, family, boss) on 1-on-1 calls!

---

### 2.5 Neural Speech Separation (Source Separation for Overlapping Speech)

Models like **SepFormer** ([Subakan et al. 2021](https://arxiv.org/abs/2010.13154)), **MossFormer2** ([Zhao et al. 2024](https://arxiv.org/abs/2312.11825)), **TF-GridNet** ([Wang et al. 2023](https://arxiv.org/abs/2209.03952)), and **Conv-TasNet** separate single-channel mixed speech into $N$ clean waveforms (`SI-SDRi` up to ~22–24 dB on synthetic WSJ0-2mix).

**Verified reasons NOT to run speech separation on-device in Recall right now:**
1. **Heavy mobile CPU cost:** Dual-path Transformers (`SepFormer`) and full-band/sub-band complex spectral models (`TF-GridNet`) require tens of GMACs per second of audio; even lighter RNN-free `MossFormer2` models are expensive on mobile ARM CPUs without GPU/NPU acceleration, and `sherpa-onnx:2.0.3` has **no** source-separation runtime.
2. **Documented ASR degradation on non-overlapped audio:** Multiple recent speech-enhancement/separation papers show that while time-domain and T-F separators improve SI-SDR, their magnitude/phase artifacts **degrade Whisper / wav2vec2 WER** on non-overlapping and real noisy speech unless jointly trained or loss-constrained with SI-SAR.
3. **Permutation & domain-mismatch problem on cellular audio:** Standard 2-speaker separators trained on clean wideband WSJ0-2mix / Libri2Mix struggle with AMR-NB/WB codec distortion + handset echo cancellation + variable speaker counts (1 vs 2 vs 3), and require stitching separated stems back to global speaker IDs across chunk boundaries.
4. **Right pragmatic UX for Recall:** Keep powerset overlap detection (`+ Speaker N talking over` pill already implemented in Recall) — and make sure overlaps are **excised from embeddings** and **not double-transcribed**. Only revisit targeted overlap-only separation (running a lightweight separator strictly on `>= 1.5 s` detected crosstalk spans) as a future research experiment if users strongly request dual transcripts during interruptions.

---

### 2.6 Joint ASR + Diarization & Lexical/LLM-Assisted Diarization

1. **Cascaded Alignment Pipelines (`WhisperX` & `whisper-diarization`):**
   - **`m-bain/whisperX`** ([GitHub](https://github.com/m-bain/whisperX), [Bain et al. 2023](https://arxiv.org/abs/2303.00747)): Batched `faster-whisper` → Wav2Vec2 phoneme/character **CTC forced alignment** (for Hebrew: **`imvladikon/wav2vec2-xls-r-300m-hebrew`** in `DEFAULT_ALIGN_MODELS_HF`) → `pyannote` diarization → word-level speaker intersection.
   - **`MahmoudAshraf97/whisper-diarization`** ([GitHub](https://github.com/MahmoudAshraf97/whisper-diarization)): Optional Demucs vocal separation → Whisper → **`ctc-forced-aligner`** (MMS/Wav2Vec2 CTC) → **NVIDIA NeMo MSDD** → **punctuation restoration** (`kredor/punctuate-all`) → sentence-level speaker realignment.
2. **Joint / Token-Level Diarizing ASR Models:**
   - **`tinydiarize`** ([GitHub](https://github.com/akashmjn/tinydiarize), MIT): Fine-tunes Whisper `small.en` to emit `[SPEAKER_TURN]` tokens. **English-only** (no Hebrew), cannot identify global speaker IDs across turns (only local turn boundaries), and has lower Hebrew accuracy than `ivrit-ai/whisper-large-v3-turbo`.
   - **Microsoft `VibeVoice-ASR`** ([arXiv:2601.18184 / Microsoft Research](https://github.com/microsoft/VibeVoice), MIT): 7B–8.7B parameter end-to-end model jointly emitting transcript + timestamps + speaker labels for up to 60 min across 50+ languages including Hebrew. **Way too large for mobile phones** (exceeds mobile RAM & latency budgets by an order of magnitude).
   - **NVIDIA Canary / Parakeet:** Current open `parakeet-tdt-0.6b-v3` and `canary` checkpoints do **not** natively emit speaker tags (and stock Parakeet v3 does not cover Hebrew; Hebrew `krut42/voice-parakeet-he-int8` was already verified on-device in PR #12 to be faster but less accurate than `ivrit-ai` Whisper Turbo).
3. **LLM-Assisted Diarization (`DiarizationLM`, [Wang et al., Google, arXiv:2401.03506](https://arxiv.org/abs/2401.03506)):**
   - Treats speaker-attribution correction as text-to-text post-processing over ASR + diarization output, using an LLM's discourse/turn-taking understanding (Q&A pairs, interruptions, pronoun consistency) to fix misattributed boundary words.
   - **Verified published results:** A **task-fine-tuned** PaLM 2 model achieved **55.5% relative WDER reduction on Fisher** and **44.9% relative WDER reduction on Callhome English** (Google also released open fine-tuning/eval code and Llama/Gemma recipes at [`speaker-id/DiarizationLM`](https://github.com/speaker-id/DiarizationLM)).
   - **Crucial mobile caveat for Recall:**
     - Zero-shot / non-fine-tuned 4B LLMs (`Gemma 3 4B`) are much weaker than fine-tuned DiarizationLM and risk hallucinating/reordering transcript words (breaking `WordSeekEstimator` timestamps) while taking **70–150 s** to rewrite a 3-minute call (~4–6 tok/s on CPU).
     - **Smart Tier B opportunity:** Instead of rewriting the whole transcript, send **only the 2–5 lowest-confidence speaker transitions** (e.g., 15-word context windows around ambiguous `< 0.10` margin turns) to `Gemma 3 4B` in a tiny structured classification prompt (`"Which word index starts the reply? Output ONLY an integer"`). That costs `< 30` output tokens (~5 s total), **never alters a single transcript word or timestamp**, and leverages the `Gemma 3 4B` model Recall *already loads* for summarization!

---

## 3. How Leading Open-Source Projects & Commercial APIs Do It

### 3.1 Open-Source & On-Device Systems

| System | Target Platform | Diarization Stack | Alignment / Reconciliation Strategy | Concrete Lesson for Recall |
|---|---|---|---|---|
| **Longhand** (`/home/agent/repos/longhand`) | Android (`sherpa-onnx`, offline, mobile CPU) | `pyannote-segmentation-3.0` (MIT, 6 MB) + `TitaNet-Small` (40 MB) + loose `FastClustering(thr=0.8)` → **`SpeakerResolver`** (anchor/probe/fragment + owner protection + exact unnormalized average-linkage AHC) → `withoutOverlaps` → **`VoiceSplit`** (1.5 s sliding window). Stereo fast-path when 2 channels differ. | **Per-turn ASR** (feeds each non-overlapping turn into Parakeet/Whisper individually, splitting >16 s turns at Silero VAD pauses). | **Steal:** `SpeakerResolver`'s `cleanParts` overlap excision, exact unnormalized average-linkage AHC, owner-protected anchoring (`0.5 s` clean speech keeps `"Me"`), stereo channel check, and `tools/diarization_eval.py` parity/tuning harness. **Do NOT copy:** Per-turn Whisper slicing (Recall already proved coverage-safe `10–16 s` super-windows prevent Whisper from dropping quiet speech or losing cross-turn context). |
| **`pyannote.audio 4.0` (`community-1`)** | Python (CPU/GPU) | Powerset segmentation + WeSpeaker ResNet (256-dim) + **PLDA + VBx** | Introduces **`exclusive_speaker_diarization`** specifically so downstream ASR word timestamps align cleanly without overlap collisions. | Compute BOTH an **exclusive track** (for clean word assignment) AND preserve an **overlap mask** (for `+ Speaker N talking over` badges & excluding crosstalk from embeddings). |
| **WhisperX** (`m-bain/whisperX`) | Python (GPU/CPU) | `pyannote` | Whisper → **Wav2Vec2 CTC forced alignment** (`imvladikon/wav2vec2-xls-r-300m-hebrew` for `he`) → word-to-turn intersection. | Confirms timestamp accuracy is half the speaker-attribution battle; however, 300M Wav2Vec2 is heavy on mobile unless Whisper DTW proves insufficient *after* fixing Recall's overlap-dedup shift bug. |
| **`whisper-diarization`** (`MahmoudAshraf97`) | Python (GPU) | NeMo MarbleNet + TitaNet + **MSDD** | Whisper → `ctc-forced-aligner` → NeMo MSDD → **punctuation restoration** → sentence-level speaker realignment. | Realigning ambiguous boundary words onto sentence/pause boundaries works well — provided punctuation is trustworthy and does not override strong acoustic pauses. |
| **DiariZen** (`BUTSpeechFIT`) | Python (GPU/CPU) | Pruned **WavLM-Large (`s80`)** + Conformer powerset + WeSpeaker + **VBx** | Pure diarization (RTTM output); strongest open-source zero-collar DER across meeting corpora. | Confirms **VBx** is the gold-standard clustering backend; WavLM backbone + CC-BY-NC-4.0 weights block mobile adoption today. |
| **SpeakerKit (Argmax)** ([GitHub](https://github.com/argmaxinc/WhisperKit)) & **FluidAudio** ([GitHub](https://github.com/FluidInference/FluidAudio)) | iOS / macOS (CoreML / ANE) | SpeakerKit OSS: Pyannote on CoreML (Pro SDK 2 adds **Sortformer**). FluidAudio: CoreML VAD + embedding + clustering on Apple Neural Engine. | Tight word-level reconciliation with WhisperKit / Parakeet CoreML. | Industry on-device convergence: Pyannote+embedding for permissive OSS today, moving toward **Sortformer** for end-to-end streaming/low-DER when runtime support matures. |
| **Senko** ([GitHub](https://github.com/narcotic-sh/senko)) & **Diart** ([GitHub](https://github.com/juanmc2005/diart)) | Python Desktop / Streaming | Senko: 3D-Speaker VAD + fbank + CAM++/ERes2Net + Spectral / UMAP+HDBSCAN. Diart: Streaming pyannote + incremental clustering. | Batch RTTM (Senko) / real-time chunk streaming (Diart). | Senko demonstrates `3D-Speaker CAM++` speed/accuracy efficiency; UMAP+HDBSCAN is unsuitable for short 2-speaker phone calls. |

### 3.2 Commercial & Reference Production Architectures (Publicly Documented)

- **Google Pixel Recorder — Turn-to-Diarize ([Google Research Blog](https://research.google/blog/speaker-labels-in-recorder-using-on-device-machine-learning/), [Xia et al., ICASSP 2022 / arXiv:2109.11641](https://arxiv.org/abs/2109.11641)):** The closest real-world peer to Recall (100% on-device Android on Pixel Tensor!). Uses an **ASR-integrated speaker turn detector** (Transformer Transducer emitting turn tokens) to produce **sparse turn-wise embeddings** instead of dense sliding windows, clustered with constrained clustering and retroactively refined as more of the recording arrives. *Key takeaway:* Diarizing **ASR/pause-delimited spoken phrases** instead of arbitrary sliding windows is dramatically faster and cleaner!
- **AssemblyAI ([Engineering Blog](https://www.assemblyai.com/blog)):** Combines transcription with **word-level speaker confidence scoring**, resolving boundary uncertainty at the word level rather than applying blunt segment-level labels, optimizing directly for **cpWER** (word + speaker accuracy jointly).
- **Deepgram ([Docs/Blog](https://developers.deepgram.com/)):** Emits per-word timestamps and per-word `speaker_confidence` in batch mode so downstream UIs can smooth low-confidence single-word flips cleanly.
- **Speechmatics ([Docs/Blog](https://www.speechmatics.com/)):** Uses Self-Supervised Learning (SSL) acoustic models + *Universal Time Alignment* with configurable lookahead (`max_delay`) to back-propagate context and jointly refine word timestamps and speaker switches.
- **Rev.ai Reverb ([arXiv:2410.03930](https://arxiv.org/abs/2410.03930)):** Demonstrated that fine-tuning the exact lightweight 2.2M-param `pyannote 3.0` segmentation network on 26,000 h of real conversational audio yields a **16.5% relative WDER reduction** without increasing mobile CPU cost — proving that domain-matched segmentation training data matters enormously.

---

## 4. Combining Diarization With Transcription ("The Alignment & Reconciliation Problem") & The Surroundings

Even a strong diarizer (`~10% DER`) produces frustrating, unreadable chat bubbles if reconciliation with ASR words is sloppy. Four layers determine final user-perceived transcript quality:

### 4.1 The Timestamp Accuracy Bottleneck

| Timestamp Source | Typical Precision | Hebrew Support | Extra Storage / Latency | Verdict for Recall |
|---|---|---|---|---|
| **Whisper Cross-Attention DTW (`sherpa-onnx` `enableTokenTimestamps = true`, 6 heads)** | `~100–300 ms` (good after fixing pause-stretching & overlap-dedup shift bug!) | Native via Recall's hybrid `ivrit-ai` Turbo ONNX | **0 MB / ~0 ms extra** | **Primary path.** Must fix the `mergeOverlappingText` token-trimming bug (`AiEngines.kt:673-694`) and verify DTW offset bias on real Hebrew calls before adding any extra model! |
| **Parakeet TDT Native Timestamps** | `~40–100 ms` (frame-synchronous transducer) | Weak (`krut42/parakeet-he` less accurate than `ivrit-ai`); excellent for English/EU | **0 MB / 0 ms extra** | Best-in-class timestamps whenever Parakeet is used (English/EU). |
| **Wav2Vec2 / MMS CTC Forced Aligner (`imvladikon/wav2vec2-xls-r-300m-hebrew` or Meta MMS)** | `~20–60 ms` (character-level CTC peaks) | **Strong** (`imvladikon` is WhisperX's default Hebrew aligner; Meta MMS supports `heb` via romanization/uroman) | **~315 MB INT8** (~1.2 GB FP32) + extra native pass + custom ORT/CTC Viterbi decoder (NOT built into `sherpa-onnx` `ForcedAligner`) | **Defer (Tier B/C).** Only pursue if objective WDER/cpWER evaluation *after* fixing DTW bugs still shows `> 3%` pure timestamp-drift WDER on Hebrew calls. |
| **`sherpa-onnx:2.0.3` `ForcedAligner` (Kaldi GMM/HMM MFA)** | `~20–50 ms` | Requires a Hebrew MFA acoustic model + grapheme-to-phoneme lexicon (Hebrew unvocalized orthography makes G2P hard!) | ~20–50 MB + G2P errors on Israeli slang/Hebrish | **Not recommended** for unvocalized Hebrew + Hebrish code-switching. |

### 4.2 Word-to-Speaker Assignment: From Greedy Heuristics to Viterbi / HMM Decoding

Today, `SherpaTokenSegmenter` assigns each word greedily by overlap with discrete diarization segments, applies a 1-word hysteresis filter, and runs an ad-hoc ±2-word `snapSpeakerTransitionsToBoundaries` pass — independently inside each 10–16 s window.

**Superior Replacement: Global Full-Call Viterbi (HMM) Word-Sequence Decoder** (pure Kotlin, `< 1 ms` for a 3,000-word call!):

First, assemble the **complete call's timeline of `TimedWord`s** across all STT windows (eliminating window-seam blindness!). For each word $w_i$ (`[start_i, end_i]`) and candidate speaker $s \in \{0, \dots, K-1\}$, define:

1. **Emission Log-Score $E(w_i, s)$:**
   - Primary term: fraction of word duration `[start_i, end_i]` covered by speaker $s$'s **exclusive** diarization turns (weighted by turn confidence), with smooth exponential decay $\exp(-d/\tau)$ for words falling in short inter-turn gaps ($\tau \approx 400\text{ ms}$).
   - Optional phrase-embedding term (see §4.3): if the pause-delimited phrase containing $w_i$ was re-embedded with `SpeakerEmbeddingExtractor`, add $\alpha \cdot \cos(\mathbf{e}_{\text{phrase}}, \mathbf{c}_s)$ (plus bonus $\beta$ if $s = \text{owner}$ matches `"Me"`!).
2. **Transition Penalty $T(s_{\text{prev}} \to s_{\text{cur}} \mid w_{i-1}, w_i)$:**
   - $T = 0$ if $s_{\text{prev}} = s_{\text{cur}}$ (staying on the same speaker is free).
   - If $s_{\text{prev}} \neq s_{\text{cur}}$ (switching speakers), charge a context-sensitive switch penalty $P_{\text{switch}}$:
     - **Lowest penalty (easy to switch):** real acoustic pause $\Delta t = \text{start}_i - \text{end}_{i-1} \ge 250\text{ ms}$ **OR** sentence-final punctuation (`.?!`) with $\Delta t \ge 80\text{ ms}$.
     - **Medium penalty:** clause punctuation (`,;:`) or short pause (`100–250 ms`).
     - **Highest penalty (strongly resists mid-phrase bleeding):** zero pause (`< 80 ms`) AND no punctuation AND inside a multi-word syntactic phrase.
   - **Short Hebrew backchannel protection (`"כן"`, `"אוקיי"`, `"נכון"`, `"בסדר"`, `"רגע"`, `"לא"`):** If a 1–2 word standalone utterance is bracketed by pauses (`>= 150 ms`) or ends in `.?!`, reduce $P_{\text{switch}}$ so legitimate short replies are **not** swallowed into the long speaker's bubble.

**Why Viterbi beats Recall's current Step 2 + Step 3 + Step 3.5:**
- Globally optimal across the entire call (fixes window seams automatically).
- Naturally absorbs 1–2 word boundary bleed **and** prevents isolated mid-sentence flips in a single unified mathematical model with 4 interpretable parameters instead of 3 interacting heuristic passes.
- Handles Hebrew RTL tokenization cleanly: keep `cleanFull` words intact (preserving `ב/ל/מ/ה/ו/כ/ש` prefixes, hyphenated words like `בית-ספר`, numbers like `20:00`, and English words in Hebrish) and never reconstruct strings from split BPE `tokens[]`.

### 4.3 Diarization-First vs. Transcription-First vs. Dual-Pass (ASR-Guided Diarization)

| Architecture | Flow | Strengths | Weaknesses |
|---|---|---|---|
| **A. Diarization-First (Recall & Longhand today)** | `VAD → Diarization (Seg+Emb+Cluster) → STT → Align` | Diarization turns help windowing (`VadWindowBuilder`), and user sees speaker separation early. | Diarizer slices audio blindly without knowing where words/sentences begin or end; two independent neural clocks (`reverb` vs `Whisper DTW`) disagree by ±200–350 ms; `VoiceSplitter` wastes CPU sliding arbitrary 1.5 s windows mid-word. |
| **B. Transcription-First (ASR-Guided Diarization — Turn-to-Diarize style)** | `VAD → STT (word timestamps + pauses) → Group into pause/sentence phrases → Embed phrases → Cluster (VB-HMM / AHC + "Me" anchor) → Viterbi assign` | **Zero clock mismatch** — speaker embeddings are extracted on *exact spoken phrases*; eliminates `OfflineSpeakerDiarization`'s redundant embedding pass AND eliminates `reverb`'s non-commercial license dependency! | **Major catch:** If two speakers talk back-to-back with **zero pause (`< 150 ms`)** and Whisper omits punctuation, a single ASR phrase can contain two speakers — unless a segmentation model (`pyannote` / `Sortformer`) or sliding-window check splits zero-pause handoffs! Also loses powerset overlap detection (`+ Speaker N talking over`). |
| **C. Dual-Pass Hybrid (Recommended Evolution for Recall)** | `Pass 1: VAD + Lightweight Segmentation + Anchored Clustering (fast!) → Pass 2: STT (coverage-safe super-windows) → Pass 3: Targeted ASR-Phrase Re-Embedding on ambiguous/long/zero-pause boundaries + Global Viterbi Word Assignment` | **Best of both worlds:** Keeps powerset overlap detection (`+ Speaker N talking over`) AND catches zero-pause handoffs via segmentation, while using ASR word/pause boundaries to re-embed uncertain/long turns (replacing blunt 1.5 s `VoiceSplitter` windows with **phrase-aligned** embeddings!) and reconciling globally via Viterbi! | Slightly more pipeline orchestration; strictly obeys single-model-in-RAM invariant (unloads Whisper before loading `SpeakerEmbeddingExtractor` if Pass 3 runs after STT, or runs `SpeakerEmbeddingExtractor` once after STT instead of twice!). |

> **Hidden Efficiency Win in Dual-Pass Hybrid:** Notice that if Recall runs `OfflineSpeakerDiarization` (or just segmentation) → STT → **a single `SpeakerEmbeddingExtractor` pass** (using the union of diarization clean spans AND ASR pause-delimited phrases + `"Me"` anchor + global Viterbi), Recall **keeps single-model RAM compliance**, cuts redundant embedding passes, fixes zero-pause handoffs, AND gets phrase-accurate speaker boundaries!

### 4.4 Objective Evaluation Harness & Zero-PII Diagnostics

You cannot tune diarization thresholds blind. Recall currently lacks objective speaker-separation scoring (`tools/eval_hebrew.py` only checks WER/CER and boolean speaker count).

#### Standard Metrics to Implement (via `meeteval` / `pyannote.metrics` / pure Python)
1. **DER (Diarization Error Rate):** $(\text{FA} + \text{Miss} + \text{Confusion}) / \text{Total Speech Time}$, reported both with **0.0 s collar (incl. overlap)** (strict modern standard) and **0.25 s collar (excl. overlap)** (telephony CALLHOME standard).
2. **JER (Jaccard Error Rate):** Macro-average per-speaker error — critical for phone calls where a quiet speaker only talks 10% of the time (DER hides a collapsed 10% speaker; JER immediately flags it!).
3. **WDER (Word Diarization Error Rate):** Fraction of aligned words attributed to the wrong speaker — the metric that directly measures what users see in Recall's chat bubbles!
4. **cpWER & tcpWER (`meeteval`):** Concatenated (and time-constrained) minimum-permutation WER — captures joint STT + diarization + alignment errors in a single number.

#### Reproducible Offline Evaluation Blueprint (`tools/eval_diarization.py`)
1. **Synthetic Mono Telephony Benchmark (Committable / CI-Friendly, Zero PII):**
   - Mix clean public Hebrew/English speakers (e.g., Mozilla Common Voice / OpenSLR / ivrit.ai CC clips) into realistic 2-speaker and 3-speaker mono conversations with: (a) 300–3400 Hz bandpass on far-end, (b) 15–25 dB near/far loudness mismatch, (c) simulated -20 dB acoustic echo bleed, (d) controlled overlaps (`5–15%`) and short backchannels (`0.4 s`), and (e) **exact ground-truth RTTM + word JSON**.
2. **Private Local Real-Call Eval Set (Git-Ignored, Modeled on Longhand's `tools/diarization_eval.py`):**
   - Store 8–15 real Hebrew/English GrapheneOS calls in git-ignored `eval_samples/` with `labels.json` (`people`, `owner`, `turns`), plus **3→2 speaker truncation tests** (cutting a 3-person call right before person #3 joins to detect spurious phantom speakers) and **leave-one-out `"Me"` voiceprint cross-call evaluation**.
   - Cache Stage 1 `sherpa-onnx` diarization outputs so sweeping Kotlin-parity Stage 2 clustering & Viterbi parameters takes seconds!
3. **Zero-PII On-Device `DiagLog` Telemetry to Add Immediately:**
   - Log strictly technical counts/scalars (zero names, numbers, or transcript words):
     - `rawSpk`, `finalSpk`, `cleanSecPerSpk=[...]`, `maxInterClusterCos`, `minIntraClusterCos`
     - `ownerEnrolled`, `ownerTopSim`, `ownerMargin`, `ownerAnchored`
     - `voiceSplitTriggers`, `overlapMsTotal`, `viterbiSwitches`, `tokenSpanFallbackCount` (catches any future `cleanWords.size != tokenSpans.size` mismatch immediately!), and `highBandRatioP50/P90` (tells us narrowband vs VoLTE ratio on real calls).

### 4.5 User-in-the-Loop Feedback Loops

Recall v2 already has UI actions for `"This is me"`, speaker rename, `"Same person as…"` merge, turn speaker reassignment, and turn splitting. Wire these cleanly into self-improving local acoustics:
- **Quality-gated `"Me"` learning:** When the user taps `"This is me"` on a recording, extract/save the speaker's voiceprint ONLY from **clean non-overlapping turns** (`>= 2.0 s` clean speech), and reject extreme outliers (`cosine < 0.35` against an already established multi-call profile) with a gentle diagnostic log instead of poisoning `my_voiceprint.bin`.
- **Re-match on merge:** When the user merges two speakers (`"Same person as…"`), recompute the merged speaker's clean voiceprint in `speaker_voices` so future `"Me"` / contact matching stays accurate.
- **Per-contact voiceprints (Tier B):** Optionally store a local voiceprint table keyed by `contactKey` (phone number hash or normalized lookup key) whenever a user confirms/names a speaker on a 1-on-1 call — enabling automatic `"Mom"` / `"Alex"` suggestions and dual-anchored (`"Me"` + `"Contact"`) diarization on repeat calls!

---

## 5. Concrete, Prioritized Engineering Action Plan for Recall

### Tier A — Immediate High-Impact Wins (Next PR — Zero New Models on `sherpa-onnx:2.0.3`)

Every item below works on Recall's **exact existing `sherpa-onnx:2.0.3` AAR and downloaded models** and directly fixes verified defects:

| Priority | Engineering Task | Files to Modify | Expected Impact & Verification |
|---|---|---|---|
| **A1** | **Fix merged-turn embedding loss + geometric clean-span extraction (`cleanParts`):** Compute non-overlapping clean spans per raw cluster (like Longhand `SpeakerResolver.cleanParts`) before embedding, aggregate embeddings by **cluster/turn mapping** (never by exact post-merge `(startMs, endMs)`!), and remove the `count < 6` (10 s) cap in favor of longest-first clean spans up to 15 s. | `AiEngines.kt`, `TranscriptChunker.kt`, `VoiceProfile.kt` | Fixes broken `speakerVoices`, stops `VoiceSplitter` from being silently disabled, and removes crosstalk contamination from centroids. |
| **A2** | **Fix short-call collapse (`rawSpeakers=2 -> finalSpeakers=1`) & true Average-Linkage AHC:** Replace L2-normalized centroid cosine with exact unnormalized unit-mean average linkage (or spherical VB-HMM), fix the unconditional `else` absorption bug (`TranscriptChunker.kt:1170-1173`), raise `distinctMicroMaxSim` from `0.30f` → `~0.42–0.48f` (calibrated via eval harness), and never unconditionally swallow a cluster whose similarity to every major speaker is `< absorbMinSim`. | `TranscriptChunker.kt` | Eliminates 2→1 collapse on short/quiet-caller calls without re-introducing 5–7 phantom speakers. |
| **A3** | **Pass `"Me"` voiceprint (`ownerVoiceprint`) INTO diarization/clustering + Single-Speaker Collapse Rescue:** Thread `ownerVoiceprint: FloatArray?` from `CallProcessingCoordinator` → `LocalAiRuntime` → `SpeakerClusterConsolidator`. Protect owner-matching clusters down to `0.5 s` clean speech, enforce cannot-link against clearly non-owner clusters (`sim <= 0.30`), and run `"Me"` sliding-window rescue if Stage 2 ever collapses a `>= 6 s` call to 1 speaker. | `CallProcessingCoordinator.kt`, `AiEngines.kt`, `TranscriptChunker.kt`, `VoiceProfile.kt` | Massive practical win on incoming/listening calls where the user speaks briefly; turns `"Me"` enrollment from cosmetic relabeling into active separation! |
| **A4** | **Fix `mergeOverlappingText` token/timestamp shift bug + Global Full-Call Viterbi Word-Speaker Alignment:** Trim the corresponding leading tokens from `result.tokens`/`timestamps`/`durations` when overlap dedup trims `text` (or deduplicate *after* word-timestamping!). Assemble full-call `TimedWord`s across windows and replace per-window greedy assignment + ad-hoc ±2-word snapping with a global **Viterbi HMM word-speaker decoder** (combining exclusive diarization overlap, pause-weighted transition costs, Hebrew backchannel rules, and optional phrase-embedding scores). | `AiEngines.kt`, `TranscriptChunker.kt` | Fixes up to 2 s timestamp shift on overlapping windows, eliminates window-seam fragmentation, and cleanly reduces boundary bleeding on rapid Hebrew turn-taking. |
| **A5** | **Fix `VoiceSplitter` overlap handling (or upgrade to Pause/Phrase-Aware Re-Splitting):** Run `VoiceSplitter` strictly on **exclusive** (non-overlapping) turns (preserving original powerset overlaps separately for `+ Speaker N talking over` badges), and snap split boundaries to nearby audio pauses / word boundaries instead of raw 250 ms cells. | `AiEngines.kt`, `VoiceProfile.kt` | Stops duplicate overlap-turn creation and removes ±375–750 ms boundary quantization error. |
| **A6** | **Separate Conditioning for Diarization Embeddings vs. Whisper STT:** Decode to raw 16 kHz sinc-resampled PCM + lightweight linear 90 Hz HPF for diarization & speaker embeddings; apply soft-gated loudness leveling strictly in-memory for Whisper windows when dynamic range spread (`p90Db - p50Db`) exceeds threshold (e.g., `> 18 dB`) or median level is very quiet (`p50Db < -30 dBFS`). | `AudioWavDecoder.kt`, `AiEngines.kt`, `CallProcessingCoordinator.kt` | Prevents syllabic AGC from distorting TitaNet embeddings while rescuing quiet far-end voices in Whisper. |
| **A7** | **Build Reproducible Diarization Eval Harness (`tools/eval_diarization.py`) + Zero-PII `DiagLog` Metrics:** Add DER (0.0 s & 0.25 s collar), JER, WDER, cpWER, synthetic mono telephony test generator, cached Stage 1 threshold sweeper, and `DiagLog` telemetry (`cleanSecPerSpk`, `maxInterClusterCos`, `ownerTopSim`, `tokenSpanFallbackCount`). | `tools/eval_diarization.py`, `AiEngines.kt` | Enables data-driven calibration of `mergeSim`, `absorbMinSim`, Viterbi penalties, and A/B embedding benchmarks. |
| **A8** | **Audit & Resolve `reverb-diarization-v1` Non-Commercial License in `ModelCatalog.kt` (COMPLETED):** Benchmarked MIT `pyannote/segmentation-3.0` (`model.onnx`, 5.99 MB) + Apache 2.0 `3D-Speaker CAM++-EN` (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`, 29.6 MB) vs `reverb-diarization-v1 + TitaNet-Large` (111 MB) and `WeSpeaker ResNet293-LM` (110 MB) on real Hebrew cellular calls (see Section 5.1 below). Switched `ModelCatalog.DIARIZATION` to `Pyannote 3.0 + CAM++` (35.6 MB total, 100% MIT + Apache 2.0, ~2× faster, higher separation margin). | `ModelCatalog.kt`, `ModelManager.kt` | Keeps Recall's default downloadable bundle 100% clean for MIT open-source distribution while improving both speed and speaker separation margin. |

### 5.1 Real-Call Benchmark Findings & Per-Turn Transcription Decision (`feat/diarization-quality`)

Empirical evaluation across 3 real mono Hebrew cellular calls (`7.5 s`, `13.8 s`, and `50.6 s`, with `19–34 dB` near/far loudness gaps and `0.54–0.71 s` short-turn callers) surfaced three decisive findings:

1. **`sherpa-onnx` C++ `ClusterEmbeddings` `min_active_ratio` Collapse Bug (`offline-speaker-diarization-pyannote-impl.h:701-751`):**
   - Under `num_clusters = -1`, `sherpa-onnx` drops every 10 s chunk-speaker active `< 0.2 * 10 s = 2.0 s`, collapsing short/asymmetric 2-speaker calls to `spk = 1` regardless of clustering threshold (`0.15..1.10`).
   - **Fix:** When Pass 1 (`numClusters = -1`) returns 1 speaker on calls `>= 4 s`, Recall runs a `numClusters = 2` probe and lets Stage 2 clean-span embeddings either keep 2 distinct voices (`cos ~ -0.05..0.27`) or merge true 1-speaker monologues (`cos >= mergeSim`) back to 1.
2. **Model A/B Benchmark (`pyannote-3.0 + CAM++-EN` vs. `reverb-v1 + TitaNet-Large` vs. `WeSpeaker ResNet293-LM`):**
   - `WeSpeaker ResNet293-LM` (110 MB) exceeded `> 150 s` CPU time on a single `50.6 s` call — disqualified for mobile CPU.
   - **Winner: `pyannote-segmentation-3.0` (5.99 MB, MIT) + `3D-Speaker CAM++-EN` (29.6 MB, Apache 2.0, 512-dim):**
     - **3× smaller** (`35.6 MB` vs `110.9 MB`) and **~2× faster** (`5.66 s` vs `11.90 s` on `50.6 s` call; `1.32 s` vs `1.96 s` on `13.8 s` call).
     - **Wider same-speaker vs. cross-speaker margin on all 3 calls:** `call_41` `+0.33` vs `+0.25` (same-speaker `0.387–0.450`, cross-speaker `-0.006–0.129`), `call_49` `+0.14` vs `+0.12` (`0.265`), `call_59` `+0.42` vs `+0.13` (`-0.046`, capturing `0.71 s` vs `0.54 s` on the brief caller).
     - Calibrated `ModelFormatDetector.recommendedDiarizationMergeSimilarity` for `campplus` at **`0.38f`**.
3. **Why Coverage-Safe Per-Turn Transcription Replaced Multi-Speaker DTW/Viterbi Alignment:**
   - Even with clean 2-speaker diarization, packing rapid alternating Hebrew turns into 10–16 s Whisper super-windows and unscrambling words via Whisper cross-attention DTW + Viterbi still bled boundary words across speakers (because DTW token timestamps have `±300–700 ms` jitter and byte-level BPE UTF-8 splits strip space tokens across JNI).
   - Benchmarking `ivrit-ai/whisper-large-v3-turbo` (`encoder.int8 + decoder.fp16`) in **Coverage-Safe Per-Turn mode** (`VadWindowBuilder.buildCoverageSafeTurnWindows`, midpoint-safe `±120 ms` padding, `1.4 s` same-speaker merge, `0.5 s` trailing silence, `max_tokens_per_second = 18`, plus Silero VAD/RMS rescue for any uncovered speech) delivered **zero cross-speaker word bleeding**, **0 empty / 0 hallucinated turns**, recovered missed opening words (`11` vs `6`), ran **faster** on short calls (`9.84 s` vs `12.37 s`), and added only `~1.7×` decode time on dense 18-turn calls — a decisive accuracy win for a background call-notes app.

---

### Tier B — Medium-Term Model & Pipeline Upgrades

1. **Upgrade `sherpa-onnx` AAR (`> 2.0.3` with PR #4032) & Benchmark `NVIDIA Streaming Sortformer v2.1` INT8 (`~135 MB`):**
   - End-to-end 4-speaker diarization with **6.57% DER** on 2-speaker CALLHOME and native overlap handling, under NVIDIA Open Model License.
   - Pair Sortformer's turns with `TitaNet-Large` (or `CAM++`) *strictly once per call* on clean spans for `"Me"` voiceprint identification + fallback to modular segmentation on `> 4`-speaker calls. Benchmark Pixel 6 / 9 / 10 CPU RTF and GrapheneOS MTE compatibility first!
2. **A/B Test Drop-In `sherpa-onnx` Embeddings + Bundled PLDA-VBx:**
   - Benchmark `wespeaker_en_voxceleb_resnet293_LM.onnx` (114 MB, 0.447% Vox1-O) and `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` (27 MB, 0.65% Vox1-O, ~3× faster) against `nemo_en_titanet_large.onnx` (101 MB) on real Hebrew cellular calls.
   - If pure-Kotlin Spherical VB-HMM improves DER/JER over AHC, optionally fit a compact `~100 KB` PLDA matrix offline for the winning embedding model and bundle it in `assets/` for full **PLDA-VBx** (matching `pyannote community-1`'s clustering math in pure Kotlin!).
3. **Evaluate `pyannote/speaker-diarization-community-1` (CC-BY-4.0) Segmentation + Embedding Export:**
   - If Sortformer's 4-speaker cap or mobile CPU latency is limiting, benchmark `community-1`'s upgraded segmentation model exported to ONNX paired with Recall's pure-Kotlin VBx.
4. **Benchmark `TEN VAD` (Already Built Into `sherpa-onnx:2.0.3`) vs. `Silero VAD`:**
   - `TenVadModelConfig` is already compiled into Recall's current AAR — worth a quick eval check on quiet far-end telephony speech and Hebrew fricative onsets.
5. **Targeted Low-Confidence LLM Boundary Refinement (Optional `Gemma 3 4B` Micro-Pass):**
   - Only on the `2–5` lowest-confidence speaker transitions per call (`< 30` output tokens, ~5 s total, reusing the already-loaded `Gemma 3 4B` summarization session), asking strictly for the boundary word index without rewriting any words or timestamps.
6. **Per-Contact Local Voiceprints (Opt-In):**
   - Store local voiceprint centroids per contact (mirroring Longhand's `VoiceMath.suggest`) to auto-name repeat callers and dual-anchor 1-on-1 calls (`"Me"` + known contact).

---

### Tier C — Out-of-Scope / Not Recommended Right Now (and Why)

| Approach | Verified Reason to Skip Right Now |
|---|---|
| **Full Neural Speech Separation (`MossFormer2`, `SepFormer`, `TF-GridNet`, `Conv-TasNet`)** | High mobile CPU compute (no `sherpa-onnx` runtime), permutation/domain mismatch on cellular codecs, and documented **ASR WER degradation** on non-overlapped speech. Powerset overlap badges (`+ Speaker N talking over`) are the right mobile UX today. |
| **Microsoft `VibeVoice-ASR` (7B–8.7B)** | Exceeds mobile RAM/CPU budgets by ~10×; violates Recall's responsive single-model mobile constraints. |
| **`DiariZen` (`WavLM-Large s80`) Pretrained Weights** | Weights are **CC-BY-NC-4.0 (Non-Commercial)**, 63M WavLM+Conformer is heavy on mobile CPU, and no `sherpa-onnx` support exists. |
| **`pyannote/precision-2`** | Proprietary closed-weight commercial product; incompatible with Recall's 100% offline open-source invariant. |
| **NVIDIA NeMo MSDD** | 5-scale TitaNet extraction (~5× embedding CPU cost) + custom decoder with no `sherpa-onnx` runtime; Sortformer v2.1 supersedes MSDD for mobile end-to-end diarization. |
| **`tinydiarize` (`[SPEAKER_TURN]`)** | English-only (`small.en`), no global speaker IDs, far weaker Hebrew accuracy than `ivrit-ai/whisper-large-v3-turbo`. |
| **Adding a 300+ MB Hebrew Wav2Vec2/MMS CTC Forced Aligner (`imvladikon/wav2vec2-xls-r-300m-hebrew`) Today** | Major extra download (~315 MB INT8) + custom ORT runtime; **fix Recall's Whisper DTW overlap-dedup shift bug (A4) and measure real WDER first** before paying that storage/latency tax. |
| **Kaldi MFA `ForcedAligner` in `sherpa-onnx:2.0.3`** | Requires an unvocalized Hebrew pronunciation lexicon + MFA acoustic model; brittle on Israeli colloquialisms, Hebrish code-switching, and cellular noise. |

---

## 6. Primary References & Verified Sources

### Papers
- **Powerset Segmentation (`pyannote 3.0`):** A. Plaquet & H. Bredin, *"Powerset multi-class cross entropy loss for neural speaker diarization"*, Interspeech 2023 — [arXiv:2305.11547](https://arxiv.org/abs/2305.11547)
- **VBx Clustering:** F. Landini, J. Profant, M. Diez, L. Burget, *"Bayesian HMM clustering of x-vector sequences (VBx) in speaker diarization: Theory, implementation and analysis on standard tasks"*, Computer Speech & Language 71 (2022) — [arXiv:2012.14952](https://arxiv.org/abs/2012.14952)
- **Rev Reverb ASR & Diarization:** N. Bhandari et al., *"Reverb: Open-Source ASR and Diarization from Rev"*, 2024 — [arXiv:2410.03930](https://arxiv.org/abs/2410.03930)
- **NVIDIA Sortformer (Offline):** T. J. Park et al., *"Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems"*, ICML / 2024 — [arXiv:2409.06656](https://arxiv.org/abs/2409.06656)
- **NVIDIA Streaming Sortformer v2:** I. Medennikov, T. J. Park et al., *"Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering"*, Interspeech 2025 — [arXiv:2507.18446](https://arxiv.org/abs/2507.18446)
- **NVIDIA NeMo MSDD:** T. J. Park et al., *"Multi-scale Speaker Diarization with Dynamic Scale Weighting"*, Interspeech 2022 — [arXiv:2203.15974](https://arxiv.org/abs/2203.15974)
- **NVIDIA TitaNet:** N. R. Koluguri, T. Park, B. Ginsburg, *"TitaNet: Neural Model for Speaker Representation with 1D Depth-wise Separable Convolutions and Global Context"*, ICASSP 2022 — [arXiv:2110.04410](https://arxiv.org/abs/2110.04410)
- **3D-Speaker CAM++ & ERes2NetV2:** H. Wang et al., *"CAM++: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking"*, Interspeech 2023 ([arXiv:2303.00332](https://arxiv.org/abs/2303.00332)); Y. Chen et al., *"3D-Speaker-Toolkit / ERes2NetV2"*, 2024 ([arXiv:2406.02167](https://arxiv.org/abs/2406.02167))
- **EEND-EDA / EEND-VC / LS-EEND:** S. Horiguchi et al. ([arXiv:2005.09921](https://arxiv.org/abs/2005.09921), [arXiv:2106.10654](https://arxiv.org/abs/2106.10654)); K. Kinoshita et al., ICASSP 2021 ([arXiv:2010.13366](https://arxiv.org/abs/2010.13366)) & Interspeech 2021 ([arXiv:2105.09040](https://arxiv.org/abs/2105.09040)); D. Liang & X. Li, *"LS-EEND"*, 2024 ([arXiv:2410.06670](https://arxiv.org/abs/2410.06670))
- **TS-VAD:** I. Medennikov et al., *"Target-Speaker Voice Activity Detection: A Novel Approach for Multi-Speaker Diarization in a Dinner Party Scenario"*, Interspeech 2020 — [arXiv:2005.07272](https://arxiv.org/abs/2005.07272)
- **Google Turn-to-Diarize:** W. Xia et al., *"Turn-to-Diarize: Online Speaker Diarization Constrained by Transformer Transducer Speaker Turn Detection"*, ICASSP 2022 — [arXiv:2109.11641](https://arxiv.org/abs/2109.11641)
- **Google DiarizationLM:** Q. Wang et al., *"DiarizationLM: Speaker Diarization Post-Processing with Large Language Models"*, 2024 — [arXiv:2401.03506](https://arxiv.org/abs/2401.03506)
- **WhisperX:** M. Bain et al., *"WhisperX: Time-Accurate Speech Transcription of Long-Form Audio"*, Interspeech 2023 — [arXiv:2303.00747](https://arxiv.org/abs/2303.00747)
- **Speech Separation:** C. Subakan et al., *"Attention is All You Need in Speech Separation (SepFormer)"* ([arXiv:2010.13154](https://arxiv.org/abs/2010.13154)); Z.-Q. Wang et al., *"TF-GridNet"* ([arXiv:2209.03952](https://arxiv.org/abs/2209.03952)); S. Zhao et al., *"MossFormer2"* ([arXiv:2312.11825](https://arxiv.org/abs/2312.11825))

### Repositories, Model Cards & Engineering Docs
- **k2-fsa / `sherpa-onnx`:** [GitHub](https://github.com/k2-fsa/sherpa-onnx) | [Speaker Recognition Models Release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) | Sortformer / Nemotron-3-Diarization PR #4032
- **pyannote:** [`pyannote/speaker-diarization-community-1`](https://huggingface.co/pyannote/speaker-diarization-community-1) | [`pyannote/segmentation-3.0`](https://huggingface.co/pyannote/segmentation-3.0)
- **BUTSpeechFIT DiariZen:** [GitHub](https://github.com/BUTSpeechFIT/DiariZen) | [`BUT-FIT/diarizen-wavlm-large-s80-md`](https://huggingface.co/BUT-FIT/diarizen-wavlm-large-s80-md)
- **NVIDIA NeMo Models:** [`nvidia/diar_streaming_sortformer_4spk-v2.1`](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) | [`nvidia/speakerverification_en_titanet_large`](https://huggingface.co/nvidia/speakerverification_en_titanet_large) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
- **Rev Reverb:** [`Revai/reverb-diarization-v1`](https://huggingface.co/Revai/reverb-diarization-v1)
- **WeSpeaker & 3D-Speaker & ReDimNet:** [wenet-e2e/wespeaker](https://github.com/wenet-e2e/wespeaker) | [`Wespeaker/wespeaker-voxceleb-resnet293-LM`](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM) | [modelscope/3D-Speaker](https://github.com/modelscope/3D-Speaker) | [IDRnD/redimnet](https://github.com/IDRnD/redimnet) | [PalabraAI/redimnet2](https://github.com/PalabraAI/redimnet2)
- **Alignment & Diarization Toolkits:** [m-bain/whisperX](https://github.com/m-bain/whisperX) | [`imvladikon/wav2vec2-xls-r-300m-hebrew`](https://huggingface.co/imvladikon/wav2vec2-xls-r-300m-hebrew) | [MahmoudAshraf97/whisper-diarization](https://github.com/MahmoudAshraf97/whisper-diarization) | [speaker-id/DiarizationLM](https://github.com/speaker-id/DiarizationLM) | [akashmjn/tinydiarize](https://github.com/akashmjn/tinydiarize) | [fgnt/meeteval](https://github.com/fgnt/meeteval)
- **On-Device & Reference Engineering:** [Google Research — Speaker Labels in Pixel Recorder](https://research.google/blog/speaker-labels-in-recorder-using-on-device-machine-learning/) | [Argmax WhisperKit / SpeakerKit](https://github.com/argmaxinc/WhisperKit) | [FluidInference/FluidAudio](https://github.com/FluidInference/FluidAudio) | [narcotic-sh/senko](https://github.com/narcotic-sh/senko) | [juanmc2005/diart](https://github.com/juanmc2005/diart) | Sibling Android repo `/home/agent/repos/longhand`

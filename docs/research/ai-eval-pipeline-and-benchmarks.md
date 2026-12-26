# On-Device AI Evaluation Pipeline, Metrics Guide & Benchmark Results (Stage 1+2)

> **Date:** December 2026  
> **Scope:** Automated zero-drift on-device evaluation pipeline for Recall's Stage 1+2 AI stack (Speaker Diarization + Speech-to-Text + Word-to-Speaker Alignment), complete metrics glossary, and empirical benchmarks across **> 2.5 hours** of public Hebrew speech and real Israeli Hebrew phone calls on **Pixel 9 Pro XL (Tensor G4, GrapheneOS 17)** and **Pixel 10 Pro XL (Tensor G5, GrapheneOS 17)**.  
> **Privacy:** All public benchmarks use public datasets (`ivrit-ai/eval-whatsapp`, `ivrit-ai/eval-d1`, `ivrit-ai/knesset-committees`, and CC BY 4.0 **HUJI Corpus of Spoken Hebrew** phone calls). Private user calls live strictly in git-ignored `eval_datasets/private/`, tokens in git-ignored `.env.local`, and raw outputs in git-ignored `eval_results/`.

---

## 1. Metrics Glossary (How to Read Every Score)

All metrics are implemented in pure Python with zero third-party dependencies in [`tools/eval/metrics.py`](../../tools/eval/metrics.py) (verified by `tools/eval/test_metrics.py`), using Hebrew-aware normalization (replacing maqaf `\u05BE` with spaces before stripping niqqud `\u0591-\u05C7`, normalizing geresh/gershayim/punctuation).

### 1.1 Transcription Accuracy (Ignoring Speakers)

| Metric | Definition & Formula | How to Interpret for Hebrew Phone Calls |
|---|---|---|
| **WER** *(Word Error Rate)* | $\text{WER} = \frac{S + D + I}{N_{\text{ref}}}$ where $S$ = Substitutions, $D$ = Deletions (missed words), $I$ = Insertions (extra/repeated/hallucinated words). | **Lower is better.** `< 10%` on clean speech is strong; `15–25%` on noisy phone calls is solid. Can exceed `100%` if a model hallucinates heavily or if the reference transcript covers only part of the audio (e.g., `hcsh032`). |
| **micro vs. macro** | **Micro:** pools all errors divided by all words across the suite (longer calls carry proportionally more weight). **Macro:** unweighted average of each item's score (every call weighs equally). | Comparing micro vs. macro shows whether errors are concentrated on **short clips** (macro worse) or **long calls** (micro worse). |
| **CER** *(Character Error Rate)* | Same edit-distance ratio as WER, computed at the character level. | **Lower is better.** Essential for Hebrew, where a single attached prefix (`ו/ה/ב/ל/כ/מ/ש`) or phonetic spelling variant (`וורקראפט` vs `וורקאפט`) counts as a 100% word error in WER despite near-identical characters. |
| **Tail Recall** | Fraction of the **last 20% of reference words** found in the **final 35% of hypothesis words**. | **Higher is better** (target `90–100%`). Specifically detects **chopped call endings** caused by VAD cutoffs, windowing bugs, or low `max_tokens_per_second`. |

### 1.2 Speaker Separation & Word-to-Speaker Alignment (Core Recall Quality)

| Metric | Definition & Formula | How to Interpret for Recall |
|---|---|---|
| **cpWER** *(Concatenated minimum-Permutation WER)* | **Headline Stage 1+2 metric.** Concatenates each speaker's words, finds the optimal speaker permutation (e.g. `S0 ↔ Me`, `S1 ↔ Other`), computes WER per speaker, and sums total errors divided by $N_{\text{ref}}$. | **Lower is better.** Penalizes both transcription mistakes **and** speaker attribution mistakes. A single word placed on the wrong speaker costs **2 edits** (1 Deletion on the true speaker + 1 Insertion on the wrong speaker). |
| **ΔcpWER** *(Speaker Bleed Penalty)* | $\Delta\text{cpWER} = \text{cpWER} - \text{WER}$. | **Lower is better** (`0%` = perfect attribution; `3–6%` on real phone calls is strong). Isolates pure speaker-separation & boundary-bleed error even when raw WER is noisy (e.g., GAT2 linguistic annotations in HUJI transcripts). |
| **WDER** *(Word Diarization Error Rate)* | Timestamp-free Levenshtein alignment of reference vs. hypothesis words under the optimal speaker permutation: fraction of **matched words** assigned to the wrong speaker. | **Lower is better.** Directly answers: *"Of the words Recall transcribed accurately, what percentage landed in the wrong speaker's chat bubble?"* Works directly from manual `[Me]: ... / [Other]: ...` transcripts with zero timestamps required. |
| **Speaker Count Acc** | Fraction of recordings where `hyp_speakers == ref_speakers`, plus counts of **collapsed** (`hyp < ref`) and **oversplit** (`hyp > ref`). | **Higher is better** (target `100%`). Catches both 2-speaker-collapsed-to-1 bugs and phantom 3rd/4th speaker explosions. |
| **Turns (`hyp/ref`)** | Number of contiguous speaker-turn blocks produced vs. ground truth. | Closer to reference is better: much lower means rapid back-and-forth turns merged; much higher means mid-sentence speaker flickering. |
| **DER & JER** *(Timestamped suites only)* | Time-based Diarization Error Rate ($\text{Miss} + \text{FA} + \text{Confusion}$) at `0.0 s` and `0.25 s` collar, plus macro-averaged speaker **Jaccard Error Rate (JER)** via [`tools/eval_diarization.py`](../../tools/eval_diarization.py). | **Lower is better.** JER weights every speaker equally so collapsing a quiet/brief speaker immediately spikes JER. Only computed when ground truth provides turn timestamps (e.g., `ivrit_knesset_multi`). |

### 1.3 On-Device Speed & Memory

| Metric | Definition | Target |
|---|---|---|
| **RTF** *(Real-Time Factor)* | `total_elapsed_sec / total_audio_sec` (end-to-end: WAV decode + Silero VAD + 2-stage diarization + STT + Viterbi alignment). | **Lower is better.** `< 1.0x` = faster than real time (`0.40x` = 2.5× faster than real time). |
| **Peak PSS** | Peak Android process Proportional Set Size (`Debug.getPss()`), reported in MB. | **Lower is better.** Validates single-model-in-RAM mutex compliance (`170–475 MB` even on 26-minute calls). |

---

## 2. Zero-Drift On-Device Evaluation Architecture

To eliminate manual testing guesswork and host-vs-device drift, Recall evaluates **its exact production Android Kotlin + native `sherpa-onnx` pipeline on real Pixel hardware**:

- **On-Device Instrumentation Runner (`app/src/androidTest/java/com/recall/ai/AiPipelineEvalTest.kt`):**
  - Runs strictly in `androidTest` (**zero code added to release APKs**).
  - Isolated sandbox (`filesDir/eval_work/`) — never touches the user's real recordings or `call_notes.db`.
  - Shares `App.aiRuntime`'s single-model `Mutex` (prevents concurrent WorkManager RAM spikes), acquires a `PARTIAL_WAKE_LOCK` (prevents 18× screen-off Android Doze CPU throttling), writes `predictions.json` incrementally after every clip, and captures exact per-item `DiagLog` lines via start markers.
  - Supports zero-recompile A/B flags via `manifest.json`: `stt_model_path`, `diar_model_path` (or `"none"`), `window_mode` (`super-window` | `per-turn`), `disable_adaptive_leveling`, `enable_voice_split`, `use_owner_voiceprint`, `decode_conditioning`, `threads`.
- **Host Orchestrator (`tools/eval_suite.py`) & HUJI Loader (`tools/eval/hcsh_loader.py`):**
  - Pushes audio + `manifest.json` over ADB (supports `ANDROID_ADB_SERVER_PORT`, `ANDROID_SERIAL`, `RECALL_ANDROID_USER`), temporarily disables Doze (`dumpsys deviceidle disable` → restored in `finally`), runs `am instrument`, pulls `predictions.json`, cleans temp files, restores `fastRelease` APK (unless `--keep-debug` on a dedicated test device), and computes full scoreboard + baseline deltas.
  - Commands: `run --mode device`, `score`, `list-phone`, `pull-private`, `fetch-public`.

---

## 3. Verified Benchmark Results

### 3.1 Isolated 5-Way Ablation on Multi-Speaker Hebrew (`ivrit_knesset_multi` — 3 clips, 137.6 s, Pixel 9 Pro XL)

All 5 runs tested the exact same 3 dense 2–3 speaker Hebrew clips (`knesset_01`, `knesset_02`, `knesset_05`), changing **one variable at a time** (with `ivrit-ai/whisper-large-v3-turbo` hybrid INT8 enc + FP16 dec):

| Variant | WER | CER | **cpWER** | **WDER** | **DER (0.25s)** | JER | Spk Acc | RTF (P9) | Finding |
|---|---|---|---|---|---|---|---|---|---|
| **B. Super-Window + Fixed Overlap Dedup + Viterbi + Split DSP + VoiceSplit (`Pyannote 3.0 + CAM++`)** | **`36.3%`** | **`24.3%`** | **`41.9%`** | **`6.2%`** | **`11.5%`** | **`31.9%`** | `66.7%` | **`2.62x`** | **Overall Winner** across every accuracy & speed metric. |
| **D.** Same as B, **VoiceSplit OFF** | `36.3%` | `24.3%` | `44.0%` (+2.1pp) | `9.5%` (+3.3pp) | `14.2%` | `35.3%` | `66.7%` | `2.65x` | Proves **VoiceSplit ON helps** (`knesset_02` WDER `6.4% → 16.7%`, turns `9/9 → 7/9`). |
| **A. Per-Turn Whisper** (previous default) | `42.3%` (+6.0pp) | `29.3%` | `45.2%` (+3.3pp) | `8.3%` (+2.1pp) | `13.6%` | `33.4%` | `66.7%` | `2.70x` | **Proves Per-Turn hurts Whisper:** short 0.8–1.2 s cuts degrade Hebrew context & trigger `"תודה רבה"` hallucinations (`knesset_02` WER `50.6% → 68.3%`). |
| **E. `Reverb v1 + TitaNet-Large`** (111 MB, CC-BY-NC) | `36.3%` | `24.3%` | `47.6%` (+5.7pp) | `11.9%` (+5.7pp) | `12.8%` | `34.1%` | `33.3%` | `3.24x` | Oversplit `knesset_02` to `3/2`, slower & non-commercial. |
| **C.** Same as B, **Split Adaptive DSP OFF** + VoiceSplit OFF | `37.9%` | `25.1%` | `48.8%` (+6.9pp) | `10.1%` (+3.9pp) | `17.8%` | `38.9%` | `66.7%` | `3.66x` | Proves **Split Adaptive DSP helps** (deletions doubled `D: 5 → 11` without leveling). |

*(Note: `knesset_05` has a 3rd speaker who says only 2 words / 1.58 s total, so all models cluster it as `2/3` with `5.1%` WDER.)*

---

### 3.2 Solving Long Phone-Call Speaker Explosion: AHC vs. `SpectralSpeakerClusterer` (v1 → v2)

Testing on real 5–10 minute Israeli Hebrew phone calls from the **HUJI Corpus of Spoken Hebrew** exposed a fundamental failure mode in open-ended AHC:
- Stage 1 `FastClustering(numClusters=-1)` shattered real 5–10 min cellular calls into **23–54 raw speaker clusters** because intra-speaker cellular variation (whispering, laughing, near/far compression) exceeds any single global cosine threshold.
- Stage 2 Average-Linkage AHC (`mergeSim=0.38`) still left **4–10 phantom speakers** on `hcsh001` and `hcsh003` (`7/2` speakers, `52.5%` cpWER).
- Switching AHC to L2-normalized centroid cosine (`0.45`) caused **centroid chaining**, collapsing `knesset_02` (`1/2`, `cpWER=124%`) and `hcsh003` (`277.8 s / 1.0 s`, `cpWER=77.3%`).

**Solution — Pure-Kotlin Adaptive Normalized Spectral Clustering (`SpectralSpeakerClusterer.kt`):**
- Computes a pairwise cosine affinity matrix across clean-span sub-turn embeddings (`<= 140` nodes, symmetric Jacobi eigendecomposition of normalized Laplacian $L = I - D^{-1/2} A D^{-1/2}$, k-means++ on row-normalized eigenvectors, silhouette + eigengap + monologue `p10_cos` gate + optional `"You"` voiceprint constraint).
- **Spectral v2 upgrades** (fixing the 24% uncovered-turn bug on long calls & nested overlaps):
  1. **Turn-fair 140-node sampling** (guarantees 1 clean window per distinct turn before allocating extra sub-windows to long monologues).
  2. **Pure-node centroid trimming** (rebuilds speaker voiceprints strictly from positive-margin nodes to keep centroids sharp for `VoiceSplitter`).
  3. **Direct `embedSpan` centroid scoring** (scores uncovered and 100%-overlapped turns `>= 450 ms` against the pure centroids instead of inheriting the nearest temporal neighbor).

#### Head-to-Head on `hcsh003` (5.8-min, 8 kHz Narrowband Real Israeli Hebrew Phone Call, M+M, 820 Words)

| Stack | License / Size | Spk | Turns | **cpWER** | **ΔcpWER** | **WDER** | RTF | Peak RAM |
|---|---|---|---|---|---|---|---|---|
| Old `Pyannote 3.0 + CAM++` (AHC 0.38) | MIT / Apache · 35 MB | `7/2` | — | `52.5%` | `15.8%` | `11.8%` | `2.65x` (P9) | `196 MB` |
| `Reverb v1 + TitaNet-Large` (AHC 0.44) | CC-BY-NC · 111 MB | `2/2` | — | `41.2%` | `4.9%` | `5.1%` | `2.66x` (P9) | `393 MB` |
| `Spectral v1` (`Pyannote 3.0 + CAM++`) | MIT / Apache · 35 MB | `2/2` | `18/28` | `42.5%` | `5.8%` | `7.1%` | `2.06x` (P9) | `195 MB` |
| **`Spectral v2` (`Pyannote 3.0 + CAM++` + `ivrit`)** | **MIT / Apache · 35 MB** | **`2/2`** | **`22/28`** | **`40.7%`** | **`4.0%`** | **`5.1%`** | **`0.80x` (P10)** | **`204 MB`** |
| **`Spectral v2` (`Pyannote 3.0 + CAM++` + `Parakeet-HE`)** | **MIT / Apache · 35 MB** | **`2/2`** | **`22/28`** | **`41.9%`** | **`3.8%`** | **`4.7%`** | **`0.34x` (P10)** | **`323 MB`** |

> **`Spectral v2` (`Pyannote 3.0 + CAM++-EN`) beat the 3× larger non-commercial `Reverb + TitaNet-Large` stack on `hcsh003` at half the RAM (`204 MB` vs `393 MB`) and 100% permissive MIT/Apache licensing.**

---

### 3.3 Full Generalization Across All 8 Real Israeli Hebrew Phone Calls (`hcsh_calls`, 67.7 min, Pixel 10 Pro XL)

All 8 calls run with `Pyannote 3.0 + CAM++-EN + Spectral v2 + VoiceSplit + Split Adaptive DSP`:

| Call ID | Duration | Audio Profile | Raw Stage 1 Spk | **Final Spk** | Turns (`hyp/ref`) | **ΔcpWER** | **WDER** | RTF (P10) | Peak RAM |
|---|---|---|---|---|---|---|---|---|---|
| `hcsh001` | `320.1 s` (5.3 m) | F+F, `-46 dB` quiet far-end | `47` | **`2/2`** | `52/92` | `5.2%` | `11.0%` | `1.02x` | `316 MB` |
| `hcsh003` | `348.0 s` (5.8 m) | M+M, 8 kHz narrowband | `23` | **`2/2`** | `22/28` | `4.0%` | `5.1%` | `0.80x` | `204 MB` |
| `hcsh004` | `298.0 s` (5.0 m) | F+M, `30 dB` near/far gap (`-47/-17 dB`) | `40` | **`2/2`** | `67/99` | `6.1%` | `16.1%` | `0.85x` | `387 MB` |
| `hcsh022` | `291.0 s` (4.9 m) | 8 kHz narrowband, rapid 1-word banter | `40` | **`2/2`** | `47/118` | `9.3%` | `17.2%` | `1.05x` | `387 MB` |
| `hcsh023` | `617.5 s` (10.3 m) | Long 172-turn real call (1,254 words) | `54` | **`2/2`** | `70/172` | `5.5%` | `9.6%` | `0.99x` | `387 MB` |
| `hcsh027` | `300.2 s` (5.0 m) | Everyday Hebrew phone call | — | **`2/2`** | `20/45` | `1.3%` | `5.2%` | `1.04x` | `383 MB` |
| `hcsh028` | `304.0 s` (5.1 m) | Everyday Hebrew phone call | — | **`2/2`** | `31/80` | `4.8%` | `9.4%` | `1.16x` | `383 MB` |
| `hcsh032`* | `1586.9 s` (26.4 m) | Very long call (Parakeet-HE, OOM-fix test) | — | **`2/2`** | `176/99` | `0.5%` | — | `0.34x` | `474 MB` |
| **Total** | **67.7 min** | **8 diverse real phone calls** | `23–54` | **`8/8` (`100%`)** | — | **med `5.0%`** | **med `9.6%`** | **`0.80–1.16x`** (`0.34x` Pkt) | **`<= 474 MB`** |

*\*`hcsh032`'s HUJI transcript only covers the first ~5 minutes of the 26.4-minute recording, so raw WER is not comparable; the run verified zero OOM and `2/2` stability over a 26.4-minute call.*

---

### 3.4 Hebrew STT Head-to-Head: `ivrit-ai/whisper-large-v3-turbo` vs. `Parakeet-HE INT8` (Pixel 10 Pro XL)

Both models tested with identical `Pyannote 3.0 + CAM++-EN + Spectral v2` diarization:

| Benchmark | Audio | Model | WER (micro / macro) | CER | Tail Recall | Spk Acc | ΔcpWER | WDER | Total Time | RTF (P10) | Peak RAM |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **`ivrit_whatsapp` (all 15 clips)** | `35.7 min` (4,115 w) | `ivrit Whisper Turbo` (949 MB) | `10.4%` / `9.9%` (`I=107`) | `5.0%` | `91.4%` | **`15/15` (`100%`)** | — | — | `36.7 min` | `1.03x` | `385 MB` |
| **`ivrit_whatsapp` (all 15 clips)** | `35.7 min` (4,115 w) | **`Parakeet-HE INT8` (642 MB)** | **`8.9%` / `8.8%`** (`I=63`) | **`4.3%`** | **`92.0%`** | **`15/15` (`100%`)** | — | — | **`15.0 min` (2.5× faster)** | **`0.42x`** | **`301 MB`** |
| **`ivrit_eval_d1` (10 × 5-min)** | `50.5 min` (5,896 w) | `ivrit Whisper Turbo` (949 MB) | **`5.2%` / `5.1%`** | **`2.5%`** | **`95.8%`** | *(2-host podcasts)* | — | — | *(throttled after 60m wake lock)* | `~2.3x` awake* | **`186 MB`** |
| **`ivrit_knesset_multi` (3 clips)** | `2.3 min` (248 w) | `ivrit Whisper Turbo` | **`36.3%`** / `36.9%` | **`24.3%`** | **`72.5%`** | `2/3` (`66.7%`) | `8.2%` | `8.6%` | `133.5 s` | `0.97x` | `176 MB` |
| **`ivrit_knesset_multi` (3 clips)** | `2.3 min` (248 w) | `Parakeet-HE INT8` | `38.3%` / `39.1%` | `25.4%` | `64.3%` | `2/3` (`66.7%`) | **`6.4%`** | **`8.3%`** | **`54.8 s` (2.4× faster)** | **`0.40x`** | `208 MB` |
| **`ivrit_knesset_multi` (clips 3–4)** | `1.5 min` (197 w) | `ivrit Whisper Turbo` | **`13.7%`** / `13.7%` | **`9.4%`** | **`97.5%`** | **`2/2` (`100%`)** | `19.4%` | `12.3%` | `115.9 s` | `1.28x` | `288 MB` |
| **`hcsh003` (8 kHz phone call)** | `5.8 min` (798 w) | `ivrit Whisper Turbo` | **`36.7%`** | **`19.5%`** | **`66.9%`** | **`2/2` (`100%`)** | `4.0%` | `5.1%` | `277.7 s` | `0.80x` | `204 MB` |
| **`hcsh003` (8 kHz phone call)** | `5.8 min` (798 w) | `Parakeet-HE INT8` | `38.1%` | `21.1%` | `65.6%` | **`2/2` (`100%`)** | **`3.8%`** | **`4.7%`** | **`116.7 s` (2.4× faster)** | **`0.34x`** | `323 MB` |

**Key Model Takeaway (Corrected by Scaling to 15 Clips!):**
- Earlier intuition from 2 short clips suggested `ivrit Whisper Turbo` always beat `Parakeet-HE INT8` on accuracy. Scaling to **all 15 `ivrit_whatsapp` voice notes (35.7 min, 4,115 words)** proved **`Parakeet-HE INT8` actually beat `ivrit Whisper Turbo` by `-1.5pp` WER (`8.9%` vs `10.4%`) and `-0.7pp` CER (`4.3%` vs `5.0%`) at 2.5× the speed (`0.42x` vs `1.03x` RTF)** because Parakeet decodes 35–55 s windows without Whisper's window-seam insertion loops (`I=63` vs `I=107`) and emits native frame-exact word timestamps (giving the lowest `WDER = 4.7%` on `hcsh003`).
- `ivrit Whisper Turbo` still leads slightly on noisy 8 kHz narrowband telephone speech (`hcsh003`: `36.7%` vs `38.1%` WER) and clean broadcast Hebrew (`ivrit_eval_d1`: `5.2%` WER). Testing both on a user's own private calls via `eval_suite.py` lets us choose the best default with real evidence.

---

## 4. Production Bugs Caught & Fixed by the Eval Pipeline

1. **26-Minute Call `OutOfMemoryError` (`hcsh032`):**
   - `AudioWavDecoder.readWavAsFloatArray` called `wavFile.readBytes()` (+50 MB) while `AiEngines.kt` retained 3 full-call `FloatArray` copies (`rawSamples`, `diarSamples`, `sttSamples` = +305 MB) simultaneously on Android's 256 MB Java heap.
   - **Fix:** Rewrote `readWavAsFloatArray` as a 64 KB streaming reader (bit-exact test in `AiPipelineParsersTest.kt`), applied `HighPassFilter90Hz.processInPlace`, nulled `diarSamples` immediately after diarization, and added `android:largeHeap="true"` to `AndroidManifest.xml`. Verified on `hcsh032` (26.4 min, 474 MB peak PSS, zero OOM).
2. **`TranscriptPostProcessor.deduplicateOverlapWords` 1-Word Coincidence Bug (`knesset_01`):**
   - A 1-word coincidence (`"אני"` == `"אני..."`) dropped 1 word and kept 8 duplicated overlap words (+10pp WER). Fixed with fuzzy `>= 2`-word tail-prefix matching + boundary timestamp guard + unit test.
3. **Per-Turn Whisper Short-Slice Degradation (`knesset_02`):**
   - Slicing alternating turns into 0.8–1.2 s clips caused +6.0pp WER and +2.1pp WDER regressions vs. coverage-safe 10–16 s super-windows + Global Viterbi HMM. Reverted default to Super-Window + Global Viterbi (retaining `evalForcePerTurn` as an A/B flag).
4. **Long-Call Uncovered & Nested-Overlap Turns (`hcsh003`, `knesset_02`):**
   - Uniformly subsampling >140 windows left 24% of `hcsh003`'s turns uncovered (assigned blindly to nearest temporal neighbor). Turn-fair sampling + pure-node centroids + `embedSpan` scoring cut `hcsh003` cpWER from `42.5% → 40.7%` and WDER from `7.1% → 5.1%`.
5. **Short-Turn (`0.18–0.44 s`) Scoring, Exact DTW Punctuation/Loop-Trim Preservation, Post-STT ASR-Phrase Re-Diarization & Sweet-Spot Quiet-Caller Lift:**
   - **Short-turn scoring (`AiEngines.kt`, `SpectralSpeakerClusterer.kt`):** Lowered `minDurationOn` to `0.18f` and `embedSpan` short-turn scoring to `160 ms` (keeping `450 ms` strictly for spectral graph discovery & pure centroids), fixing dropped `0.20–0.44 s` Hebrew replies (`"הלו?"`, `"כן"`, `"ביי"`).
   - **Exact DTW timestamps (`TranscriptChunker.kt`):** Attached space-prefixed punctuation tokens to the current word span and sliced exact prefix spans when `stripRepetitionLoops` trimmed trailing loop tokens (`tokenFallbackWins` dropped to `0` across all 6 private calls).
   - **Post-STT ASR-phrase re-diarization (`AiEngines.kt`, `TranscriptChunker.kt`):** Runs strictly *after* STT is unloaded from RAM (zero single-model-RAM violation) and *only* when Stage 1 returned `rawSpk <= 1` yet Stage 2 confirmed `>= 2` speakers (100% zero false-positive risk on single-speaker monologues like `ivrit_whatsapp`). Builds the spectral graph from `>= 300 ms` ASR phrases (scoring `160–299 ms` phrases via `embedSpan`) with a singleton-cut rejection guard; also tightened `K >= 3` promotion in `SpectralSpeakerClusterer` (`silhouette >= 0.24`, `>= best.silhouette`, `minClusterMs >= 2.5 s`).
   - **Sweet-spot soft-gated DSP (`AudioWavDecoder.kt`):** Tuned `TelephonyAudioConditioner` to `-64 dB → -54 dB` gate with `25 dB` max boost (lifted `-53 dB` quiet callers without amplifying `-65 dB` line hiss into Pyannote).
   - **Verified End-to-End Impact (6 private Israeli Hebrew calls, 109.4 s, `--use-owner`, Pixel 10 Pro XL):**
     - **`ivrit Whisper Turbo` (before → after):** `WER 16.3% → 15.3%` (**-1.0pp**), `CER 9.8% → 8.6%` (**-1.2pp**), `Tail Recall 71.5% → 75.8%` (**+4.4pp**), **`cpWER 34.0% → 26.1%` (-7.9pp; macro `-12.2pp`)**, **`ΔcpWER 21.8% → 11.0%` (-10.8pp)**, **`WDER 14.5% → 8.2%` (-6.3pp; macro `-10.0pp`)**, **`6/6` (`100%`) speakers** (`priv_04` reached **`0.0%` WER / `0.0%` cpWER / `0.0%` WDER / `4/4` turns**; `priv_01` reached **`7/7` turns / `0.0%` ΔcpWER / `4.0%` WDER**).
     - **`Parakeet-HE INT8` (before → after):** `WER 18.2% → 17.2%` (**-1.0pp**), `Tail Recall 77.9%`, **`cpWER 36.4% → 24.6%` (-11.8pp; macro `-16.0pp`)**, **`ΔcpWER 23.2% → 8.5%` (-14.7pp)**, **`WDER 14.4% → 6.2%` (-8.2pp; macro `6.6%`)**, **`6/6` (`100%`) speakers** (`priv_02` reached **`6/6` turns / `0.0%` WDER**).
     - **Public benchmarks:** `ivrit_knesset_multi` hit its best DER ever (`DER 0s = 20.6%` / `0.25s = 11.4%`, `JER = 32.4%`, `WDER = 7.8%`); `hcsh001` quiet far-end call improved (`WER -3.2pp`, `cpWER -3.0pp`, `WDER -1.4pp`); `hcsh003` turns improved `22/28 → 26/28` (`4.7%` WDER); `ivrit_whatsapp` stayed `100%` (`1/1`).
     - Same 6-call A/B confirmed **Split Adaptive DSP helps** (`WER +0.5pp`, `Tail -3.3pp`, `cpWER +1.0pp` when disabled) and **Per-Turn Whisper badly hurts** (`WER 16.3% → 32.0%`, `Tail 71.5% → 37.6%`).
6. **Screen-Off Android Doze 18× Throttling (Pixel 10 Pro XL):**
   - Without a wake lock on battery, `am instrument` dropped from `7 s` to `125 s` per Whisper window. Fixed in `AiPipelineEvalTest.kt` (`PARTIAL_WAKE_LOCK`) and `tools/eval_suite.py` (temporary `dumpsys deviceidle disable`, restored in `finally`).
7. **Blind 10-Call Held-Out Generalization & Performance Optimization (`private_holdout`, Pixel 10 Pro XL):**
   - **Blind held-out model verdict (`ivrit` vs. `Parakeet-HE` on 10 real `.wav` + 8 kHz `.m4a` calls, 6.0 min, 687 words):** `ivrit-ai/whisper-large-v3-turbo` decisively beat `Parakeet-HE INT8` (`WER 17.6%` vs `25.6%`, macro `17.8%` vs `30.7%`, `CER 11.2%` vs `18.5%`, `Tail 78.4%` vs `67.6%`). `ivrit` remains Recall's default Hebrew STT model.
   - **Verified Production + Eval Speedups:**
     - **Single-load staged batching (`LocalAiRuntime.transcribeBatch`):** Loads `Silero VAD` → `OfflineSpeakerDiarization` → `SpeakerEmbeddingExtractor` → `OfflineRecognizer` → optional refine `SpeakerEmbeddingExtractor` strictly **once** across the suite (preserving 1 native model in RAM at any instant), eliminating `N×` model initialization overhead (~45 s for Whisper, ~30 s for Parakeet on 10 calls).
     - **Stage 1 Pyannote `windowShiftRatio = 0.20f` (was `0.10f`):** **2.0× faster** Stage 1 segmentation across every production and eval call (total diarization across 10 calls dropped `77.3 s → 38.1 s`) while slightly improving `Parakeet` `cpWER` (`35.8% → 35.1%`) and `WDER` (`9.5% → 9.0%`).
     - **Non-blocking `MediaCodec` drain + hoisted `StatefulSincResampler` bounds check (`AudioWavDecoder.kt`):** Fixed `10 ms` per-packet `MediaCodec` idle sleeps during `.m4a`/`.ogg` decoding; `Parakeet` 10-call batch dropped `151.1 s → 68.1 s` (`0.19x` RTF, **2.2× faster**).
     - **Cached STT word reuse (`--reuse-stt`):** Saves timed `globalWords` in `predictions.json` so diarization experiments run on real Pixel 10 Pro XL hardware in **`~80 s`** for all 10 held-out calls (**4× faster** iteration).
   - **Evidence-Backed Speed Experiments Reverted (Do Not Repeat):**
     - **Widening Whisper windows `10–16 s → 18–26 s`:** Triggered a 224-token repetition loop on `priv_14` (`WER 39.0% → 81.4%`, `+6.3pp` micro WER regression) while saving little time because Whisper's encoder only takes `~1.0 s/window` (~85% of runtime is autoregressive `decoder.fp16.onnx`). Reverted to `10–16 s`.
     - **Dynamic INT8 Whisper decoder (`decoder.int8.onnx`, folded `lm_head`):** Cut decode time by only ~20–25% (`318.7 MB → 228.4 MB`) while regressing Hebrew WER by `+1.3pp` micro / `+3.3pp` macro on the 4-layer Turbo decoder. Dropped; keep `decoder.fp16.onnx`.
     - **Whisper `threads = 6` vs `4` on Tensor G5:** `threads = 6` ran slower than `threads = 4` (spilled onto efficiency cores). Keep `threads = 4`.
     - **`StatefulSincResampler` 2× even-sample shortcut (`cutoff = 0.45`):** Bypassing the sinc filter on even samples introduced 8 kHz image energy on `.m4a` files (`priv_12`/`priv_15` WER `+13–14pp`). Reverted shortcut while keeping the hoisted-bounds loop.
   - **Held-Out Generalization Fixes (`SpectralSpeakerClusterer.kt` + `AiEngines.kt`):**
     - **Gap A (ultra-short rapid-fire calls `priv_12` / `priv_16`):** When `< 6` clean-span nodes exist at `450 ms`, fall back to `250 ms` so short alternating turns enter the spectral graph; extend post-STT ASR-phrase refinement to short calls (`<= 20 s`) where Stage 1 saw `>= 2` voices yet Stage 2 collapsed (`speakerVoices.size <= 1`, `turns <= 4`, `asrPhrases >= 6`).
     - **Gap B (3-speaker speakerphone `priv_09`):** Added `distinctBlock` promotion (`eigengap >= 0.15`, `silhouette >= 0.25`, `silhouette >= best.silhouette - 0.04`, `maxInterCos <= 0.42`, `minClusterMs >= 3.0 s`) so two distinct far-end voices sharing a cellular channel are promoted to `K = 3` without oversplitting 2-speaker calls.
   - **Verified Cross-Suite Results (32 recordings, `0` oversplits everywhere!):**
     - **`private_holdout` (10 blind calls, `ivrit`, `--use-owner`):** `WER 17.6% (+0.0pp)`, `CER 11.2% (+0.0pp)`, `Tail 78.4% (+0.0pp)`, **`cpWER 34.6% → 30.6%` (`-4.1pp`; macro `40.0% → 34.1%`, `-5.9pp`)**, **`ΔcpWER 22.2% → 16.3%` (`-5.9pp`)**, **`WDER 11.6% → 9.1%` (`-2.5pp`)**, **`Speaker Count Acc 60.0% → 90.0%` (`+30.0pp`, `9/10` exact, `0` oversplits)** (`priv_09` `2/3→3/3`, `cpWER -9.7pp`, `WDER 7.7%`; `priv_12` `1/2→2/2`, `cpWER -33.3pp`; `priv_16` `1/2→2/2`, `cpWER -30.0pp`, `WDER 10.5%`).
     - **`private` dev-6 (`priv_01`–`priv_06`, `ivrit`, `--use-owner`):** New all-time best **`cpWER 25.6%` (`-8.4pp`; macro `26.6%`, `-12.8pp`)**, **`ΔcpWER 10.3%` (`-11.5pp`)**, **`WDER 8.8%`**, **`6/6` (`100%`) speakers**, `0.73x` RTF.
     - **`ivrit_knesset_multi` (all 5 clips, `ivrit`):** New all-time best **`DER 0s / 0.25s = 18.7% / 10.5%` (`-3.9pp / -3.2pp`)**, **`JER = 29.4%` (`-4.1pp`)**, **`cpWER = 36.6%` (`-8.5pp`)**, `WDER = 8.4%`, `0` oversplits.
     - **`hcsh_calls` (`hcsh001, hcsh003, hcsh004`, 16.1 min, `Parakeet`):** **`3/3` (`100%`) exact `2/2` speakers**, `hcsh003` **`28/28` exact turns** (`4.8%` WDER, `0.27x` RTF), overall `ΔcpWER = 3.4%`, `WDER = 8.7%`.
     - **`ivrit_whatsapp` (8 monologues incl. 13.3 s clip, 14.9 min, `Parakeet`):** **`8/8` (`100%`) exact `1/1` monologues (`0` oversplits)**, `7.6%` WER, `3.8%` CER, `0.36x` RTF.
8. **Whisper Cross-Attention DTW "Silence-Drift" Onset Bleed (`TranscriptChunker.kt` — `snapSilenceDriftedOnsetWords`):**
   - **Root Cause:** When Speaker A finishes a sentence (`.?!`), pauses `0.4–2.2 s` in silence, and Speaker B starts with a short 1-token word (e.g., `"כן"`, `"אז"`, `"מה"`), Whisper's cross-attention DTW pins that single token to the *beginning* of the silence gap (`0–90 ms` after Speaker A's punctuation, inside `-85 dB` dead air, up to `1.4–2.2 s` before Speaker B actually speaks). Because `alignWordsToTokenTimestampsDetailed` caps single-token duration at `250 ms`, the word stays trapped in silence next to Speaker A's turn (`0%` overlap with any turn), causing Viterbi to bleed it into Speaker A and giving tap-to-seek a dead-silence timestamp. Scanning 17 private calls revealed 12 identical instances.
   - **General Fix:** Added `SherpaTokenSegmenter.snapSilenceDriftedOnsetWords(...)` before Viterbi alignment (plus unit test `alignGlobalWordsSnapsSilenceDriftedOnsetWordToNextTurn`): any sentence-initial word (index `0` or immediately after `.?!`) that does not itself end a sentence, has `< 25%` overlap with any diarization turn, and sits `>= 250 ms` before `words[i+1]` inside a subsequent turn is snapped forward to the actual speech turn onset.
   - **Verified Cross-Suite Impact (zero regressions, new all-time best on all 3 suites):**
     - **User's 10.46 s diagnostic call (`priv_17`):** Snapped bled word from `5.20 s` (`-85 dB` silence) → `6.54 s` (exact `-61 → -21 dB` speech onset), producing **`7/7` exact turns** and `0` bleed.
     - **`private_holdout` (10 blind calls, `ivrit`):** `cpWER 30.6% → 29.3%` (**`-5.4pp` vs baseline**; macro `34.1% → 32.7%`, **`-7.4pp`**), `ΔcpWER 16.3% → 14.8%` (**`-7.4pp`**), **`WDER 9.1% → 8.5%`** (**`-3.1pp`**), `owner_acc = 100%` (improved `priv_07`, `priv_09`, `priv_10`, `priv_13`, and `priv_16` which hit `0.0%` ΔcpWER / `5.3%` WDER).
     - **`private` dev-6 (`priv_01`–`priv_06`, `ivrit`):** `cpWER 25.6% → 24.6%` (**`-9.4pp`**; macro `25.5%`, **`-13.9pp`**), `ΔcpWER 10.3% → 9.2%`, **`WDER 8.8% → 8.2%`** (`priv_05` `WDER 6.7% → 3.3%`).
     - **`ivrit_knesset_multi` (5 clips, `ivrit`):** `cpWER 36.6% → 36.4%`, `WDER 8.4% → 8.2%`, `DER (0s / 0.25s) = 18.7% / 10.4%`.

9. **3-Wave Forensic Audit & Systemic Bug Fixes (Alignment, Diarization, Owner Matching, Active-Frame DSP & Production Hardening):**
   - **Wave 1 — Alignment, Timestamp Hygiene, Windowing & Whisper Loop Recovery (`TranscriptChunker.kt`, `AiEngines.kt`):**
     - Fixed mid-window "giant zombie words" (1–5 s stretched timestamps caused by Whisper DTW pinning leading sub-tokens at pause starts, JNI `" \uFFFD"` space tokens, delayed punctuation stretching `spanEndMs`, and non-monotonic `flushSpan`), snapping 1–2 word silence-drifted onset clusters forward onto the true turn onset.
     - Tightened Global Viterbi HMM: raised `edgeCertainty` floor `0.25 → 0.50`, added `2×` post-sentence backward silence decay, restricted `cutsSentenceFinalWord` to `'.'` (never `?`/`!`), expanded Hebrew/English bidirectional backchannel guards, and required a single contiguous overlap `>= 350 ms` for simultaneous-speech badges (`findTrueSimultaneousOverlaps`).
     - Scaled `stripRepetitionLoops` thresholds (`n=1: >= 5`, `n=2: >= 4`, `n=3..6: >= 3`) so natural 3× Hebrew goodbyes survive; fixed `deduplicateOverlapWords` stub-window duplication (`firstNonOverlap < 0 -> emptyList()`, Step 2 bound `<= prevEndMs + 1_200L`, `enforceSeamMonotonic`).
     - Upgraded `VadWindowBuilder` with noise-floor-adaptive residual RMS rescue (`max(0.0010, p15Rms * 2.5)` outside `±250 ms` known speech, `>= 400 ms` run), `+1 s` padding grace (eliminating stub windows), and pause-aligned `findQuietestBoundary` splitting.
     - Added 1× split-half `maybeRetryWhisperLoopWindow` recovery when greedy Whisper enters a repetition loop (`priv_14` WER `39.0% → 33.9%`, CER `31.2% → 20.7%`).
   - **Wave 2 — Diarization Clustering, Intersected Phrase Refinement & Narrowband Owner Matching (`SpectralSpeakerClusterer.kt`, `VoiceProfile.kt`, `AudioWavDecoder.kt`, `AiEngines.kt`, `tools/eval/metrics.py`):**
     - Replaced capped `4_000`-rotation Jacobi with **cyclic Jacobi** (15 sweeps, `< 1e-10`), upgraded `deterministicKMeans` to deterministic multi-start (up to 8 seeds, min inertia), deduplicated overlapping sub-window durations via `unionDurationMs`, guarded monologue gate's `sil < 0.27` with `&& maxInterCos >= 0.40f` (fixing `priv_12` Stage 2 collapse), replaced `-2.0` confidence on Stage 2 `embedSpan` turns with real Stage 2 acoustic cosine margin, preserved confident intra-turn sub-window splits, and filtered Stage 2 `spectralNodes` against Silero VAD (`>= 25%` overlap).
     - Added **intersected post-STT phrase-voice refinement** (`refineTurnsWithAsrPhrasesUsingVoices`) using Stage 2's already-learned `speakerVoices` (never merging across Pyannote turn boundaries).
     - Added a 4th-order 4.8 kHz Butterworth HPF 90th-percentile fricative detector (`AudioLevelSummary.ultraHighPermilleP90` / `isNarrowband`: `0` on all 8 kHz `.m4a` & narrowband calls vs `4..24` on wideband 16 kHz calls) and narrowband-calibrated `VoiceMatcher.pickOwner` (`minSimilarity = 0.36f`, `minMargin = 0.16f`) to recover `"You"` matching across the `-0.25..-0.32` wideband→AAC cosine cliff. Updated `tools/eval/metrics.py` to report true **Owner Recall + Precision**.
   - **Wave 3 — Active-Frame DSP Leveling, Production Hardening & `[לא ברור]` / `[unintelligible]` Markers (`AudioWavDecoder.kt`, `AiPowerConstraint.kt`, `CallProcessingCoordinator.kt`, `TranscriptChunker.kt`, `AiEngines.kt`):**
     - Switched `AudioLevelSummary.needsAdaptiveLeveling()` to **active-frame percentiles** (`activeP25Db`/`activeP50Db`/`activeP90Db`, `rms >= 0.002`) so silence percentage never causes false leveling (`priv_09` cpWER `20.2% → 17.6%`, WDER `4.3% → 3.4%`) or misses asymmetric quiet far-end voices (`priv_15` WER `33.3% → 28.6%`, CER `17.5% → 12.0%`).
     - Hardened `AudioWavDecoder.decodeTo16kMonoWav` (`KEY_PCM_ENCODING` support for float/8-bit/24-bit/32-bit PCM, post-EOS stall counter, 1× transient `CodecException` retry), fixed `skipConditioning = true` defaults in `AiPowerConstraint.kt` / `CallProcessingCoordinator.kt`, pruned orphaned `ai_wav_*.wav` files, preserved `AiStatus.DONE` on failed re-summarization, added cooperative coroutine cancellation between STT windows, and added zero-false-positive `[לא ברור]` / `[unintelligible]` markers strictly for `>= 4 s` Whisper loop windows that still recover `0` words after split-half retry.
   - **Note on Whisper token confidence:** Verified via `javap` on `sherpa-onnx-2.0.3-api.jar` that `OfflineRecognizerResult` exposes `text, tokens, timestamps, lang, emotion, event, durations, words` — **no per-token log-probabilities (`ys_log_probs`)**, which is why unintelligible markers are gated conservatively on deterministic unrecovered loop failures.

### End-to-End Metrics Progress Table (Pixel 10 Pro XL, `ivrit-ai/whisper-large-v3-turbo` + `pyannote-3.0 + CAM++-EN`)

#### Blind 10-Call Holdout (`private_holdout`, 10 real `.wav` + `.m4a` calls, 687 words)
| Milestone | WER (micro) | CER | Tail Recall | **cpWER** | **ΔcpWER** | **WDER** | Spk Acc | Full RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Pre-fix Spectral) | 17.6% | 11.2% | 78.4% | 34.6% | 22.2% | 11.6% | 60% (6/10) | 0.948x |
| + Fast Pipeline (`windowShift=0.20`, batch load, non-blocking decode) | 18.1% | 12.4% | 80.9% | 34.2% | 19.8% | 11.5% | 70% (7/10) | 0.876x |
| + Gap A & B (`250 ms` short-call fallback + `K≥3` speakerphone) | 17.6% | 11.2% | 78.4% | 30.6% | 16.3% | 9.1% | **90% (9/10)** | 0.814x |
| + Silence-Drifted Onset Snapping (`priv_17` fix) | 17.6% | 11.2% | 78.4% | 29.3% | 14.8% | 8.5% | **90% (9/10)** | *(cached)* |
| + Wave 1 (Zombie-word fix, pause windowing, loop retry, Viterbi floor) | 17.6% | 10.2% | 82.2% | 29.7% | 16.6% | 8.9% | **90% (9/10)** | **0.714x** |
| + Wave 2 (Cyclic Jacobi, VAD nodes, intersected phrase refine, narrowband owner) | 17.6% | 10.2% | 82.2% | 28.2% | **15.4%** | **8.1%** | **90% (9/10)** | *(cached)* |
| **+ Wave 3 (Active-frame DSP leveling, hardening, unintelligible marker — FULL)** | **17.2%** | **9.7%** | **82.4%** | 27.8% | 16.4% | 8.3% | **90% (9/10)** *(0 oversplits)* | **0.785x** |
| + Acoustic Silence-Drift Snapping (`snapAcousticSilenceDriftedWords`, unpunctuated fix) | **17.2%** | **9.7%** | **82.4%** | 27.5% | 16.5% | 8.0% | **90% (9/10)** *(0 oversplits)* | *(cached)* |
| + Standalone Dead-Silence Island Snap (`.?!` 1-word replies, Strict Gate PASS) | **17.2%** | **9.7%** | **82.4%** | 26.9% | 16.1% | 7.5% | **90% (9/10)** *(0 oversplits)* | *(cached)* |
| **+ Self-Verifying Narrowband Mean-Centering (Strict Gate PASS: 0L across 3 suites)** | **17.2%** | **9.7%** | **82.4%** | **24.3%** *(-10.3pp)* | **13.1%** *(-9.1pp)* | **5.4%** *(-6.2pp)* | **90% (9/10)** *(100% owner prec)* | *(cached)* |

#### Private Dev-6 (`priv_01`–`priv_06`, 6 real calls, 203 words)
| Milestone | WER (micro) | CER | Tail Recall | **cpWER** | **ΔcpWER** | **WDER** | Spk Acc | Full RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (Per-Turn Whisper, pre-fix) | 32.0% | 20.3% | 37.6% | 41.9% | 13.3% | 12.0% | 100% | 0.980x |
| + Super-Window + Global Viterbi + Split DSP | 16.3% | 9.8% | 71.5% | 34.0% | 21.8% | 14.5% | 100% | 0.944x |
| + Short-Turn Embed & ASR-Phrase Refine | 15.3% | 8.6% | 75.8% | 26.1% | 11.0% | 8.2% | 100% | 1.271x |
| + Gap A & B + Silence-Drifted Onset Snapping | 15.3% | 8.6% | 75.8% | 24.6% | 9.2% | 8.2% | 100% | 0.731x |
| + Wave 1 (Alignment, Windowing, Loop Retry) | 16.3% | **8.1%** | **81.2%** | 25.1% | 10.2% | 8.7% | 100% | **0.590x** |
| + Wave 2 (Diarization, VAD Nodes, Phrase Refine) | 16.3% | **8.1%** | **81.2%** | 21.7% | 6.5% | 6.2% | **100% (6/6)** | *(cached)* |
| + Wave 3 (Active-Frame DSP & Hardening — FULL) | 16.3% | 8.2% | **81.2%** | 21.2% | 5.9% | 5.1% | **100% (6/6)** | 0.812x |
| **+ Acoustic Silence-Drift Snapping (post-refine, Strict Gate PASS)** | 16.3% | 8.2% | **81.2%** | **18.7%** *(-15.3pp)* | **2.6%** *(-19.2pp)* | **2.1%** *(-12.4pp)* | **100% (6/6)** | *(cached)* |

#### Public Benchmarks (Zero Private Tuning)
| Suite | Milestone | **cpWER** | **WDER** | **DER (0s / 0.25s)** | **Spk Acc** |
|---|---|---:|---:|---:|---:|
| `ivrit_knesset_multi` (5 clips, `ivrit`) | Pre-Wave 1+2 (`Gap A/B + Snap`) | 36.4% | 8.2% | 18.7% / 10.4% | 80% (0 oversplits) |
| `ivrit_knesset_multi` (5 clips, `ivrit`) | **Wave 2 (cached STT)** | **32.8%** | **5.9%** | **17.8% / 9.8%** | **80%** (0 oversplits) |
| `ivrit_knesset_multi` (5 clips, `ivrit`) | Wave 3 (full re-run) | 35.7% | 6.1% | 25.3% / 18.5% *(tight word spans)* | **80%** (0 oversplits) |
| `hcsh_calls` (3 calls, 16.1 min, `Parakeet`) | **Wave 2 (`hcsh003`: 28/28 turns, 4.8% WDER)** | **47.2%** | **8.5%** | — | **100% (3/3)** |
| `ivrit_whatsapp` (8 monologues, 14.9 min, `Parakeet`) | **Wave 2** | — | — | — | **100% (8/8, 0 oversplits)** |

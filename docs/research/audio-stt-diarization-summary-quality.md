# Audio DSP, Hebrew STT, Automatic Diarization & Summary Language Research

> Deep-dive technical audit, implemented fixes (PR #12), real-device Pixel 9 Pro XL / GrapheneOS findings, and next-step plan for improving 100% offline Hebrew call-recording AI quality in **Recall**.
>
> Companion to [ai-runtime-compatibility.md](ai-runtime-compatibility.md) (which covers native runtime benchmarks & GrapheneOS MTE verification across Pixel 6 / 9 Pro XL / 10 Pro XL).

---

## 1. Executive Summary & Real-Device Field Results

Following PR #10/#11, real-world testing on **Pixel 9 Pro XL (GrapheneOS 17, full hardware MTE, 16 GB RAM)** exposed three concrete quality gaps on Hebrew cellular calls:
1. **Transcription accuracy (~70% or lower on unclear calls)** — slow `whisper.cpp` GGML or degraded INT8 Whisper ONNX, plus aliased audio resampling and unleveled near/far caller volume.
2. **Speaker separation** — artificial 2-speaker cap (or 5–7 fake phantom speakers under raw `FastClustering(numClusters = -1)`) and misaligned chat bubbles.
3. **Summary & key-point language inconsistency** — randomly flipping between Hebrew and English (or Hebrew summary + English bullets) on Hebrew calls.

### What Was Implemented in PR #12 (Phases 1–3)

| Area | Implemented in PR #12 | Real-Device Result (Pixel 9 Pro XL, GrapheneOS) |
|---|---|---|
| **Audio DSP & VAD** | Stateful 64-phase Kaiser-windowed sinc resampler (`StatefulSincResampler`) + 90 Hz Butterworth HPF + noise-gated syllabic DRC/AGC + soft limiter (`TelephonyAudioConditioner`) + bundled MIT `silero_vad.onnx` (629 KB, `sherpa-onnx` `Vad`) | Cleanly removes aliasing, equalizes quiet far-end callers, and strips dead air/ringtones before diarization & STT. |
| **Hebrew STT** | Wired `VadWindowBuilder`, `SherpaTokenSegmenter.toSpeakerAttributedSegments`, `TranscriptPostProcessor` (repetition-loop & overlap dedup), `detectParakeetFeatureDim` (`128` mel bins), FP16/FP32 Whisper decoder preference in `ModelManager`, and tested `krut42/voice-parakeet-he-int8` (`thewh1teagle/parakeet-tdt-0.6b-v3-he`) | **`parakeet-he` is dramatically faster** (~10× real-time, true word timestamps), **but not more accurate than `ivrit-ai/whisper-large-v3-turbo`** on real Hebrew calls. Confirms `ivrit-ai` remains the Hebrew accuracy leader — next step is hybrid INT8-encoder + FP16-decoder `ivrit-ai` ONNX (see §6). |
| **Auto Diarization** | Removed manual `2 / 3 / Auto` cap; implemented two-stage automatic speaker discovery (`OfflineSpeakerDiarization` with `reverb-diarization-v1` FP32 + `nemo_en_titanet_large.onnx` → `SpeakerEmbeddingExtractor` turn re-embedding → `SpeakerClusterConsolidator` cosine AHC + pyannote-style `min_cluster_size` absorption); fixed alignment bugs (`< 6`-char merge bug, active-speech interpolation, multi-speaker segment splitting, speaker-aligned super-windows) | **Noticeably improved** over `pyannote` INT8 + `3D-Speaker` `zh-cn`, though **not yet at studio/dual-channel accuracy** due to mono compressed cellular audio limits (see §4.4 for realistic bounds & next levers). |
| **Summary Language** | Added `SummaryLanguage` (`Match call` default / `עברית` / `English`), `SummaryLanguageResolver` (15% Hebrew threshold for Hebrish), 100% Hebrew `SummaryPromptBuilder` (`סיכום:`, `נקודות עיקריות:`, `דובר 1:`), native `LlamaBridge.applyChatTemplate` + `LlamaBridge.generate` (removing Llamatik's hardcoded English `CONTEXT:`/`QUESTION:` wrapper & wrong Gemma turn tags), `SummaryLanguageValidator` + 1× greedy in-memory retry with header prefill, and expanded `SummaryParser` Hebrew headers | **Validated: summaries & key points are much better** and stay consistently in the call's language (`Gemma 3 4B IT Q4_K_M`). |

---

## 2. Telephony Audio Conditioning & Resampling

### 2.1 Root Causes Found in Previous `AudioWavDecoder.kt`
1. **Unfiltered 3:1 decimation (aliasing):** GrapheneOS Dialer `.ogg`/Opus files decode at **48 kHz** via `MediaCodec`. The old linear `PcmResampler.resampleTo16k` computed `srcPos = i * 3.0` (`frac = 0.0` on every output sample), dropping 2 of every 3 samples with **zero anti-aliasing low-pass filter**. Energy in 8–24 kHz folded directly back into 0–8 kHz speech, smearing Hebrew fricatives (`ש / ס / צ / ז / ח / כ`). On 8 kHz AMR-NB (`ratio = 0.5`), linear upsampling also created spectral imaging mirrors in 4–8 kHz.
2. **Per-buffer stateless resampling glitches:** Calling `resampleTo16k` independently on every ~20 ms `MediaCodec` buffer truncated fractional remainders (`~50` phase jumps/sec on 44.1 kHz or uneven frames) and clamped boundary samples.
3. **15–30 dB near-end vs. far-end loudness gap:** Whisper normalizes log-Mel spectrograms **globally per 30 s window** (`clamp(log10(mel), max - 8.0)`). When the local microphone peaks around `-6 dBFS` and the cellular far-end caller sits at `-25` to `-35 dBFS`, the loud speaker pins `max` high and crushes the quiet caller's consonants into the `-8.0` floor — hurting both Whisper WER and `pyannote`/`reverb` segmentation.

### 2.2 Implemented DSP Pipeline (`AudioWavDecoder.kt` & `AiEngines.kt`)
- **`StatefulSincResampler`:** 64-phase, 17-tap Kaiser-windowed (`β = 5.5`) polyphase FIR resampler with low-pass cutoff at `0.45 * min(srcRate, 16000)` (~7.2 kHz for 48 kHz → 16 kHz), preserving tail history and fractional phase across `MediaCodec` buffers. Pure Kotlin, unit-tested, `< 50 ms` per 5-minute call.
- **`TelephonyAudioConditioner`:**
  1. 2nd-order Butterworth high-pass filter at **90 Hz** (strips 50/60 Hz hum, DC offset, and handling rumble without touching vocal fundamentals/formants).
  2. **Noise-gated soft-knee syllabic DRC/AGC:** 10 ms attack / 180 ms release RMS envelope, noise floor gate at `-45 dBFS` (so dead silence and cellular comfort noise are never boosted into hiss), compressing loud near-end peaks (`> -24 dBFS`, 3:1 ratio) and lifting quiet far-end voices up to `+14 dB` toward `-18 dBFS` RMS.
  3. Smooth hyperbolic soft limiter at `-1 dBFS` peak ceiling.
- **Bundled Silero VAD (`app/src/main/assets/silero_vad.onnx`, 629 KB, MIT license):**
  - Uses `com.k2fsa.sherpa.onnx.Vad` + `SileroVadModelConfig` (already bundled inside `sherpa-onnx:2.0.3`), runs in `< 1 ms` per 30 s of audio, and strictly calls `vad.release()` in `finally` before any diarizer or STT model loads.
  - Replaces raw RMS energy splitting for stripping ringtones, dial tones, hold music, and dead air, feeding `VadWindowBuilder` clean speech intervals (with 2 s overlap + word-level deduplication only when an unbroken monologue exceeds max window duration).

### 2.3 Why Neural Speech Denoisers Are Kept OFF by Default
- `sherpa-onnx:2.0.3` includes `OfflineSpeechDenoiser` (GTCRN / DPDFNet / VoxLock), **but** Interspeech/ICASSP literature (*"When De-noising Hurts"*, *"Where Speech Enhancement Hurts Recognition"*) consistently shows generic single-channel neural denoisers **increase Whisper WER** and **distort speaker-embedding timbre** on normal calls.
- Cellular calls have already passed through handset mic DSP and AMR/EVS/Opus codec noise suppression; stacking neural magnitude masking strips weak Hebrew fricatives (`ש / ס / פ / ח`) and shifts vocal-tract harmonics needed by TitaNet/WeSpeaker.
- **Policy:** Keep neural denoising **OFF by default**. Only ever consider exposing it later as an explicit opt-in *"Enhance very noisy call"* retry with wet/dry mixing (~50–60%) for extreme wind/highway SNR calls.

---

## 3. Hebrew Speech-to-Text: Models & Runtime Trade-Offs

### 3.1 Binary Audit of Llamatik `WhisperBridge` (`com.llamatik:core-android:2.5.2`)
Inspecting `jni/arm64-v8a/` inside `core-release.aar` explained why GGML Whisper via Llamatik was ~10–20× slower than `sherpa-onnx` on Pixel 9 Pro XL:
1. **CPU-only, zero GPU/KleidiAI acceleration:** Ships standard NEON/`DOTPROD`/`MATMUL_INT8` builds — **no `libggml-vulkan.so`, no `libggml-opencl.so`, and zero Arm KleidiAI (`kai_`) symbols**.
2. **No decoding knobs exposed:** Unlike `LlamaBridge.updateGenerateParams(...)`, `WhisperBridge` exposes no `n_threads`, `best_of`, `beam_size`, `temperature_inc`, or `no_context`. Default `whisper.cpp` parameters (`best_of = 5`, `temperature_inc = 0.2` retrying noisy cellular segments up to 6×, plus `libomp.so` thread-pool contention across Tensor G4's 4 LITTLE cores) cripple latency.
3. **MTE & `Q5_0` overhead:** On Tensor G4 under GrapheneOS full hardware MTE, Llamatik `whisper.cpp` ran ~1.5–2× slower than on Pixel 6 (`0.47–0.50x` vs `0.334x` RTF on `base.en-q5_1`), whereas `sherpa-onnx` pinned to 4 big/mid cores ran `0.192x` RTF.

### 3.2 Hebrew STT Model Comparison

| Model & Format | Runtime | Accuracy (Hebrew Telephony) | Speed (Pixel 9 Pro XL) | Word Timestamps | Notes & Verdict |
|---|---|---|---|---|---|
| **`ivrit-ai/whisper-large-v3-turbo`** (`ggml-q5_0.bin`, 548 MB) | Llamatik `whisper.cpp` | **High** (~5.3% `eval-d1`, ~7.1% `eval-whatsapp`) | **Very slow** (Llamatik CPU-only, no thread/beam knobs) | Phrase-level (`t0`, `t1`) | Best raw accuracy among currently packaged single-file models, bottlenecked strictly by Llamatik's wrapper. |
| **`pantinor` `ivrit-ai` INT8 ONNX** (`encoder.int8` + `decoder.int8`, ~988 MB) | `sherpa-onnx` | **Degraded** on noisy calls | **Fast** | None (estimated) | Dynamic INT8 PTQ on the pruned **4-layer** turbo decoder hurts autoregressive logit margins on muffled Hebrew clitics (`ב/ל/מ/ה/ו/כ/ש`) & Hebrish. |
| **`krut42/voice-parakeet-he-int8`** (`thewh1teagle/parakeet-tdt-0.6b-v3-he`, 642 MB, 128 mels) | `sherpa-onnx` | **Mixed / lower than `ivrit-ai`** on real calls (~6.1% `eval-d1`, ~8.8% `eval-whatsapp`, ~26% FLEURS; INT8 degrades non-English further) | **Fastest (~10× real-time)** | **True native token timestamps** | Zero Whisper hallucination loops, huge speed win, **confirmed on-device to be much faster but not more accurate than `ivrit-ai`**. |
| **Hybrid `ivrit-ai/whisper-large-v3-turbo` ONNX (`encoder.int8.onnx` 644 MB + `decoder.fp16.onnx` 304 MB + 6-head DTW cross-attention)** *(Implemented & Provisioned)* | `sherpa-onnx` (`enableTokenTimestamps = true`, `enableSegmentTimestamps = false`, `max_tokens_per_second = 16`) | **Best Fast Option** (full `ivrit-ai` FP16 decoder precision: `0.00569` max logit diff vs FP32, exact top-1 agreement) | **Fast** (~80–85% of CPU time is in INT8 encoder; total bundle 949 MB — smaller than `pantinor`'s 988 MB INT8) | **True DTW word timestamps** (6 alignment heads `[[2,4],[2,11],[3,3],[3,6],[3,11],[3,14]]`) | Exported directly from official `ivrit-ai/whisper-large-v3-turbo` in 3 low-RAM stages; `ModelManager.kt` (`detectSttModel` + `importSttDirectory`) prefers FP16/FP32 Whisper decoders over INT8. |
| **`ivrit-ai/whisper-large-v3` (32-layer)** or `turbo` via standalone `whisper.cpp` JNI (`KleidiAI` + `Vulkan`) *(Optional Future)* | Custom NDK JNI (`-DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON`) | **Absolute ceiling** (32-layer decoder recovers muffled Hebrew context best + `initial_prompt`) | 2–4× faster than Llamatik (turbo interactive; 32-layer suited to charging/overnight mode) | DTW `t_dtw` available in `libwhisper` | Worth building only if hybrid `sherpa-onnx` Whisper doesn't already meet accuracy goals. |

*(Important model note: `ivrit-ai/yi-whisper-*` models are **Yiddish (`yi`)**, not Modern Hebrew. `ivrit-ai/zipformer2-66m-streaming-he` is ~23.4% WER with no punctuation and is for live dictation only. Stock NVIDIA `parakeet-tdt-0.6b-v3` covers 25 European languages without Hebrew.)*

### 3.3 Hybrid `ivrit-ai/whisper-large-v3-turbo` Export Recipe & Key Gotchas
Exporting official HuggingFace `ivrit-ai/whisper-large-v3-turbo` (`model.safetensors`, 3.24 GB, `n_mels=128`, `n_vocab=51866`, `num_languages=100`, 32 encoder / 4 decoder layers, 6 alignment heads `[[2,4],[2,11],[3,3],[3,6],[3,11],[3,14]]`) into `sherpa-onnx` revealed three practical rules:
1. **Run in 3 separate low-RAM subprocesses on <= 12 GB VMs:** Exporting the 2.5 GB FP32 encoder and running `quantize_dynamic` in the same Python process peaks > 11 GB and triggers `earlyoom`. Splitting into (a) encoder FP32 export, (b) `quantize_dynamic` (`MatMul` → `QInt8`, single self-contained file + re-writing `sherpa-onnx` v2 metadata `n_alignment_heads=6`, `version=2`), and (c) decoder export loading ONLY `model.decoder.*` tensors via `safetensors.safe_open` keeps peak RAM ~3.5 GB.
2. **Keep decoder I/O and attention/LayerNorm in FP32, store large weights in FP16:** `sherpa-onnx`'s `OfflineWhisperModel::ForwardDecoder` calls `GetTensorData<float>()` on logits and KV caches, and `onnxconverter_common.convert_float_to_float16` can stall for minutes on protobuf 7.x / 66M-element embeddings. Converting all 88 weight initializers (`>= 1024` elements) directly to `FLOAT16` with prepended `Cast(FLOAT16 -> FLOAT)` nodes takes **5.7 seconds**, cuts decoder size from `636.3 MB` → **`304 MiB` (`318.7 MB`)**, avoids any FP16 Softmax/LayerNorm overflow, and passed ONNX Runtime verification (`max_abs_diff = 0.00569` vs FP32 logits, exact top-1 match `220 == 220`, `cross_attention_weights` shape `(1, 6, 4, 1500)`, softmax `mean_row_sum = 1.00000`).
3. **Never reconstruct Whisper Hebrew text from `result.tokens[]`:** `sherpa-onnx` JNI converts each byte-level BPE token individually via `SafeNewStringUTF`, so a 2-byte UTF-8 Hebrew character split across two BPE tokens becomes `U+FFFD` / truncated in `tokens[i]`, whereas `result.text` is concatenated in C++ first and is 100% intact. `SherpaTokenSegmenter.alignWordsToTokenTimestamps` extracts word-start timestamps from ASCII space/`▁` boundaries in `tokens[]` and attaches them to the intact Hebrew words from `result.text`.

### 3.4 Critical Hebrew Whisper Truncation & Quiet-Voice Fixes (Verified in `sherpa-onnx:2.0.3` C++)
Real-device testing of the hybrid `ivrit-ai` bundle uncovered **four** compounding bugs causing quiet speakers to disappear, call endings to truncate, and speakers to flip across windows:
1. **`sherpa-onnx` hardcoded `max_tokens_per_second = 6` (`offline-whisper-decode-params.h`):** Whisper stops decoding every window at `min(duration_sec * max_tokens_per_second, n_text_ctx / 2)`. English uses ~3 tok/s, whereas Hebrew byte-level BPE (`multilingual.tiktoken`) uses **2.5–4.5 tokens/word (~9–12 tok/s)** — truncating the end of dense Hebrew windows and almost every call ending!
   - **Fix:** Call `stream.setOption("max_tokens_per_second", "16")` on every Whisper stream, disable `enableSegmentTimestamps = false` (keeping `enableTokenTimestamps = true` so Whisper uses OpenAI's `no_timestamps` DTW anchor instead of wasting tokens on `<|t|>` markers), and cap Whisper windows to **`10–16 s`** so Hebrew stays safely below `n_text_ctx / 2 = 224` tokens.
2. **Diarization-only windowing dropped quiet speech & call endings:** Previously `transcribeSherpaWhisper` built STT windows strictly from `DiarizationTurnMerger.buildSuperWindows(rawTurns)`. Any quiet speaker or trailing phrase missed by `reverb` was never sent to Whisper.
   - **Fix:** `VadWindowBuilder.buildCoverageSafeWindows` builds STT windows from the **union** of sensitive Silero VAD (`threshold = 0.28f`) + diarization turns + a low-threshold residual energy scan (`RMS >= 0.0010f`), plus zero-PII `AudioLevelSummary` (`durMs`, `dB p10/p50/p90`, `vadEndMs`, `diarEndMs`, `winEndMs`) in `DiagLog` so any future drop is immediately diagnosable.
3. **AGC noise gate too high for quiet cellular voices:** `TelephonyAudioConditioner` previously gated below `0.005` (~`-40 dBFS` speech RMS). Lowered to a smooth soft-gate (`0.0008..0.0030`, up to `+22 dB` boost, `-14 dB` peak cut, 12 ms attack) so soft voices get leveled cleanly without amplifying digital silence.
4. **Per-window speaker-ID remapping bug + mono overlap visibility:** `SherpaTokenSegmenter.toSpeakerAttributedSegments` previously created a fresh `speakerMap` per window, flipping Speaker 1/2 whenever a different speaker started the next window. Fixed to lock speaker IDs to global `sortedTurns` order, and added `TranscriptSegment.overlapSpeakers` (`SegmentJson` `"ov"`) + a `+ Speaker N talking over` pill in `AiNotesSheet` whenever `reverb`'s powerset model detects `>= 350 ms` of simultaneous talking. *(True dual-transcript recovery from mono overlap requires a neural speech separator such as MossFormer2/SepFormer run on overlap spans before Whisper — tracked as a future research option.)*

### 3.5 Why Raw-Transcript LLM Proofreading Is Avoided
Running `Gemma 3 4B` (~4–6 tok/s on CPU) over a 3-minute call (~500 tokens) adds **70–150 s**, risks subtly rewriting numbers/dates/names or over-correcting colloquial Israeli Hebrew, and invalidates word-level audio timestamps (`WordSeekEstimator`). Instead, Recall keeps the raw transcript verbatim for tap-to-seek playback and lets the existing summarization pass semantically clean up minor phonetic typos in the summary & key points at zero extra latency.

---

## 4. Automatic Multi-Speaker Diarization

### 4.1 Why Diarization Previously Failed
1. **`sherpa-onnx` `FastClustering(numClusters = -1)` has no `min_cluster_size` outlier absorption:** Short backchannels (`"כן"`, `"אוקיי"`, 0.3–0.6 s), codec glitches, or echo formed isolated 1–2 turn phantom clusters → **5–7 fake speakers at `threshold = 0.55`**, while blindly raising `threshold = 0.80` collapsed distinct real voices on speakerphone.
2. **Wrong embedding model domain:** `3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` was trained on Chinese wideband speech, not narrowband/AMR cellular telephony.
3. **INT8 segmentation + coarse temporal hysteresis:** `ModelManager` previously forced `model.int8.onnx` (1.5 MB) over FP32, and `minDurationOff = 0.5f` blurred rapid turn-taking.
4. **Severe Whisper ↔ Diarization alignment bugs:**
   - `SentenceSegmentSplitter` previously merged `< 6`-char replies (`"כן."`, `"לא."`, `"טוב."`, `"רגע."`) onto the previous speaker's bubble.
   - Wall-clock linear interpolation across 16–24 s windows drifted by 2–5 s whenever pauses/silence occurred, missing snap tolerances.
   - `DiarizationTurnMerger.assignSpeakersToSegments` picked a single `maxByOrNull` speaker per segment and never split multi-speaker segments at internal speaker changes.

### 4.2 Implemented Two-Stage Automatic Diarization (PR #12)
1. **Model upgrade (no artificial 2-speaker cap; manual 2/3/Auto chips removed):**
   - **Segmentation:** `sherpa-onnx-reverb-diarization-v1` **FP32** (`reverb_segmentation.onnx`, 9.0 MB — drop-in pyannote 3.0 architecture fine-tuned on 26,000 h of real conversational audio, ~16.5% relative WDER reduction over stock pyannote 3.0). `ModelManager.kt` now prefers FP32 over INT8 for diarization.
   - **Speaker Embeddings:** `nemo_en_titanet_large.onnx` (97 MB, 192-dim, Vox1-O EER ~0.66%, explicitly trained on telephony corpora Switchboard, Fisher, NIST SRE + VoxCeleb + RIR noise).
2. **Stage 1 (`OfflineSpeakerDiarization`):** Runs on DSP-conditioned audio with `windowShiftRatio = 0.1f`, `minDurationOn = 0.25f`, `minDurationOff = 0.15f`, `FastClusteringConfig(numClusters = -1, threshold = 0.55f, computeConfidence = true)` — intentionally conservative so distinct speakers on speakerphone are never prematurely collapsed.
3. **Stage 2 (`SpeakerEmbeddingExtractor` + `SpeakerClusterConsolidator`):**
   - Strictly releases `OfflineSpeakerDiarization` before loading `SpeakerEmbeddingExtractor` (preserving the single-model RAM invariant).
   - Extracts duration-weighted L2-normalized turn embeddings (averaging 2.5 s sliding sub-windows on turns > 3.5 s).
   - Consolidates candidate clusters via **average-linkage Cosine AHC** using model-calibrated thresholds (`ModelFormatDetector.recommendedDiarizationMergeSimilarity`: `0.58f` TitaNet-Large, `0.55f` WeSpeaker ResNet34_LM / 3D-Speaker, `0.52f` WeSpeaker ResNet293_LM).
   - **Pyannote-style `min_cluster_size` absorption:** Micro-clusters with `< 2.0 s` cumulative speech are absorbed into the nearest major speaker if `cosineSim >= 0.35f`, and only promoted to an independent speaker if they have `>= 1.0 s` clean speech AND `cosineSim < 0.30f` against every major speaker.
   - Absorbs `< 350 ms` blips sandwiched inside a single speaker's continuous turn and reassigns low-confidence turns (`confidence < 0.2f`) with a `+0.05` continuity prior.
4. **Two-model reconciliation & boundary alignment (`TranscriptChunker.kt`):**
   - Because diarization (`reverb` + `TitaNet-Large`, emitting acoustic time intervals) and transcription (`Whisper`, emitting timestamped words) are two independent neural models whose clocks naturally differ by ±200–350 ms at rapid handoffs, `SherpaTokenSegmenter.toSpeakerAttributedSegments` reconciles them cleanly:
     - **Global speaker-ID lock:** Maps speaker IDs strictly from global `sortedTurns` order (fixing cross-window Speaker 1/2 flipping).
     - **No pause-duration stretching:** Caps single-token DTW durations at `450 ms` and stops stretching `word.endMs` across inter-turn silence gaps (preventing the last word before a pause from drifting into the next speaker's turn).
     - **Overlap-weighted word assignment:** Replaces `firstOrNull` (which biased toward the earlier speaker when turns touched) with duration-overlap-weighted matching over `[word.startMs, word.endMs]`, tie-broken by proximity to turn interior.
     - **Sentence/clause/pause boundary snapping (`snapSpeakerTransitionsToBoundaries`):** Adjusts each speaker transition by at most ±2 words / ±700 ms onto a stronger nearby sentence boundary (`.?!`), clause break (`,;:`), or pause (`>= 180 ms`), plus a window-edge guard for dangling first/last words — fixing both start-of-turn and end-of-turn word bleeding without swallowing standalone short replies (`"כן."`).
     - **Mono simultaneous-overlap detection:** Records overlapping speakers active for `>= 350 ms` (`TranscriptSegment.overlapSpeakers`, persisted in `SegmentJson` `"ov"`) and displays a `+ Speaker N talking over` pill in `AiNotesSheet.kt`.
   - `DiarizationTurnMerger.assignSpeakersToSegments` (legacy / `whisper.cpp` path): splits multi-speaker segments at internal speaker transitions using active-speech-fraction weighting and also records `overlapSpeakers`.
   - Removed the `< 6`-char merge bug in `SentenceSegmentSplitter` and switched timing estimation to active-speech-time interpolation.

### 4.3 Realistic Expectations & Physical Limits on Mono Cellular Audio
On-device feedback confirmed separation **improved**, though it is **not yet at the level expected**. It is important to separate **fixable pipeline gaps** from the **physical ceiling of mono cellular recordings**:
- **Physical ceiling of single-channel cellular calls (~8–15% DER even for state-of-the-art cloud systems):**
  - GrapheneOS Dialer records a **mono mix** of two mismatched acoustic channels: near-end local mic (wideband, close-talk) mixed with far-end cellular audio (narrowband/AMR-WB 300–3400 Hz, packet loss, handset echo cancellation).
  - **Simultaneous talking (overlaps) & < 0.5 s backchannels** (`"כן"`, `"בדיוק"`, `"אוקיי"`) contain too little voiceprint signal (< 500 ms) for any embedding model to reliably identify the speaker from acoustics alone.
  - **Acoustic echo / bleed** (e.g., speakerphone or loud earpiece leaking the far-end voice into the near-end mic) creates hybrid embeddings that sit midway between two speakers.
- **What IS still improvable (concrete remaining levers):**
  1. **True word-level timestamps on `ivrit-ai` Whisper (`enableTokenTimestamps = true` via cross-attention DTW):** Currently, Whisper ONNX lacks word timestamps and falls back to sentence-level estimation. Pairing `ivrit-ai` accuracy with DTW word timestamps eliminates bubble drift on rapid turn-taking.
  2. **Threshold calibration from real `DiagLog` telemetry:** `DiagLog` now logs `rawSpeakers=X -> finalSpeakers=Y, turns=N, embTurns=M, mergeSim=...` (zero PII). Inspecting these numbers on 5–10 real 2-speaker and 3+-speaker calls lets us tune `mergeSimThreshold` (`0.58f`) and `absorbSim` (`0.35f`) empirically instead of guessing.
  3. **A/B test `wespeaker_en_voxceleb_resnet293_LM.onnx` (110 MB, 0.45% Vox1-O EER):** Deepest Large-Margin ResNet in `sherpa-onnx` — stronger angular margin between similar-pitch voices (e.g., two men or two women on speakerphone) than TitaNet-Large on wideband/VoLTE calls.
  4. **Optional "Enroll My Voice" (`Me` anchor, high-value UX win):** Recording/selecting one clean 5–10 s clip of the user's own voice (or picking their own turn from one call) stores a single local 192-dim L2 embedding vector in app storage. Every future call can anchor `"Me"` directly via cosine similarity (`SpeakerEmbeddingManager`), dramatically stabilizing 2-party AND multi-party speakerphone separation AND labeling bubbles **`Me`** vs **`Speaker 2` / `Speaker 3`** instead of anonymous `Speaker 1 / Speaker 2`!
  5. **Stereo dual-channel fast path (if ever available):** If a future recording source provides dual-channel audio (near=L, far=R), per-channel RMS gives near-100% near-vs-far attribution for free while reserving diarization strictly for splitting multiple voices on the far-end channel.

---

## 5. Summary & Key-Point Language Consistency (Validated)

### 5.1 Seven Root Causes Identified
1. **Hardcoded English `CONTEXT:` / `QUESTION:` wrapper & wrong Gemma turn tokens in `LlamaBridge.generateWithContext`** *(verified in `core-release.aar` bytecode)*: Llamatik buried the Hebrew transcript inside `CONTEXT:\n...\n\nQUESTION:\n<English>` and emitted `<start_of_turn>system` / `<start_of_turn>assistant` — whereas Gemma 3 IT only recognizes `<start_of_turn>user` and `<start_of_turn>model`.
2. **Forced English structural headers (`SUMMARY:` / `KEY_POINTS:`):** Token #1 being English caused autoregressive 4B decoders to flip the summary or bullet list into English.
3. **100% English `SYSTEM_PROMPT` & user prompt** even on Hebrew calls.
4. **English `Speaker 1:` / `Speaker 2:` prefixes** injected before every Hebrew turn.
5. **ASCII / English `callTitle`** (`CallRecording_*` filenames or phone numbers) interpolated right before generation.
6. **Hebrew tokenization density (`contextLength = 4096` with `maxChars = 9,000`, `maxTokens = 384`, `repeatPenalty = 1.1f`):** Could crowd instructions or clip bullets.
7. **Missing Hebrew header variants & pre-header preamble leaks** in `SummaryParser.parse`.

### 5.2 Three-Layer Fix Implemented (PR #12)
1. **User setting (`SettingsStore.summaryLanguage`, default `"auto"` = `Match call`):** Compact `FilterChip` row (`Match call` / `עברית` / `English`) under Summarization LLM in `AiSettingsSection.kt`.
2. **100% Language-Native Prompting + Native Chat Templates (`SummaryParser.kt` & `AiEngines.kt`):**
   - `SummaryLanguageResolver` detects Hebrew at a **15% Hebrew-letter ratio** (`>= 8` Hebrew letters) so Israeli "Hebrish" tech calls stay Hebrew.
   - `SummaryPromptBuilder` uses 100% Hebrew instructions (`תמלול השיחה:`, `סיכום:`, `נקודות עיקריות:`, `דובר 1:`), skips raw `CallRecording_*` / pure phone-number / ASCII titles in Hebrew mode, and caps context safely at `5,500` chars for Hebrew (`7,500` for English).
   - Replaced `LlamaBridge.generateWithContext(...)` with `formatLlamaChatPrompt(...)` (`LlamaBridge.getModelChatTemplate()` + `LlamaBridge.applyChatTemplate(...)` folding system+user into `"user"` for Gemma → `LlamaBridge.generate(...)`), `maxTokens = 512`, `repeatPenalty = 1.05f`.
3. **Script Validation + 1× Zero-Reload In-Memory Retry:**
   - `SummaryLanguageValidator` checks both `summary` and `keyPoints` independently (allowing English product names like `Zoom` / `PDF` inside Hebrew bullets while rejecting English-flipped bullets).
   - On mismatch, runs 1 in-memory retry (`sessionReset()`, `temperature = 0.0f`, assistant header prefill `"סיכום: "` / `"SUMMARY: "`) on both `llama.cpp` and `LiteRT-LM`.
   - `SummaryParser.parse` expanded with Hebrew header variants (`סיכום השיחה:`, `סיכום קצר:`, `נקודות מפתח:`, `נקודות חשובות:`, `משימות להמשך:`, etc.) and strips pre-header conversational preamble.

**Result:** Validated on Pixel 9 Pro XL with `Gemma 3 4B IT Q4_K_M` — summaries and key points are noticeably higher quality and consistently match the call's language.

---

## 6. Engineering Plan & Status

### Completed on PR #12
- ✅ **Audio DSP & Silero VAD + A/B Inspection Tools:** `StatefulSincResampler`, smooth soft-gated `TelephonyAudioConditioner` (`0.0008..0.0030`, up to `+22 dB` boost / `-14 dB` peak cut), bundled MIT `silero_vad.onnx` (`0.28f`), `VadWindowBuilder.buildCoverageSafeWindows`, zero-PII `AudioLevelSummary` diagnostics, on-device **Original vs. AI DSP audio preview toggle** (`SpaciousPlayerBar` + `AiNotesSheet`, cached in `cacheDir/ai_audio_preview/`), and one-tap **Raw (no DSP) / Re-process raw** submission (`skipConditioning = true`) to isolate DSP vs. model errors directly on device.
- ✅ **Hybrid `ivrit-ai/whisper-large-v3-turbo` ONNX + Hebrew Truncation Fixes:** Exported & verified `encoder.int8.onnx` (644 MB) + `decoder.fp16.onnx` (304 MB) with 6 DTW alignment heads; wired `enableTokenTimestamps = true`, `enableSegmentTimestamps = false`, `stream.setOption("max_tokens_per_second", "16")`, `10–16 s` windows, UTF-8 BPE-safe `SherpaTokenSegmenter`, and FP16/FP32 Whisper decoder preference in `ModelManager.importSttDirectory`.
- ✅ **Two-Stage Auto Diarization & Boundary Alignment:** `reverb-diarization-v1` FP32 + `nemo_en_titanet_large.onnx`, `SpeakerClusterConsolidator`, global speaker-ID locking, pause-duration capping, overlap-weighted word assignment, `snapSpeakerTransitionsToBoundaries`, and `+ Speaker N talking over` UI badge.
- ✅ **100% Consistent Summary Language:** `Match call` / `עברית` / `English` setting, native `LlamaBridge.applyChatTemplate` + `LlamaBridge.generate`, 100% Hebrew prompt + `SummaryLanguageValidator` + 1× greedy retry.
- ✅ **`CallProcessingWorker` Crash-Loop Safety Guard:** `runAttemptCount >= 3` check marking repeatedly interrupted batches `AiStatus.ERROR`.

### Next Steps (Prioritized)
1. **Diarization Calibration & "Enroll My Voice" (`Me` anchor):**
   - Collect zero-PII `rawSpeakers -> finalSpeakers` diagnostic logs across real 2-speaker and 3+-speaker calls to calibrate `SpeakerClusterConsolidator` thresholds (`mergeSimThreshold`, `absorbSim`).
   - A/B test `wespeaker_en_voxceleb_resnet293_LM.onnx` vs `nemo_en_titanet_large.onnx` on real speakerphone calls.
   - Add an optional local **"My Voice Profile"** anchor (1 stored 192-dim embedding vector from a user-chosen turn or short clip) so Recall reliably separates and labels **`Me`** vs remote caller(s).
2. **Mono Overlapping-Speech Dual Transcription (Optional Research):**
   - Today Recall detects simultaneous speech via `reverb` and shows `+ Speaker N talking over`, while single-stream Whisper transcribes the dominant speaker. If dual transcripts during overlap are needed, prototype running a lightweight neural speech separator (e.g. MossFormer2 / SepFormer) strictly on short detected overlap regions (2–5 s) to generate two separated stems for Whisper and render simultaneous bubbles in `AiNotesSheet`.
3. **Optional Standalone `whisper.cpp` JNI (`KleidiAI` + `Vulkan` Mali-G715):**
   - Only if hybrid `sherpa-onnx` `ivrit-ai` turbo still leaves accuracy on the table for extremely unclear calls: build a minimal NDK JNI wrapper around `whisper.cpp` with `-DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON`, `n_threads = 4`, `best_of = 1`, and optional in-memory `initial_prompt`, unlocking fast `ivrit-ai/whisper-large-v3` (full 32-layer decoder) for charging/overnight runs.

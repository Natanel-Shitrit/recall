# AGENTS.md — Handoff, Architecture, Lessons Learned & Roadmap

This repository (`Natanel-Shitrit/recall`, Android app ID `com.recall`) is a fork of [`joroizin/call-recorder`](https://github.com/joroizin/call-recorder) transformed into **Recall**: a privacy-first, **100% offline** Android companion app for **GrapheneOS's native Dialer call recorder** (`Recordings/CallRecordings`), with on-device AI transcription, summarization, and natural-language Smart Search.

---

## 1. Non-Negotiable Privacy & Design Invariants

Preserve these invariants unless the user explicitly asks to change them:

1. **No `android.permission.INTERNET`** in `app/src/main/AndroidManifest.xml`. Audio decoding, Whisper transcription, LLM summarization, and semantic search run strictly on-device with locally imported model files.
2. **No recording / microphone / accessibility / Shizuku permissions.** GrapheneOS's native Dialer handles recording; Recall is read/playback/inspection/AI-notes only (unless the user explicitly opts into a separate VoIP-only flavor later).
3. **GrapheneOS-friendly storage access.** Primary access is via SAF (`ACTION_OPEN_DOCUMENT_TREE` persisted URI for `Recordings/CallRecordings`) with an optional `MediaStore` fallback (`READ_MEDIA_AUDIO` / GrapheneOS Storage Scopes). Never require `MANAGE_EXTERNAL_STORAGE`.
4. **No Google Play Services / AICore dependency.** Everything runs via standard Android APIs + open-source native libraries.
5. **Single native AI model in RAM at a time.** `LocalAiRuntime` serializes `sherpa-onnx` (`OfflineSpeakerDiarization` + `OfflineRecognizer`), `Llamatik` (`WhisperBridge` + `LlamaBridge`), and `LiteRT-LM` behind a single `Mutex`, releasing each native engine before loading the next so phones do not OOM.
6. **Zero PII in logs or notifications.** `DiagLog`, `logcat`, and WorkManager foreground notifications must only record technical events (sync counts, audio/AI stages, chunk/window counts), never phone numbers, contact names, transcripts, or summaries.
7. **Documentation is part of "done" (do it proactively).** After any meaningful feature, bug fix, model/runtime finding, or workflow change — before pushing or wrapping up — proactively update the relevant docs without waiting to be asked: `AGENTS.md` (PR status, lessons learned, gotchas, roadmap), `docs/research/*.md` (research, benchmarks, export recipes, root causes), `README.md` (when user-facing features or project layout change), and git-ignored `AGENTS.local.md` (local VM binaries, caches, ADB workflow).

---

## 2. Current Branch & PR Status

### Merged into `main`
- **PR #1 (`feat/remove-recorder`)**: Removed upstream `audio/`, `shell/`, `aidl/`, `RecorderAccessibilityService`, `ShizukuAccess`, `Notifications`, `HighQuality`, `CaptureProbe`, Shizuku dependencies, and all recording/microphone/accessibility permissions.
- **PR #2 (`feat/grapheneos-call-recordings`)**: Added `CallRecordingsScanner` (SAF + MediaStore/Storage Scopes), `FilenameParser` + `FilenameParserTest`, expanded `CallInfoResolver`, incremental URI `RecordingStore`, and `PlayerController` with `content://` URI playback, `playFrom(...)`, and `1x / 1.25x / 1.5x / 2x` speed control.
- **PR #5 (`feat/recall-branding-and-icon`)**: Renamed app to **Recall** and added the custom **Recall Search Ring** Adaptive Icon (`ic_launcher_background.xml`, `ic_launcher_foreground.xml`, `ic_launcher_monochrome.xml`).
- **PR #6 (`feat/recording-metadata`)**: Added `RecordingMetadata.kt` (`RecordingMetadataReader` + `RecordingMetadataFormatter`), `RecordingMetadataTest.kt`, `ic_info.xml`, and the animated Material 3 `RecordingMetadataSheet` (`ModalBottomSheet`) behind each recording's **Info** button.
- **PR #8 (`docs/ai-runtime-research`)**: Added `docs/research/ai-runtime-compatibility.md` with real-device benchmarks across Pixel 6 (PixelOS 16), Pixel 9 Pro XL (GrapheneOS 17 + full MTE), and Pixel 10 Pro XL (100% de-Googled GrapheneOS 17).
- **PR #9 (`feat/ai-runtime-layer`)**: Pluggable on-device AI runtime layer (`sherpa-onnx:2.0.3`, `com.llamatik:core-android:2.5.2`, `litertlm-android:0.20.1`, `litert-npu-runtime-google-tensor:2.4.1`, AndroidX `WorkManager`), `AiCapabilities`, `LocalAiRuntime`, `AudioWavDecoder`, `ModelManager`, `SummaryParser`, `TranscriptChunker`, `SmartSearchEngine`, `CallProcessingWorker`, `CallProcessingCoordinator`, SQLite v3→v4 migration, and manifest `tools:node="remove"` guard for `INTERNET`. *(Superseded PR #3, which was closed.)*
- **PR #10 (`feat/ai-notes-smart-search-ui`)**: Complete on-device AI UX, speaker separation, fine-grained seeking, persistent WorkManager queue with power constraints + "Process now" override (`AiPowerConstraint.kt`), live granular AI progress UI, and real-time streaming `DiagnosticsScreen` (`DiagLog.lines` `StateFlow`).
- **PR #11 (`feat/recall-branding-cleanup`)**: Migrated package from `io.github.joroizin.callrecorder` → `com.recall`, softened Material 3 sage tonal palette, and cleaned up branding/repo metadata (`Natanel-Shitrit/recall`).

### Open PRs
- **PR #12 (`feat/audio-dsp-summary-lang-auto-diarization`)**: Major audio DSP, Hebrew Whisper DTW & truncation fixes, automatic multi-speaker diarization, Silero VAD, and summary language consistency upgrades (full research, export recipe & field results in [`docs/research/audio-stt-diarization-summary-quality.md`](docs/research/audio-stt-diarization-summary-quality.md)):
  - **Telephony Audio DSP & A/B Debugging (`AudioWavDecoder.kt`, `PlayerController.kt`, `RecordingsScreen.kt`, `AiNotesSheet.kt`)**: Replaced stateless linear resampling with `StatefulSincResampler` (64-phase Kaiser-windowed FIR low-pass at ~7.2 kHz) + `TelephonyAudioConditioner` (90 Hz Butterworth HPF + smooth soft-gated syllabic DRC/AGC `0.0008..0.0030` up to `+22 dB` boost / `-14 dB` peak cut + soft limiter) + zero-PII `AudioLevelSummary` diagnostics (`durMs`, `dB p10/p50/p90`, `active%`). Added live **`Orig` / `AI DSP`** playback toggle (cached preview WAV in `cacheDir/ai_audio_preview/`, max 3 files) and **`Re-process raw`** / **`Raw (no DSP)`** (`skipConditioning = true`) so DSP vs. model errors can be isolated directly on-device.
  - **Bundled Silero VAD, Coverage-Safe Windowing & Hebrew Whisper Fixes (`AiEngines.kt`, `TranscriptChunker.kt`, `ModelManager.kt`)**: Bundled MIT `silero_vad.onnx` (629 KB, sensitive `0.28f` threshold), added `VadWindowBuilder.buildCoverageSafeWindows` (Silero VAD ∪ diarization turns ∪ `0.0010f` RMS scan so quiet speakers and call endings are never dropped), fixed `sherpa-onnx` Hebrew truncation via `stream.setOption("max_tokens_per_second", "16")` + `10–16 s` windows + `enableTokenTimestamps = true` / `enableSegmentTimestamps = false`, hardened `SherpaTokenSegmenter` for Whisper byte-level BPE UTF-8 splits (`cleanFull` text aligned to DTW timestamps), and updated `ModelManager` (`detectSttModel` + `importSttDirectory`) to prefer FP16/FP32 Whisper decoders over INT8.
  - **Two-Stage Automatic Multi-Speaker Diarization & Boundary Alignment (`AiEngines.kt`, `TranscriptChunker.kt`, `RecordingStore.kt`, `AiNotesSheet.kt`)**: Removed artificial 2-speaker cap and manual `2 / 3 / Auto` picker; runs `OfflineSpeakerDiarization` (`reverb-diarization-v1` FP32 + `nemo_en_titanet_large.onnx`, `numClusters = -1`, `threshold = 0.55f`, `computeConfidence = true`) followed by `SpeakerEmbeddingExtractor` turn re-embedding + `SpeakerClusterConsolidator` (cosine AHC + pyannote-style `min_cluster_size` outlier absorption). Fixed cross-window speaker ID locking, capped DTW pause durations (`<= 450 ms`), switched to overlap-weighted word-to-speaker assignment, added `snapSpeakerTransitionsToBoundaries` (±2 words / ±700 ms onto `.?!` / `,;:` / pauses + window-edge guard), and added simultaneous overlap persistence (`TranscriptSegment.overlapSpeakers` / `SegmentJson` `"ov"`) + `+ Speaker N talking over` UI badge.
  - **100% Consistent Summary Language (`SummaryParser.kt`, `AiEngines.kt`, `SettingsStore.kt`, `AiSettingsSection.kt`)**: Added `summaryLanguage` (`Match call` default / `עברית` / `English`), `SummaryLanguageResolver` (15% Hebrew ratio for Hebrish), 100% Hebrew `SummaryPromptBuilder` (`סיכום:`, `נקודות עיקריות:`, `דובר 1:`), native `LlamaBridge.applyChatTemplate` + `LlamaBridge.generate` (removing Llamatik's hardcoded English `CONTEXT:`/`QUESTION:` wrapper & wrong Gemma turn tags), and `SummaryLanguageValidator` with 1× zero-reload greedy retry + header prefill.
  - **Worker Retry-Loop Guard (`CallProcessingWorker.kt`, `CallProcessingCoordinator.kt`)**: Checks `runAttemptCount >= 3` at the start of `doWork()` so repeatedly interrupted/crashing batches fail cleanly (`AiStatus.ERROR`) instead of retrying forever.

---

## 3. What We Learned About This App (For Next Agents)

### Codebase Philosophy & Architecture
- **Intentionally ultra-lean:** There is no Hilt/Dagger, no Room, no Jetpack Navigation library, and no ViewModel layer. `App` owns singletons (`SettingsStore`, `RecordingStore`, and in PR #3 `ModelManager` + `CallProcessingCoordinator`), exposing `StateFlow`s consumed directly in Compose via `collectAsStateWithLifecycle()`. Follow this lightweight pattern instead of introducing heavy DI/ORM frameworks unnecessarily.
- **Plain SQLite (`SQLiteOpenHelper`):** `RecordingStore` uses `call_notes.db` with explicit transactions and calls `reload()` to publish immutable `List<Recording>` snapshots. Keep schema migrations backwards-safe and preserve existing AI columns during `syncDiscovered(...)` whenever `lastModified` and `sizeBytes` have not changed.
- **Pure-Kotlin separation for testability:** Put parsing, resampling, formatting, chunking, and search ranking into pure-Kotlin objects (`FilenameParser`, `RecordingMetadataFormatter`, `PcmResampler`, `WhisperOutputParser`, `TranscriptChunker`, `SummaryParser`, `SmartSearchEngine`) with zero Android framework calls so they run fast under `./gradlew :app:testDebugUnitTest`.

### GrapheneOS & Android Storage Quirks
- **Prefer `DocumentsContract` over `DocumentFile`:** `CallRecordingsScanner` queries `DocumentsContract.buildChildDocumentsUriUsingTree(...)` in a single ContentResolver cursor (fetching ID, display name, MIME, size, lastModified together). Avoid pulling in `androidx.documentfile` (`DocumentFile.listFiles()` triggers N separate IPC queries per file).
- **GrapheneOS `CallRecordings` paths & naming:** Native Dialer files live under `Recordings/CallRecordings` (occasionally `Recordings/Call Recordings`). Historical GrapheneOS filenames omit incoming/outgoing direction, so `CallInfoResolver` matches recordings against `CallLog` using a window of **120 s before** to **15 s after** (incoming call log timestamps reflect ring start, not call answer / recording start).
- **Audio metadata probing (`RecordingMetadataReader`):** `MediaMetadataRetriever` frequently omits bitrate and channel count on OGG/Opus files. Combine `MediaMetadataRetriever` with `MediaExtractor` audio track `MediaFormat` (`KEY_MIME`, `KEY_SAMPLE_RATE`, `KEY_CHANNEL_COUNT`, `KEY_BIT_RATE`, `KEY_DURATION`) and fall back to `(sizeBytes * 8_000L) / durationMs` for average bitrate when the container omits it.
- **Keep `MediaMetadataRetriever` / `MediaExtractor` / file copies off the main thread:** Always run inside `withContext(Dispatchers.IO)` and always release native resources in `finally` blocks.

### UI & Design Preferences Learned From the User
- **Visual over tabular:** The user strongly prefers modern, scannable Material 3 visuals (e.g., `ModalBottomSheet` with drag handle, hero header + pill badges, 2×2 tonal stat cards, staggered spring/fade entrance animations, `AnimatedContent` crossfades) over plain key-value property lists or bare `AlertDialog`s.
- **Zero clutter or redundant fields:** Do not display raw Android `content://` URIs in user-facing UI, and do not repeat fields already visible on the parent list item (such as phone numbers).
- **Adaptive Icon safe zone:** Keep all foreground vector artwork within ~`0.82` scale centered at `(54, 54)` on the `108×108` Adaptive Icon canvas so neither Circle nor Squircle launcher masks clip outer strokes/sparkles. Always maintain a matching `ic_launcher_monochrome.xml` for GrapheneOS / Pixel themed icons, and use two half-arcs (`A20.5,20.5 0 1,0 ... A20.5,20.5 0 1,0 ...`) instead of a near-360° arc for full circles in Android `VectorDrawable`.

### On-Device AI, Audio DSP, Hebrew STT & Diarization Lessons (PR #8–#12)
- **Research docs:** See [`docs/research/ai-runtime-compatibility.md`](docs/research/ai-runtime-compatibility.md) (Pixel 6/9/10 runtime & MTE benchmarks) and [`docs/research/audio-stt-diarization-summary-quality.md`](docs/research/audio-stt-diarization-summary-quality.md) (audio DSP, Hebrew STT models, auto-diarization, and summary language consistency).
- **Pluggable multi-runtime stack:** Combines `sherpa-onnx:2.0.3` (via GitHub Releases Ivy repo in `settings.gradle.kts` for Parakeet/Whisper ONNX + `Vad` + `OfflineSpeakerDiarization` + `SpeakerEmbeddingExtractor`), `com.llamatik:core-android:2.5.2` (`whisper.cpp` GGML + `llama.cpp` GGUF LLM & embeddings), and `com.google.ai.edge.litertlm:litertlm-android:0.20.1` + `litert-npu-runtime-google-tensor:2.4.1` (Tensor G5+ NPU AOT). `arm64-v8a` debug APK is ~85 MB with zero `INTERNET` permission (`tools:node="remove"` guard in `AndroidManifest.xml`).
- **Real-device runtime benchmarks (`docs/research/ai-runtime-compatibility.md`):** Tested across Pixel 6 (PixelOS 16), Pixel 9 Pro XL (GrapheneOS 17 + Sandboxed Play + full MTE), and Pixel 10 Pro XL (100% de-Googled GrapheneOS 17). Key takeaways: AICore fails on GrapheneOS (`ErrorCode 606`) and merges `INTERNET`; all 3 native runtimes pass full hardware MTE + Hardened Malloc with Exploit Protection Compatibility Mode OFF; `sherpa-onnx` + Parakeet TDT 0.6B INT8 (4 threads) runs `0.052x–0.181x` RTF; LiteRT-LM runs real **Tensor G5 NPU** (`21.4 tok/s`, `323 MB` app PSS on Gemma 4 E2B, zero GMS/INTERNET) when `useLegacyPackaging = true` and `<uses-native-library>` vendor EdgeTPU libs are declared, while `llama.cpp` remains the best universal CPU GGUF + embedding runtime across older Pixels. Never run `Backend.NPU` on non-AOT models (causes OOM/slow fallback).
- **Telephony audio conditioning & Silero VAD (`AudioWavDecoder.kt`):**
  - Never use naive linear decimation (`48 kHz -> 16 kHz` Opus drops 2/3 samples with zero anti-aliasing, aliasing >8 kHz noise into Hebrew fricatives). Keep `StatefulSincResampler` + `TelephonyAudioConditioner` (90 Hz HPF + noise-gated syllabic DRC/AGC so quiet far-end voices aren't crushed below Whisper's `-8.0` log-Mel floor).
  - Bundled `silero_vad.onnx` (629 KB, MIT) runs in `< 1 ms / 30 s` via `sherpa-onnx` `Vad` (released strictly in `finally`) to strip ringtones/dead air before STT.
  - Keep neural speech denoisers (`OfflineSpeechDenoiser` GTCRN/DPDFNet/RNNoise) **OFF by default** — empirical ASR literature shows generic single-channel neural masking hurts Whisper WER and distorts vocal-tract timbre for speaker embeddings after cellular codec DSP.
- **Hebrew STT runtime & model lessons (real-device verified on Pixel 9 Pro XL):**
  - **Never slice audio per diarization turn before Whisper — and NEVER let diarization drop audio from Whisper!** Whisper ONNX always pads its encoder to a fixed 30 s window. Use `VadWindowBuilder.buildCoverageSafeWindows` (union of sensitive Silero VAD `0.28f` + diarization turns + low-threshold `0.0010f` RMS scan) capped at **10–16 s** with `0.5 s` trailing silence + `tailPaddings = 300`, so quiet speakers and call endings are never dropped and Hebrew never hits `sherpa-onnx`'s `n_text_ctx / 2 = 224`-token cap.
  - **CRITICAL Hebrew `sherpa-onnx` Whisper setting:** Always call `stream.setOption("max_tokens_per_second", "16")` and keep `enableSegmentTimestamps = false` with `enableTokenTimestamps = true`! `sherpa-onnx`'s default `max_tokens_per_second = 6` truncates Hebrew byte-level BPE (~9–12 tok/s) mid-window and chops off call endings. Also always map `SherpaTokenSegmenter` speaker IDs from global `sortedTurns` order (never per-window word order), and keep `cleanFull` (`result.text`) as the source of Hebrew strings so byte-level BPE UTF-8 splits in `result.tokens[]` never corrupt text.
  - **`featureDim = 128`** for both `whisper-large-v3` / `turbo` (`ModelFormatDetector.detectWhisperFeatureDim`) and `parakeet-tdt-0.6b-v3` (`ModelFormatDetector.detectParakeetFeatureDim`).
  - **Llamatik `WhisperBridge` bottleneck:** Binary inspection of `com.llamatik:core-android:2.5.2` confirmed `libwhisper.so` is CPU-only (no Vulkan/KleidiAI) and exposes no `n_threads`/`best_of`/`temperature_inc` knobs, making GGML Whisper ~10–20× slower than `sherpa-onnx`.
  - **`ivrit-ai` vs `parakeet-he` field verdict:** On real Hebrew calls, `krut42/voice-parakeet-he-int8` (`thewh1teagle/parakeet-tdt-0.6b-v3-he`) is **dramatically faster** (~10× real-time, true native word timestamps, zero hallucination loops) **but NOT more accurate than `ivrit-ai/whisper-large-v3-turbo`**. Meanwhile, `pantinor` pre-built INT8 ONNX degrades `ivrit-ai`'s pruned 4-layer turbo decoder. The best combined path is a **hybrid `ivrit-ai/whisper-large-v3-turbo` ONNX** (`encoder.int8.onnx` + `decoder.fp16.onnx` + DTW cross-attention `enableTokenTimestamps = true`; `ModelManager.kt` already prefers FP16/FP32 Whisper decoders). *(Note: `ivrit-ai/yi-whisper-*` is Yiddish, not Modern Hebrew.)*
- **Automatic multi-speaker diarization (`OfflineSpeakerDiarization` + `SpeakerClusterConsolidator`):**
  - Do **not** artificially cap calls at 2 speakers or rely on `FastClustering(numClusters = -1)` alone (it lacks `min_cluster_size` outlier absorption and splits 2 callers into 5–7 phantom clusters).
  - Instead, run two-stage diarization: Stage 1 `OfflineSpeakerDiarization` (`reverb-diarization-v1` FP32 + `nemo_en_titanet_large.onnx`, `numClusters = -1`, `threshold = 0.55f`, `computeConfidence = true`), release it, then Stage 2 `SpeakerEmbeddingExtractor` turn re-embedding + `SpeakerClusterConsolidator` (model-calibrated cosine AHC + pyannote-style `min_cluster_size` micro-cluster absorption).
  - Always prefer **FP32** segmentation (`model.onnx` / `reverb_segmentation.onnx`) over INT8 in `ModelManager.kt`.
  - On mono compressed cellular calls, expect a physical DER ceiling (~8–15%) on simultaneous crosstalk and < 0.5 s backchannels; further gains come from DTW word timestamps, calibrating `mergeSimThreshold` from zero-PII `rawSpeakers -> finalSpeakers` logs, A/B testing `wespeaker_en_voxceleb_resnet293_LM.onnx`, and optional local `"Me"` voice enrollment.
- **LLM chat templates, KV-cache isolation & summary language consistency (`LlamaBridge`):**
  - **Never use `LlamaBridge.generateWithContext(...)` for multilingual summaries!** Bytecode inspection showed it injects hardcoded English `CONTEXT:`/`QUESTION:` wrappers and wrong Gemma turn markers (`<start_of_turn>system`/`assistant` instead of `user`/`model`), causing random Hebrew/English flips. Use `formatLlamaChatPrompt(...)` (`LlamaBridge.applyChatTemplate` + `LlamaBridge.generate`) with 100% target-language prompts (`SummaryPromptBuilder`) and `SummaryLanguageValidator` + 1× greedy in-memory retry.
  - Always call `LlamaBridge.sessionReset()` both before and after generation (in addition to `shutdown()`), and call `RecordingStore.clearAiNotes(id)` at the start of forced re-processing (`force = true`) so old key points or KV-cache tokens never bleed across calls.
  - For Hebrew summarization on 16 GB phones, **`Gemma 3 4B IT Q4_K_M`** (`~2.4 GB`, `maxTokens = 512`, `repeatPenalty = 1.05f`) is validated as strong and language-consistent. For Hebrew Smart Search embeddings, **`bge-m3-Q4_K_M.gguf`** (`~418 MB`, raw text without prefix) is far better than English-centric `nomic-embed-text` (`ModelFormatDetector.formatEmbedDocument/Query` handles `nomic`, `e5`, and raw `bge-m3` automatically).
- **Whisper audio input format:** `WhisperBridge.transcribeWavSegments` strictly requires a **16 kHz mono 16-bit PCM WAV** file. `AudioWavDecoder` decodes any Android audio format via `MediaExtractor` + `MediaCodec` + `StatefulSincResampler` + `TelephonyAudioConditioner`, then deletes the temp WAV in `finally`.
- **Smart Search timestamp attachment:** In `SmartSearchEngine.scoreLexical`, always set `matchedTimestampMs` whenever a transcript chunk matches the query — even if the summary field scored higher overall — so the clickable `Play MM:SS` jump chip is never dropped.
- **JVM unit test gotcha:** `app/build.gradle.kts` enables `unitTests.isReturnDefaultValues = true`, which silently stubs Android's `org.json.*` on the JVM. Keep `testImplementation(libs.org.json)` for pure-Kotlin JSON parser tests.
- **ProGuard / R8:** Keep `com.llamatik.core.platform.**` and `com.k2fsa.sherpa.onnx.**` in `app/proguard-rules.pro` so JNI lookups from C++ do not break in release builds.
- **`SummaryParser` Markdown & Hebrew headers:** Small LLMs emit `**SUMMARY:**` / `**Key Points:**` or Hebrew headers (`סיכום:`, `נקודות עיקריות:`); strip surrounding Markdown bold/heading characters before bullet/header matching.

### Git & Workflow Lessons
- **Never delete a stacked PR's base branch before retargeting child PRs:** Deleting a merged PR's branch on GitHub while another open PR targets it will cause GitHub to auto-close the child PR. Always run `gh pr edit <child> --base main` first.
- **Separate project vs. local environment docs:** Track project docs in `AGENTS.md`; keep VM/machine-specific notes strictly in git-ignored `AGENTS.local.md` (excluded via `.gitignore` and `.git/info/exclude`).

---

## 4. Build & Test Notes

- **Prerequisites:** JDK 21 and an Android SDK with API 37 platform + Build-Tools 36/37 (configured via `ANDROID_HOME` or git-ignored `local.properties`).
  *(If present on the current machine, also read git-ignored `AGENTS.local.md` for local VM/toolchain details.)*
- **Standard CI verification command** (matches `.github/workflows/ci.yml`):
  ```bash
  ./gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
  ```
- **On-device testing (use `fastRelease` for iteration, full `release` for final PR verification!):** Never test with `debug` because `isDebuggable = true` cripples ART/Compose performance. For fast local iteration (~15–25 s incremental builds at full ART/Compose speed, skipping 3-min R8), use `fastRelease`; run full R8 `release` + `lintDebug` before final PR verification. All build types share the same signing config in `app/build.gradle.kts`, so they install over each other seamlessly:
  ```bash
  ./gradlew :app:assembleFastRelease   # fast non-debuggable iteration build (skips R8)
  ./gradlew :app:assembleRelease       # full R8-minified release build (final verification)
  ```
- **Output APKs:**
  - Fast iteration release: `app/build/outputs/apk/fastRelease/app-fastRelease.apk`
  - Full release (R8): `app/build/outputs/apk/release/app-release.apk`
  - Debug (transient `run-as` provisioning only): `app/build/outputs/apk/debug/app-debug.apk`

---

## 5. Known Gotchas & Near-Term Polish

1. **Diarization calibration & optional "My Voice" (`Me`) anchor:** Inspect zero-PII `rawSpeakers -> finalSpeakers` diagnostic logs across real 2-speaker and 3+-speaker calls to tune `SpeakerClusterConsolidator` thresholds, A/B test `wespeaker_en_voxceleb_resnet293_LM.onnx` vs `nemo_en_titanet_large.onnx`, and consider storing a local 192-dim `"Me"` voiceprint anchor (`SpeakerEmbeddingManager`) to stabilize speaker labels and render **`Me`** vs remote speakers.
2. **Mono overlapping-speech transcription (optional future research):** `reverb` powerset segmentation already detects simultaneous talking (`TranscriptSegment.overlapSpeakers` + `+ Speaker N talking over` pill), but single-stream Whisper only transcribes the dominant voice during mono overlap. Transcribing both voices separately would require running a lightweight neural speech separator (e.g. MossFormer2 / SepFormer) strictly on short detected overlap spans before Whisper.
3. **Verify real GrapheneOS filename samples:** Once real (redacted) filenames from the user's GrapheneOS device are confirmed, add exact regression cases to `FilenameParserTest.kt`.
4. **Optional standalone `whisper.cpp` JNI (`KleidiAI` + `Vulkan`):** If hybrid `sherpa-onnx` `ivrit-ai/whisper-large-v3-turbo` still leaves accuracy on the table for extremely unclear calls, build a small NDK JNI wrapper (`-DGGML_CPU_KLEIDIAI=ON -DGGML_VULKAN=ON`, `n_threads = 4`, `best_of = 1`, `initial_prompt`) to unlock fast `ivrit-ai/whisper-large-v3` (32-layer decoder) for charging/overnight mode.
5. **Hardware acceleration & stereo speaker attribution:** Expose optional `LlamaBridge` `gpuLayers`/thread tuning once benchmarked, and add a dual-channel RMS fast path if future recordings ever provide stereo (near/far) audio.

---

## 6. Ideas & Roadmap for Next Agents

### High-Value Next Features
1. **"Ask My Calls" (Local RAG Q&A across call history)**
   - Feed top 5–8 `SearchHit` chunks from `SmartSearchEngine` into `LlamaBridge.generateWithContext(...)` with explicit `[Call #id @ MM:SS]` citations, showing a synthesized answer above search results with clickable timestamp jumps.

2. **Structured Action Item & Entity Extraction**
   - Extract dates/appointments, addresses, prices, and follow-ups via `LlamaBridge.generateJsonWithContext`, rendered as 1-tap action chips (**Add to Calendar**, **Copy**, **Open in Maps**).

3. **Auto-Tagging & Smart Categories**
   - Assign 1–3 concise tags (`Work`, `Medical`, `Finance`, `Delivery`, `Family`, `Important`) and add tag filter chips at the top of `RecordingsScreen` (favorites/starring is already implemented).

4. **Contact History Timeline & Pre-Call "Catch-Up" Brief**
   - Tapping a contact opens their chronological call timeline plus an on-demand local LLM brief summarizing the last 3–5 calls before calling back.

### Quality-of-Life & Privacy Enhancements
5. **Upgraded Audio Player (`PlayerController.kt` + `RecordingsScreen.kt`)**
   - Add `±10s` skip buttons, lightweight amplitude waveform scrubber, and optional skip-silence.

6. **Markdown Export & "Keep Notes, Purge Audio"**
   - Export call metadata + summary + key points + timestamped transcript to `.md` via `CreateDocument("text/markdown")` (great for Obsidian / Logseq / Nextcloud Notes).
   - Optionally archive text notes when the underlying audio file is deleted from `Recordings/CallRecordings` to save phone storage.

7. **Encrypted Local Database (Optional)**
   - Wrap `call_notes.db` with SQLCipher + Android Keystore-backed key if transcripts/summaries should be encrypted independently of OS file-based encryption.

8. **Optional VoIP-Only Recording Flavor (Only If Requested Later)**
   - Keep the default GrapheneOS APK permission-minimal; if VoIP recording is ever wanted later, isolate it in a separate opt-in build flavor referencing `upstream/main`.

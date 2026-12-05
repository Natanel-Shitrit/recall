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

---

## 2. Current Branch & PR Status

### Merged into `main`
- **PR #1 (`feat/remove-recorder`)**: Removed upstream `audio/`, `shell/`, `aidl/`, `RecorderAccessibilityService`, `ShizukuAccess`, `Notifications`, `HighQuality`, `CaptureProbe`, Shizuku dependencies, and all recording/microphone/accessibility permissions.
- **PR #2 (`feat/grapheneos-call-recordings`)**: Added `CallRecordingsScanner` (SAF + MediaStore/Storage Scopes), `FilenameParser` + `FilenameParserTest`, expanded `CallInfoResolver`, incremental URI `RecordingStore`, and `PlayerController` with `content://` URI playback, `playFrom(...)`, and `1x / 1.25x / 1.5x / 2x` speed control.
- **PR #5 (`feat/recall-branding-and-icon`)**: Renamed app to **Recall** and added the custom **Recall Search Ring** Adaptive Icon (`ic_launcher_background.xml`, `ic_launcher_foreground.xml`, `ic_launcher_monochrome.xml`).
- **PR #6 (`feat/recording-metadata`)**: Added `RecordingMetadata.kt` (`RecordingMetadataReader` + `RecordingMetadataFormatter`), `RecordingMetadataTest.kt`, `ic_info.xml`, and the animated Material 3 `RecordingMetadataSheet` (`ModalBottomSheet`) behind each recording's **Info** button.
- **PR #8 (`docs/ai-runtime-research`)**: Added `docs/research/ai-runtime-compatibility.md` with real-device benchmarks across Pixel 6 (PixelOS 16), Pixel 9 Pro XL (GrapheneOS 17 + full MTE), and Pixel 10 Pro XL (100% de-Googled GrapheneOS 17).
- **PR #9 (`feat/ai-runtime-layer`)**: Pluggable on-device AI runtime layer (`sherpa-onnx:2.0.3`, `com.llamatik:core-android:2.5.2`, `litertlm-android:0.20.1`, `litert-npu-runtime-google-tensor:2.4.1`, AndroidX `WorkManager`), `AiCapabilities`, `LocalAiRuntime`, `AudioWavDecoder`, `ModelManager`, `SummaryParser`, `TranscriptChunker`, `SmartSearchEngine`, `CallProcessingWorker`, `CallProcessingCoordinator`, SQLite v3→v4 migration, and manifest `tools:node="remove"` guard for `INTERNET`. *(Superseded PR #3, which was closed.)*

### Open PRs
- **PR #10 (`feat/ai-notes-smart-search-ui`)**: Complete on-device AI UX, speaker separation, fine-grained seeking, and observability:
  - `AiSettingsSection.kt` in `SettingsScreen.kt`: device SoC/RAM header, STT (`.bin` GGML + `sherpa-onnx` folder) + language chips (`עברית (he)`, `Auto`, `English`), Speaker Separation (`pyannote` + `3D-Speaker` folder + `2 speakers` / `3 speakers` / `Auto-detect` selector), Summarization LLM (`.gguf` / `.litertlm` + accelerator selector), Semantic Embeddings (`.gguf` + Re-index), and background WorkManager queue controls.
  - `AiNotesSheet.kt` + `RecordingsScreen.kt`: alternating Material 3 speaker chat bubbles (`Speaker 1`, `Speaker 2`) with RTL `TextDirection.Content`, pause-aligned sentence splits + tap-any-word audio seeking (`WordSeekEstimator`), live word/segment highlight during playback, `SmartSearchHitCard` with `Play MM:SS`, live granular AI progress directly on collapsed recording rows, expanded call cards, top queue banner, and a 3-stage pipeline stepper inside `AiNotesSheet`.
  - Real-time streaming `DiagnosticsScreen` (`DiagLog.lines` `StateFlow` with `LIVE` badge and smart auto-scroll).
  - Hebrew summary headers (`סיכום:`, `תקציר:`, `נקודות עיקריות:`, `עיקרי הדברים:`, `משימות:`) and model-aware embedding prefixes (`nomic`, `e5`, raw `bge-m3`).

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

### On-Device AI, Hebrew STT & Diarization Lessons (PR #8–#10)
- **Pluggable multi-runtime stack:** Combines `sherpa-onnx:2.0.3` (via GitHub Releases Ivy repo in `settings.gradle.kts` for Parakeet/Whisper ONNX + built-in `OfflineSpeakerDiarization`), `com.llamatik:core-android:2.5.2` (`whisper.cpp` GGML + `llama.cpp` GGUF LLM & embeddings), and `com.google.ai.edge.litertlm:litertlm-android:0.20.1` + `litert-npu-runtime-google-tensor:2.4.1` (Tensor G5+ NPU AOT). `arm64-v8a` debug APK is ~85 MB with zero `INTERNET` permission (`tools:node="remove"` guard in `AndroidManifest.xml`).
- **Real-device runtime benchmarks (`docs/research/ai-runtime-compatibility.md`):** Tested across Pixel 6 (PixelOS 16), Pixel 9 Pro XL (GrapheneOS 17 + Sandboxed Play + full MTE), and Pixel 10 Pro XL (100% de-Googled GrapheneOS 17). Key takeaways: AICore fails on GrapheneOS (`ErrorCode 606`) and merges `INTERNET`; all 3 native runtimes pass full hardware MTE + Hardened Malloc with Exploit Protection Compatibility Mode OFF; `sherpa-onnx` + Parakeet TDT 0.6B INT8 (4 threads) runs `0.052x–0.181x` RTF; LiteRT-LM runs real **Tensor G5 NPU** (`21.4 tok/s`, `323 MB` app PSS on Gemma 4 E2B, zero GMS/INTERNET) when `useLegacyPackaging = true` and `<uses-native-library>` vendor EdgeTPU libs are declared, while `llama.cpp` remains the best universal CPU GGUF + embedding runtime across older Pixels. Never run `Backend.NPU` on non-AOT models (causes OOM/slow fallback).
- **Whisper ONNX gotchas (critical!):**
  - **Never slice audio per diarization turn before Whisper!** Whisper ONNX always pads its encoder to a fixed 30 s window — slicing a 2-minute call into 44 short diarization turns caused a 6–8× slowdown, stripped Whisper of conversational context, and clipped trailing words at pyannote boundaries. Instead, decode full 16–24 s pause-aligned windows with `0.5 s` trailing silence + `tailPaddings = 300` (keeping `24 + 0.5 + 3.0 = 27.5 s <= 30 s` so trailing words are never cut off), and align diarization speakers afterward.
  - **`featureDim = 128` for `whisper-large-v3` / `turbo`:** Older Whisper sizes use 80 mel bins, while `large-v3` and `turbo` require 128 (`ModelFormatDetector.detectWhisperFeatureDim`).
  - **Hebrew `ivrit-ai/whisper-large-v3-turbo` quantization:** Unquantized FP16 GGML (`1.55 GB`) is slow on CPU, and ONNX dynamic INT8 (`pantinor`, `988 MB`) degrades the 4-layer turbo decoder on noisy cellular audio. Block-quantized GGML (`ggml-ivrit-large-v3-turbo-q5_0.bin`, `548 MB`, via `WhisperBridge.transcribeWavSegments`) gives better decoder precision AND real native Whisper phrase timestamps (`t0`, `t1`).
- **Speaker diarization on phone calls (`OfflineSpeakerDiarization`):**
  - Uses `pyannote-segmentation-3-0` INT8 (`1.5 MB`) + `3D-Speaker` ERes2Net (`26 MB`) — both language-agnostic (works on Hebrew), run in ~1–2 s, and release native RAM before STT loads.
  - **Always default `FastClusteringConfig(numClusters = 2)` for phone calls!** Auto-detecting with a tight threshold (`0.55`) fragments 2 callers into 5–7 fake clusters due to cellular compression/echo. When `Auto-detect` (`numClusters = -1`) is chosen for conference calls, use a looser `threshold = 0.80f`.
- **LLM KV-cache isolation & re-processing (`LlamaBridge`):**
  - Always call `LlamaBridge.sessionReset()` both before and after `generateWithContext(...)` (in addition to `shutdown()`), and call `RecordingStore.clearAiNotes(id)` at the start of forced re-processing (`force = true`) so old key points or KV-cache tokens can never bleed across calls.
  - For Hebrew summarization on 16 GB phones, **`Gemma 3 4B IT Q4_K_M`** (`~2.4 GB`) is dramatically stronger than tiny `1.5B` models. For Hebrew Smart Search embeddings, **`bge-m3-Q4_K_M.gguf`** (`~418 MB`, raw text without prefix) is far better than English-centric `nomic-embed-text` (`ModelFormatDetector.formatEmbedDocument/Query` handles `nomic`, `e5`, and raw `bge-m3` automatically).
- **Whisper audio input format:** `WhisperBridge.transcribeWavSegments` strictly requires a **16 kHz mono 16-bit PCM WAV** file. `AudioWavDecoder` decodes any Android audio format via `MediaExtractor` + `MediaCodec` + `PcmResampler`, then deletes the temp WAV in `finally`.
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
- **On-device testing (use Release, not Debug!):** Always build and install the **release** APK for real-device testing because debug Compose/ART builds have significantly worse UI and runtime performance (and release builds also catch R8/ProGuard issues). Both `debug` and `release` share the same signing config in `app/build.gradle.kts`, so they install over each other seamlessly:
  ```bash
  ./gradlew :app:assembleRelease
  ```
- **Output APKs:**
  - Release (preferred for device testing): `app/build/outputs/apk/release/app-release.apk`
  - Debug: `app/build/outputs/apk/debug/app-debug.apk`

---

## 5. Known Gotchas & Near-Term Polish

1. **Verify real GrapheneOS filename samples:** Once real (redacted) filenames from the user's GrapheneOS device are confirmed, add exact regression cases to `FilenameParserTest.kt`.
2. **Real-world comparison of Hebrew STT & LLM models (PR #10):** Compare `ggml-ivrit-large-v3-turbo-q5_0.bin` + `gemma-3-4b-it-Q4_K_M.gguf` + `bge-m3-Q4_K_M.gguf` on Pixel 9 Pro XL (`User 10`) before merging PR #10.
3. **Hardware acceleration tuning:** Expose optional settings for `LlamaBridge` `gpuLayers` and CPU thread count once benchmarked across Pixel 6 / 9 / 10.
4. **Stereo speaker attribution:** If future recordings have dual-channel (left=near, right=far) audio, compare per-channel RMS for zero-cost speaker separation in addition to `pyannote` + `3D-Speaker`.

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

# Recall

[![CI](https://github.com/Natanel-Shitrit/recall/actions/workflows/ci.yml/badge.svg)](https://github.com/Natanel-Shitrit/recall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A privacy-first, **100% offline** Android companion app (`com.recall`) for **GrapheneOS's native Dialer call recorder**. Browse, play, inspect, transcribe, summarize, and semantically search your call recordings strictly on-device.

Recall declares **no `INTERNET` permission**, no microphone permission, no accessibility service, and no Shizuku integration — nothing can leave your phone unless you explicitly share or export it.

---

## Features

- **Native GrapheneOS `Recordings/CallRecordings` integration:**
  - Connect your `Recordings/CallRecordings` folder once using Android's system folder picker (SAF, `ACTION_OPEN_DOCUMENT_TREE`) with **zero broad storage permissions**, or optionally use `MediaStore` with **GrapheneOS Storage Scopes**.
  - Incremental SQLite indexing keeps the library in sync automatically whenever you return to the app or tap refresh.
- **Automatic caller enrichment:**
  - Parses timestamps, phone numbers, contact hints, and direction indicators from GrapheneOS / AOSP Dialer filenames.
  - Optionally cross-references the system Call Log and Contacts to label each call with contact name, phone number, and incoming/outgoing direction.
- **Built-in audio player & management:**
  - Plays `content://` recording URIs directly (`.m4a`, `.ogg`, `.opus`, `.wav`, `.aac`, `.amr`, `.mp3`, etc.) with scrubber seeking, `±10s` skip controls, **`1x / 1.25x / 1.5x / 2x`** playback speed, and a live **`Orig` / `AI DSP`** toggle to A/B listen to the original call vs. the DSP-conditioned 16 kHz audio fed to on-device AI.
  - Day-grouped timeline, quick filters (starred, incoming/outgoing, AI notes), Share, Save a copy, and Delete (delete underlying file or remove entry only).
- **Animated Recording Info sheet:**
  - Tap **Info** on any recording to open a Material 3 bottom sheet displaying format/codec badges, a 2×2 metric grid (Duration, File size, Bitrate, Sample rate & channels), file details, and one-tap **Copy details**.
- **Material 3 & Adaptive Icon:**
  - Soft, low-chroma Material 3 sage tonal theme (light & dark) with optional Material You dynamic wallpaper colors, plus the custom **Recall Search Ring** Adaptive Icon with monochrome themed icon support.
- **100% On-Device AI (Transcription, Diarization, Summarization & Smart Search):**
  - Zero cloud APIs, zero Google Play Services / AICore, and zero `INTERNET` permission — runs strictly locally via `sherpa-onnx`, `whisper.cpp` / `llama.cpp`, and `LiteRT-LM` (with Tensor G5+ NPU support).
  - **Transcription:** Local `sherpa-onnx` folders (Whisper ONNX with DTW word timestamps / Parakeet TDT) or Whisper GGML (`.bin`, including Hebrew-tuned `ivrit-ai/whisper-large-v3-turbo`) backed by anti-aliased telephony audio conditioning (Kaiser-sinc resampling, 90 Hz HPF, soft-gated AGC — with optional **Raw (no DSP)** / **Re-process raw** bypass) and bundled MIT **Silero VAD**, with language presets (including Hebrew `עברית`) and interactive tap-any-word audio seeking.
  - **Automatic Speaker Separation (Diarization):** Two-stage offline diarization (`reverb-diarization-v1` / `pyannote` FP32 segmentation + `TitaNet-Large` / `WeSpeaker` embeddings + cosine AHC & micro-cluster consolidation) automatically discovers 1, 2, or 3+ speakers without an artificial 2-speaker cap, snaps turn handoffs onto sentence/pause boundaries, renders alternating speaker chat bubbles, and flags simultaneous crosstalk (`+ Speaker N talking over`).
  - **Summarization:** Local `.gguf` (e.g., `Gemma 3 4B IT`, `Qwen`) or `.litertlm` (e.g., `Gemma 4` Tensor NPU) models with native chat-template formatting, language-validated summaries & key points (`Match call` / `עברית` / `English`), and English & Hebrew header parsing.
  - **Smart Search:** Natural-language hybrid search combining lexical scoring and multilingual semantic embeddings (e.g., `bge-m3`, `multilingual-e5`, `nomic-embed-text`) with clickable `Play MM:SS` timestamp jumps.
  - **Background Queue & Live Progress:** AndroidX `WorkManager` pipeline with persisted queue survival across restarts, optional charging-only constraint + one-tap *Process now* override, live progress bars in the recordings list and AI Notes sheet, and a real-time streaming Diagnostic Log.

---

## Privacy & Permissions

Recall is built for GrapheneOS users who want minimal permissions and strict offline isolation:

- **No network access:** `android.permission.INTERNET` is absent from `AndroidManifest.xml` (and explicitly stripped via `tools:node="remove"` during manifest merge).
- **No recording or screen access:** No `RECORD_AUDIO`, no accessibility service, no foreground recording service, and no Shizuku.
- **No cloud backup:** `android:allowBackup="false"`.
- **Clean diagnostic log:** Technical sync and AI stage events only — never logs phone numbers, contact names, transcripts, or summaries.

| Permission | Used for | Required? |
| --- | --- | --- |
| SAF folder picker (`Recordings/CallRecordings`) | Read & play native GrapheneOS call recordings (no storage permission needed) | Recommended |
| Audio (`READ_MEDIA_AUDIO` / Storage Scopes) | Alternative MediaStore discovery of `Recordings/CallRecordings` | Optional |
| Call log & Contacts (`READ_CALL_LOG`, `READ_CONTACTS`) | Match caller name, phone number, and incoming/outgoing direction | Optional |
| Notifications (`POST_NOTIFICATIONS`) | Generic zero-PII progress notification while WorkManager runs on-device AI in the background | Optional |

---

## Build & Install

You need **JDK 21** and the **Android SDK** (compileSdk 37, targetSdk 36, minSdk 31).

```sh
./gradlew :app:testDebugUnitTest      # run JVM unit tests
./gradlew :app:lintDebug              # run Android lint
./gradlew :app:assembleDebug          # build debug APK
./gradlew :app:assembleFastRelease    # fast non-debuggable iteration APK (skips R8 & lint)
./gradlew :app:assembleRelease        # full R8-minified release APK (recommended for daily use)
```

For real-device testing and daily use, prefer **`fastRelease`** (fast incremental iteration at full ART/Compose speed) or **`release`** (`app/build/outputs/apk/release/app-release.apk`, full R8 optimization). Install over USB or Wireless debugging with:

```sh
adb install -r app/build/outputs/apk/release/app-release.apk
```

### Signing

Out of the box, builds are signed with the Android debug key (both `debug` and `release` share the same signing config so they install cleanly over each other). To sign releases with your own key, add git-ignored entries to `local.properties`:

```properties
signing.storeFile=keystore/release.jks
signing.storePassword=...
signing.keyAlias=...
signing.keyPassword=...
```

---

## Project Layout

```text
app/src/main/java/com/recall/
  App.kt                         Application singleton wiring settings, store, AI runtime, and sync
  ai/
    AiCapabilities.kt            SoC/RAM detection, thread tuning, and Tensor NPU AOT gating
    AiEngines.kt                 Single-Mutex LocalAiRuntime (sherpa-onnx, whisper.cpp, llama.cpp, LiteRT-LM)
    AiPowerConstraint.kt         Power-constraint diagnostics, queue persistence codec & batching
    AudioWavDecoder.kt           Off-thread MediaCodec decoder + Kaiser-sinc resampler & telephony DRC/AGC
    CallProcessingCoordinator.kt WorkManager queue, live granular progress, and Smart Search
    CallProcessingWorker.kt      Background CoroutineWorker with generic zero-PII foreground notification
    ModelManager.kt              Local file/folder model importer and format/prefix detector
    SmartSearchEngine.kt         Hybrid lexical + cosine-vector search with timestamp jump extraction
    SummaryParser.kt             Language-consistent prompt builder, script validator & EN/HE summary parser
    TranscriptChunker.kt         Silero VAD windowing, two-stage speaker consolidation, sentence & word seeking
  data/
    CallRecordingsScanner.kt     SAF + MediaStore discovery for Recordings/CallRecordings
    DiagLog.kt                   Real-time streaming on-device diagnostic log (zero PII)
    FilenameParser.kt            GrapheneOS / AOSP Dialer filename parser (unit-tested)
    RecordingMetadata.kt         Off-thread MediaExtractor/MediaMetadataRetriever prober & formatter
    RecordingStore.kt            SQLite index (`call_notes.db`) with segments, chunks, embeddings & FTS5
    SettingsStore.kt             SharedPreferences + StateFlow settings store
  service/
    CallInfoResolver.kt          Optional Call Log + Contacts enrichment
  ui/
    AiNotesSheet.kt              Speaker chat bubbles, tap-any-word seek, live 3-stage progress stepper
    AiSettingsSection.kt         Local model import slots, language/speaker/accelerator controls
    MainActivity.kt              Edge-to-edge Material 3 theme & screen routing
    PlayerController.kt          MediaPlayer wrapper for content:// URIs with speed & seek
    RecordingsListModel.kt       Timeline filtering, grouping, and search display state
    RecordingsScreen.kt          Timeline list, Smart Search, live AI progress, player bar, Info sheet
    SettingsScreen.kt            Folder config, AI settings, appearance, setup checklist, live log
    Setup.kt                     GrapheneOS folder + Storage Scopes + optional Call Log checklist
    Theme.kt                     Soft Material 3 sage tonal palette & Material You dynamic theme support
```

For architectural decisions, real-device benchmarks ([docs/research/ai-runtime-compatibility.md](docs/research/ai-runtime-compatibility.md)), audio DSP / Hebrew STT / diarization / summary quality research ([docs/research/audio-stt-diarization-summary-quality.md](docs/research/audio-stt-diarization-summary-quality.md)), engineering lessons learned, and the roadmap, see [AGENTS.md](AGENTS.md).

---

## License & Attribution

[MIT License](LICENSE). Originally forked from [`joroizin/call-recorder`](https://github.com/joroizin/call-recorder) © Jonathan Roizin.

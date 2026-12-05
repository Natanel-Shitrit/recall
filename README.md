# Recall

[![CI](https://github.com/Natanel-Shitrit/call-recorder/actions/workflows/ci.yml/badge.svg)](https://github.com/Natanel-Shitrit/call-recorder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A privacy-first, **100% offline** Android companion app for **GrapheneOS's native Dialer call recorder**. Forked from [`joroizin/call-recorder`](https://github.com/joroizin/call-recorder), Recall removes the built-in recording engine and focuses purely on browsing, playing, inspecting, and (via on-device AI) understanding the calls recorded by GrapheneOS.

The app declares **no `INTERNET` permission**, no microphone permission, no accessibility service, and no Shizuku integration — nothing can leave your phone unless you explicitly share or export it.

---

## Features

### Available on `main`
- **Native GrapheneOS `Recordings/CallRecordings` integration:**
  - Connect your `Recordings/CallRecordings` folder once using Android's system folder picker (SAF, `ACTION_OPEN_DOCUMENT_TREE`) with **zero broad storage permissions**, or optionally use `MediaStore` with **GrapheneOS Storage Scopes**.
  - Incremental SQLite indexing keeps the library in sync automatically whenever you return to the app or tap refresh.
- **Automatic caller enrichment:**
  - Parses timestamps, phone numbers, contact hints, and direction indicators from GrapheneOS / AOSP Dialer filenames.
  - Optionally cross-references the system Call Log and Contacts to label each call with contact name, phone number, and incoming/outgoing direction.
- **Built-in audio player & management:**
  - Plays `content://` recording URIs directly (`.m4a`, `.ogg`, `.opus`, `.wav`, `.aac`, `.amr`, `.mp3`, etc.) with scrubber seeking and **`1x / 1.25x / 1.5x / 2x`** playback speed.
  - Day-grouped timeline, quick search, Share, Save a copy, and Delete (delete underlying file or remove entry only).
- **Animated Recording Info sheet:**
  - Tap **Info** on any recording to open a Material 3 bottom sheet displaying format/codec badges, a 2×2 metric grid (Duration, File size, Bitrate, Sample rate & channels), file details, and one-tap **Copy details**.
- **Material You & Adaptive Icon:**
  - Dynamic Material 3 color theme (light & dark) and custom **Recall Search Ring** Adaptive Icon with Material You monochrome themed icon support.

- **100% On-Device AI (Runtime on `main`, full UI in PR [#10](https://github.com/Natanel-Shitrit/call-recorder/pull/10)):**
  - Zero cloud APIs, zero Google Play Services / AICore, and zero `INTERNET` permission — runs strictly locally via `sherpa-onnx`, `whisper.cpp` / `llama.cpp`, and `LiteRT-LM` (with Tensor G5+ NPU support).
  - **Transcription:** Local Whisper GGML (`.bin`, including Hebrew-tuned `ivrit-ai/whisper-large-v3-turbo`) or `sherpa-onnx` folders (Parakeet TDT / Whisper INT8) with language presets (including Hebrew `עברית`) and interactive tap-any-word audio seeking.
  - **Speaker Separation (Diarization):** Offline `pyannote` + `3D-Speaker` diarization renders calls as alternating **Speaker 1 / Speaker 2** chat bubbles (defaulting to 2 speakers for phone calls, with 3-speaker / auto-detect options).
  - **Summarization:** Local `.gguf` (e.g., `Gemma 3 4B IT`, `Qwen`) or `.litertlm` (e.g., `Gemma 4` Tensor NPU) models generating summaries and key points in the call's language (English & Hebrew headers supported).
  - **Smart Search:** Natural-language hybrid search combining lexical scoring and multilingual semantic embeddings (e.g., `bge-m3`, `multilingual-e5`, `nomic-embed-text`) with clickable `Play MM:SS` timestamp jumps.
  - **Background Queue & Live Progress:** AndroidX `WorkManager` pipeline with optional charging-only constraint, live progress bars directly in the recordings list and AI Notes sheet, and a real-time streaming Diagnostic Log.

---

## Privacy & Permissions

Recall is built for GrapheneOS users who want minimal permissions and strict offline isolation:

- **No network access:** `android.permission.INTERNET` is absent from `AndroidManifest.xml`.
- **No recording or screen access:** No `RECORD_AUDIO`, no accessibility service, no foreground recording service, and no Shizuku.
- **No cloud backup:** `android:allowBackup="false"`.
- **Clean diagnostic log:** Technical sync events only — never logs phone numbers, contact names, or call contents.

| Permission | Used for | Required? |
| --- | --- | --- |
| SAF folder picker (`Recordings/CallRecordings`) | Read & play native GrapheneOS call recordings (no storage permission needed) | Recommended |
| Audio (`READ_MEDIA_AUDIO` / Storage Scopes) | Alternative MediaStore discovery of `Recordings/CallRecordings` | Optional |
| Call log & Contacts (`READ_CALL_LOG`, `READ_CONTACTS`) | Match caller name, phone number, and incoming/outgoing direction | Optional |

---

## Build & Install

You need **JDK 21** and the **Android SDK** (compileSdk 37, targetSdk 36, minSdk 31).

```sh
./gradlew :app:testDebugUnitTest   # run JVM unit tests
./gradlew :app:lintDebug           # run Android lint
./gradlew :app:assembleDebug       # build debug APK
./gradlew :app:assembleRelease     # build release APK
```

The debug APK is written to `app/build/outputs/apk/debug/app-debug.apk`. Install over USB or Wireless debugging with:

```sh
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### Signing

Out of the box, builds are signed with the Android debug key. To sign releases with your own key so future builds install cleanly as updates, add a git-ignored `local.properties` entry:

```properties
signing.storeFile=keystore/release.jks
signing.storePassword=...
signing.keyAlias=...
signing.keyPassword=...
```

---

## Project Layout

```text
app/src/main/java/io/github/joroizin/callrecorder/
  App.kt                         Application singleton wiring settings, store, AI runtime, and sync
  ai/
    AiCapabilities.kt            SoC/RAM detection, thread tuning, and Tensor NPU AOT gating
    AiEngines.kt                 Single-Mutex LocalAiRuntime (sherpa-onnx, whisper.cpp, llama.cpp, LiteRT-LM)
    AudioWavDecoder.kt           Off-thread MediaExtractor/MediaCodec -> 16 kHz mono WAV decoder
    CallProcessingCoordinator.kt WorkManager queue, live granular progress, and Smart Search
    CallProcessingWorker.kt      Background CoroutineWorker with generic zero-PII foreground notification
    ModelManager.kt              Local file/folder model importer and format/prefix detector
    SmartSearchEngine.kt         Hybrid lexical + cosine-vector search with timestamp jump extraction
    SummaryParser.kt             Structured English/Hebrew summary & bullet parser
    TranscriptChunker.kt         Pause-aligned windowing, diarization turn merging, sentence & word seeking
  data/
    CallRecordingsScanner.kt     SAF + MediaStore discovery for Recordings/CallRecordings
    FilenameParser.kt            GrapheneOS / AOSP Dialer filename parser (unit-tested)
    RecordingMetadata.kt         Off-thread MediaExtractor/MediaMetadataRetriever prober & formatter
    RecordingStore.kt            SQLite index (`call_notes.db`) with segments, chunks, embeddings & FTS5
    SettingsStore.kt             SharedPreferences + StateFlow settings store
    DiagLog.kt                   Real-time streaming on-device diagnostic log (zero PII)
  service/
    CallInfoResolver.kt          Optional Call Log + Contacts enrichment
  ui/
    MainActivity.kt              Edge-to-edge Material 3 dynamic theme & screen routing
    Setup.kt                     GrapheneOS folder + Storage Scopes + optional Call Log checklist
    RecordingsScreen.kt          Timeline list, Smart Search, live AI progress, player bar, Info sheet
    AiNotesSheet.kt              Speaker chat bubbles, tap-any-word seek, live 3-stage progress stepper
    AiSettingsSection.kt         Local model import slots, language/speaker/accelerator controls
    PlayerController.kt          MediaPlayer wrapper for content:// URIs with speed & seek
    SettingsScreen.kt            Folder config, AI settings, setup checklist, privacy info, live log
```

For architectural decisions, real-device benchmarks ([docs/research/ai-runtime-compatibility.md](docs/research/ai-runtime-compatibility.md)), engineering lessons learned, and the roadmap, see [AGENTS.md](AGENTS.md).

---

## License & Attribution

[MIT License](LICENSE). Originally forked from [joroizin/call-recorder](https://github.com/joroizin/call-recorder) © Jonathan Roizin.

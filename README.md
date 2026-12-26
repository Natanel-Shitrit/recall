# Recall

[![CI](https://github.com/Natanel-Shitrit/recall/actions/workflows/ci.yml/badge.svg)](https://github.com/Natanel-Shitrit/recall/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A privacy-first, **offline-by-default** Android companion app (`com.recall`) for **GrapheneOS's native Dialer call recorder**. Browse, play, inspect, transcribe, summarize, edit, export, and semantically search your call recordings strictly on-device.

Recall declares **no microphone permission**, no accessibility service, and no Shizuku integration. `INTERNET` is used **only** when you explicitly tap Download to fetch SHA-256-verified open-source AI models — with 1-tap **Enable / Disable Network in App Info** buttons so you can revoke GrapheneOS's Network toggle immediately after downloading and run **100% offline**.

---

## Features

- **Native GrapheneOS `Recordings/CallRecordings` integration:**
  - Connect your `Recordings/CallRecordings` folder once using Android's system folder picker (SAF, `ACTION_OPEN_DOCUMENT_TREE`) with **zero broad storage permissions**, or optionally use `MediaStore` with **GrapheneOS Storage Scopes**.
  - Incremental SQLite indexing keeps the library in sync automatically whenever you return to the app or tap refresh.
- **Automatic caller enrichment:**
  - Parses timestamps, phone numbers, contact hints, and direction indicators from GrapheneOS / AOSP Dialer filenames.
  - Optionally cross-references the system Call Log and Contacts to label each call with contact name, phone number, and incoming/outgoing direction.
- **Built-in audio player & multi-screen UX:**
  - Dedicated **Calls → Call Detail → Settings → Common Corrections** navigation with unmistakable transcribed (`AI Topic` + `Notes` pill) vs. untranscribed (`Not transcribed`) indicators, right-edge **Fast-Scroll Month Scrubber**, and per-contact filtering (**"Calls with …"** by tapping any caller avatar).
  - Persistent bottom audio player in Call Detail (and floating mini-player in Calls) works **immediately even before transcribing** — non-blocking `prepareAsync()`, audio focus, headphone-unplug pause (`ACTION_AUDIO_BECOMING_NOISY`), `±10s` skip, and **`1x / 1.25x / 1.5x / 2x`** playback speed.
  - Always-visible one-tap **Cancel** during both transcription and summarization.
- **Guided Setup & Offline-by-Default Model Downloads:**
  - Numbered Setup screen (`01`–`07`) with live **100% Offline · Network Off** badge, 1-tap **Enable / Disable Network in App Info**, independent Wi-Fi resumable **SHA-256-verified** downloads for Hebrew (`ivrit.ai` Turbo hybrid ONNX), English/EU (`Parakeet TDT 0.6B v3`), Speaker Separation (`Pyannote 3.0 + CAM++`, MIT + Apache 2.0), Summaries (`Gemma 3 4B IT`), and Smart Search (`bge-m3`), plus local file/folder import fallback.
- **Speaker Voiceprints, Inline Editing, Common Corrections & Export:**
  - Tap your speaker label once and choose **“This is me”** to learn a local on-device voiceprint that labels you **“You”** across past and future calls, rename speakers, or merge duplicate clusters (**“Same person as…”**).
  - Toggleable **`VoiceSplit`** mid-turn speaker takeover splitting for long turns.
  - Long-press any turn to edit text, split at any word, reassign speaker, or copy; maintain a **Common Corrections** dictionary applied automatically to new (and optionally existing) calls; export clean **Markdown (`.md`)** or **Plain Text (`.txt`)**.
- **Animated Recording Info sheet:**
  - Tap **Info** on any recording to open a Material 3 bottom sheet displaying format/codec badges, a 2×2 metric grid (Duration, File size, Bitrate, Sample rate & channels), file details, and one-tap **Copy details**.
- **Material 3 & Adaptive Icon:**
  - Soft, low-chroma Material 3 sage tonal theme (light & dark) with optional Material You dynamic wallpaper colors, plus the custom **Recall Search Ring** Adaptive Icon with monochrome themed icon support.
- **100% On-Device AI (Transcription, Diarization, Summarization & Smart Search):**
  - Zero cloud APIs, zero Google Play Services / AICore, and zero `INTERNET` permission — runs strictly locally via `sherpa-onnx`, `whisper.cpp` / `llama.cpp`, and `LiteRT-LM` (with Tensor G5+ NPU support).
  - **Transcription:** Local `sherpa-onnx` folders (Whisper ONNX with DTW word timestamps / Parakeet TDT) or Whisper GGML (`.bin`, including Hebrew-tuned `ivrit-ai/whisper-large-v3-turbo`) backed by anti-aliased telephony audio conditioning (Kaiser-sinc resampling, 90 Hz HPF, soft-gated AGC — with optional **Raw (no DSP)** / **Re-process raw** bypass) and bundled MIT **Silero VAD**, with language presets (including Hebrew `עברית`) and interactive tap-any-word audio seeking.
  - **Automatic Speaker Separation & Per-Turn Transcription:** Two-stage offline diarization (`pyannote-segmentation-3.0` FP32 + `3D-Speaker CAM++` 512-dim embeddings + exact average-linkage AHC, owner-anchored consolidation, and pause-snapped `VoiceSplit`) automatically discovers 1, 2, or 3+ speakers without an artificial 2-speaker cap; **coverage-safe per-turn transcription** then decodes each speaker turn independently (with midpoint-safe padding + Silero VAD/RMS rescue) to eliminate cross-speaker word bleeding while rendering alternating speaker chat bubbles and genuine simultaneous crosstalk badges (`+ Speaker N talking over`).
  - **Summarization:** Local `.gguf` (e.g., `Gemma 3 4B IT`, `Qwen`) or `.litertlm` (e.g., `Gemma 4` Tensor NPU) models with native chat-template formatting, language-validated summaries & key points (`Match call` / `עברית` / `English`), and English & Hebrew header parsing.
  - **Smart Search:** Natural-language hybrid search combining lexical scoring and multilingual semantic embeddings (e.g., `bge-m3`, `multilingual-e5`, `nomic-embed-text`) with clickable `Play MM:SS` timestamp jumps.
  - **Background Queue & Live Progress:** AndroidX `WorkManager` pipeline with persisted queue survival across restarts, optional charging-only constraint + one-tap *Process now* override, live progress bars in the recordings list and AI Notes sheet, and a real-time streaming Diagnostic Log.

---

## Privacy & Permissions

Recall is built for GrapheneOS users who want minimal permissions and strict offline isolation:

- **Offline-by-default network access:** `android.permission.INTERNET` + `ACCESS_NETWORK_STATE` are used strictly when you explicitly tap Download for SHA-256-verified open-source AI models from pinned URLs. Zero background traffic or telemetry; toggle GrapheneOS's Network permission OFF right after downloading via Recall's 1-tap **Disable Network in App Info** button (or import models locally while keeping Network permanently OFF).
- **No recording or screen access:** No `RECORD_AUDIO`, no accessibility service, no foreground recording service, and no Shizuku.
- **No cloud backup:** `android:allowBackup="false"`.
- **Clean diagnostic log:** Technical sync and AI stage events only — never logs phone numbers, contact names, transcripts, or summaries.

| Permission | Used for | Required? |
| --- | --- | --- |
| SAF folder picker (`Recordings/CallRecordings`) | Read & play native GrapheneOS call recordings (no storage permission needed) | Recommended |
| Network (`INTERNET` / `ACCESS_NETWORK_STATE`) | User-initiated SHA-256-verified AI model downloads only (safe to revoke in GrapheneOS App Info after downloading) | Optional |
| Audio (`READ_MEDIA_AUDIO` / Storage Scopes) | Alternative MediaStore discovery of `Recordings/CallRecordings` | Optional |
| Call log & Contacts (`READ_CALL_LOG`, `READ_CONTACTS`) | Match caller name, phone number, and incoming/outgoing direction | Optional |
| Notifications (`POST_NOTIFICATIONS`) | Generic zero-PII progress notification while WorkManager runs on-device AI or downloads models | Optional |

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
    AudioWavDecoder.kt           Off-thread MediaCodec decoder + Kaiser-sinc resampler & optional telephony DRC/AGC
    CallProcessingCoordinator.kt WorkManager queue, live granular progress, voiceprint matching & Smart Search
    CallProcessingWorker.kt      Background CoroutineWorker with generic zero-PII foreground notification
    ModelCatalog.kt              Pinned HTTPS URLs, exact byte sizes & SHA-256 hashes for downloadable models
    ModelDownloadWorker.kt       User-initiated Wi-Fi resumable HTTP Range + SHA-256 model downloader
    ModelManager.kt              Local file/folder model importer and format/prefix detector
    NetworkGuard.kt              Local OS offline/online status detector + 1-tap App Info Network shortcut
    SmartSearchEngine.kt         Hybrid lexical + cosine-vector search with timestamp jump extraction
    SummaryParser.kt             Language-consistent prompt builder (TOPIC + Summary + Key Points) & EN/HE parser
    TranscriptChunker.kt         Silero VAD windowing, two-stage speaker consolidation, sentence & word seeking
    TranscriptEditing.kt         Common Corrections engine, inline edit/split/reassign/merge ops & .md/.txt exporter
    VoiceProfile.kt              Local "Me" voiceprint store, owner matcher & VoiceSplit mid-turn splitter
  data/
    CallRecordingsScanner.kt     SAF + MediaStore discovery for Recordings/CallRecordings
    DiagLog.kt                   Real-time streaming on-device diagnostic log (zero PII)
    FilenameParser.kt            GrapheneOS / AOSP Dialer filename parser (unit-tested)
    RecordingMetadata.kt         Off-thread MediaExtractor/MediaMetadataRetriever prober & formatter
    RecordingStore.kt            SQLite v5 WAL index (`call_notes.db`) with topics, voices, corrections & FTS5
    SettingsStore.kt             SharedPreferences + StateFlow settings store
  service/
    CallInfoResolver.kt          Optional Call Log + Contacts enrichment
  ui/
    AiSettingsSection.kt         Independent model downloads, local imports, language & VoiceSplit controls
    CallDetailScreen.kt          Full-screen call notes, docked player, Cancel, speaker "Me"/edit/split & export
    CallsScreen.kt               Editorial calls timeline, Smart Search, contact filter & unmistakable AI state
    CorrectionsScreen.kt         Common Corrections dictionary manager
    FastScroller.kt              Right-edge month scrubber (`MMM yyyy` pill)
    MainActivity.kt              Edge-to-edge Material 3 theme & multi-screen routing
    PlayerBar.kt                 Docked Call Detail player bar & floating Calls mini-player
    PlayerController.kt          App-scoped async MediaPlayer with audio focus & headphone-unplug pause
    RecordingDialogs.kt          Animated Info sheet, delete confirmation & SmartSearchHitCard
    RecordingsListModel.kt       Timeline filtering (incl. Transcribed & ContactFilter) & day grouping
    SettingsScreen.kt            Privacy & Network card, folder config, Your Voice, AI, Setup & live log
    Setup.kt                     GrapheneOS folder + Storage Scopes + optional Call Log helpers
    SetupScreen.kt               Guided numbered first-run Setup & independent model downloads
    Theme.kt                     Soft Material 3 sage tonal palette & Material You dynamic theme support
```

For architectural decisions, real-device benchmarks ([docs/research/ai-runtime-compatibility.md](docs/research/ai-runtime-compatibility.md)), audio DSP / Hebrew STT / diarization / summary quality research ([docs/research/audio-stt-diarization-summary-quality.md](docs/research/audio-stt-diarization-summary-quality.md)), engineering lessons learned, and the roadmap, see [AGENTS.md](AGENTS.md).

---

## License & Attribution

[MIT License](LICENSE). Originally forked from [`joroizin/call-recorder`](https://github.com/joroizin/call-recorder) © Jonathan Roizin.

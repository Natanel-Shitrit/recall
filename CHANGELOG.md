# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Changed (Recall)

- **Repository & app identifier branding cleanup**:
  - Renamed Android `applicationId`, `namespace`, and Kotlin package hierarchy to `com.recall` (and Gradle project to `recall`, theme style to `Theme.Recall`).
  - Renamed GitHub repository to [`Natanel-Shitrit/recall`](https://github.com/Natanel-Shitrit/recall) and updated `README.md`, documentation, and issue/PR templates.
  - Replaced high-saturation neon teal/mint colors with a softer, low-chroma Material 3 sage tonal palette across `Theme.kt` and the Adaptive Icon.

### Added (Recall fork)

- **Native GrapheneOS `Recordings/CallRecordings` support** ([#2](https://github.com/Natanel-Shitrit/recall/pull/2)):
  - Discover recordings via Android's Storage Access Framework (`ACTION_OPEN_DOCUMENT_TREE`) pre-hinted to `Recordings/CallRecordings`, plus an optional `MediaStore` / GrapheneOS Storage Scopes fallback.
  - Heuristic filename parser (`FilenameParser`) and optional Call Log + Contacts enrichment (`CallInfoResolver`) for caller name, phone number, and incoming/outgoing direction.
  - Incremental SQLite URI sync (`RecordingStore`) and `content://` URI audio playback (`PlayerController`) with `1x / 1.25x / 1.5x / 2x` playback speed and timestamp seeking.
- **Recall branding & Adaptive Icon** ([#5](https://github.com/Natanel-Shitrit/recall/pull/5)):
  - Renamed app to **Recall** and replaced the legacy red-dot recording icon with the **Recall Search Ring** Adaptive Icon + Material You monochrome silhouette.
- **Animated Recording Info sheet** ([#6](https://github.com/Natanel-Shitrit/recall/pull/6)):
  - Added an **Info** button to each recording opening a Material 3 `ModalBottomSheet` with staggered entrance animations, format/codec pills, a 2×2 metric grid (Duration, File size, Bitrate, Sample rate & channels), file details, and one-tap copy.
- **Project documentation** ([#4](https://github.com/Natanel-Shitrit/recall/pull/4)):
  - Updated `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, and added `AGENTS.md` (with `.gitignore` exclusion for local-only `AGENTS.local.md`).

### Removed (Recall fork)

- **Built-in call recording engine** ([#1](https://github.com/Natanel-Shitrit/recall/pull/1)):
  - Removed the accessibility service, microphone/direct audio capture pipeline, Shizuku dependency/provider/AIDL, recording notifications, auto-retention deletion of recordings, and all recording/microphone/accessibility permissions.

## 1.2 - 2026-12-02 (Upstream `joroizin/call-recorder`)

### Added

- **Settings → Recording quality → High quality recording** (optional, off by default). With the
  free [Shizuku](https://github.com/RikkaApps/Shizuku) app installed and running, phone calls
  and internet calls are recorded from the call audio itself instead of the microphone, so the
  other person is as clear as you are, also on a headset. The setting explains the three setup
  steps. The microphone recording keeps running as a safety net and is used whenever the high
  quality one is missing, incomplete or silent, so nothing changes when Shizuku is not running.
- **Keep the two sides separate**: saves high quality recordings in stereo, with you on the left
  and the other person on the right.
- The app and the recording notification show during a call whether it is being recorded in
  **High quality** or **Standard quality (microphone)**, and recordings taken from the call audio
  are marked "High quality" in the list.
- **Settings → Recording quality** explains the two ways of recording, each with a diagram of
  how the sound reaches the recording.
- Debug builds contain `CaptureProbe`, which tests over adb whether a phone exposes call audio.

### Changed

- The app now bundles the Shizuku client library (MIT licence) and declares Shizuku's
  permission and provider. They do nothing unless high quality recording is turned on. The app still
  has no internet permission.

## 1.1 - 2026-12-02 (Upstream)

### Added

- **Settings → Keep recordings for**: recordings older than the chosen period are deleted
  automatically. Choices are 1, 3, 7, 30 or 90 days, 6 months, 1 year, 2 years, or forever.
  Shortening the period asks for confirmation when it would delete existing recordings.

### Changed

- The default retention is **90 days**. After updating from 1.0, recordings older than that are
  deleted the first time the app runs. Choose "Forever" to keep the old behaviour.

## 1.0 (Upstream)

First public version.

### Added

- Automatic recording of phone calls on unrooted Android 12+, using an accessibility service
  and the `VOICE_RECOGNITION` audio source.
- Optional recording of internet calls, detected through the audio mode.
- Recordings list with search, playback, share, save a copy and delete.
- Call details (number, contact name, direction) taken from the call log.
- Automatic gain to lift the quieter side of the call, with selectable strength.
- Option to raise the call volume while recording.
- Setup checklist for permissions, and an on-device diagnostic log.

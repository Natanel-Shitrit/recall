# Contributing

Thanks for your interest in **Recall**. By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

If you are an AI coding agent or contributor picking up the codebase, read [AGENTS.md](AGENTS.md) first for architecture notes, privacy invariants, lessons learned, and the feature roadmap.

## Ways to help

### Report a bug or GrapheneOS filename format
- Open an issue on [Natanel-Shitrit/recall](https://github.com/Natanel-Shitrit/recall/issues) and include the diagnostic log from **Settings → Diagnostic log → Copy**.
- If a GrapheneOS recording filename doesn't parse cleanly, share a **redacted** example filename (e.g., `20260315_143022_+15550000000.m4a`) so we can add a unit test in `FilenameParserTest.kt`.
- **Never attach a real call recording or personal phone numbers to a public issue.**
- Security and privacy issues should be reported privately; see [SECURITY.md](SECURITY.md).

### Suggest a feature
Open an issue before writing code for larger changes. The following are deliberately out of scope:

- **Network access of any kind** (`android.permission.INTERNET`, cloud sync, telemetry, crash reporting, remote AI APIs). Recall is strictly offline.
- **Google Play Services / AICore dependencies.** Everything must work cleanly on GrapheneOS without Play Services.
- **Broad storage or invasive permissions** (`MANAGE_EXTERNAL_STORAGE`, `RECORD_AUDIO`, accessibility services).

## Development setup

You need **JDK 21** and the **Android SDK** (compileSdk 37). From the command line:

```sh
./gradlew :app:testDebugUnitTest    # unit tests
./gradlew :app:lintDebug            # Android lint
./gradlew :app:assembleDebug        # debug APK
```

No signing setup is needed for development; builds default to the Android debug key.

## Pull requests

1. Create a focused branch from `main` (one logical change per PR).
2. Follow official Kotlin code style (`kotlin.code.style=official`) and keep dependencies minimal.
3. Add or update unit tests for pure-Kotlin logic (e.g. `FilenameParserTest`, `RecordingMetadataTest`, AI parsers/search).
4. Verify `./gradlew :app:testDebugUnitTest :app:lintDebug :app:assembleDebug` all pass with zero warnings.
5. Update [CHANGELOG.md](CHANGELOG.md) under **Unreleased** for user-visible changes.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).

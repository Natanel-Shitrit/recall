# Security Policy

Recall handles sensitive personal data: native call recordings, caller names/numbers, and (with local AI) call transcripts and summaries. Reports of security and privacy issues are taken seriously.

## Supported versions

Only the `main` branch and latest release receive fixes.

## Reporting a vulnerability

**Please do not open a public issue for a security or privacy problem.**

Report it privately via the repository's [Security Advisories](https://github.com/Natanel-Shitrit/recall/security/advisories) page. Include:

- what the problem is and its impact,
- reproduction steps or proof of concept,
- app version, device model, and Android / GrapheneOS version.

Never include real call recordings, transcripts, or personal phone numbers in a report.

## In-scope security & privacy guarantees

- Any path by which audio, transcripts, summaries, or metadata could leave the device without explicit user action (Recall must never declare `android.permission.INTERNET`).
- Unauthorized file access outside the user-granted SAF tree (`Recordings/CallRecordings`) or GrapheneOS Storage Scopes.
- Phone numbers, contact names, or call contents leaking into `DiagLog` or Android `logcat`.
- Unsafe handling of untrusted audio files or locally imported AI model files (path traversal, crashes, memory corruption).
- Backups or exported components exposing private app data (`allowBackup="false"` must remain enforced).

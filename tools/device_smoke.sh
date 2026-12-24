#!/usr/bin/env bash
# Automated ADB smoke test for Recall on GrapheneOS / Pixel.
# Installs an APK (fastRelease by default) on the target Android user (default: 10),
# verifies clean launch with zero fatal exceptions, and captures a screenshot + UI hierarchy
# ONLY when the target user is currently in the foreground (so it never disturbs User 0).
set -euo pipefail

ADB="${ADB:-/home/agent/Android/Sdk/platform-tools/adb}"
export ANDROID_ADB_SERVER_PORT="${ANDROID_ADB_SERVER_PORT:-15037}"
USER_ID="${RECALL_ANDROID_USER:-10}"
APK="${1:-app/build/outputs/apk/fastRelease/app-fastRelease.apk}"
OUT_DIR="${2:-build/device_smoke}"
PKG="com.recall"
ACTIVITY="com.recall/.ui.MainActivity"

if [[ ! -f "$APK" ]]; then
  echo "ERROR: APK not found at $APK" >&2
  exit 1
fi

echo "==> Checking ADB device on port ${ANDROID_ADB_SERVER_PORT}..."
"$ADB" get-state >/dev/null

echo "==> Installing $APK for --user $USER_ID..."
"$ADB" install -r --user "$USER_ID" "$APK"

echo "==> Clearing logcat and launching $ACTIVITY on --user $USER_ID..."
"$ADB" logcat -c
"$ADB" shell am force-stop --user "$USER_ID" "$PKG" || true
"$ADB" shell am start -W --user "$USER_ID" -n "$ACTIVITY"
sleep 3

echo "==> Checking process liveness & crash logcat..."
PID=$("$ADB" shell pidof "$PKG" || true)
if [[ -z "$PID" ]]; then
  echo "ERROR: $PKG is not running after launch!" >&2
  "$ADB" logcat -d -s AndroidRuntime:E Recall:I | tail -n 80
  exit 1
fi

CRASHES=$("$ADB" logcat -d -s AndroidRuntime:E | grep -E "FATAL EXCEPTION|Process: $PKG" || true)
if [[ -n "$CRASHES" ]]; then
  echo "ERROR: Crash detected in logcat:" >&2
  echo "$CRASHES" >&2
  exit 1
fi

CURRENT_USER=$("$ADB" shell am get-current-user | tr -d '\r\n')
mkdir -p "$OUT_DIR"
if [[ "$CURRENT_USER" == "$USER_ID" ]]; then
  echo "==> User $USER_ID is foreground — capturing screenshot & UI hierarchy to $OUT_DIR..."
  "$ADB" exec-out screencap -p > "$OUT_DIR/launch.png"
  "$ADB" shell uiautomator dump /sdcard/recall_ui.xml >/dev/null 2>&1 || true
  "$ADB" pull /sdcard/recall_ui.xml "$OUT_DIR/ui.xml" >/dev/null 2>&1 || true
else
  echo "==> Current foreground user is $CURRENT_USER (target is $USER_ID); skipping screencap so foreground user is not disturbed."
fi

echo "==> Smoke test PASSED (pid=$PID, user=$USER_ID)."

#!/bin/bash
# Install (or remove) a macOS LaunchAgent that runs `tick_all.sh` (one `tick` per provider) once a day.
# `tick` collects finished jobs every day and submits a new one only when interval_days have passed,
# so the daily cadence costs no QPU time. If the Mac is asleep at the set time, launchd runs it on wake.
#
#   ./install_schedule.sh            install, daily at 09:30 local time
#   ./install_schedule.sh 14 05      install, daily at 14:05
#   ./install_schedule.sh remove     uninstall
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
LABEL="com.kappatracker.tick"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ "${1:-}" = "remove" ]; then
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST"
  echo "removed $LABEL"
  exit 0
fi

HOUR="${1:-9}"; MINUTE="${2:-30}"
[ -x "$DIR/.venv/bin/python" ] || { echo "run ./setup_env.sh first"; exit 1; }
mkdir -p "$HOME/Library/LaunchAgents" "$DIR/data"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array>
    <string>/bin/bash</string><string>$DIR/tick_all.sh</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>$HOUR</integer><key>Minute</key><integer>$MINUTE</integer></dict>
  <key>StandardOutPath</key><string>$DIR/data/tick.log</string>
  <key>StandardErrorPath</key><string>$DIR/data/tick.log</string>
</dict></plist>
EOF
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "installed $LABEL: runs daily at $(printf '%02d:%02d' "$HOUR" "$MINUTE"); log at $DIR/data/tick.log"

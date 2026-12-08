#!/usr/bin/env bash
set -euo pipefail

if ! pgrep -x Xvfb >/dev/null 2>&1; then
  Xvfb :1 -screen 0 1600x1000x24 -ac +extension GLX +render -noreset >/tmp/retouch-xvfb.log 2>&1 &
  sleep 2
fi
export DISPLAY=:1
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-vscode}"
mkdir -p "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

if ! pgrep -x xfce4-session >/dev/null 2>&1; then
  xfce4-session >/tmp/retouch-xfce.log 2>&1 &
fi
if ! pgrep -x x11vnc >/dev/null 2>&1; then
  x11vnc -display :1 -forever -shared -localhost -nopw -rfbport 5900 >/tmp/retouch-x11vnc.log 2>&1 &
fi
if ! pgrep -f "websockify.*6080" >/dev/null 2>&1; then
  websockify --web=/usr/share/novnc 6080 localhost:5900 >/tmp/retouch-novnc.log 2>&1 &
fi

echo "Desktop is available on forwarded port 6080 (noVNC)."

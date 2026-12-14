#!/usr/bin/env bash
set -euo pipefail

STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/aokiro-voice"

stop_pid_file() {
  local name="$1"
  local file="$STATE_DIR/$name.pid"
  if [ -f "$file" ]; then
    local pid
    pid="$(cat "$file" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      echo "[aokiro] Stopping $name (pid=$pid)..."
      kill "$pid" 2>/dev/null || true
    fi
    rm -f "$file"
  fi
}

stop_pid_file ui
stop_pid_file bridge
stop_pid_file qwenpaw
stop_pid_file ollama_q8

pkill -f "[e]lectron42.*aokiro-dots" 2>/dev/null || true
if [ "${AOKIRO_NO_SYSTEMD_STOP:-0}" != "1" ]; then
  systemctl --user stop aokiro-voice.service 2>/dev/null || true
fi
echo "[aokiro] Stopped UI, voice bridge, and QwenPaw."

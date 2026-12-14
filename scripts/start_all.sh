#!/usr/bin/env bash
set -euo pipefail

export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if [ -z "${DBUS_SESSION_BUS_ADDRESS:-}" ] && [ -S "$XDG_RUNTIME_DIR/bus" ]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
fi

# Wait briefly during fresh graphical login for Wayland/Hyprland sockets
for _ in $(seq 1 25); do
  if [ -z "${WAYLAND_DISPLAY:-}" ]; then
    for s in "$XDG_RUNTIME_DIR"/wayland-*; do
      case "$s" in *.lock|*\*) continue ;; esac
      if [ -S "$s" ]; then
        export WAYLAND_DISPLAY="$(basename "$s")"
        break
      fi
    done
  fi
  if [ -z "${HYPRLAND_INSTANCE_SIGNATURE:-}" ] && [ -d "$XDG_RUNTIME_DIR/hypr" ]; then
    hdir="$(ls -dt "$XDG_RUNTIME_DIR"/hypr/* 2>/dev/null | head -n1 || true)"
    if [ -n "$hdir" ] && [ -S "$hdir/.socket.sock" ]; then
      export HYPRLAND_INSTANCE_SIGNATURE="$(basename "$hdir")"
    fi
  fi
  [ -n "${WAYLAND_DISPLAY:-}" ] && [ -n "${HYPRLAND_INSTANCE_SIGNATURE:-}" ] && break
  sleep 0.4
done
export XDG_CURRENT_DESKTOP="${XDG_CURRENT_DESKTOP:-Hyprland}"

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_BIN="$PROJECT_DIR/.venv/bin"
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/aokiro-voice"
mkdir -p "$STATE_DIR"

export QWENPAW_TELEMETRY_DISABLED=true
export QWENPAW_LLM_STREAM_FIRST_CONTENT_TIMEOUT="${QWENPAW_LLM_STREAM_FIRST_CONTENT_TIMEOUT:-60}"
export QWENPAW_WORKING_DIR="${QWENPAW_WORKING_DIR:-$HOME/.qwenpaw}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
export AOKIRO_OLLAMA_Q8_HOST="${AOKIRO_OLLAMA_Q8_HOST:-http://127.0.0.1:11439}"
export AOKIRO_BRIDGE_URL="${AOKIRO_BRIDGE_URL:-http://127.0.0.1:8766}"

# 1. Free VRAM on system Ollama (if older models are pinned) and launch a clean q8_0 KV-cache Ollama instance for 3B
if curl -sf "$OLLAMA_HOST/api/ps" >/dev/null 2>&1; then
  for m in $(curl -sf "$OLLAMA_HOST/api/ps" | python3 -c "import sys,json; print(' '.join(x['name'] for x in json.load(sys.stdin).get('models',[])))" 2>/dev/null || true); do
    curl -sf "$OLLAMA_HOST/api/generate" -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null 2>&1 || true
  done
fi

if ! curl -sf "$AOKIRO_OLLAMA_Q8_HOST/api/tags" >/dev/null 2>&1; then
  echo "[aokiro] Starting q8_0 Ollama runtime on 127.0.0.1:11439..."
  OLLAMA_MODELS_DIR="${OLLAMA_MODELS:-/var/lib/ollama}"
  if [ ! -d "$OLLAMA_MODELS_DIR" ]; then
    OLLAMA_MODELS_DIR="$HOME/.ollama/models"
  fi
  OLLAMA_HOST="127.0.0.1:11439" \
  OLLAMA_MODELS="$OLLAMA_MODELS_DIR" \
  OLLAMA_FLASH_ATTENTION=1 \
  OLLAMA_KV_CACHE_TYPE=q8_0 \
  OLLAMA_CONTEXT_LENGTH=8192 \
  OLLAMA_KEEP_ALIVE=10m \
  OLLAMA_NUM_PARALLEL=1 \
    nohup ollama serve </dev/null >"$STATE_DIR/ollama_q8.log" 2>&1 &
  echo $! >"$STATE_DIR/ollama_q8.pid"
  for _ in $(seq 1 30); do
    curl -sf "$AOKIRO_OLLAMA_Q8_HOST/api/tags" >/dev/null 2>&1 && break
    sleep 0.3
  done
fi

# 2. Start Voice Bridge + Ollama Tool Proxy (port 8766) BEFORE QwenPaw so model discovery works immediately
if ! curl -sf "http://127.0.0.1:8766/health" >/dev/null 2>&1; then
  echo "[aokiro] Starting voice bridge & LLM proxy..."
  nohup "$VENV_BIN/aokiro" run </dev/null >"$STATE_DIR/bridge.log" 2>&1 &
  echo $! >"$STATE_DIR/bridge.pid"
  for _ in $(seq 1 40); do
    curl -sf "http://127.0.0.1:8766/health" >/dev/null 2>&1 && break
    sleep 0.3
  done
fi

# 3. Ensure QwenPaw config + Ollama proxy + MCP + SOUL.md are synced
echo "[aokiro] Syncing QwenPaw config..."
"$VENV_BIN/aokiro" setup >/dev/null

# 4. Start QwenPaw FastAPI backend (port 8088)
if ! curl -sf "http://127.0.0.1:8088/api/version" >/dev/null 2>&1; then
  echo "[aokiro] Starting QwenPaw backend..."
  nohup "$VENV_BIN/qwenpaw" app --host 127.0.0.1 --port 8088 </dev/null >"$STATE_DIR/qwenpaw.log" 2>&1 &
  echo $! >"$STATE_DIR/qwenpaw.pid"
  for _ in $(seq 1 40); do
    curl -sf "http://127.0.0.1:8088/api/version" >/dev/null 2>&1 && break
    sleep 0.5
  done
fi

# 4b. Prewarm qwen2.5-coder:3b into VRAM so first voice query responds immediately
curl -sf "$AOKIRO_OLLAMA_Q8_HOST/api/chat" \
  -d '{"model":"qwen2.5-coder:3b","messages":[],"keep_alive":"10m"}' >/dev/null 2>&1 || true

# 5. Launch Always-On-Top OpenAI Dots Electron Overlay
if ! pgrep -f "[e]lectron42.*aokiro-dots" >/dev/null 2>&1; then
  # Wait up to 4s on fresh login for top bar (Waybar/Quickshell) to register monitor reserved inset
  for _ in $(seq 1 10); do
    reserved_top="$(hyprctl monitors -j 2>/dev/null | python3 -c "import sys,json; m=json.load(sys.stdin); print(m[0].get('reserved',[0,0])[1] if m else 0)" 2>/dev/null || echo 0)"
    [ "${reserved_top:-0}" -gt 0 ] && break
    sleep 0.4
  done
  echo "[aokiro] Launching floating OpenAI dots UI..."
  cd "$PROJECT_DIR/ui"
  if [ ! -d dist ] || [ ! -d dist-electron ]; then
    npm run build
  fi
  ELECTRON_OZONE_PLATFORM_HINT=auto nohup electron42 --disable-features=Vulkan --class=aokiro-dots-ui . </dev/null >"$STATE_DIR/ui.log" 2>&1 &
  echo $! >"$STATE_DIR/ui.pid"
fi
echo "[aokiro] All services running. Say 'Aokiro' or press Alt+A to talk!"

# Aokiro Agent: Fully Local Qwen AI Voice Assistant

A **100% local, privacy-first Linux AI voice assistant** powered by **Qwen** (`qwen2.5-coder:3b`) through **Ollama**, built on top of the official **[QwenPaw](https://github.com/agentscope-ai/QwenPaw)** (`agentscope-ai/QwenPaw`) runtime with an **OpenAI-style floating 4-dots Electron overlay**, offline **`"aokiro"`** wake-word detection, **`faster-whisper`** speech recognition, **Piper ONNX** TTS, and native **MCP** computer control.

No paid cloud APIs. No telemetry (`QWENPAW_TELEMETRY_DISABLED=true`).

---

## Architecture

```text
Microphone (16 kHz PipeWire / sounddevice)
  │
  ▼
Silero VAD v6 (ONNX CPU, bundled in faster-whisper)
  │  └─► Offline "aokiro" wake-word detection + continuous follow-up + barge-in
  ▼
faster-whisper (small, CPU INT8, English / Hindi / Hinglish translation)
  │
  ▼
Voice Bridge + Fast OpenAI-to-Ollama Tool Proxy (:8766)
  ├── qwen2.5-coder:3b on Ollama q8_0 KV-cache runtime (:11439, ~2.2 GB VRAM)
  ├── Compact <tools> prompt compiler + Hinglish command normalizer + 1-shot retry
  └── QwenPaw Backend (:8088, ReAct loop, ReMe 3-layer memory, Playwright, Shell/Files)
        └── MCP Client (stdio): mcp/linux_desktop_mcp.py
              ├─ App launcher (XDG .desktop + relative aliases + TUI-in-terminal)
              ├─ Hyprland window & workspace control + multi-window close disambiguation
              ├─ YouTube Music Desktop / Firefox song playback & web search
              └─ System telemetry (CPU/RAM/disk/GPU), PipeWire volume, brightness, MPRIS
  │
  ▼ (SSE sentence stream)
Piper ONNX TTS (CPU, EN + HI auto-switching)
  │
  ▼ (60 Hz WebSocket: state + 4-band audio energy)
Always-On-Top Floating 4-Dots UI (Electron 42 + React + Canvas, Hyprland pin=true)
```

---

## Key Features

- **100% Local & Private:** Runs end-to-end on your machine. `QWENPAW_TELEMETRY_DISABLED=true` is enforced cleanly.
- **Built on Official QwenPaw + MCP:** Uses QwenPaw's native ReAct agent loop, SSE streaming, ReMe memory, shell/file tools, Playwright browser automation, and stdio MCP client rather than reinventing agent infrastructure.
- **Optimized for 4 GB VRAM GPUs:** `qwen2.5-coder:3b` runs on GPU (`q8_0` KV-cache with flash attention on port `11439`) while Silero VAD v6, `faster-whisper` (`small`, CPU INT8), and Piper TTS run on CPU.
- **Fast, Reliable 3B Tool Calling (`ollama_proxy.py`):**
  - Compiles verbose tool schemas into compact Qwen2.5 `<tools>` ChatML format.
  - Normalizes Hinglish commands (`"Discord band kar"`, `"window 1 pe jaa"`, `"file manager kholo"`, `"clock-rs chalao"`).
  - Deduplicates multi-app hallucinations, repairs misrouted browser/close intents, merges multi-tool responses cleanly, and recovers disambiguation prompts.
- **Smart Linux & Hyprland Desktop Control (`mcp/linux_desktop_mcp.py`):**
  - **Apps & TUI Binaries:** Launch or focus GUI apps by exact or relative terms (`"file manager"`, `"music player"`, `"code editor"`, `"task manager"`, `"settings"`) and automatically launch CLI/TUI apps (`clock-rs`, `btop`, `htop`, `nvim`, etc.) inside a visible terminal (`kitty`, `foot`, `alacritty`, etc.).
  - **Window & Workspace Control:** `"Close the current window"` closes immediately if 1 app is open on the active workspace, or asks by app name if 2+ apps are open there; `"Jump to window 1"` / `"window 2 pe jaa"` switches Hyprland workspaces cleanly.
  - **Browser & YouTube Music:** `"Open Firefox and search/tell me about <topic>"` opens a live search tab directly in Firefox without inventing URLs; `"Open YouTube Music and play <song>"` resolves tracks via YouTube Music and triggers playback in YouTube Music Desktop App (with browser fallback).
  - **System Controls:** Read CPU/RAM/disk/GPU stats, adjust PipeWire audio (`volume up/down/set/mute`), screen brightness (`brightnessctl`), and MPRIS playback (`playerctl`).
- **Floating OpenAI-Style 4-Dots Overlay (`ui/`):**
  - Transparent, frameless, always-on-top Wayland overlay anchored below your top bar (`pin = true` across all Hyprland workspaces).
  - Smooth spring physics for `idle`, `listening` (4-band mic reactive), `thinking`, `tool_use`, and `speaking` (4-band TTS reactive).
  - Click dots to talk/interrupt, drag anywhere to reposition, double-click to re-center.
  - Global hotkeys: `Alt+A` (wake/listen), `Ctrl+Shift+Space` (stop/interrupt), `Alt+Shift+A` (show/hide).

---

## Project Structure

```text
├── config/
│   ├── SOUL.md                      # Voice-first assistant persona rules
│   └── mcp_servers.example.json     # Example MCP server definitions
├── mcp/
│   └── linux_desktop_mcp.py         # Stdio FastMCP server for Linux/Hyprland/Media
├── scripts/
│   ├── start_all.sh                 # Starts q8_0 Ollama, bridge, QwenPaw, and Electron UI
│   └── stop_all.sh                  # Stops all runtime components cleanly
├── src/aokiro_voice/
│   ├── audio_io.py                  # PipeWire/sounddevice capture, playback, 4-band levels
│   ├── bridge_server.py             # FastAPI bridge, WebSocket hub & /llm proxy mount
│   ├── cli.py                       # `aokiro` CLI (setup, doctor, chat, run)
│   ├── config.py                    # Pydantic settings (.env support)
│   ├── ollama_proxy.py              # OpenAI-to-Ollama ChatML & tool-call proxy
│   ├── orchestrator.py              # Continuous VAD, wake-word, STT, TTS & barge-in loop
│   ├── qwenpaw_client.py            # Async SSE client + sentence chunker
│   ├── qwenpaw_setup.py             # Configures ~/.qwenpaw, MCP, SOUL.md & Ollama provider
│   ├── stt.py                       # Local faster-whisper CPU INT8 STT wrapper
│   ├── tts.py                       # Local Piper ONNX TTS (EN + HI)
│   └── wake_word.py                 # Offline "aokiro" alias/fuzzy wake spotter
├── tests/                           # Unit test suite (pytest)
├── ui/                              # Electron 42 + React + Vite + Canvas floating UI
├── .env.example                     # Configuration template
└── pyproject.toml
```

---

## Prerequisites

- **OS:** Linux (tested on Arch Linux + Hyprland Wayland; works on X11/Wayland desktops too)
- **Python:** 3.11 to 3.13 (`uv` recommended)
- **Node.js & Electron:** Node 18+ and `electron42` (or system Electron) for the overlay UI
- **Ollama:** Installed with `qwen2.5-coder:3b` pulled (`ollama pull qwen2.5-coder:3b`)
- **System Audio / Desktop Utilities:** PipeWire (`wpctl`), `playerctl`, `brightnessctl`, and optional `wtype` (Wayland key activation for media players)

---

## Quick Start

### 1. Clone & Install Python Environment

```bash
git clone https://github.com/Aokiro112/Aokiro-Agent.git
cd Aokiro-Agent
uv venv --python 3.12 .venv
uv pip install -e ".[dev]"
```

Ensure Qwen is available in Ollama:

```bash
ollama pull qwen2.5-coder:3b
```

Sync QwenPaw configuration, MCP registration, and `SOUL.md`:

```bash
.venv/bin/aokiro setup
```

### 2. Build the Floating Dots Overlay UI

```bash
cd ui
ELECTRON_SKIP_BINARY_DOWNLOAD=1 npm install
npm run build
cd ..
```

### 3. Start Everything

```bash
chmod +x scripts/start_all.sh scripts/stop_all.sh
./scripts/start_all.sh
```

Or run components individually:

- Diagnostics check: `.venv/bin/aokiro doctor`
- Terminal text chat: `.venv/bin/aokiro chat`
- Voice bridge only: `.venv/bin/aokiro run`
- Stop all services: `./scripts/stop_all.sh`

---

## Autostart on Login (systemd + Hyprland)

Create `~/.config/systemd/user/aokiro-voice.service` (adjust `/path/to/Aokiro-Agent` to your clone path):

```ini
[Unit]
Description=Aokiro Local Voice Agent (Qwen + QwenPaw + Hyprland Dots UI)
After=graphical-session.target hyprland-session.target pipewire-pulse.service
PartOf=graphical-session.target

[Service]
Type=oneshot
RemainAfterExit=yes
Environment=HOME=%h
Environment=XDG_CURRENT_DESKTOP=Hyprland
Environment=AOKIRO_NO_SYSTEMD_STOP=1
ExecStart=/usr/bin/bash /path/to/Aokiro-Agent/scripts/start_all.sh
ExecStop=/usr/bin/bash /path/to/Aokiro-Agent/scripts/stop_all.sh
TimeoutStartSec=90

[Install]
WantedBy=graphical-session.target hyprland-session.target
```

Enable and start it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now aokiro-voice.service
```

---

## Example Voice Commands

- **Wake Word:** `"Aokiro"` or `"Aokiro, open Firefox"`
- **Apps & TUI:** `"Open Discord"`, `"Open file manager"`, `"Run clock-rs"`, `"Open code editor"`
- **Smart Closing:** `"Close file manager"`, `"Discord band kar"`, `"Close the current window"` (asks which app if 2+ are open on the workspace)
- **Workspaces:** `"Jump to window 1"`, `"Window 3 pe jaa"`, `"Next workspace"`
- **Browser & Research:** `"Open Firefox and tell me about air pollution"`, `"Search quantum computing"`
- **Music & System:** `"Open YouTube Music and play Billie Jean"`, `"Check my current RAM usage"`, `"Volume up"`, `"Set brightness to 70%"`

---

## Configuration

Copy `.env.example` to `.env` to customize settings:

| Variable | Default | Description |
| --- | --- | --- |
| `AOKIRO_OLLAMA_MODEL` | `qwen2.5-coder:3b` | Ollama model name |
| `AOKIRO_OLLAMA_Q8_HOST` | `http://127.0.0.1:11439` | Dedicated `q8_0` KV-cache Ollama port |
| `AOKIRO_WAKE_WORD` | `aokiro` | Offline wake word |
| `AOKIRO_WHISPER_MODEL` | `small` | `faster-whisper` CPU INT8 model |
| `AOKIRO_FOLLOWUP_SECONDS` | `12.0` | Post-reply conversational follow-up window |
| `AOKIRO_BRIDGE_PORT` | `8766` | FastAPI voice bridge & `/llm` proxy port |

---

## Adding More MCP Servers

Edit `~/.qwenpaw/workspaces/default/agent.json` under `mcp.clients` (see `config/mcp_servers.example.json` for examples like `@modelcontextprotocol/server-filesystem`, `mcp-server-fetch`, and `mcp-server-time`), or manage servers via QwenPaw's Web Console at `http://127.0.0.1:8088` under **Settings -> MCP**.

---

## Running Tests

```bash
.venv/bin/pytest -v tests
```

## License

MIT (see [LICENSE](LICENSE)).

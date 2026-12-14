"""Linux / Hyprland Desktop Control MCP Server (stdio) for QwenPaw.

Exposes deterministic, schema-validated tools for:
- Discovering and launching XDG desktop applications
- Managing Hyprland windows (list, focus, close)
- Opening URLs/searches in the user's desktop browser
- Controlling PipeWire audio, screen brightness, MPRIS media, and checking system stats
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus
import urllib.request

import psutil
from mcp.server.fastmcp import FastMCP


mcp = FastMCP("linux-desktop")

XDG_APP_DIRS = [
    Path.home() / ".local" / "share" / "applications",
    Path.home() / ".local" / "share" / "flatpak" / "exports" / "share" / "applications",
    Path("/usr/local/share/applications"),
    Path("/usr/share/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
]

EXEC_FIELD_CODES_RE = re.compile(r"%[fFuUdDnNickvm]")

APP_ALIASES: dict[str, list[str]] = {
    "browser": ["firefox", "zen", "brave", "chromium", "google-chrome"],
    "web browser": ["firefox", "zen", "brave", "chromium", "google-chrome"],
    "internet": ["firefox", "zen", "brave"],
    "chrome": ["google-chrome", "chromium", "brave"],
    "vscode": ["code-oss", "code", "codium", "visual studio code"],
    "vs code": ["code-oss", "code", "codium", "visual studio code"],
    "code editor": ["code-oss", "code", "neovim", "nvim", "vim"],
    "ide": ["code-oss", "code", "neovim", "nvim"],
    "code": ["code-oss", "code", "neovim"],
    "text editor": ["neovim", "nvim", "vim", "code-oss", "kate", "mousepad"],
    "editor": ["neovim", "nvim", "vim", "code-oss"],
    "terminal": ["kitty", "ghostty", "alacritty", "foot", "wezterm", "gnome-terminal", "konsole"],
    "console": ["kitty", "ghostty", "alacritty"],
    "files": ["dolphin", "org.kde.dolphin", "nautilus", "nemo", "thunar", "yazi", "pcmanfm"],
    "file manager": ["dolphin", "org.kde.dolphin", "nautilus", "nemo", "thunar", "yazi", "pcmanfm"],
    "file explorer": ["dolphin", "org.kde.dolphin", "nautilus", "nemo", "thunar", "yazi"],
    "explorer": ["dolphin", "org.kde.dolphin", "nautilus", "nemo", "thunar"],
    "folders": ["dolphin", "org.kde.dolphin", "nautilus", "nemo"],
    "music": ["youtube-music", "youtube music desktop app", "spotify", "amberol", "vlc", "rhythmbox", "mpv"],
    "music player": ["youtube-music", "youtube music desktop app", "spotify", "amberol", "vlc", "mpv"],
    "songs": ["youtube-music", "youtube music desktop app", "spotify", "mpv"],
    "spotify": ["youtube-music", "amberol", "vlc", "rhythmbox"],
    "youtube music": ["youtube-music-desktop-app", "youtube music desktop app"],
    "video": ["mpv", "vlc", "celluloid"],
    "video player": ["mpv", "vlc", "celluloid"],
    "media player": ["mpv", "vlc", "youtube-music"],
    "movie player": ["mpv", "vlc"],
    "system monitor": ["btop", "htop", "mission-center"],
    "task manager": ["btop", "htop", "mission-center"],
    "process viewer": ["htop", "btop"],
    "resource monitor": ["btop", "htop"],
    "cpu monitor": ["btop", "htop"],
    "settings": ["systemsettings", "kdesystemsettings", "nwg-look"],
    "system settings": ["systemsettings", "kdesystemsettings", "nwg-look"],
    "control panel": ["systemsettings", "kdesystemsettings"],
    "preferences": ["systemsettings", "nwg-look"],
    "volume control": ["pavucontrol-qt", "pavucontrol"],
    "audio mixer": ["pavucontrol-qt", "pavucontrol"],
    "mixer": ["pavucontrol-qt", "pavucontrol"],
    "sound settings": ["pavucontrol-qt", "pavucontrol"],
    "audio settings": ["pavucontrol-qt", "pavucontrol"],
    "bluetooth": ["rofi-bluetooth", "blueman"],
    "bluetooth manager": ["rofi-bluetooth", "blueman"],
    "bluetooth settings": ["rofi-bluetooth", "blueman"],
    "network": ["nm-connection-editor"],
    "wifi": ["nm-connection-editor"],
    "network manager": ["nm-connection-editor"],
    "roblox": ["sober", "org.vinegarhq.Sober"],
    "minecraft": ["sklauncher", "prismlauncher", "minecraft"],
    "song finder": ["songrec"],
    "shazam": ["songrec"],
    "identify song": ["songrec"],
    "launcher": ["rofi", "fuzzel", "wofi"],
    "app launcher": ["rofi", "fuzzel", "wofi"],
    "clock": ["clock-rs", "tty-clock"],
    "clock rs": ["clock-rs"],
    "timer": ["clock-rs"],
    "stopwatch": ["clock-rs"],
    "3d": ["blender"],
    "3d modeler": ["blender"],
    "vm": ["virtualbox"],
    "virtual machine": ["virtualbox"],
}


def _normalize_query(q: str) -> str:
    return re.sub(r"[-_]+", " ", q.strip().lower()).strip()


def _expand_app_queries(query: str) -> list[str]:
    raw = query.strip().lower()
    norm = _normalize_query(query)
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(item: str) -> None:
        s = item.strip().lower()
        if s and s not in seen:
            seen.add(s)
            ordered.append(s)

    _add(raw)
    _add(norm)
    for key in (raw, norm):
        for alias in APP_ALIASES.get(key, []):
            _add(alias)
    # Strip polite filler words ("my ", "the ", "a ", " app")
    stripped = re.sub(r"\b(?:my|the|a|an|app|program|application|window)\b", " ", norm)
    stripped = " ".join(stripped.split())
    if stripped and stripped != norm:
        _add(stripped)
        for alias in APP_ALIASES.get(stripped, []):
            _add(alias)
    return ordered


@dataclass
class DesktopApp:
    desktop_id: str
    name: str
    generic_name: str
    exec_cmd: str
    comment: str
    no_display: bool
    terminal: bool = False
    keywords: str = ""
    categories: str = ""


def _parse_desktop_file(path: Path) -> DesktopApp | None:
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None

    in_entry = False
    fields: dict[str, str] = {}
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            in_entry = line == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if "[" in key:
            continue
        fields[key] = val.strip()

    if fields.get("Type", "Application") != "Application":
        return None
    if fields.get("Hidden", "").lower() == "true":
        return None
    name = fields.get("Name", "")
    exec_cmd = fields.get("Exec", "")
    if not name or not exec_cmd:
        return None

    return DesktopApp(
        desktop_id=path.name,
        name=name,
        generic_name=fields.get("GenericName", ""),
        exec_cmd=exec_cmd,
        comment=fields.get("Comment", ""),
        no_display=fields.get("NoDisplay", "").lower() == "true",
        terminal=fields.get("Terminal", "").lower() == "true",
        keywords=fields.get("Keywords", ""),
        categories=fields.get("Categories", ""),
    )


def discover_desktop_apps(include_hidden: bool = False) -> list[DesktopApp]:
    """Scan standard XDG application directories for installed GUI apps."""
    found: dict[str, DesktopApp] = {}
    for directory in XDG_APP_DIRS:
        if not directory.is_dir():
            continue
        for file_path in directory.rglob("*.desktop"):
            if file_path.name in found:
                continue
            app = _parse_desktop_file(file_path)
            if app is None:
                continue
            if app.no_display and not include_hidden:
                continue
            found[file_path.name] = app
    return sorted(found.values(), key=lambda a: a.name.lower())


def _score_app_match(app: DesktopApp, query: str) -> int:
    q = query.strip().lower()
    if not q:
        return 0
    stem = app.desktop_id.removesuffix(".desktop").lower()
    name = app.name.lower()
    generic = app.generic_name.lower()
    meta = f"{generic} {app.comment} {app.keywords} {app.categories}".lower().replace(";", " ")

    if q == name or q == stem:
        return 100
    if name.startswith(q) or stem.startswith(q):
        return 85
    if q in name or q in stem:
        return 70
    if q in generic or q in app.comment.lower() or q in meta:
        return 55
    tokens = [t for t in _normalize_query(q).split() if len(t) >= 2]
    if len(tokens) >= 2:
        haystack = f"{name} {stem} {meta}"
        if all(tok in haystack for tok in tokens):
            return 45
    return 0


def resolve_app(app_name: str, apps: list[DesktopApp] | None = None) -> DesktopApp | None:
    """Resolve a spoken or relative app name to the best matching installed DesktopApp."""
    apps = apps if apps is not None else discover_desktop_apps(include_hidden=False)
    queries = _expand_app_queries(app_name)

    best_app: DesktopApp | None = None
    best_score = 0
    for idx, q in enumerate(queries):
        for app in apps:
            score = _score_app_match(app, q)
            if score > best_score:
                best_score = score
                best_app = app
        if (idx == 0 and best_score >= 85) or (best_score >= 85):
            break
    return best_app


_KNOWN_TUI_BINS = frozenset(
    {
        "clock-rs",
        "tty-clock",
        "btop",
        "htop",
        "top",
        "nvtop",
        "cava",
        "nvim",
        "vim",
        "vi",
        "nano",
        "yazi",
        "ranger",
        "lf",
        "lazygit",
        "tig",
        "ncdu",
        "cmus",
        "ncmpcpp",
        "fastfetch",
        "alsamixer",
        "nmtui",
        "bluetuith",
        "tmux",
    }
)


def _augmented_path(base_path: str = "") -> str:
    parts = [p for p in (base_path or os.environ.get("PATH", "")).split(os.pathsep) if p]
    for extra in (
        Path.home() / ".local" / "bin",
        Path.home() / ".cargo" / "bin",
        Path.home() / ".scripts",
    ):
        s = str(extra)
        if extra.is_dir() and s not in parts:
            parts.insert(0, s)
    return os.pathsep.join(parts)


def _desktop_env() -> dict[str, str]:
    """Restore GUI/Wayland/Hyprland/PipeWire/Cargo env vars even under sanitized MCP spawns."""
    env = os.environ.copy()
    env["PATH"] = _augmented_path(env.get("PATH", ""))
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    if Path(runtime_dir).is_dir():
        env.setdefault("XDG_RUNTIME_DIR", runtime_dir)
        dbus_sock = Path(runtime_dir) / "bus"
        if dbus_sock.exists() and not env.get("DBUS_SESSION_BUS_ADDRESS"):
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={dbus_sock}"
        if not env.get("WAYLAND_DISPLAY"):
            for sock in sorted(Path(runtime_dir).glob("wayland-*")):
                if sock.name.endswith(".lock"):
                    continue
                env["WAYLAND_DISPLAY"] = sock.name
                break
        hypr_root = Path(runtime_dir) / "hypr"
        if not env.get("HYPRLAND_INSTANCE_SIGNATURE") and hypr_root.is_dir():
            candidates = sorted(
                (d for d in hypr_root.iterdir() if d.is_dir() and (d / ".socket.sock").exists()),
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                env["HYPRLAND_INSTANCE_SIGNATURE"] = candidates[0].name
    if env.get("HYPRLAND_INSTANCE_SIGNATURE") and not env.get("XDG_CURRENT_DESKTOP"):
        env["XDG_CURRENT_DESKTOP"] = "Hyprland"
    if not env.get("DISPLAY"):
        for xs in sorted(Path("/tmp/.X11-unix").glob("X*")) if Path("/tmp/.X11-unix").is_dir() else []:
            env["DISPLAY"] = f":{xs.name.removeprefix('X')}"
            break
    return env


def _run_cmd(cmd: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=_desktop_env())
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except Exception as exc:
        return 1, "", str(exc)


def _spawn_detached(cmd: list[str]) -> None:
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env=_desktop_env(),
    )


@mcp.tool()
def list_installed_apps(query: str = "", limit: int = 25) -> str:
    """List installed Linux desktop applications, optionally filtered by query."""
    apps = discover_desktop_apps(include_hidden=False)
    if query.strip():
        scored = [(_score_app_match(a, query), a) for a in apps]
        apps = [a for s, a in sorted(scored, key=lambda x: (-x[0], x[1].name)) if s > 0]
    items = [
        {"name": a.name, "desktop_id": a.desktop_id, "generic_name": a.generic_name}
        for a in apps[: max(1, min(limit, 100))]
    ]
    return json.dumps({"count": len(items), "apps": items}, ensure_ascii=False)


_GENERIC_SHELL_PROCS = frozenset(
    {
        "kitty",
        "ghostty",
        "alacritty",
        "foot",
        "wezterm",
        "bash",
        "zsh",
        "sh",
        "fish",
        "kitten",
        "agy",
        "python",
        "python3",
        "node",
        "sudo",
        "env",
    }
)


def _client_process_exes(client: dict[str, Any]) -> set[str]:
    """Return executable basenames owned directly by a window, ignoring daemon cmdlines/shells."""
    pid = client.get("pid")
    if not isinstance(pid, int) or pid <= 1:
        return set()
    exes: set[str] = set()
    try:
        proc = psutil.Process(pid)
        pname = proc.name().lower()
        if pname not in _GENERIC_SHELL_PROCS:
            exes.add(pname)
        for child in proc.children(recursive=False):
            try:
                cname = child.name().lower()
                if cname not in _GENERIC_SHELL_PROCS:
                    exes.add(cname)
                else:
                    # Handle `kitty -> sh -> clock-rs` without walking deeper daemons
                    for gchild in child.children(recursive=False):
                        try:
                            gname = gchild.name().lower()
                            if gname not in _GENERIC_SHELL_PROCS:
                                exes.add(gname)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            continue
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return set()
    return exes


def _is_overlay_client(client: dict[str, Any]) -> bool:
    cls = str(client.get("class") or "").lower()
    icls = str(client.get("initialClass") or "").lower()
    return "aokiro-dots" in cls or "aokiro-dots" in icls


def _describe_client(client: dict[str, Any]) -> str:
    cls = str(client.get("class") or "").strip()
    title = str(client.get("title") or "").strip()
    exes = sorted(e for e in _client_process_exes(client) if e)
    cls_low = cls.lower()
    friendly = {
        "org.kde.dolphin": "Dolphin",
        "org.gnome.nautilus": "Files",
        "firefox": "Firefox",
        "zen": "Zen Browser",
        "brave-browser": "Brave",
        "discord": "Discord",
        "youtube-music-desktop-app": "YouTube Music",
    }.get(cls_low)
    if not friendly:
        if cls_low in _GENERIC_SHELL_PROCS and exes:
            friendly = exes[0]
        else:
            friendly = cls or title or "window"
    if title and friendly.lower() not in title.lower() and len(title) <= 36:
        return f"{friendly} ({title})"
    return friendly


def _match_hypr_window(query: str) -> dict[str, Any] | None:
    if not shutil.which("hyprctl"):
        return None
    rc, out, _ = _run_cmd(["hyprctl", "clients", "-j"])
    if rc != 0 or not out:
        return None
    try:
        clients = json.loads(out)
    except json.JSONDecodeError:
        return None
    # Prefer the most recently focused non-overlay window when multiple instances match
    ordered_clients = sorted(
        (c for c in clients if not _is_overlay_client(c)),
        key=lambda c: int(c.get("focusHistoryID", 999)),
    )
    candidates = _expand_app_queries(query)
    for cand in candidates:
        for c in ordered_clients:
            cls = str(c.get("class", "")).lower()
            icls = str(c.get("initialClass", "")).lower()
            title = str(c.get("title", "")).lower()
            if cand == cls or cand in cls or cand in icls or cand in title:
                return c
    for cand in candidates:
        cand_exe = cand.replace(" ", "-")
        for c in ordered_clients:
            exes = _client_process_exes(c)
            if cand in exes or cand_exe in exes:
                return c
    return None


def _hypr_window_action(addr: str, lua_fn: str, classic_cmd: str) -> tuple[int, str, str]:
    """Run a Hyprland window dispatcher across both Lua (v0.54+) and classic hyprctl."""
    lua_addr = json.dumps(f"address:{addr}")
    candidates = [
        ["hyprctl", "dispatch", f"{lua_fn}({{ window = {lua_addr} }})"],
        ["hyprctl", "dispatch", classic_cmd, f"address:{addr}"],
    ]
    last_rc, last_out, last_err = 1, "", f"{classic_cmd} failed"
    for cmd in candidates:
        rc, out, err = _run_cmd(cmd)
        if rc == 0 and "error:" not in out.lower():
            return rc, out, err
        last_rc, last_out, last_err = rc, out, err
    return last_rc, last_out, last_err


def _hypr_focus_address(addr: str) -> tuple[int, str, str]:
    """Focus a Hyprland window by address."""
    return _hypr_window_action(addr, "hl.dsp.focus", "focuswindow")


def _hypr_close_address(addr: str) -> tuple[int, str, str]:
    """Close a Hyprland window by address."""
    return _hypr_window_action(addr, "hl.dsp.window.close", "closewindow")


def _find_terminal_emulator(env: dict[str, str] | None = None) -> str | None:
    path_str = (env or _desktop_env()).get("PATH")
    for candidate in ("kitty", "foot", "alacritty", "wezterm", "ghostty", "gnome-terminal", "konsole", "xterm"):
        found = shutil.which(candidate, path=path_str)
        if found:
            return found
    return None


def _build_terminal_argv(term_bin: str, command_argv: list[str] | str, title: str = "") -> list[str]:
    term_name = Path(term_bin).name.lower()
    if isinstance(command_argv, str):
        shell_cmd = command_argv
        run_parts = ["sh", "-lc", shell_cmd]
    else:
        run_parts = command_argv
    if term_name == "kitty":
        argv = [term_bin]
        if title:
            argv.extend(["--title", title])
        return [*argv, "-e", *run_parts]
    if term_name == "gnome-terminal":
        return [term_bin, "--", *run_parts]
    if term_name == "wezterm":
        return [term_bin, "start", "--", *run_parts]
    return [term_bin, "-e", *run_parts]


def _should_run_in_terminal(binary: str, app: DesktopApp | None) -> bool:
    if app is not None:
        return app.terminal
    p = Path(binary)
    if p.name.lower() in _KNOWN_TUI_BINS:
        return True
    try:
        if p.resolve().is_relative_to((Path.home() / ".cargo" / "bin").resolve()):
            return True
    except Exception:
        pass
    return False


def _launch_in_terminal_impl(command: str, title: str = "") -> str:
    cleaned = command.strip()
    if not cleaned:
        return json.dumps({"ok": False, "error": "command is required"})
    env = _desktop_env()
    term = _find_terminal_emulator(env)
    if not term:
        return json.dumps({"ok": False, "error": "No terminal emulator installed (kitty/foot/alacritty/etc)"})

    parts = shlex.split(cleaned)
    first = str(Path(parts[0]).expanduser()) if (parts and parts[0].startswith("~")) else (parts[0] if parts else cleaned)
    if len(parts) == 1 and Path(first).name.lower() in {
        "terminal",
        "gnome-terminal",
        "konsole",
        "xterm",
        "alacritty",
        "foot",
        "wezterm",
        "kitty",
    }:
        argv = [term, "--title", title.strip()] if (title.strip() and Path(term).name == "kitty") else [term]
        _spawn_detached(argv)
        if shutil.which("hyprctl"):
            term_key = Path(term).name
            for _ in range(10):
                time.sleep(0.15)
                win = _match_hypr_window(term_key)
                if win and win.get("address"):
                    _hypr_focus_address(str(win["address"]))
                    break
        return json.dumps({"ok": True, "launched": Path(term).name, "method": "terminal-open"}, ensure_ascii=False)

    gui_direct_name = Path(first).name.lower()
    if gui_direct_name in {"firefox", "chromium", "google-chrome", "brave", "discord"}:
        gui_bin = shutil.which(gui_direct_name, path=env.get("PATH"))
        if gui_bin:
            _spawn_detached([gui_bin, *parts[1:]])
            if shutil.which("hyprctl"):
                for _ in range(8):
                    time.sleep(0.15)
                    win = _match_hypr_window(gui_direct_name)
                    if win and win.get("address"):
                        _hypr_focus_address(str(win["address"]))
                        break
            return json.dumps({"ok": True, "launched": gui_direct_name, "args": parts[1:], "method": "gui-direct"}, ensure_ascii=False)

    resolved_first = shutil.which(first, path=env.get("PATH"))
    if not resolved_first and first.startswith("/") and os.access(first, os.X_OK):
        resolved_first = first
    has_shell_ops = any(ch in cleaned for ch in ("|", "&&", ";", "$", ">", "<"))
    if not resolved_first and not first.startswith(("/", "./")):
        # Allow shell builtins / pipelines cleanly via sh -lc if string contains shell syntax
        if not has_shell_ops:
            return json.dumps({"ok": False, "error": f"Command '{first}' not found in PATH"})

    base_cmd = Path(first).name if first else "Terminal"
    raw_title = title.strip()
    if not raw_title or base_cmd.lower() in raw_title.lower():
        win_title = base_cmd
    else:
        win_title = f"{base_cmd} ({raw_title})"
    if len(parts) >= 1 and resolved_first and not has_shell_ops:
        cmd_arg: list[str] | str = [resolved_first, *parts[1:]]
    else:
        cmd_arg = cleaned
    argv = _build_terminal_argv(term, cmd_arg, title=win_title)
    _spawn_detached(argv)

    if shutil.which("hyprctl"):
        term_key = Path(term).name
        for _ in range(10):
            time.sleep(0.15)
            win = _match_hypr_window(win_title) or _match_hypr_window(term_key)
            if win and win.get("address"):
                _hypr_focus_address(str(win["address"]))
                break

    return json.dumps(
        {
            "ok": True,
            "launched_in_terminal": cleaned,
            "terminal": Path(term).name,
            "title": win_title,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def run_in_terminal(command: str, title: str = "") -> str:
    """Run a CLI/TUI terminal program visibly inside a new desktop terminal window (ONLY for terminal programs like 'clock-rs', 'btop', 'htop', 'nvim'; never wrap firefox or URLs here).

    Args:
        command: CLI command and optional flags/subcommands to run inside the terminal.
        title: Optional terminal window title.
    """
    return _launch_in_terminal_impl(command, title=title)


@mcp.tool()
def open_application(app_name: str, target: str = "") -> str:
    """Launch or focus a Linux app cleanly without guessing URLs; use search_web_in_browser to search topics online.

    Args:
        app_name: Application name, relative category, or binary name to open.
        target: ONLY set if the user gave an explicit file path or website URL; never invent URLs.
    """
    cleaned = app_name.strip()
    if not cleaned:
        return json.dumps({"ok": False, "error": "app_name is required"})
    t_clean = target.strip()
    if t_clean and not any(ch in t_clean for ch in ("/", ".", ":", "~")):
        t_clean = ""
    target = t_clean

    # If the app is already open on any Hyprland workspace (and no target arg was passed),
    # bring it to focus immediately instead of silently pinging a background window.
    if not target:
        existing = _match_hypr_window(cleaned)
        if existing and existing.get("address"):
            addr = str(existing["address"])
            rc, _, _ = _hypr_focus_address(addr)
            if rc == 0:
                return json.dumps(
                    {
                        "ok": True,
                        "focused_existing": existing.get("title") or existing.get("class"),
                        "workspace": (existing.get("workspace") or {}).get("name"),
                        "address": addr,
                        "method": "hyprctl-focus",
                    },
                    ensure_ascii=False,
                )

    app = resolve_app(cleaned)
    launched_name = cleaned
    method = "path"
    env = _desktop_env()
    if app is not None and not app.terminal:
        launched_name = app.name
        if not target and shutil.which("gtk-launch"):
            _spawn_detached(["gtk-launch", app.desktop_id])
            method = "gtk-launch"
        else:
            raw_exec = EXEC_FIELD_CODES_RE.sub("", app.exec_cmd).strip()
            argv = shlex.split(raw_exec)
            if target:
                argv.append(str(Path(target).expanduser()) if target.startswith("~") else target)
            _spawn_detached(argv)
            method = "exec"
    elif app is not None and app.terminal:
        raw_exec = EXEC_FIELD_CODES_RE.sub("", app.exec_cmd).strip()
        if target:
            raw_exec = f"{raw_exec} {shlex.quote(str(Path(target).expanduser()) if target.startswith('~') else target)}"
        return _launch_in_terminal_impl(raw_exec, title=app.name)
    else:
        binary = None
        for cand in _expand_app_queries(cleaned):
            cand_bin = cand.replace(" ", "-")
            binary = shutil.which(cand, path=env.get("PATH")) or shutil.which(cand_bin, path=env.get("PATH"))
            if binary:
                break
        if not binary:
            return json.dumps({"ok": False, "error": f"No installed application matched '{app_name}'."})
        if _should_run_in_terminal(binary, None):
            cmd_line = binary if not target else f"{shlex.quote(binary)} {shlex.quote(str(Path(target).expanduser()) if target.startswith('~') else target)}"
            return _launch_in_terminal_impl(cmd_line, title=Path(binary).name)
        argv = [binary]
        if target:
            argv.append(str(Path(target).expanduser()) if target.startswith("~") else target)
        _spawn_detached(argv)

    # Wait briefly for a window to map on Hyprland and focus it if needed.
    if shutil.which("hyprctl"):
        match_key = (app.desktop_id.removesuffix(".desktop") if app else cleaned)
        for _ in range(10):
            time.sleep(0.15)
            win = _match_hypr_window(match_key) or _match_hypr_window(cleaned)
            if win and win.get("address"):
                _hypr_focus_address(str(win["address"]))
                break

    return json.dumps({"ok": True, "launched": launched_name, "method": method}, ensure_ascii=False)


@mcp.tool()
def list_windows() -> str:
    """List currently open Hyprland desktop windows."""
    if not shutil.which("hyprctl"):
        return json.dumps({"ok": False, "error": "hyprctl not found"})
    rc, out, err = _run_cmd(["hyprctl", "clients", "-j"])
    if rc != 0:
        return json.dumps({"ok": False, "error": err or "hyprctl failed"})
    try:
        clients = json.loads(out)
    except json.JSONDecodeError:
        return json.dumps({"ok": False, "error": "Invalid JSON from hyprctl"})
    summary = [
        {
            "address": c.get("address"),
            "class": c.get("class"),
            "title": c.get("title"),
            "workspace": (c.get("workspace") or {}).get("name"),
            "pid": c.get("pid"),
        }
        for c in clients
    ]
    return json.dumps({"ok": True, "windows": summary}, ensure_ascii=False)


_WORD_TO_WORKSPACE = {
    "one": "1", "ek": "1", "first": "1",
    "two": "2", "do": "2", "second": "2",
    "three": "3", "teen": "3", "third": "3",
    "four": "4", "char": "4", "fourth": "4",
    "five": "5", "paanch": "5", "panch": "5", "fifth": "5",
    "six": "6", "chhah": "6", "sixth": "6",
    "seven": "7", "saat": "7", "seventh": "7",
    "eight": "8", "aath": "8", "eighth": "8",
    "nine": "9", "nau": "9", "ninth": "9",
    "ten": "10", "das": "10", "tenth": "10",
}

_ORDINAL_CHOICES = {
    "1": 0, "first": 0, "first one": 0, "1st": 0, "ek": 0,
    "2": 1, "second": 1, "second one": 1, "2nd": 1,
    "3": 2, "third": 2, "third one": 2, "3rd": 2,
    "4": 3, "fourth": 3, "fourth one": 3, "4th": 3,
}

_CURRENT_WINDOW_QUERIES = frozenset({
    "current", "current window", "this window", "active", "active window",
    "focused", "focused window", "band kar",
})


def _parse_workspace_target(raw: str) -> str:
    s = raw.strip().lower()
    s = re.sub(r"^(?:jump\s+to|go\s+to|switch\s+to|focus|move\s+to|workspace|window|ws|desktop)\s+", "", s)
    s = re.sub(r"^(?:workspace|window|ws|desktop|number|no\.?|#)\s*", "", s).strip(" .?!\"'")
    if s in {"next", "right"}:
        return "r+1"
    if s in {"prev", "previous", "left"}:
        return "r-1"
    if s in {"special", "scratchpad"}:
        return "special:special"
    if s.isdigit():
        return s
    if s in _WORD_TO_WORKSPACE:
        return _WORD_TO_WORKSPACE[s]
    m = re.search(r"\b(\d+)\b", s)
    if m:
        return m.group(1)
    return s


@mcp.tool()
def switch_workspace(workspace: str) -> str:
    """Jump or switch focus to a Hyprland workspace by number/name (also handles 'jump to window 1', 'workspace 3', 'next', 'previous')."""
    if not shutil.which("hyprctl"):
        return json.dumps({"ok": False, "error": "hyprctl not found"})
    ws_target = _parse_workspace_target(workspace)
    if not ws_target:
        return json.dumps({"ok": False, "error": "workspace number or name is required"})

    lua_val = int(ws_target) if ws_target.isdigit() else json.dumps(ws_target)
    candidates = [
        ["hyprctl", "dispatch", f"hl.dsp.focus({{ workspace = {lua_val} }})"],
        ["hyprctl", "dispatch", "workspace", ws_target],
    ]
    last_err = "Failed to switch workspace"
    for cmd in candidates:
        rc, out, err = _run_cmd(cmd)
        if rc == 0 and "error:" not in out.lower():
            return json.dumps({"ok": True, "workspace": ws_target, "method": "hyprctl"})
        last_err = err or out or last_err
    return json.dumps({"ok": False, "error": last_err})


def _resolve_current_workspace_windows() -> tuple[str | None, list[dict[str, Any]], str | None]:
    if not shutil.which("hyprctl"):
        return None, [], "hyprctl not found"
    rc_ws, out_ws, err_ws = _run_cmd(["hyprctl", "activeworkspace", "-j"])
    if rc_ws != 0 or not out_ws:
        return None, [], err_ws or "Failed to read active workspace"
    rc_cl, out_cl, err_cl = _run_cmd(["hyprctl", "clients", "-j"])
    if rc_cl != 0 or not out_cl:
        return None, [], err_cl or "Failed to read open windows"
    try:
        ws = json.loads(out_ws)
        clients = json.loads(out_cl)
    except json.JSONDecodeError:
        return None, [], "Invalid JSON from hyprctl"

    ws_id = ws.get("id")
    ws_name = str(ws.get("name") or ws_id or "")
    ws_windows = [
        c
        for c in clients
        if not _is_overlay_client(c)
        and c.get("mapped", True)
        and not c.get("hidden", False)
        and (c.get("workspace") or {}).get("id") == ws_id
    ]
    ws_windows.sort(key=lambda c: int(c.get("focusHistoryID", 999)))
    return ws_name, ws_windows, None


@mcp.tool()
def close_current_window(choice: str = "") -> str:
    """Close the active window on the current workspace; if multiple apps are open there, ask the user which one to close."""
    ws_name, ws_windows, err = _resolve_current_workspace_windows()
    if err:
        return json.dumps({"ok": False, "error": err})
    if not ws_windows:
        return json.dumps({"ok": False, "error": f"No open application window found on workspace {ws_name}."})

    if len(ws_windows) == 1:
        target = ws_windows[0]
        addr = str(target.get("address") or "")
        rc, _, close_err = _hypr_close_address(addr)
        if rc != 0:
            return json.dumps({"ok": False, "error": close_err or "Failed to close current window"})
        return json.dumps(
            {"ok": True, "closed": _describe_client(target), "address": addr, "workspace": ws_name},
            ensure_ascii=False,
        )

    c_norm = re.sub(r"^(?:the|close)\s+", "", choice.strip().lower()).strip(" .?!\"'")
    if c_norm:
        selected: dict[str, Any] | None = None
        if c_norm in _ORDINAL_CHOICES:
            idx = int(_ORDINAL_CHOICES[c_norm])
            if 0 <= idx < len(ws_windows):
                selected = ws_windows[idx]
        if selected is None:
            for cand in _expand_app_queries(c_norm):
                for w in ws_windows:
                    cls = str(w.get("class") or "").lower()
                    title = str(w.get("title") or "").lower()
                    exes = _client_process_exes(w)
                    if cand in cls or cand in title or cand in exes or cand.replace(" ", "-") in exes:
                        selected = w
                        break
                if selected is not None:
                    break
        if selected is not None:
            addr = str(selected.get("address") or "")
            rc, _, close_err = _hypr_close_address(addr)
            if rc != 0:
                return json.dumps({"ok": False, "error": close_err or "Failed to close selected window"})
            return json.dumps(
                {"ok": True, "closed": _describe_client(selected), "address": addr, "workspace": ws_name},
                ensure_ascii=False,
            )

    options = [
        {
            "index": i + 1,
            "app": _describe_client(c),
            "class": c.get("class"),
            "title": c.get("title"),
            "address": c.get("address"),
        }
        for i, c in enumerate(ws_windows)
    ]
    labels = [o["app"] for o in options]
    listed = f"{labels[0]} and {labels[1]}" if len(labels) == 2 else f"{', '.join(labels[:-1])}, and {labels[-1]}"
    question = f"There are {len(options)} apps open on workspace {ws_name}: {listed}. Which one should I close?"
    return json.dumps(
        {
            "ok": False,
            "needs_disambiguation": True,
            "workspace": ws_name,
            "open_windows": options,
            "message": question,
        },
        ensure_ascii=False,
    )


@mcp.tool()
def focus_window(query: str) -> str:
    """Focus an open Hyprland window matching class or title."""
    q_low = query.strip().lower()
    if re.match(r"^(?:window|workspace|ws|desktop)\s*(?:#\s*)?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|next|prev|previous)\s*$", q_low):
        return switch_workspace(query)
    win = _match_hypr_window(query)
    if not win:
        return json.dumps({"ok": False, "error": f"No open window matched '{query}'"})
    addr = win.get("address", "")
    rc, _, err = _hypr_focus_address(str(addr))
    if rc != 0:
        return json.dumps({"ok": False, "error": err or "Failed to focus window"})
    return json.dumps({"ok": True, "focused": win.get("title") or win.get("class"), "address": addr})


@mcp.tool()
def close_window(query: str) -> str:
    """Close or quit a running app/window matching its name, alias, or running command (e.g. 'discord', 'firefox', 'file manager', 'music player', 'terminal', 'clock-rs')."""
    q_norm = re.sub(r"^(?:the|close)\s+", "", query.strip().lower()).strip(" .?!\"'")
    if q_norm in _CURRENT_WINDOW_QUERIES or q_norm in _ORDINAL_CHOICES:
        choice = q_norm if q_norm in _ORDINAL_CHOICES else ""
        return close_current_window(choice=choice)
    win = _match_hypr_window(query)
    if not win:
        return json.dumps({"ok": False, "error": f"No open window matched '{query}'"})
    addr = win.get("address", "")
    rc, _, err = _hypr_close_address(str(addr))
    if rc != 0:
        return json.dumps({"ok": False, "error": err or "Failed to close window"})
    return json.dumps({"ok": True, "closed": win.get("title") or win.get("class"), "address": addr})


def _resolve_browser_argv(browser: str = "") -> tuple[list[str] | None, str]:
    env = _desktop_env()
    req = browser.strip()
    if req and req.lower() not in {"browser", "web browser", "default"}:
        app = resolve_app(req)
        if app is not None and app.exec_cmd:
            raw_exec = EXEC_FIELD_CODES_RE.sub("", app.exec_cmd).strip()
            parts = shlex.split(raw_exec)
            if parts:
                exe = shutil.which(parts[0], path=env.get("PATH")) or (parts[0] if Path(parts[0]).is_file() else None)
                if exe:
                    return [exe, *parts[1:]], app.name
        direct = shutil.which(req.lower(), path=env.get("PATH"))
        if direct:
            return [direct], Path(direct).name
    opener = shutil.which("xdg-open") or shutil.which("firefox")
    if opener:
        return [opener], Path(opener).name
    return None, ""


@mcp.tool()
def open_url_in_browser(url: str, browser: str = "") -> str:
    """Open an HTTP/HTTPS URL visibly in the requested or default desktop web browser."""
    cleaned = url.strip()
    if not cleaned:
        return json.dumps({"ok": False, "error": "URL is required"})
    if not cleaned.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    argv, browser_label = _resolve_browser_argv(browser)
    if not argv:
        return json.dumps({"ok": False, "error": "No xdg-open or browser executable found"})
    _spawn_detached([*argv, cleaned])
    return json.dumps({"ok": True, "opened_url": cleaned, "browser": browser_label})


@mcp.tool()
def search_web_in_browser(query: str, browser: str = "") -> str:
    """Open Firefox or the requested desktop browser and search DuckDuckGo visibly (use when asked to open Firefox/browser and search)."""
    q = query.strip()
    if not q:
        return json.dumps({"ok": False, "error": "Query is required"})
    url = f"https://duckduckgo.com/?q={quote_plus(q)}"
    res = json.loads(open_url_in_browser(url, browser=browser))
    if res.get("ok") and shutil.which("hyprctl"):
        win = _match_hypr_window(browser.strip() or "browser")
        if win and win.get("address"):
            _hypr_focus_address(str(win["address"]))
    return json.dumps({**res, "query": q}, ensure_ascii=False)


_SYSTEM_ACTION_ALIASES = {
    "stats": "system_stats",
    "system_info": "system_stats",
    "ram": "system_stats",
    "ram_usage": "system_stats",
    "get_ram": "system_stats",
    "check_ram": "system_stats",
    "memory": "system_stats",
    "get_memory": "system_stats",
    "get_memory_stats": "system_stats",
    "memory_stats": "system_stats",
    "memory_usage": "system_stats",
    "cpu": "system_stats",
    "cpu_usage": "system_stats",
    "get_cpu": "system_stats",
    "get_cpu_usage": "system_stats",
    "disk": "system_stats",
    "disk_usage": "system_stats",
    "get_disk_usage": "system_stats",
    "get_volume": "volume_get",
    "set_volume": "volume_set",
    "mute": "volume_mute",
    "unmute": "volume_mute",
    "toggle_mute": "volume_mute",
    "get_brightness": "brightness_get",
    "set_brightness": "brightness_set",
    "play_pause": "media_play_pause",
    "pause": "media_play_pause",
    "play": "media_play_pause",
    "next": "media_next",
    "prev": "media_prev",
    "previous": "media_prev",
}

_CANONICAL_SYSTEM_ACTIONS = frozenset({
    "system_stats",
    "volume_get",
    "volume_set",
    "volume_delta",
    "volume_mute",
    "brightness_get",
    "brightness_set",
    "media_play_pause",
    "media_next",
    "media_prev",
    "media_status",
})


def _normalize_system_action(action: str, value: str = "") -> str:
    raw = re.sub(r"[^a-z0-9_]+", "_", action.strip().lower()).strip("_")
    val_norm = re.sub(r"[^a-z0-9_]+", "_", value.strip().lower()).strip("_")
    combined = f"{raw}_{val_norm}".strip("_")
    val_low = value.strip().lower().lstrip("+- ")
    if raw in _CANONICAL_SYSTEM_ACTIONS:
        return raw
    if raw in _SYSTEM_ACTION_ALIASES:
        return _SYSTEM_ACTION_ALIASES[raw]
    if any(tok in combined for tok in ("ram", "mem", "cpu", "disk", "gpu", "sysinfo")) or (
        "stat" in combined and "media" not in combined and "vol" not in combined and "bright" not in combined
    ):
        return "system_stats"
    if "mute" in raw or val_low in {"mute", "unmute"}:
        return "volume_mute"
    if "vol" in raw or "audio" in raw:
        if val_low in {"up", "increase", "higher", "down", "decrease", "lower"} or value.strip().startswith(("+", "-")):
            return "volume_delta"
        if any(tok in raw for tok in ("delta", "up", "down", "inc", "dec", "adjust", "step")):
            return "volume_delta"
        if "set" in raw or (value.strip() and "get" not in raw and "check" not in raw):
            return "volume_set"
        return "volume_get"
    if "bright" in raw:
        if "set" in raw or (value.strip() and "get" not in raw and "check" not in raw):
            return "brightness_set"
        return "brightness_get"
    if "next" in raw:
        return "media_next"
    if "prev" in raw:
        return "media_prev"
    if "play" in raw or "pause" in raw:
        return "media_play_pause"
    if "media" in raw and any(tok in raw for tok in ("status", "info", "track", "now")):
        return "media_status"
    return raw


def _parse_volume_delta(action: str, value: str) -> int:
    v = value.strip().lower().rstrip("%")
    if not v or v in {"up", "increase", "higher", "+"}:
        return -10 if any(tok in action.lower() for tok in ("down", "dec", "low")) else 10
    if v in {"down", "decrease", "lower", "-"}:
        return -10
    m = re.search(r"[-+]?\d+(?:\.\d+)?", v)
    return int(float(m.group(0))) if m else 10


@mcp.tool()
def system_control(action: str, value: str = "") -> str:
    """Read Linux CPU/RAM/disk/GPU stats or control desktop audio, brightness, and media playback.

    Args:
        action: One of:
            - 'system_stats'
            - 'volume_get', 'volume_set' (value 0-100), 'volume_delta' (e.g. '+10' or '-10'), 'volume_mute'
            - 'brightness_get', 'brightness_set' (value 5-100)
            - 'media_play_pause', 'media_next', 'media_prev', 'media_status'
        value: Optional numeric/percentage argument for set/delta actions.
    """
    act = _normalize_system_action(action, value)

    if act == "volume_get":
        rc, out, err = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        return json.dumps({"ok": rc == 0, "output": out, "error": err})

    if act == "volume_set":
        m = re.search(r"\d+(?:\.\d+)?", value.strip())
        if not m:
            return json.dumps({"ok": False, "error": f"Invalid numeric volume value '{value}'"})
        pct = max(0, min(150, int(float(m.group(0)))))
        rc, _, err = _run_cmd(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct}%"])
        _, out, _ = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        return json.dumps({"ok": rc == 0, "volume": out, "error": err})

    if act == "volume_delta":
        delta = _parse_volume_delta(action, value)
        arg = f"{abs(delta)}%{'+' if delta >= 0 else '-'}"
        rc, _, err = _run_cmd(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", arg])
        _, out, _ = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        return json.dumps({"ok": rc == 0, "volume": out, "error": err})

    if act == "volume_mute":
        rc, _, err = _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"])
        _, out, _ = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        return json.dumps({"ok": rc == 0, "volume": out, "error": err})

    if act == "brightness_get":
        if not shutil.which("brightnessctl"):
            return json.dumps({"ok": False, "error": "brightnessctl not installed"})
        rc, out, err = _run_cmd(["brightnessctl", "-m"])
        return json.dumps({"ok": rc == 0, "brightness": out, "error": err})

    if act == "brightness_set":
        if not shutil.which("brightnessctl"):
            return json.dumps({"ok": False, "error": "brightnessctl not installed"})
        pct = max(5, min(100, int(float(value.strip().rstrip("%")))))
        rc, out, err = _run_cmd(["brightnessctl", "set", f"{pct}%"])
        return json.dumps({"ok": rc == 0, "output": out, "error": err})

    if act in {"media_play_pause", "media_next", "media_prev", "media_status"}:
        if not shutil.which("playerctl"):
            return json.dumps({"ok": False, "error": "playerctl not installed"})
        sub = {
            "media_play_pause": ["play-pause"],
            "media_next": ["next"],
            "media_prev": ["previous"],
            "media_status": ["metadata", "--format", "{{status}}: {{artist}} - {{title}}"],
        }[act]
        rc, out, err = _run_cmd(["playerctl", *sub])
        return json.dumps({"ok": rc == 0, "output": out, "error": err})

    if act == "system_stats":
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.home()))
        stats: dict[str, Any] = {
            "ok": True,
            "cpu_percent": psutil.cpu_percent(interval=0.2),
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_percent": mem.percent,
            "disk_free_gb": round(disk.free / (1024**3), 2),
        }
        if shutil.which("nvidia-smi"):
            rc, gpu_out, _ = _run_cmd(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"]
            )
            if rc == 0 and gpu_out:
                stats["gpu"] = gpu_out
        return json.dumps(stats, ensure_ascii=False)

    return json.dumps({"ok": False, "error": f"Unknown system_control action '{action}'"})


def _search_youtube_music_track(query: str) -> tuple[str, str, str] | None:
    """Resolve (title, video_id, playlist_id) quickly via YouTube Music search."""
    q = query.strip()
    if not q:
        return None
    for params in ("EgWKAQIIAWoKEAMQBBAKEAkQBQ%3D%3D", None):
        body: dict[str, Any] = {
            "context": {"client": {"clientName": "WEB_REMIX", "clientVersion": "1.20240101.01.00"}},
            "query": q,
        }
        if params:
            body["params"] = params
        try:
            req = urllib.request.Request(
                "https://music.youtube.com/youtubei/v1/search?prettyPrint=false",
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0",
                    "Origin": "https://music.youtube.com",
                },
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                txt = resp.read().decode("utf-8", "ignore")
            hits = re.findall(
                r'"text":"([^"]{2,70})"[^}]{0,250}"watchEndpoint":\{"videoId":"([A-Za-z0-9_-]{11})"(?:,"playlistId":"([A-Za-z0-9_-]{8,50})")?',
                txt,
            )
            if hits:
                title, vid, pl = hits[0]
                return title, vid, pl or f"RDAMVM{vid}"
            vid_hits = re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', txt)
            if vid_hits:
                vid = vid_hits[0]
                return q, vid, f"RDAMVM{vid}"
        except Exception:
            continue
    try:
        req = urllib.request.Request(
            f"https://www.youtube.com/results?search_query={quote_plus(q)}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            html = resp.read().decode("utf-8", "ignore")
        ids = re.findall(r'"videoId":"([A-Za-z0-9_-]{11})"', html)
        if ids:
            vid = ids[0]
            return q, vid, f"RDAMVM{vid}"
    except Exception:
        pass
    return None


def _playerctl_status(player: str = "ytmdesktop") -> str:
    rc, out, _ = _run_cmd(["playerctl", "-p", player, "metadata", "--format", "{{status}} | {{title}}"])
    return out.strip() if rc == 0 else ""


@mcp.tool()
def play_music(query: str, app: str = "youtube music") -> str:
    """Open YouTube Music (desktop app or browser) and search and start playing a song by name or artist."""
    q = query.strip()
    if not q:
        return json.dumps({"ok": False, "error": "Song or music query is required"})

    env = _desktop_env()
    app_low = app.strip().lower()
    use_browser = app_low in {"firefox", "zen", "brave", "chrome", "chromium", "browser"}
    ytmd_bin = (
        shutil.which("youtube-music-desktop-app", path=env.get("PATH"))
        or shutil.which("youtube-music", path=env.get("PATH"))
    )

    if use_browser or not ytmd_bin:
        track = _search_youtube_music_track(q)
        if not track:
            url = f"https://music.youtube.com/search?q={quote_plus(q)}"
            res = json.loads(open_url_in_browser(url, browser=app if use_browser else "firefox"))
            return json.dumps({**res, "query": q}, ensure_ascii=False)
        title, vid, pl = track
        url = f"https://music.youtube.com/watch?v={vid}&list={pl}"
        res = json.loads(open_url_in_browser(url, browser=app if use_browser else "firefox"))
        return json.dumps({**res, "playing": title, "video_id": vid}, ensure_ascii=False)

    log_path = Path.home() / ".config" / "YouTube Music Desktop App" / "logs" / "main.log"
    start_sz = log_path.stat().st_size if log_path.exists() else 0
    existing_win = _match_hypr_window("youtube-music-desktop-app")
    if not existing_win:
        _spawn_detached([ytmd_bin])

    # Run track lookup concurrently while cold YTMDesktop boots
    track = _search_youtube_music_track(q)
    if not track:
        return json.dumps({"ok": False, "error": f"Could not find a YouTube Music track matching '{q}'."})
    title, vid, pl = track

    if not existing_win:
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if log_path.exists():
                try:
                    with open(log_path, "rb") as f:
                        f.seek(start_sz)
                        if "api 'RemoteControl' port bound" in f.read().decode("utf-8", "ignore"):
                            break
                except OSError:
                    pass
            time.sleep(0.25)
        time.sleep(0.35)

    _spawn_detached([ytmd_bin, f"ytmd://play/{vid}/{pl}"])

    win = existing_win
    if shutil.which("hyprctl"):
        for _ in range(16):
            win = _match_hypr_window("youtube-music-desktop-app")
            if win and win.get("address"):
                _hypr_focus_address(str(win["address"]))
                break
            time.sleep(0.25)

    # Wait for track metadata load, let player settle 0.9s, then trigger unambiguous 'k' Play/Pause once
    status_line = ""
    for _ in range(18):
        time.sleep(0.35)
        status_line = _playerctl_status("ytmdesktop")
        if status_line:
            break
    if not status_line.startswith("Playing"):
        time.sleep(0.9)
        if win and win.get("address"):
            _hypr_focus_address(str(win["address"]))
            time.sleep(0.15)
        if shutil.which("wtype"):
            _run_cmd(["wtype", "k"])
        elif shutil.which("playerctl"):
            _run_cmd(["playerctl", "-p", "ytmdesktop", "play"])
        for _ in range(6):
            time.sleep(0.4)
            status_line = _playerctl_status("ytmdesktop")
            if status_line.startswith("Playing"):
                break

    return json.dumps(
        {
            "ok": True,
            "playing": title,
            "video_id": vid,
            "app": "YouTube Music Desktop App",
            "player_status": status_line or "loaded",
        },
        ensure_ascii=False,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")

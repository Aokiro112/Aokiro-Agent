"""Tests for the Linux/Hyprland Desktop MCP server."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mcp"))
import linux_desktop_mcp as mcp_mod  # noqa: E402


def test_resolve_app_matches_alias_and_exact() -> None:
    fake_apps = [
        mcp_mod.DesktopApp("firefox.desktop", "Firefox", "Web Browser", "firefox %u", "Browser", False),
        mcp_mod.DesktopApp("kitty.desktop", "kitty", "Terminal emulator", "kitty", "Terminal", False),
        mcp_mod.DesktopApp("code-oss.desktop", "Code - OSS", "Editor", "code-oss %F", "IDE", False),
    ]
    assert mcp_mod.resolve_app("browser", fake_apps).desktop_id == "firefox.desktop"
    assert mcp_mod.resolve_app("terminal", fake_apps).desktop_id == "kitty.desktop"
    assert mcp_mod.resolve_app("vscode", fake_apps).desktop_id == "code-oss.desktop"


def test_resolve_app_handles_hyphenated_and_relative_terms() -> None:
    fake_apps = [
        mcp_mod.DesktopApp("org.kde.dolphin.desktop", "Dolphin", "File Manager", "dolphin %u", "", False, False, "files;folders", "System;FileManager"),
        mcp_mod.DesktopApp("youtube-music-desktop-app.desktop", "YouTube Music Desktop App", "YouTube Music Desktop App", "youtube-music", "", False, False, "music;songs", "AudioVideo"),
        mcp_mod.DesktopApp("mpv.desktop", "mpv Media Player", "Multimedia player", "mpv", "", False, False, "", "AudioVideo;Video"),
        mcp_mod.DesktopApp("btop.desktop", "btop++", "System Monitor", "btop", "", False, True, "", "System;Monitor"),
        mcp_mod.DesktopApp("code-oss.desktop", "Code - OSS", "Text Editor", "code-oss", "", False, False, "", "Development;IDE"),
    ]
    assert mcp_mod.resolve_app("file-manager", fake_apps).desktop_id == "org.kde.dolphin.desktop"
    assert mcp_mod.resolve_app("music player", fake_apps).desktop_id == "youtube-music-desktop-app.desktop"
    assert mcp_mod.resolve_app("spotify", fake_apps).desktop_id == "youtube-music-desktop-app.desktop"
    assert mcp_mod.resolve_app("video player", fake_apps).desktop_id == "mpv.desktop"
    assert mcp_mod.resolve_app("task manager", fake_apps).desktop_id == "btop.desktop"
    assert mcp_mod.resolve_app("code editor", fake_apps).desktop_id == "code-oss.desktop"


def test_close_window_matches_relative_app_and_child_process(monkeypatch) -> None:
    closed: list[list[str]] = []

    def fake_run(cmd: list[str], timeout: float = 4.0):
        if cmd[:3] == ["hyprctl", "clients", "-j"]:
            return 0, json.dumps([
                {"address": "0x111", "class": "kitty", "title": "agy ~", "pid": 999991, "focusHistoryID": 1},
                {"address": "0x222", "class": "kitty", "title": "Clock", "pid": 999992, "focusHistoryID": 2},
                {"address": "0x333", "class": "org.kde.dolphin", "title": "Home — Dolphin", "pid": 999993, "focusHistoryID": 0},
            ]), ""
        if cmd[:2] == ["hyprctl", "dispatch"] and "close" in cmd[2]:
            closed.append(cmd)
            return 0, "ok", ""
        return 1, "", "unexpected"

    def fake_proc_exes(c: dict) -> set[str]:
        return {"clock-rs"} if c.get("pid") == 999992 else set()

    monkeypatch.setattr(mcp_mod.shutil, "which", lambda bin_name: "/usr/bin/hyprctl" if bin_name == "hyprctl" else None)
    monkeypatch.setattr(mcp_mod, "_run_cmd", fake_run)
    monkeypatch.setattr(mcp_mod, "_client_process_exes", fake_proc_exes)

    res_fm = json.loads(mcp_mod.close_window("file manager"))
    assert res_fm["ok"] is True
    assert res_fm["address"] == "0x333"

    res_clock = json.loads(mcp_mod.close_window("clock-rs"))
    assert res_clock["ok"] is True
    assert res_clock["address"] == "0x222"


def test_open_application_focuses_existing_hyprland_window(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], timeout: float = 4.0):
        calls.append(cmd)
        if cmd[:3] == ["hyprctl", "clients", "-j"]:
            return 0, json.dumps([{"address": "0xabc", "class": "discord", "title": "Discord", "workspace": {"name": "3"}}]), ""
        if cmd[:3] == ["hyprctl", "dispatch", "focuswindow"]:
            return 0, "ok", ""
        return 1, "", "unexpected"

    monkeypatch.setattr(mcp_mod.shutil, "which", lambda bin_name: "/usr/bin/hyprctl" if bin_name == "hyprctl" else None)
    monkeypatch.setattr(mcp_mod, "_run_cmd", fake_run)
    res = json.loads(mcp_mod.open_application("Discord"))
    assert res["ok"] is True
    assert res["method"] == "hyprctl-focus"
    assert res["workspace"] == "3"
    assert ["hyprctl", "dispatch", "focuswindow", "address:0xabc"] in calls


def test_open_application_uses_hyprland_lua_dispatch(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], timeout: float = 4.0):
        calls.append(cmd)
        if cmd[:3] == ["hyprctl", "clients", "-j"]:
            return 0, json.dumps([{"address": "0xdef", "class": "discord", "title": "Discord", "workspace": {"name": "3"}}]), ""
        if cmd[:2] == ["hyprctl", "dispatch"] and "hl.dsp.focus" in cmd[2]:
            return 0, "ok", ""
        return 1, "", "unexpected"

    monkeypatch.setattr(mcp_mod.shutil, "which", lambda bin_name: "/usr/bin/hyprctl" if bin_name == "hyprctl" else None)
    monkeypatch.setattr(mcp_mod, "_run_cmd", fake_run)
    res = json.loads(mcp_mod.open_application("Discord"))
    assert res["ok"] is True
    assert res["method"] == "hyprctl-focus"
    assert any("hl.dsp.focus" in c[2] for c in calls if len(c) > 2)


def test_open_application_launches_tui_binary_in_terminal(monkeypatch) -> None:
    spawned: list[list[str]] = []

    def fake_which(bin_name: str, path: str | None = None):
        if Path(bin_name).name == "kitty":
            return "/usr/bin/kitty"
        if Path(bin_name).name == "clock-rs":
            return "/home/user/.cargo/bin/clock-rs"
        return None

    monkeypatch.setattr(mcp_mod, "_match_hypr_window", lambda _q: None)
    monkeypatch.setattr(mcp_mod, "resolve_app", lambda _q: None)
    monkeypatch.setattr(mcp_mod.shutil, "which", fake_which)
    monkeypatch.setattr(mcp_mod, "_spawn_detached", lambda cmd: spawned.append(cmd))

    res = json.loads(mcp_mod.open_application("clock-rs"))
    assert res["ok"] is True
    assert res["terminal"] == "kitty"
    assert spawned and spawned[0][:4] == ["/usr/bin/kitty", "--title", "clock-rs", "-e"]
    assert spawned[0][4] == "/home/user/.cargo/bin/clock-rs"


def test_run_in_terminal_redirects_gnome_terminal_to_installed_terminal(monkeypatch) -> None:
    spawned: list[list[str]] = []

    def fake_which(bin_name: str, path: str | None = None):
        if Path(bin_name).name == "kitty":
            return "/usr/bin/kitty"
        return None

    monkeypatch.setattr(mcp_mod, "_match_hypr_window", lambda _q: None)
    monkeypatch.setattr(mcp_mod.shutil, "which", fake_which)
    monkeypatch.setattr(mcp_mod, "_spawn_detached", lambda cmd: spawned.append(cmd))

    res = json.loads(mcp_mod.run_in_terminal("gnome-terminal"))
    assert res["ok"] is True
    assert res["launched"] == "kitty"
    assert spawned == [["/usr/bin/kitty"]]


def test_run_in_terminal_spawns_gui_browser_directly_without_kitty(monkeypatch) -> None:
    spawned: list[list[str]] = []

    def fake_which(bin_name: str, path: str | None = None):
        if Path(bin_name).name == "kitty":
            return "/usr/bin/kitty"
        if Path(bin_name).name == "firefox":
            return "/usr/bin/firefox"
        return None

    monkeypatch.setattr(mcp_mod, "_match_hypr_window", lambda _q: None)
    monkeypatch.setattr(mcp_mod.shutil, "which", fake_which)
    monkeypatch.setattr(mcp_mod, "_spawn_detached", lambda cmd: spawned.append(cmd))

    res = json.loads(mcp_mod.run_in_terminal("firefox https://duckduckgo.com/?q=quantum"))
    assert res["ok"] is True
    assert res["method"] == "gui-direct"
    assert spawned == [["/usr/bin/firefox", "https://duckduckgo.com/?q=quantum"]]


def test_mcp_stdio_lists_tools_and_reads_system_stats() -> None:
    server_path = Path(__file__).resolve().parent.parent / "mcp" / "linux_desktop_mcp.py"

    async def run():
        params = StdioServerParameters(command=sys.executable, args=[str(server_path)])
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                names = {t.name for t in tools_res.tools}
                stats_res = await session.call_tool("system_control", {"action": "system_stats"})
                payload = json.loads(stats_res.content[0].text)
                return names, payload

    tool_names, stats = asyncio.run(run())
    assert {
        "list_installed_apps",
        "open_application",
        "run_in_terminal",
        "list_windows",
        "focus_window",
        "close_window",
        "close_current_window",
        "switch_workspace",
        "open_url_in_browser",
        "search_web_in_browser",
        "play_music",
        "system_control",
    }.issubset(tool_names)
    assert stats["ok"] is True
    assert "ram_total_gb" in stats


def test_system_control_normalizes_action_variants() -> None:
    assert mcp_mod._normalize_system_action("get_memory_stats") == "system_stats"
    assert mcp_mod._normalize_system_action("check_ram_usage") == "system_stats"
    assert mcp_mod._normalize_system_action("volume_up") == "volume_delta"
    assert mcp_mod._normalize_system_action("check_volume") == "volume_get"
    assert mcp_mod._normalize_system_action("set_brightness", "60") == "brightness_set"
    res = json.loads(mcp_mod.system_control("get_memory_stats"))
    assert res["ok"] is True
    assert "ram_total_gb" in res
    assert json.loads(mcp_mod.system_control("read", "RAM"))["ok"] is True
    bad = json.loads(mcp_mod.system_control("completely_invalid_action"))
    assert bad["ok"] is False


def test_search_web_in_browser_uses_explicit_firefox_executable(monkeypatch) -> None:
    spawned: list[list[str]] = []

    def fake_which(bin_name: str, path: str | None = None):
        if Path(bin_name).name == "firefox":
            return "/usr/bin/firefox"
        if Path(bin_name).name == "xdg-open":
            return "/usr/bin/xdg-open"
        return None

    monkeypatch.setattr(mcp_mod.shutil, "which", fake_which)
    monkeypatch.setattr(mcp_mod, "_match_hypr_window", lambda _q: None)
    monkeypatch.setattr(mcp_mod, "_spawn_detached", lambda cmd: spawned.append(cmd))

    res = json.loads(mcp_mod.search_web_in_browser("air pollution", browser="firefox"))
    assert res["ok"] is True
    assert spawned == [["/usr/bin/firefox", "https://duckduckgo.com/?q=air+pollution"]]


def test_close_current_window_single_and_disambiguation(monkeypatch) -> None:
    closed_cmds: list[list[str]] = []
    fake_clients: list[dict] = [
        {"address": "0xpill", "class": "aokiro-dots-ui", "title": "Aokiro", "workspace": {"id": 2}, "focusHistoryID": 9, "mapped": True, "hidden": False},
        {"address": "0xwin1", "class": "kitty", "title": "agy ~", "workspace": {"id": 2}, "focusHistoryID": 0, "mapped": True, "hidden": False},
    ]

    def fake_run(cmd: list[str], timeout: float = 4.0):
        if cmd[:3] == ["hyprctl", "activeworkspace", "-j"]:
            return 0, json.dumps({"id": 2, "name": "2"}), ""
        if cmd[:3] == ["hyprctl", "clients", "-j"]:
            return 0, json.dumps(fake_clients), ""
        if cmd[:2] == ["hyprctl", "dispatch"] and "close" in cmd[2]:
            closed_cmds.append(cmd)
            return 0, "ok", ""
        return 1, "", "unexpected"

    monkeypatch.setattr(mcp_mod.shutil, "which", lambda b: "/usr/bin/hyprctl" if b == "hyprctl" else None)
    monkeypatch.setattr(mcp_mod, "_run_cmd", fake_run)
    monkeypatch.setattr(mcp_mod, "_client_process_exes", lambda _c: set())

    # Single user window (+ overlay ignored): closes 0xwin1 right away
    res1 = json.loads(mcp_mod.close_current_window())
    assert res1["ok"] is True
    assert res1["address"] == "0xwin1"
    assert len(closed_cmds) == 1

    # Two windows open on workspace 2: must ask instead of closing blindly
    closed_cmds.clear()
    fake_clients.append(
        {"address": "0xwin2", "class": "org.kde.dolphin", "title": "Home — Dolphin", "workspace": {"id": 2}, "focusHistoryID": 1, "mapped": True, "hidden": False}
    )
    res2 = json.loads(mcp_mod.close_current_window())
    assert res2["ok"] is False
    assert res2["needs_disambiguation"] is True
    assert len(res2["open_windows"]) == 2
    assert "Dolphin" in res2["message"]
    assert closed_cmds == []

    # Disambiguation via ordinal/name via close_window or close_current_window
    res3 = json.loads(mcp_mod.close_window("second one"))
    assert res3["ok"] is True
    assert res3["address"] == "0xwin2"


def test_switch_workspace_parses_window_numbers_and_hinglish(monkeypatch) -> None:
    dispatched: list[list[str]] = []

    def fake_run(cmd: list[str], timeout: float = 4.0):
        dispatched.append(cmd)
        return 0, "ok", ""

    monkeypatch.setattr(mcp_mod.shutil, "which", lambda b: "/usr/bin/hyprctl" if b == "hyprctl" else None)
    monkeypatch.setattr(mcp_mod, "_run_cmd", fake_run)

    assert mcp_mod._parse_workspace_target("window 1") == "1"
    assert mcp_mod._parse_workspace_target("workspace three") == "3"
    assert mcp_mod._parse_workspace_target("ek") == "1"
    assert mcp_mod._parse_workspace_target("next") == "r+1"

    res = json.loads(mcp_mod.focus_window("window 1"))
    assert res["ok"] is True
    assert res["workspace"] == "1"
    assert any("workspace = 1" in c[2] for c in dispatched if len(c) > 2)


def test_play_music_launches_ytmdesktop_and_browser_fallback(monkeypatch) -> None:
    spawned: list[list[str]] = []
    cmds: list[list[str]] = []

    monkeypatch.setattr(
        mcp_mod,
        "_search_youtube_music_track",
        lambda q: ("Billie Jean", "7CTJcHjkq0E", "RDAMVM7CTJcHjkq0E"),
    )
    monkeypatch.setattr(
        mcp_mod.shutil,
        "which",
        lambda b, path=None: f"/usr/bin/{Path(b).name}"
        if Path(b).name in {"youtube-music-desktop-app", "wtype", "playerctl", "hyprctl", "firefox"}
        else None,
    )
    monkeypatch.setattr(
        mcp_mod,
        "_match_hypr_window",
        lambda q: {"address": "0xytm", "class": "youtube-music-desktop-app"} if "youtube" in q else None,
    )
    monkeypatch.setattr(mcp_mod, "_spawn_detached", lambda cmd: spawned.append(cmd))
    monkeypatch.setattr(mcp_mod, "_run_cmd", lambda cmd, timeout=4.0: (cmds.append(cmd) or (0, "ok", "")))
    statuses = iter(["", "Stopped | Billie Jean", "Playing | Billie Jean"])
    monkeypatch.setattr(mcp_mod, "_playerctl_status", lambda player="ytmdesktop": next(statuses, "Playing | Billie Jean"))
    monkeypatch.setattr(mcp_mod.time, "sleep", lambda _s: None)

    res = json.loads(mcp_mod.play_music("Billie Jeans"))
    assert res["ok"] is True
    assert res["playing"] == "Billie Jean"
    assert ["/usr/bin/youtube-music-desktop-app", "ytmd://play/7CTJcHjkq0E/RDAMVM7CTJcHjkq0E"] in spawned
    assert ["wtype", "k"] in cmds

    spawned.clear()
    res_ff = json.loads(mcp_mod.play_music("Billie Jean", app="firefox"))
    assert res_ff["ok"] is True
    assert spawned == [["/usr/bin/firefox", "https://music.youtube.com/watch?v=7CTJcHjkq0E&list=RDAMVM7CTJcHjkq0E"]]


def test_system_control_handles_relative_volume_words(monkeypatch) -> None:
    cmds: list[list[str]] = []
    monkeypatch.setattr(mcp_mod, "_run_cmd", lambda cmd, timeout=4.0: (cmds.append(cmd) or (0, "Volume: 0.50", "")))

    res_up = json.loads(mcp_mod.system_control("volume", "up"))
    assert res_up["ok"] is True
    assert ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "10%+"] in cmds

    cmds.clear()
    res_dn = json.loads(mcp_mod.system_control("volume", "down"))
    assert res_dn["ok"] is True
    assert ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "10%-"] in cmds

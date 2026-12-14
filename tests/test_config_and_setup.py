"""Tests for configuration discovery and privacy-safe QwenPaw workspace setup."""

from __future__ import annotations

import json
from pathlib import Path

from aokiro_voice.config import AokiroSettings, discover_piper_model
from aokiro_voice.qwenpaw_setup import setup_qwenpaw


def test_discover_piper_model_finds_onnx(tmp_path: Path) -> None:
    model = tmp_path / "en_US-lessac-medium.onnx"
    model.write_bytes(b"fake-onnx")
    found = discover_piper_model("en", explicit=str(model))
    assert found == str(model)


def test_setup_qwenpaw_isolated_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("QWENPAW_WORKING_DIR", str(tmp_path))
    monkeypatch.setenv("QWENPAW_SECRET_DIR", str(tmp_path / ".secret"))
    settings = AokiroSettings(
        qwenpaw_working_dir=str(tmp_path),
        ollama_model="qwen2.5-coder:3b",
    )
    result = setup_qwenpaw(settings)

    agent_json = tmp_path / "workspaces" / "default" / "agent.json"
    soul_md = tmp_path / "workspaces" / "default" / "SOUL.md"
    telemetry = tmp_path / ".telemetry_collected"

    assert agent_json.is_file()
    assert soul_md.is_file()
    assert telemetry.is_file()

    t_data = json.loads(telemetry.read_text(encoding="utf-8"))
    assert t_data["opted_out"] is True

    a_data = json.loads(agent_json.read_text(encoding="utf-8"))
    assert a_data["language"] == "en"
    assert a_data["active_model"]["provider_id"] == "ollama"
    assert a_data["active_model"]["model"] == "qwen2.5-coder:3b"
    assert "linux_desktop" in a_data["mcp"]["clients"]
    assert a_data["mcp"]["clients"]["linux_desktop"]["enabled"] is True
    assert result["model"] == "qwen2.5-coder:3b"

    driver_card = tmp_path / "workspaces" / "default" / "drivers" / "mcp" / "linux_desktop.yaml"
    assert driver_card.is_file()
    assert "default_effect: allow" in driver_card.read_text(encoding="utf-8")

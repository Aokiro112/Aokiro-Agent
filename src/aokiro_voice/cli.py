"""CLI entry points for Aokiro Local Qwen Voice Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import shutil
import sys

import uvicorn

from aokiro_voice.bridge_server import BridgeHub, create_bridge_app
from aokiro_voice.config import AokiroSettings, ensure_local_privacy_env
from aokiro_voice.orchestrator import VoiceOrchestrator
from aokiro_voice.qwenpaw_client import QwenPawClient
from aokiro_voice.qwenpaw_setup import setup_qwenpaw


def _cmd_setup() -> int:
    settings = AokiroSettings()
    result = setup_qwenpaw(settings)
    print(json.dumps(result, indent=2))
    return 0


async def _run_voice_bridge(settings: AokiroSettings) -> None:
    hub = BridgeHub()
    app = create_bridge_app(hub, settings=settings)
    orchestrator = VoiceOrchestrator(settings, hub)

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=settings.bridge_host,
            port=settings.bridge_port,
            log_level="warning",
        )
    )
    await asyncio.gather(server.serve(), orchestrator.run())


def _cmd_run() -> int:
    ensure_local_privacy_env()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    settings = AokiroSettings()
    try:
        asyncio.run(_run_voice_bridge(settings))
    except KeyboardInterrupt:
        pass
    return 0


async def _cmd_chat_async() -> int:
    settings = AokiroSettings()
    client = QwenPawClient(
        base_url=settings.qwenpaw_base_url,
        session_id=settings.qwenpaw_session_id,
    )
    print("Aokiro CLI Chat (connected to QwenPaw). Type 'exit' to quit.")
    try:
        while True:
            try:
                user_text = input("\nyou> ").strip()
            except EOFError:
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break
            reply = await client.stream_chat(user_text)
            print(f"\naokiro> {reply}")
    finally:
        await client.close()
    return 0


def _cmd_doctor() -> int:
    settings = AokiroSettings()
    report = {
        "qwenpaw_working_dir": str(settings.resolved_working_dir),
        "qwenpaw_url": settings.qwenpaw_base_url,
        "ollama_host": settings.ollama_host,
        "ollama_model": settings.ollama_model,
        "wake_word": settings.wake_word,
        "piper_en_model": settings.resolved_piper_en_model() or "NOT_FOUND",
        "piper_hi_model": settings.resolved_piper_hi_model() or "NOT_FOUND",
        "binaries": {
            "ollama": shutil.which("ollama"),
            "electron42": shutil.which("electron42"),
            "hyprctl": shutil.which("hyprctl"),
            "wpctl": shutil.which("wpctl"),
            "playerctl": shutil.which("playerctl"),
            "firefox": shutil.which("firefox"),
        },
    }
    try:
        import sounddevice as sd

        report["audio_default_devices"] = str(sd.default.device)
    except Exception as exc:
        report["audio_error"] = str(exc)

    print(json.dumps(report, indent=2))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="aokiro", description="Aokiro local Qwen voice agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Configure QwenPaw + Ollama + MCP + Aokiro persona")
    sub.add_parser("run", help="Run the local wake-word voice bridge + WebSocket server")
    sub.add_parser("chat", help="Interactive text chat against QwenPaw")
    sub.add_parser("doctor", help="Check local models, audio, and Linux binaries")

    args = parser.parse_args()
    if args.command == "setup":
        sys.exit(_cmd_setup())
    elif args.command == "run":
        sys.exit(_cmd_run())
    elif args.command == "chat":
        sys.exit(asyncio.run(_cmd_chat_async()))
    elif args.command == "doctor":
        sys.exit(_cmd_doctor())


if __name__ == "__main__":
    main()

"""FastAPI + WebSocket bridge broadcasting live voice state & 4-band levels to Electron OpenAI Dots UI."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable, Awaitable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from aokiro_voice.config import AokiroSettings
from aokiro_voice.ollama_proxy import create_ollama_proxy_router

logger = logging.getLogger(__name__)


class ChatInputRequest(BaseModel):
    text: str


class BridgeHub:
    """In-memory pub/sub state hub between voice orchestrator and floating Electron dots UI."""

    def __init__(self) -> None:
        self.state: str = "idle"
        self.muted: bool = False
        self.last_transcript: str = ""
        self.last_response: str = ""
        self.active_tool: str = ""
        self.clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

        # Hooks wired by VoiceOrchestrator
        self.on_trigger_listen: Callable[[], Awaitable[None]] | None = None
        self.on_stop_turn: Callable[[], Awaitable[None]] | None = None
        self.on_toggle_mute: Callable[[bool], Awaitable[None]] | None = None
        self.on_text_chat: Callable[[str], Awaitable[str]] | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def broadcast(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        msg = json.dumps(
            {
                "type": event_type,
                "state": self.state,
                "muted": self.muted,
                "payload": payload or {},
            },
            ensure_ascii=False,
        )
        dead: list[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)

    def broadcast_threadsafe(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        if not self._loop or self._loop.is_closed() or not self.clients:
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(event_type, payload), self._loop)

    async def set_state(self, state: str, detail: str = "") -> None:
        self.state = state
        if state in ("idle", "listening"):
            self.active_tool = ""
        await self.broadcast("state", {"state": state, "detail": detail})


def create_bridge_app(hub: BridgeHub, settings: AokiroSettings | None = None) -> FastAPI:
    settings = settings or AokiroSettings()
    app = FastAPI(title="Aokiro Voice Bridge", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(
        create_ollama_proxy_router(
            primary_ollama_url=settings.ollama_q8_host,
            fallback_ollama_url=settings.ollama_host,
            num_ctx=8192,
        )
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "ok": True,
            "state": hub.state,
            "muted": hub.muted,
            "active_tool": hub.active_tool,
        }

    @app.post("/trigger")
    async def trigger_listen() -> dict[str, Any]:
        if hub.on_trigger_listen:
            await hub.on_trigger_listen()
        return {"ok": True, "state": hub.state}

    @app.post("/stop")
    async def stop_turn() -> dict[str, Any]:
        if hub.on_stop_turn:
            await hub.on_stop_turn()
        return {"ok": True, "state": hub.state}

    @app.post("/mute")
    async def toggle_mute() -> dict[str, Any]:
        hub.muted = not hub.muted
        if hub.on_toggle_mute:
            await hub.on_toggle_mute(hub.muted)
        await hub.broadcast("mute", {"muted": hub.muted})
        return {"ok": True, "muted": hub.muted}

    @app.post("/chat")
    async def send_text_chat(req: ChatInputRequest) -> dict[str, Any]:
        text = req.text.strip()
        if not text:
            return {"ok": False, "error": "Empty text"}
        if not hub.on_text_chat:
            return {"ok": False, "error": "Chat handler not ready"}
        reply = await hub.on_text_chat(text)
        return {"ok": True, "response": reply}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        hub.clients.add(websocket)
        await websocket.send_text(
            json.dumps(
                {
                    "type": "snapshot",
                    "state": hub.state,
                    "muted": hub.muted,
                    "payload": {
                        "transcript": hub.last_transcript,
                        "response": hub.last_response,
                        "active_tool": hub.active_tool,
                    },
                },
                ensure_ascii=False,
            )
        )
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    cmd = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                action = cmd.get("action")
                if action == "trigger" and hub.on_trigger_listen:
                    await hub.on_trigger_listen()
                elif action == "stop" and hub.on_stop_turn:
                    await hub.on_stop_turn()
                elif action == "toggle_mute":
                    await toggle_mute()
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(websocket)

    return app

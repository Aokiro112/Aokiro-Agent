"""Tests for QwenPaw SSE parsing, reasoning filtering, MCP tool events, and TTS chunking."""

from __future__ import annotations

import asyncio
import json

import httpx

from fastapi.testclient import TestClient

from aokiro_voice.bridge_server import BridgeHub, create_bridge_app
from aokiro_voice.qwenpaw_client import (
    ChatStreamCallbacks,
    QwenPawClient,
    SentenceStreamChunker,
    clean_text_for_tts,
    parse_qwenpaw_sse_line,
)


def test_clean_text_for_tts() -> None:
    raw = "Here is **bold** `code()` and [a link](https://example.com). ```py\nprint(1)\n```"
    cleaned = clean_text_for_tts(raw)
    assert "**" not in cleaned
    assert "https://example.com" not in cleaned
    assert "bold" in cleaned
    assert "a link" in cleaned
    assert "code snippet" in cleaned


def test_sentence_stream_chunker() -> None:
    chunker = SentenceStreamChunker(min_chars=15)
    assert chunker.feed("Hi! ") == []  # Too short; buffers until next sentence
    out = chunker.feed("I opened Firefox for you. Next ")
    assert out == ["Hi! I opened Firefox for you."]
    assert chunker.flush() == "Next"


def test_parse_qwenpaw_sse_line() -> None:
    assert parse_qwenpaw_sse_line("") is None
    assert parse_qwenpaw_sse_line("data: [DONE]") is None
    ev = parse_qwenpaw_sse_line('data: {"object": "content", "type": "text", "text": "hi"}')
    assert ev == {"object": "content", "type": "text", "text": "hi"}


def test_qwenpaw_client_filters_reasoning_and_tracks_mcp_tools() -> None:
    events = [
        {"object": "message", "id": "m_reason", "type": "reasoning", "status": "in_progress"},
        {"object": "content", "msg_id": "m_reason", "type": "text", "text": "secret thought", "delta": True},
        {
            "object": "message",
            "id": "m_tool",
            "type": "mcp_tool_call",
            "status": "completed",
            "content": [{"type": "data", "data": {"call_id": "c1", "name": "open_application"}}],
        },
        {
            "object": "message",
            "id": "m_tool_out",
            "type": "mcp_tool_call_output",
            "status": "completed",
            "content": [{"type": "data", "data": {"call_id": "c1", "name": "open_application", "output": "ok"}}],
        },
        {"object": "content", "msg_id": "m_ans", "type": "text", "text": "Opened ", "delta": True},
        {"object": "content", "msg_id": "m_ans", "type": "text", "text": "Firefox.", "delta": True},
        {"object": "content", "msg_id": "m_ans", "type": "text", "text": "Opened Firefox.", "delta": False},
        {"object": "response", "status": "completed", "output": []},
    ]
    sse_body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/console/chat"
        return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

    async def run() -> tuple[str, list[str], list[str]]:
        client = QwenPawClient(base_url="http://127.0.0.1:8088")
        await client._client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

        deltas: list[str] = []
        started: list[str] = []
        finished: list[str] = []

        async def on_delta(d: str) -> None:
            deltas.append(d)

        async def on_start(name: str, _data: dict) -> None:
            started.append(name)

        async def on_finish(name: str) -> None:
            finished.append(name)

        reply = await client.stream_chat(
            "Open Firefox",
            ChatStreamCallbacks(
                on_text_delta=on_delta,
                on_tool_start=on_start,
                on_tool_finish=on_finish,
            ),
        )
        await client.close()
        return reply, started, finished

    reply, started, finished = asyncio.run(run())
    assert reply == "Opened Firefox."
    assert started == ["open_application"]
    assert finished == ["open_application"]


def test_bridge_server_endpoints_and_websocket() -> None:
    hub = BridgeHub()
    triggered = []
    stopped = []

    async def on_trigger() -> None:
        triggered.append(True)
        await hub.set_state("listening")

    async def on_stop() -> None:
        stopped.append(True)
        await hub.set_state("idle")

    async def on_chat(text: str) -> str:
        return f"echo:{text}"

    hub.on_trigger_listen = on_trigger
    hub.on_stop_turn = on_stop
    hub.on_text_chat = on_chat

    app = create_bridge_app(hub)
    with TestClient(app) as client:
        assert client.get("/health").json()["state"] == "idle"
        assert client.post("/trigger").json()["state"] == "listening"
        assert triggered == [True]
        assert client.post("/mute").json()["muted"] is True
        assert client.post("/stop").json()["state"] == "idle"
        assert stopped == [True]
        assert client.post("/chat", json={"text": "hi"}).json()["response"] == "echo:hi"

        with client.websocket_connect("/ws") as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"


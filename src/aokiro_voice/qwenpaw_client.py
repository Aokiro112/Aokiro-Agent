"""Async SSE client for QwenPaw's /api/console/chat & /api/console/chat/stop."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Awaitable

import httpx


_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_SYMBOL_RE = re.compile(r"(?:^|\s)[#>*_~]+|\*\*|__")
_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?।])\s+|\n+")


def clean_text_for_tts(text: str) -> str:
    """Convert Markdown-heavy LLM output into natural spoken prose for TTS."""
    if not text:
        return ""
    cleaned = _CODE_BLOCK_RE.sub(" I have included the code snippet on screen. ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _MD_SYMBOL_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("|", ", ")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


class SentenceStreamChunker:
    """Incrementally split streamed LLM text tokens into speakable sentences."""

    def __init__(self, min_chars: int = 24) -> None:
        self.min_chars = min_chars
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        out: list[str] = []
        search_from = 0
        while True:
            match = _SENTENCE_BOUNDARY_RE.search(self._buf, search_from)
            if not match:
                break
            candidate = self._buf[: match.start()].strip()
            rest = self._buf[match.end() :]
            has_newline = "\n" in self._buf[match.start() : match.end()]
            if len(candidate) >= self.min_chars or (has_newline and candidate):
                spoken = clean_text_for_tts(candidate)
                if spoken:
                    out.append(spoken)
                self._buf = rest
                search_from = 0
            else:
                # Merge short fragment ("Hi! ") with the following sentence
                search_from = match.end()
        return out

    def flush(self) -> str:
        spoken = clean_text_for_tts(self._buf)
        self._buf = ""
        return spoken


@dataclass
class ChatStreamCallbacks:
    on_text_delta: Callable[[str], Awaitable[None]] | None = None
    on_tool_start: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
    on_tool_finish: Callable[[str], Awaitable[None]] | None = None
    on_error: Callable[[str], Awaitable[None]] | None = None


def parse_qwenpaw_sse_line(line: str) -> dict[str, Any] | None:
    """Parse one `data: ...` SSE line into a JSON dictionary."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None
    raw_json = stripped[5:].strip()
    if not raw_json or raw_json == "[DONE]":
        return None
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


class QwenPawClient:
    """Async HTTP/SSE client communicating with QwenPaw's FastAPI backend."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8088",
        session_id: str = "aokiro-voice",
        user_id: str = "aokiro",
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.session_id = session_id
        self.user_id = user_id
        self.timeout_s = timeout_s
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))

    async def close(self) -> None:
        await self._client.aclose()

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get(f"{self.base_url}/api/version", timeout=2.5)
            return resp.status_code == 200
        except Exception:
            return False

    async def stop_chat(self) -> bool:
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/console/chat/stop",
                params={"chat_id": self.session_id},
                timeout=3.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    async def stream_chat(
        self,
        text: str,
        callbacks: ChatStreamCallbacks | None = None,
    ) -> str:
        """Send a user turn to QwenPaw and stream back the assistant response."""
        payload = {
            "input": [
                {
                    "role": "user",
                    "type": "message",
                    "content": [{"type": "text", "text": text}],
                }
            ],
            "session_id": self.session_id,
            "user_id": self.user_id,
            "channel": "console",
            "stream": True,
        }

        reasoning_msg_ids: set[str] = set()
        streamed_text_msg_ids: set[str] = set()
        full_chunks: list[str] = []

        async with self._client.stream(
            "POST",
            f"{self.base_url}/api/console/chat",
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as response:
            if response.status_code >= 400:
                detail = (await response.aread()).decode("utf-8", errors="replace")
                err = f"QwenPaw HTTP {response.status_code}: {detail[:240]}"
                if callbacks and callbacks.on_error:
                    await callbacks.on_error(err)
                raise RuntimeError(err)

            async for line in response.aiter_lines():
                event = parse_qwenpaw_sse_line(line)
                if not event:
                    continue

                if "error" in event and event.get("object") != "response":
                    msg = str(event["error"])
                    if callbacks and callbacks.on_error:
                        await callbacks.on_error(msg)
                    continue

                obj = event.get("object")
                status = event.get("status")

                if obj == "content":
                    if event.get("type") != "text":
                        continue
                    chunk = str(event.get("text") or "")
                    if not chunk:
                        continue
                    msg_id = event.get("msg_id")
                    is_delta = bool(event.get("delta", False))
                    if is_delta and msg_id:
                        streamed_text_msg_ids.add(str(msg_id))
                    elif msg_id and str(msg_id) in streamed_text_msg_ids:
                        continue
                    if msg_id and str(msg_id) in reasoning_msg_ids:
                        continue
                    full_chunks.append(chunk)
                    if callbacks and callbacks.on_text_delta:
                        await callbacks.on_text_delta(chunk)
                    continue

                if obj == "message":
                    msg_type = str(event.get("type") or "")
                    msg_id = str(event.get("id") or "")
                    if msg_type == "reasoning":
                        if msg_id:
                            reasoning_msg_ids.add(msg_id)
                        continue

                    if msg_type in {"plugin_call", "function_call", "mcp_tool_call"} and status == "completed":
                        for item in event.get("content") or []:
                            data = item.get("data") if isinstance(item, dict) else None
                            if isinstance(data, dict):
                                tool_name = str(data.get("name") or "tool")
                                if callbacks and callbacks.on_tool_start:
                                    await callbacks.on_tool_start(tool_name, data)
                        continue

                    if msg_type in {"plugin_call_output", "function_call_output", "mcp_tool_call_output"} and status == "completed":
                        for item in event.get("content") or []:
                            data = item.get("data") if isinstance(item, dict) else None
                            if isinstance(data, dict):
                                tool_name = str(data.get("name") or "tool")
                                if callbacks and callbacks.on_tool_finish:
                                    await callbacks.on_tool_finish(tool_name)
                        continue

                    if (
                        msg_type == "message"
                        and status == "completed"
                        and event.get("role") == "assistant"
                        and msg_id not in streamed_text_msg_ids
                        and msg_id not in reasoning_msg_ids
                    ):
                        for item in event.get("content") or []:
                            if isinstance(item, dict) and item.get("type") == "text":
                                chunk = str(item.get("text") or "")
                                if chunk:
                                    full_chunks.append(chunk)
                                    if callbacks and callbacks.on_text_delta:
                                        await callbacks.on_text_delta(chunk)
                        continue

                if obj == "response":
                    if status == "failed":
                        err_info = event.get("error") or {}
                        err_msg = (
                            err_info.get("message")
                            if isinstance(err_info, dict)
                            else str(err_info)
                        ) or "Agent response failed"
                        if callbacks and callbacks.on_error:
                            await callbacks.on_error(err_msg)
                        raise RuntimeError(err_msg)
                    if status == "completed" and not full_chunks:
                        for msg in event.get("output") or []:
                            if not isinstance(msg, dict):
                                continue
                            if msg.get("role") != "assistant" or msg.get("type") != "message":
                                continue
                            for item in msg.get("content") or []:
                                if isinstance(item, dict) and item.get("type") == "text":
                                    chunk = str(item.get("text") or "")
                                    if chunk:
                                        full_chunks.append(chunk)
                                        if callbacks and callbacks.on_text_delta:
                                            await callbacks.on_text_delta(chunk)

        return "".join(full_chunks).strip()

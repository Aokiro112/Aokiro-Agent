"""Fast OpenAI-compatible Ollama proxy that fixes qwen2.5-coder:3b tool calling & prompt latency.

Why this exists:
1. Ollama's Go template for `qwen2.5-coder:3b` corrupts output (`nil>"`, broken keys) when
   the `tools=` parameter is sent natively.
2. QwenPaw injects ~7k-12k tokens of verbose skill guides (like the 10.5 KB browser skill)
   and boilerplate tool schemas on every request, slowing 4 GB VRAM GPUs dramatically.

This proxy compiles QwenPaw's tools into a compact (~900 token) prompt, trims oversized
built-in skill manuals while preserving SOUL.md and ReMe memory, streams Ollama `/api/chat`
without `tools=`, and translates JSON/tag tool calls back into standard OpenAI `tool_calls`
SSE chunks for QwenPaw's official ReAct + MCP loop.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger(__name__)

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_SKILL_SECTION_RE = re.compile(
    r"^#+\s*browser[^\n]*\n[\s\S]*?(?=\n#\s|\Z)",
    re.IGNORECASE | re.MULTILINE,
)


def _compact_tool_description(raw: Any) -> str:
    """Keep concise 1-sentence tool summary plus any enumerated action names."""
    text = str(raw or "").strip()
    if not text:
        return ""
    flat = " ".join(text.replace("``", "`").split())
    actions = re.findall(r"'([a-z][a-z0-9_]{2,24})'", flat)
    summary = re.split(r"\s+(?:Args|Parameters|IMPORTANT):", flat, maxsplit=1)[0].strip()
    if len(summary) > 120:
        first_sentence = summary.split(". ", 1)[0].strip()
        summary = (first_sentence + ".") if 12 <= len(first_sentence) <= 120 else (summary[:117] + "...")
    if actions and len(actions) <= 15:
        unique_actions = list(dict.fromkeys(actions))
        act_str = " [" + ", ".join(unique_actions) + "]"
        if len(summary) + len(act_str) <= 230:
            summary += act_str
    return summary


_RETRIEVAL_BLOCK_RE = re.compile(
    r"Your conversations are durably recorded[\s\S]*?(?=\n###\s*Memory|\n#\s|\Z)",
    re.IGNORECASE,
)


def _compact_parameters(parameters: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(parameters, dict):
        return {"type": "object", "properties": {}}
    props = parameters.get("properties")
    compact_props: dict[str, Any] = {}
    if isinstance(props, dict):
        for pname, pspec in list(props.items())[:6]:
            if not isinstance(pspec, dict):
                compact_props[pname] = {"type": "string"}
                continue
            ptype = pspec.get("type", "string")
            if isinstance(ptype, list):
                non_null = [str(x) for x in ptype if x != "null"]
                ptype = non_null[0] if len(non_null) == 1 else (non_null or "string")
            entry: dict[str, Any] = {"type": ptype}
            enum_vals = pspec.get("enum")
            if isinstance(enum_vals, list) and enum_vals and len(enum_vals) <= 12:
                entry["enum"] = enum_vals
            compact_props[pname] = entry
    out: dict[str, Any] = {"type": "object", "properties": compact_props}
    req = parameters.get("required")
    if isinstance(req, list) and req:
        out["required"] = [str(r) for r in req if r in compact_props]
    return out


_OMITTED_PROMPT_TOOLS = frozenset({"Skill", "recall_history"})
_FILLER_ACTION_RE = re.compile(
    r"^(?:(?:sure,?\s*)?(?:i(?:'ll| will| can)\s+)?)?(?:opening|running|launching|closing|checking|starting|focusing|searching)\b[^.?!]{0,90}(?:\.\.\.|\.|!)?$",
    re.IGNORECASE,
)


def compile_compact_tools_prompt(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI tool schemas in Qwen2.5's native `<tools>` ChatML format."""
    tool_lines: list[str] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name or name in _OMITTED_PROMPT_TOOLS:
            continue
        raw_desc = _compact_tool_description(fn.get("description"))
        compact_fn = {
            "type": "function",
            "function": {
                "name": name,
                "description": raw_desc,
                "parameters": _compact_parameters(fn.get("parameters")),
            },
        }
        tool_lines.append(json.dumps(compact_fn, ensure_ascii=False, separators=(",", ":")))

    if not tool_lines:
        return ""

    return (
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools>:\n"
        "<tools>\n"
        + "\n".join(tool_lines)
        + "\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> with NO other text. Do not include any backticks or ```json.\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


def _trim_system_prompt(raw: str) -> str:
    """Keep Aokiro SOUL identity, working dir, and profile while stripping huge QwenPaw boilerplate."""
    cleaned = _SKILL_SECTION_RE.sub("", raw)
    cleaned = _RETRIEVAL_BLOCK_RE.sub("", cleaned)

    kept: list[str] = []
    soul_match = re.search(
        r"(?:^#\s*SOUL\.md\s*\n)?(^#\s*Identity[\s\S]*?|#+\s*SOUL\.md\s*\n[\s\S]*?)(?=\n###\s*Directories|\n###\s*Memory|\n#\s*(?:PROFILE\.md|Env|AGENTS\.md)|\n##?#?\s*RETRIEVAL|\Z)",
        cleaned,
        re.MULTILINE | re.IGNORECASE,
    )
    if soul_match:
        soul_text = re.sub(r"^#\s*SOUL\.md\s*", "", soul_match.group(0)).strip()
        if soul_text:
            kept.append(soul_text)

    wd_match = re.search(r"^Working directory:.*$", cleaned, re.MULTILINE)
    if wd_match:
        kept.append(wd_match.group(0).strip())

    profile_match = re.search(
        r"^#\s*PROFILE\.md[^\n]*\n([\s\S]*?)(?=\n###\s|\n#\s|\Z)",
        cleaned,
        re.MULTILINE | re.IGNORECASE,
    )
    if profile_match and profile_match.group(1).strip():
        kept.append(f"# PROFILE\n{profile_match.group(1).strip()[:600]}")

    if kept:
        return "\n\n".join(kept)[:3600].strip()

    if len(cleaned) > 2800:
        return cleaned[-2800:].strip()
    return cleaned.strip()


def _clean_tool_response(raw: str) -> str:
    """Deduplicate MCP responses and summarize disambiguation cleanly for 3B."""
    snippet = raw.strip()
    if snippet.startswith("{"):
        decoder = json.JSONDecoder()
        try:
            first_obj, end_idx = decoder.raw_decode(snippet)
            rest = snippet[end_idx:].lstrip()
            if rest.startswith("{"):
                second_obj, end2 = decoder.raw_decode(rest)
                if (
                    end2 == len(rest)
                    and isinstance(second_obj, dict)
                    and list(second_obj.keys()) == ["result"]
                ):
                    snippet = json.dumps(first_obj, ensure_ascii=False)
            if isinstance(first_obj, dict) and first_obj.get("needs_disambiguation") and first_obj.get("message"):
                return f"ASK_USER: {first_obj['message']}"
        except Exception:
            pass
    if len(snippet) > 3500:
        snippet = snippet[:3500] + "\n...[truncated]"
    return snippet


def _extract_ask_user_question(tool_prompt_text: str) -> str | None:
    m = re.search(r"ASK_USER:\s*(.+?)(?:\n</tool_response>|\n|$)", tool_prompt_text)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return None


def _fallback_text_from_tool_response(tool_prompt_text: str) -> str:
    ask_q = _extract_ask_user_question(tool_prompt_text)
    if ask_q:
        return ask_q
    for obj in _iter_json_dicts(tool_prompt_text):
        if obj.get("playing"):
            return f"Playing {obj['playing']} on {obj.get('app') or 'YouTube Music'}."
        if obj.get("closed"):
            return f"Closed {obj['closed']}."
        if obj.get("launched_in_terminal"):
            return f"Launched {obj.get('title') or obj['launched_in_terminal']} in terminal."
        if obj.get("launched"):
            return f"Opened {obj['launched']}."
        if obj.get("focused_existing"):
            return f"Focused {obj['focused_existing']}."
        if obj.get("workspace"):
            return f"Switched to workspace {obj['workspace']}."
        if obj.get("ram_used_gb") is not None:
            return f"RAM usage is {obj['ram_used_gb']} GB out of {obj.get('ram_total_gb')} GB, {obj.get('ram_percent')}%."
        if obj.get("opened_url"):
            return f"Opened {obj.get('query') or obj['opened_url']} in the browser."
        if obj.get("error"):
            return str(obj["error"])
    return "Done."


_HINGLISH_CLOSE_RE = re.compile(r"\b(?:ko\s+)?band\s+kar(?:o|na|de|do)?\b", re.IGNORECASE)
_HINGLISH_OPEN_RE = re.compile(r"\b(?:ko\s+)?khol(?:o|na|de|do)?\b", re.IGNORECASE)
_HINGLISH_RUN_RE = re.compile(r"\b(?:ko\s+)?chala(?:o|na|de|do)?\b", re.IGNORECASE)
_HINGLISH_GOTO_WS_RE = re.compile(
    r"\b(?:window|workspace)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten|ek|do|teen|char|paanch)\s+(?:pe|par|me|mein)\s+(?:ja+|jaa+|chale?\s+ja+|chalo|shift\s+ho)\b",
    re.IGNORECASE,
)


def normalize_user_command(text: str) -> str:
    """Normalize explicit Roman Hinglish command verbs into unambiguous English for Qwen 3B."""
    raw = text.strip()
    if not raw or raw.lstrip().startswith("<tool_response>"):
        return text
    ws_m = _HINGLISH_GOTO_WS_RE.search(raw)
    if ws_m:
        return f"Switch to workspace {ws_m.group(1)}."
    if _HINGLISH_CLOSE_RE.search(raw):
        cleaned = _HINGLISH_CLOSE_RE.sub("", raw).strip(" .,:;-")
        cleaned = re.sub(r"^(?:is|yeh)\s+window$", "current window", cleaned, flags=re.IGNORECASE)
        return f"Close window: {cleaned}." if cleaned else "Close current window."
    if _HINGLISH_OPEN_RE.search(raw):
        cleaned = _HINGLISH_OPEN_RE.sub("", raw).strip(" .,:;-")
        return f"Open {cleaned}." if cleaned else "Open application."
    if _HINGLISH_RUN_RE.search(raw):
        cleaned = _HINGLISH_RUN_RE.sub("", raw).strip(" .,:;-")
        return f"Run {cleaned}." if cleaned else "Run command."
    return text


def prepare_ollama_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Transform OpenAI chat messages + tools into clean Ollama `/api/chat` messages."""
    tool_block = compile_compact_tools_prompt(tools) if tools else ""
    out: list[dict[str, Any]] = []
    injected_tools = False

    for msg in messages:
        role = str(msg.get("role") or "user")
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            text_parts = [
                str(p.get("text") or "")
                for p in raw_content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            content = "\n".join(t for t in text_parts if t)
        else:
            content = str(raw_content or "")

        if role == "system":
            cleaned = _trim_system_prompt(content)
            if tool_block and not injected_tools:
                cleaned = f"{cleaned}\n\n{tool_block}" if cleaned else tool_block
                injected_tools = True
            out.append({"role": "system", "content": cleaned})
            continue

        if role == "assistant" and msg.get("tool_calls"):
            calls = msg.get("tool_calls") or []
            call_lines = []
            for c in calls:
                fn = c.get("function") if isinstance(c, dict) else None
                if isinstance(fn, dict):
                    args = fn.get("arguments") or "{}"
                    if isinstance(args, str):
                        try:
                            args_obj = json.loads(args)
                        except json.JSONDecodeError:
                            args_obj = {}
                    else:
                        args_obj = args
                    call_lines.append(
                        f"<tool_call>\n{json.dumps({'name': fn.get('name', ''), 'arguments': args_obj}, ensure_ascii=False)}\n</tool_call>"
                    )
            assistant_text = "\n".join(call_lines) or content.strip()
            if assistant_text:
                out.append({"role": "assistant", "content": assistant_text})
            continue

        if role == "assistant" and not content.strip():
            # Never replay empty assistant turns from interrupted/thinking-only history
            continue

        if role == "tool":
            # Convert tool output into Qwen2.5 ChatML tool_response observation;
            # merge adjacent tool results so ChatML never sees multiple consecutive user turns.
            snippet = _clean_tool_response(content)
            block = f"<tool_response>\n{snippet}\n</tool_response>"
            if out and out[-1].get("role") == "user" and str(out[-1].get("content") or "").lstrip().startswith("<tool_response>"):
                out[-1]["content"] = f"{out[-1]['content']}\n{block}"
            else:
                out.append({"role": "user", "content": block})
            continue

        if role == "user":
            out.append({"role": "user", "content": normalize_user_command(content)})
            continue

        out.append({"role": role, "content": content})

    if tool_block and not injected_tools:
        out.insert(0, {"role": "system", "content": tool_block})

    if tool_block and len(out) > 2:
        sys_msg = out[0] if out[0].get("role") == "system" else None
        rest = out[1:] if sys_msg is not None else list(out)
        groups: list[list[dict[str, Any]]] = []
        for item in rest:
            r = item.get("role")
            c = str(item.get("content") or "")
            if r == "user" and not c.lstrip().startswith("<tool_response>"):
                groups.append([item])
            elif groups:
                groups[-1].append(item)
            else:
                groups.append([item])

        if len(groups) > 1:
            current_group = groups[-1]
            clean_prior: list[list[dict[str, Any]]] = []
            for grp in groups[:-1]:
                last_msg = grp[-1]
                last_text = str(last_msg.get("content") or "").strip()
                has_tool_step = any("<tool_call>" in str(m.get("content") or "") for m in grp)
                if not has_tool_step and last_msg.get("role") == "assistant" and _FILLER_ACTION_RE.match(last_text):
                    # Drop unfulfilled fake-action stubs ("Opening...") so they never poison 3B
                    continue
                clean_prior.append(grp)
            kept_groups = [*clean_prior[-1:], current_group]
            out = ([sys_msg] if sys_msg is not None else []) + [m for grp in kept_groups for m in grp]

    return out


def _resolve_tool_name(candidate: str, valid_names: list[str]) -> str | None:
    cand = candidate.strip()
    if not cand:
        return None
    if cand in valid_names:
        return cand
    low = cand.lower()
    for vn in valid_names:
        if vn.lower() == low or vn.lower().endswith(f"__{low}"):
            return vn
    # Common 3B alias repairs
    if "open_app" in low and "linux_desktop__open_application" in valid_names:
        return "linux_desktop__open_application"
    if ("run_in_terminal" in low or "open_in_terminal" in low or "terminal_app" in low) and "linux_desktop__run_in_terminal" in valid_names:
        return "linux_desktop__run_in_terminal"
    if "system" in low and "linux_desktop__system_control" in valid_names:
        return "linux_desktop__system_control"
    if ("shell" in low or "bash" in low or "terminal" in low) and "execute_shell_command" in valid_names:
        return "execute_shell_command"
    return None


def _iter_json_dicts(raw: str) -> list[dict[str, Any]]:
    """Decode one or multiple adjacent JSON objects from a tool-call block."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    n = len(raw)
    while idx < n:
        brace = raw.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(raw, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = max(end_idx, brace + 1)
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


def extract_tool_calls_from_output(
    text: str,
    valid_names: list[str],
) -> list[dict[str, Any]]:
    """Parse `<tool_call>` or raw JSON tool calls emitted by qwen2.5-coder:3b."""
    if not valid_names:
        return []
    stripped = text.strip()
    candidates: list[str] = []

    tag_matches = _TOOL_CALL_TAG_RE.findall(stripped)
    if tag_matches:
        candidates.extend(tag_matches)
    else:
        fence_matches = _CODE_FENCE_RE.findall(stripped)
        if fence_matches:
            candidates.extend(fence_matches)
        elif "{" in stripped and "}" in stripped:
            candidates.append(stripped)

    parsed_calls: list[dict[str, Any]] = []
    for raw in candidates:
        for obj in _iter_json_dicts(raw):
            raw_name = str(obj.get("name") or obj.get("tool") or "").strip()
            resolved = _resolve_tool_name(raw_name, valid_names)
            if not resolved:
                continue
            args = obj.get("arguments")
            if args is None:
                args = obj.get("args")
            if args is None:
                args = {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            parsed_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": resolved,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            )
    return parsed_calls


_FAKE_ACTION_PREFIX_RE = re.compile(
    r"^(?:sure,?\s*(?:i(?:'ll| will| can)|let me)\s+(?:open|run|launch|search|check|close|stop|play|focus|start|help)\b|"
    r"(?:i(?:'ll| will)|let me)\s+(?:open|run|launch|search|check|close|stop|play|focus|start)\b|"
    r"(?:opening|running|launching|focusing|searching|closing|stopping|playing)\s+[a-z0-9_.-]+|"
    r"(?:stop|open|close|run|launch|play|jump|switch)\s+[a-z0-9_.-]+|"
    r"please run the following|band kar\b|you can (?:open|close|run)\b)",
    re.IGNORECASE,
)

_USER_ACTION_HINT_RE = re.compile(
    r"\b(?:open|launch|start|stop|close|quit|kill|exit|play|pause|mute|unmute|search|browse|jump|switch|turn\s+(?:on|off)|check\s+(?:my|current)\s+(?:ram|memory|cpu|disk|volume|brightness)|set\s+(?:volume|brightness)|(?:ram|memory|cpu|disk)\s+(?:usage|stats)|go\s+to\s+(?:window|workspace)|band\s+kar|khol|chala)\b|\brun\s+[a-z0-9_.-]+",
    re.IGNORECASE,
)

_PLAY_MUSIC_RE = re.compile(
    r"^\s*(?:please\s+)?(?:(?:open|launch|start)\s+(?:youtube\s+music|ytm|music(?:\s+player)?)\s+(?:and\s+)?)?(?:play|bajao|chala(?:o)?)\s+(?:the\s+song\s+|song\s+|track\s+)?(.+?)(?:\s+(?:on|in)\s+(?:youtube\s+music|ytm|spotify|music))?[.?!]*$",
    re.IGNORECASE,
)

_NAMED_CLOSE_TARGET_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+)?(?:close|quit|kill|exit|stop|shut\s+down)\b[\s,:-]*(?:the\s+)?(.+?)[.?!]*$",
    re.IGNORECASE,
)

_WORKSPACE_JUMP_RE = re.compile(
    r"\b(?:jump|go|switch|move)\s+(?:to\s+)?(?:window|workspace|ws)\s*(?:#\s*)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten|ek|do|teen|char|paanch|next|prev|previous)\b",
    re.IGNORECASE,
)
_CURRENT_WIN_CLOSE_RE = re.compile(
    r"\b(?:close|quit|kill|exit)\b[^.?!]{0,40}\b(?:current|this|active|focused)\s+window\b",
    re.IGNORECASE,
)

_BROWSER_TOPIC_QUERY_RES = (
    re.compile(
        r"\b(?:open|launch|use)\s+(?:firefox|browser|zen|brave|chrome)\s+(?:and\s+)?(?:tell\s+me\s+about|search(?:\s+for|\s+about)?|look\s+up|find(?:\s+info\s+(?:on|about))?|explain|what\s+is)\s+(.+?)[.?!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:search|google|look\s+up)\s+(?:about\s+|for\s+)?(.+?)(?:\s+(?:in|on)\s+(?:firefox|browser))?[.?!]*$",
        re.IGNORECASE,
    ),
)
_EXPLICIT_URL_OR_DOMAIN_RE = re.compile(
    r"https?://|\b[a-z0-9-]+\.(?:com|org|net|io|dev|gov|edu|in|co|ai|app)\b",
    re.IGNORECASE,
)
_BROWSER_NAME_RE = re.compile(r"\b(firefox|zen|brave|chromium|chrome)\b", re.IGNORECASE)


def _extract_browser_search_topic(user_text: str) -> str | None:
    if _EXPLICIT_URL_OR_DOMAIN_RE.search(user_text):
        return None
    for pat in _BROWSER_TOPIC_QUERY_RES:
        m = pat.search(user_text.strip())
        if m and m.group(1).strip():
            return m.group(1).strip(" .?!\"'")
    return None


def repair_tool_calls_for_user_intent(
    parsed_calls: list[dict[str, Any]],
    user_text: str,
    valid_names: list[str],
) -> list[dict[str, Any]]:
    """Repair common 3B argument hallucinations (unasked web URLs or misrouted close intents)."""
    if not parsed_calls or not user_text or user_text.lstrip().startswith("<tool_response>"):
        return parsed_calls

    repaired = [dict(c, function=dict(c["function"])) for c in parsed_calls]
    search_tool = "linux_desktop__search_web_in_browser"
    close_tool = "linux_desktop__close_window"
    topic = _extract_browser_search_topic(user_text)
    browser_m = _BROWSER_NAME_RE.search(user_text)
    browser_name = browser_m.group(1).lower() if browser_m else ""

    if topic and search_tool in valid_names:
        search_args: dict[str, Any] = {"query": topic}
        if browser_name:
            search_args["browser"] = browser_name
        has_search = False
        new_calls: list[dict[str, Any]] = []
        for c in repaired:
            fname = c["function"]["name"]
            if fname == search_tool:
                c["function"]["arguments"] = json.dumps(search_args, ensure_ascii=False)
                has_search = True
                new_calls.append(c)
                continue
            if fname == "linux_desktop__open_application":
                try:
                    args = json.loads(c["function"]["arguments"])
                except json.JSONDecodeError:
                    args = {}
                app_name = str(args.get("app_name") or "").strip().lower()
                if app_name in {"firefox", "browser", "zen", "brave", "chrome", "chromium"}:
                    if not has_search:
                        c["function"]["name"] = search_tool
                        c["function"]["arguments"] = json.dumps(search_args, ensure_ascii=False)
                        has_search = True
                        new_calls.append(c)
                    continue
            new_calls.append(c)
        if not has_search:
            new_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": search_tool,
                        "arguments": json.dumps(search_args, ensure_ascii=False),
                    },
                }
            )
        repaired = new_calls

    close_intent = bool(re.search(r"^\s*(?:close|quit|kill|exit)\b", user_text, re.IGNORECASE)) and not bool(
        re.search(r"\b(?:open|launch|start)\b", user_text, re.IGNORECASE)
    )
    if close_intent and close_tool in valid_names:
        if not any(c["function"]["name"] == close_tool for c in repaired):
            for c in repaired:
                if c["function"]["name"] in {"linux_desktop__open_application", "linux_desktop__run_in_terminal"}:
                    try:
                        args = json.loads(c["function"]["arguments"])
                    except json.JSONDecodeError:
                        args = {}
                    q = str(args.get("app_name") or args.get("command") or "").strip()
                    if q:
                        c["function"]["name"] = close_tool
                        c["function"]["arguments"] = json.dumps({"query": q}, ensure_ascii=False)
                        break

    ws_m = _WORKSPACE_JUMP_RE.search(user_text)
    ws_tool = "linux_desktop__switch_workspace"
    if ws_m and ws_tool in valid_names and not any(c["function"]["name"] == ws_tool for c in repaired):
        ws_val = ws_m.group(1).strip(" .?!\"'")
        for c in repaired:
            if c["function"]["name"] in {"linux_desktop__focus_window", "linux_desktop__open_application"}:
                c["function"]["name"] = ws_tool
                c["function"]["arguments"] = json.dumps({"workspace": ws_val}, ensure_ascii=False)
                break

    curr_close_tool = "linux_desktop__close_current_window"
    is_explicit_current = bool(_CURRENT_WIN_CLOSE_RE.search(user_text))
    if is_explicit_current and curr_close_tool in valid_names:
        if not any(c["function"]["name"] == curr_close_tool for c in repaired):
            for c in repaired:
                if c["function"]["name"] in {"linux_desktop__close_window", "linux_desktop__open_application"}:
                    c["function"]["name"] = curr_close_tool
                    c["function"]["arguments"] = json.dumps({}, ensure_ascii=False)
                    break

    # If user named a specific app to close/stop (e.g. "Close, clock-rs." or "Stop clock-rs"),
    # never allow close_current_window({}) without choice to trigger multi-window ambiguity instead.
    if not is_explicit_current and close_tool in valid_names:
        named_m = _NAMED_CLOSE_TARGET_RE.search(user_text)
        if named_m:
            raw_target = named_m.group(1).split(",", 1)[0].strip(" .?!\"'")
            raw_target = re.sub(r"\s+(?:window|app|application|program)$", "", raw_target, flags=re.I).strip()
            if raw_target and raw_target.lower() not in {"window", "it", "this", "current", "active"}:
                for c in repaired:
                    if c["function"]["name"] == curr_close_tool:
                        try:
                            args = json.loads(c["function"]["arguments"])
                        except json.JSONDecodeError:
                            args = {}
                        if not str(args.get("choice") or "").strip():
                            c["function"]["name"] = close_tool
                            c["function"]["arguments"] = json.dumps({"query": raw_target}, ensure_ascii=False)
                    elif close_intent and c["function"]["name"] == "linux_desktop__open_application":
                        c["function"]["name"] = close_tool
                        c["function"]["arguments"] = json.dumps({"query": raw_target}, ensure_ascii=False)

    # Route "Open YouTube Music and play <song>" / "Play <song>" cleanly to play_music
    play_m = _PLAY_MUSIC_RE.search(user_text)
    play_tool = "linux_desktop__play_music"
    if play_m and play_tool in valid_names:
        song_q = play_m.group(1).strip(" .?!\"'")
        low_song = song_q.lower()
        if (
            song_q
            and low_song not in {"pause", "media", "music", "music player", "video"}
            and not re.search(r"\b(?:minecraft|roblox|game)\b", low_song)
        ):
            return [
                {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": play_tool,
                        "arguments": json.dumps({"query": song_q, "app": "youtube music"}, ensure_ascii=False),
                    },
                }
            ]

    # Deduplicate spurious multi-app launches (e.g. echoing clock-rs + btop + htop) on single-app queries
    if len(repaired) > 1 and not re.search(r"\band\b|,|&", user_text, re.IGNORECASE):
        launch_calls = [c for c in repaired if c["function"]["name"] in {"linux_desktop__open_application", "linux_desktop__run_in_terminal"}]
        if len(launch_calls) == len(repaired):
            u_low = user_text.lower()
            picked = next(
                (c for c in repaired if any(tok in u_low for tok in re.findall(r"[a-z0-9-]{2,}", c["function"]["arguments"].lower()))),
                repaired[0],
            )
            repaired = [picked]

    return repaired


def _should_retry_fake_action(text: str, can_retry: bool, last_user_text: str = "") -> bool:
    if not can_retry:
        return False
    stripped = text.lstrip()
    if _FAKE_ACTION_PREFIX_RE.match(stripped):
        return True
    if last_user_text and _USER_ACTION_HINT_RE.search(last_user_text) and not _looks_like_tool_prefix(stripped):
        return True
    return False


def _build_tool_retry_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sys_content = str(messages[0].get("content") or "") if messages and messages[0].get("role") == "system" else ""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = str(m.get("content") or "")
            break
    nudge = (
        f"{sys_content}\n\n"
        "You MUST emit <tool_call> JSON object(s) from <tools> to carry out the user's request right now. "
        "Do NOT output conversational text or instructions. "
        "Rules: 'close current window' -> linux_desktop__close_current_window; "
        "'close/stop <app>' -> linux_desktop__close_window; "
        "'jump to window/workspace N' -> linux_desktop__switch_workspace; "
        "'open youtube music and play <song>' -> linux_desktop__play_music(query=<song>); "
        "'open firefox and tell/search about X' -> linux_desktop__search_web_in_browser(query=X, browser='firefox'); "
        "'open/run CLI app like clock-rs' -> linux_desktop__run_in_terminal."
    ).strip()
    return [
        {"role": "system", "content": nudge},
        {"role": "user", "content": last_user},
    ]


def _looks_like_tool_prefix(buf: str) -> bool:
    s = buf.lstrip()
    if not s:
        return True
    return s.startswith(("<", "{", "```"))


def create_ollama_proxy_router(
    primary_ollama_url: str = "http://127.0.0.1:11439",
    fallback_ollama_url: str = "http://127.0.0.1:11434",
    num_ctx: int = 8192,
) -> APIRouter:
    """Create FastAPI router exposing OpenAI-compatible `/llm/v1/*` backed by Ollama `/api/chat`."""
    router = APIRouter(prefix="/llm", tags=["ollama-proxy"])

    async def _pick_upstream(client: httpx.AsyncClient) -> str:
        for url in (primary_ollama_url.rstrip("/"), fallback_ollama_url.rstrip("/")):
            try:
                r = await client.get(f"{url}/api/tags", timeout=0.8)
                if r.status_code == 200:
                    return url
            except Exception:
                continue
        return fallback_ollama_url.rstrip("/")

    @router.get("/v1/models")
    async def list_models() -> JSONResponse:
        async with httpx.AsyncClient(timeout=5.0) as client:
            upstream = await _pick_upstream(client)
            r = await client.get(f"{upstream}/api/tags")
            r.raise_for_status()
            tags = r.json().get("models", [])
        data = [
            {
                "id": m.get("name"),
                "object": "model",
                "created": int(time.time()),
                "owned_by": "ollama",
                "context_length": num_ctx,
            }
            for m in tags
            if m.get("name")
        ]
        return JSONResponse({"object": "list", "data": data})

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Any:
        body = await request.json()
        model = str(body.get("model") or "qwen2.5-coder:3b")
        stream = bool(body.get("stream", False))
        tools = body.get("tools") or []
        valid_names = [
            str(t.get("function", {}).get("name") or "")
            for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        ]
        valid_names = [n for n in valid_names if n]
        messages = prepare_ollama_messages(body.get("messages") or [], tools)

        options: dict[str, Any] = {"num_ctx": num_ctx}
        if valid_names:
            # Deterministic decoding dramatically improves 3B tool-call accuracy
            options["temperature"] = 0.0
        elif body.get("temperature") is not None:
            options["temperature"] = min(float(body["temperature"]), 0.15)
        else:
            options["temperature"] = 0.1
        if body.get("top_p") is not None:
            options["top_p"] = float(body["top_p"])
        if body.get("max_tokens") is not None:
            options["num_predict"] = int(body["max_tokens"])

        ollama_req = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        debug_file = os.environ.get("AOKIRO_PROXY_DEBUG_FILE", "").strip()
        if debug_file:
            try:
                Path(debug_file).write_text(
                    json.dumps(
                        {
                            "raw_messages": body.get("messages") or [],
                            "tool_names": valid_names,
                            "ollama_req": ollama_req,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass

        last_user_msg_text = (
            str(messages[-1].get("content") or "")
            if messages and messages[-1].get("role") == "user"
            else ""
        )
        can_retry_tool_turn = (
            bool(valid_names)
            and bool(messages)
            and messages[-1].get("role") == "user"
            and not last_user_msg_text.lstrip().startswith("<tool_response>")
        )

        async def _non_stream() -> JSONResponse:
            async with httpx.AsyncClient(timeout=120.0) as client:
                upstream = await _pick_upstream(client)
                r = await client.post(f"{upstream}/api/chat", json=ollama_req)
                r.raise_for_status()
                res = r.json()
                text = str((res.get("message") or {}).get("content") or "")
                parsed = repair_tool_calls_for_user_intent(
                    extract_tool_calls_from_output(text, valid_names),
                    last_user_msg_text,
                    valid_names,
                )
                if not parsed and _should_retry_fake_action(text, can_retry_tool_turn, last_user_msg_text):
                    retry_req = {**ollama_req, "messages": _build_tool_retry_messages(messages)}
                    r = await client.post(f"{upstream}/api/chat", json=retry_req)
                    r.raise_for_status()
                    res = r.json()
                    text = str((res.get("message") or {}).get("content") or "")
                    parsed = repair_tool_calls_for_user_intent(
                        extract_tool_calls_from_output(text, valid_names),
                        last_user_msg_text,
                        valid_names,
                    )
            msg_out: dict[str, Any] = {"role": "assistant"}
            finish_reason = "stop"
            if parsed:
                msg_out["content"] = None
                msg_out["tool_calls"] = parsed
                finish_reason = "tool_calls"
            else:
                if last_user_msg_text.lstrip().startswith("<tool_response>"):
                    ask_q = _extract_ask_user_question(last_user_msg_text)
                    if ask_q and ("?" not in text or len(text.strip()) < 24):
                        text = ask_q
                    elif not text.strip():
                        text = _fallback_text_from_tool_response(last_user_msg_text)
                msg_out["content"] = text

            prompt_tokens = int(res.get("prompt_eval_count") or 0)
            completion_tokens = int(res.get("eval_count") or 0)
            return JSONResponse(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [{"index": 0, "message": msg_out, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        if not stream:
            return await _non_stream()

        async def _sse_stream() -> AsyncIterator[str]:
            cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=5.0))
            try:
                upstream = await _pick_upstream(client)
                for attempt in (0, 1):
                    req_payload = (
                        ollama_req
                        if attempt == 0
                        else {**ollama_req, "messages": _build_tool_retry_messages(messages)}
                    )
                    allow_retry = can_retry_tool_turn and attempt == 0
                    is_tool_obs_turn = last_user_msg_text.lstrip().startswith("<tool_response>")
                    ask_user_q = _extract_ask_user_question(last_user_msg_text) if is_tool_obs_turn else None
                    prefix_guard_len = 9999 if ask_user_q else (28 if allow_retry else 3)
                    buf = ""
                    mode = "undecided"  # "undecided" | "text" | "tool"
                    prompt_tokens = 0
                    completion_tokens = 0
                    need_retry = False

                    async with client.stream("POST", f"{upstream}/api/chat", json=req_payload) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue
                            chunk = json.loads(line)
                            delta_text = str((chunk.get("message") or {}).get("content") or "")
                            done = bool(chunk.get("done", False))
                            if done:
                                prompt_tokens = int(chunk.get("prompt_eval_count") or 0)
                                completion_tokens = int(chunk.get("eval_count") or 0)

                            if delta_text:
                                if mode == "undecided":
                                    buf += delta_text
                                    lstrip_buf = buf.lstrip()
                                    if len(lstrip_buf) >= 3 and _looks_like_tool_prefix(buf) and valid_names:
                                        mode = "tool"
                                    elif len(lstrip_buf) >= prefix_guard_len:
                                        if allow_retry and _should_retry_fake_action(buf, True, last_user_msg_text):
                                            need_retry = True
                                            break
                                        mode = "text"
                                        payload = {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [
                                                {"index": 0, "delta": {"role": "assistant", "content": buf}, "finish_reason": None}
                                            ],
                                        }
                                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                                        buf = ""
                                elif mode == "text":
                                    payload = {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model,
                                        "choices": [
                                            {"index": 0, "delta": {"content": delta_text}, "finish_reason": None}
                                        ],
                                    }
                                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                                else:
                                    buf += delta_text

                            if done:
                                if mode == "undecided" and not buf and is_tool_obs_turn:
                                    buf = _fallback_text_from_tool_response(last_user_msg_text)
                                if mode == "undecided" and buf:
                                    if _looks_like_tool_prefix(buf) and valid_names:
                                        mode = "tool"
                                    elif allow_retry and _should_retry_fake_action(buf, True, last_user_msg_text):
                                        need_retry = True
                                        break
                                    else:
                                        if ask_user_q and ("?" not in buf or len(buf.strip()) < 24):
                                            buf = ask_user_q
                                        payload = {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [
                                                {"index": 0, "delta": {"role": "assistant", "content": buf}, "finish_reason": None}
                                            ],
                                        }
                                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                                        buf = ""

                                finish_reason = "stop"
                                if mode == "tool" and buf:
                                    parsed = repair_tool_calls_for_user_intent(
                                        extract_tool_calls_from_output(buf, valid_names),
                                        last_user_msg_text,
                                        valid_names,
                                    )
                                    if parsed:
                                        tc_deltas = [
                                            {"index": idx, "id": tc["id"], "type": "function", "function": tc["function"]}
                                            for idx, tc in enumerate(parsed)
                                        ]
                                        payload = {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [
                                                {"index": 0, "delta": {"role": "assistant", "tool_calls": tc_deltas}, "finish_reason": None}
                                            ],
                                        }
                                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                                        finish_reason = "tool_calls"
                                    else:
                                        payload = {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model,
                                            "choices": [
                                                {"index": 0, "delta": {"role": "assistant", "content": buf}, "finish_reason": None}
                                            ],
                                        }
                                        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                                final_chunk = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                                    "usage": {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                    },
                                }
                                yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
                                yield "data: [DONE]\n\n"
                    if not need_retry:
                        break
            finally:
                await client.aclose()

        return StreamingResponse(_sse_stream(), media_type="text/event-stream")

    return router

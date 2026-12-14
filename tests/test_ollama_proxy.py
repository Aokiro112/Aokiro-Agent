"""Tests for the fast OpenAI-to-Ollama tool proxy."""

from __future__ import annotations

import json

from aokiro_voice.ollama_proxy import (
    _extract_ask_user_question,
    _fallback_text_from_tool_response,
    _should_retry_fake_action,
    compile_compact_tools_prompt,
    extract_tool_calls_from_output,
    normalize_user_command,
    prepare_ollama_messages,
    repair_tool_calls_for_user_intent,
)


def test_compile_compact_tools_and_trim_prompt() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "linux_desktop__open_application",
                "description": "Launch or focus an app.\nExtra line ignored.",
                "parameters": {
                    "type": "object",
                    "properties": {"app_name": {"type": "string"}},
                    "required": ["app_name"],
                },
            },
        }
    ]
    compact = compile_compact_tools_prompt(tools)
    assert "<tools>" in compact
    assert '"name":"linux_desktop__open_application"' in compact
    assert "Extra line ignored" in compact

    msgs = [
        {
            "role": "system",
            "content": (
                "# Protected execution contract\nRules.\n\n"
                "# SOUL.md\n\n# Identity\nYou are Aokiro.\n\n"
                "### Directories\nWorking directory: /home/user/.qwenpaw/workspaces/default\n\n"
                "Your conversations are durably recorded.\n\nRETRIEVAL HEADLINE\nLots of noise\n\n"
                "# browser-en\n" + ("huge browser manual\n" * 400)
            ),
        },
        {"role": "assistant", "content": ""},  # empty assistant turn must be dropped
        {"role": "user", "content": "Open Discord"},
    ]
    prepared = prepare_ollama_messages(msgs, tools)
    assert len(prepared) == 2
    assert "huge browser manual" not in prepared[0]["content"]
    assert "RETRIEVAL HEADLINE" not in prepared[0]["content"]
    assert "You are Aokiro." in prepared[0]["content"]
    assert "Working directory: /home/user/.qwenpaw/workspaces/default" in prepared[0]["content"]
    assert "linux_desktop__open_application" in prepared[0]["content"]
    assert "Protected execution contract" not in prepared[0]["content"]
    assert prepared[-1] == {"role": "user", "content": "Open Discord"}


def test_extract_tool_calls_supports_tags_fences_and_aliases() -> None:
    valid = ["linux_desktop__open_application", "linux_desktop__system_control"]

    tagged = '<tool_call>{"name": "linux_desktop__open_application", "arguments": {"app_name": "discord"}}</tool_call>'
    calls = extract_tool_calls_from_output(tagged, valid)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "linux_desktop__open_application"
    assert json.loads(calls[0]["function"]["arguments"]) == {"app_name": "discord"}

    fenced = '```json\n{"name": "open_application", "arguments": {"app_name": "firefox"}}\n```'
    calls2 = extract_tool_calls_from_output(fenced, valid)
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "linux_desktop__open_application"

    plain = "Hello! How can I help you today?"
    assert extract_tool_calls_from_output(plain, valid) == []


def test_prepare_messages_deduplicates_qwenpaw_tool_result() -> None:
    msgs = [
        {"role": "system", "content": "# SOUL.md\nYou are Aokiro."},
        {"role": "user", "content": "Check RAM"},
        {
            "role": "assistant",
            "tool_calls": [
                {"type": "function", "function": {"name": "linux_desktop__system_control", "arguments": '{"action": "system_stats"}'}}
            ],
        },
        {
            "role": "tool",
            "content": '{"ok": true, "ram_used_gb": 3.5}{\n  "result": "{\\"ok\\": true, \\"ram_used_gb\\": 3.5}"\n}',
        },
        {"role": "assistant", "content": "RAM is 3.5 GB."},
        {"role": "user", "content": "Open Discord"},
    ]
    prepared = prepare_ollama_messages(msgs, [])
    tool_obs = [m["content"] for m in prepared if "<tool_response>" in m["content"]][0]
    assert '"result"' not in tool_obs
    assert '{"ok": true, "ram_used_gb": 3.5}' in tool_obs


def test_prepare_messages_prunes_filler_action_stubs() -> None:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "linux_desktop__open_application",
                "description": "Open a Linux app.",
                "parameters": {"type": "object", "properties": {"app_name": {"type": "string"}}, "required": ["app_name"]},
            },
        }
    ]
    msgs = [
        {"role": "system", "content": "# SOUL.md\nYou are Aokiro."},
        {"role": "user", "content": "Open."},
        {"role": "assistant", "content": "Opening..."},
        {"role": "user", "content": "Open Discord"},
    ]
    prepared = prepare_ollama_messages(msgs, tools)
    contents = [m["content"] for m in prepared]
    assert "Opening..." not in contents
    assert prepared[-1] == {"role": "user", "content": "Open Discord"}


def test_extract_tool_calls_parses_multiple_raw_json_calls() -> None:
    valid = ["linux_desktop__open_application", "linux_desktop__search_web_in_browser"]
    multi = (
        '{"name": "linux_desktop__open_application", "arguments": {"app_name": "firefox"}}\n'
        '{"name": "linux_desktop__search_web_in_browser", "arguments": {"query": "quantum computing"}}'
    )
    calls = extract_tool_calls_from_output(multi, valid)
    assert [c["function"]["name"] for c in calls] == [
        "linux_desktop__open_application",
        "linux_desktop__search_web_in_browser",
    ]


def test_should_retry_fake_action_handles_browser_and_close_misses() -> None:
    assert _should_retry_fake_action(
        "Sure, I can help you with that. Here's info about air pollution:",
        True,
        "Open Firefox and tell me about air pollution.",
    )
    assert _should_retry_fake_action(
        "band kar clock-rs",
        True,
        "Close clock-rs.",
    )
    assert not _should_retry_fake_action(
        "Air pollution is caused by emissions and particulate matter.",
        True,
        "What is air pollution?",
    )


def test_normalize_hinglish_and_repair_browser_and_close_calls() -> None:
    assert normalize_user_command("Discord band kar.") == "Close window: Discord."
    assert normalize_user_command("file manager kholo") == "Open file manager."
    assert normalize_user_command("clock-rs chalao") == "Run clock-rs."
    assert normalize_user_command("<tool_response>\nband kar\n</tool_response>") == "<tool_response>\nband kar\n</tool_response>"

    valid = [
        "linux_desktop__open_application",
        "linux_desktop__close_window",
        "linux_desktop__search_web_in_browser",
    ]
    hallucinated_browser = extract_tool_calls_from_output(
        '{"name": "linux_desktop__open_application", "arguments": {"app_name": "firefox", "target": "https://www.airnow.gov/fake"}}',
        valid,
    )
    repaired_browser = repair_tool_calls_for_user_intent(
        hallucinated_browser,
        "Open Firefox and tell me about air pollution.",
        valid,
    )
    assert len(repaired_browser) == 1
    assert repaired_browser[0]["function"]["name"] == "linux_desktop__search_web_in_browser"
    assert json.loads(repaired_browser[0]["function"]["arguments"]) == {
        "query": "air pollution",
        "browser": "firefox",
    }

    explicit_url = extract_tool_calls_from_output(
        '{"name": "linux_desktop__open_application", "arguments": {"app_name": "firefox", "target": "https://example.com"}}',
        valid,
    )
    preserved = repair_tool_calls_for_user_intent(explicit_url, "Open firefox to https://example.com", valid)
    assert preserved[0]["function"]["name"] == "linux_desktop__open_application"

    wrong_close = extract_tool_calls_from_output(
        '{"name": "linux_desktop__open_application", "arguments": {"app_name": "discord"}}',
        valid,
    )
    repaired_close = repair_tool_calls_for_user_intent(wrong_close, "Close window: Discord.", valid)
    assert len(repaired_close) == 1
    assert repaired_close[0]["function"]["name"] == "linux_desktop__close_window"
    assert json.loads(repaired_close[0]["function"]["arguments"]) == {"query": "discord"}


def test_hinglish_workspace_and_current_window_repairs() -> None:
    assert normalize_user_command("window 1 pe jaa") == "Switch to workspace 1."
    assert normalize_user_command("is window ko band kar") == "Close window: current window."

    valid = [
        "linux_desktop__open_application",
        "linux_desktop__focus_window",
        "linux_desktop__close_window",
        "linux_desktop__close_current_window",
        "linux_desktop__switch_workspace",
    ]
    ws_call = extract_tool_calls_from_output(
        '{"name": "linux_desktop__focus_window", "arguments": {"query": "window 1"}}',
        valid,
    )
    repaired_ws = repair_tool_calls_for_user_intent(ws_call, "Jump to window 1.", valid)
    assert len(repaired_ws) == 1
    assert repaired_ws[0]["function"]["name"] == "linux_desktop__switch_workspace"
    assert json.loads(repaired_ws[0]["function"]["arguments"]) == {"workspace": "1"}

    curr_call = extract_tool_calls_from_output(
        '{"name": "linux_desktop__close_window", "arguments": {"query": "current window"}}',
        valid,
    )
    repaired_curr = repair_tool_calls_for_user_intent(curr_call, "Close the current window.", valid)
    assert len(repaired_curr) == 1
    assert repaired_curr[0]["function"]["name"] == "linux_desktop__close_current_window"


def test_voice_session_bug_fixes_merge_disambiguate_dedup_and_music() -> None:
    # 1. Consecutive tool responses merge into one ChatML user block & extract ASK_USER
    msgs = [
        {"role": "system", "content": "You are Aokiro."},
        {"role": "user", "content": "Open clock-rs."},
        {
            "role": "assistant",
            "tool_calls": [
                {"type": "function", "function": {"name": "linux_desktop__open_application", "arguments": '{"app_name": "clock-rs"}'}}
            ],
        },
        {"role": "tool", "content": '{"ok": true, "launched_in_terminal": "/home/user/.cargo/bin/clock-rs"}'},
        {"role": "tool", "content": '{"ok": false, "needs_disambiguation": true, "message": "There are 2 apps open on workspace 3: clock-rs and Discord. Which one should I close?"}'},
    ]
    prepared = prepare_ollama_messages(msgs, [])
    user_tool_msgs = [m for m in prepared if m["role"] == "user" and "<tool_response>" in m["content"]]
    assert len(user_tool_msgs) == 1
    ask_q = _extract_ask_user_question(user_tool_msgs[0]["content"])
    assert ask_q and "Which one should I close?" in ask_q
    assert _fallback_text_from_tool_response(user_tool_msgs[0]["content"]) == ask_q

    # 2. Duplicate single-app bursts deduplicated cleanly ("Open clock-rs." -> clock-rs + btop + htop)
    valid = [
        "linux_desktop__open_application",
        "linux_desktop__close_window",
        "linux_desktop__close_current_window",
        "linux_desktop__play_music",
        "linux_desktop__system_control",
    ]
    burst = extract_tool_calls_from_output(
        '<tool_call>{"name":"linux_desktop__open_application","arguments":{"app_name":"clock-rs"}}</tool_call>\n'
        '<tool_call>{"name":"linux_desktop__open_application","arguments":{"app_name":"btop"}}</tool_call>\n'
        '<tool_call>{"name":"linux_desktop__open_application","arguments":{"app_name":"htop"}}</tool_call>',
        valid,
    )
    deduped = repair_tool_calls_for_user_intent(burst, "Open clock-rs.", valid)
    assert len(deduped) == 1
    assert json.loads(deduped[0]["function"]["arguments"])["app_name"] == "clock-rs"

    # 3. Named close misrouted to close_current_window({}) remaps to close_window(query="clock-rs")
    misrouted = extract_tool_calls_from_output(
        '<tool_call>{"name":"linux_desktop__close_current_window","arguments":{}}</tool_call>',
        valid,
    )
    fixed_close = repair_tool_calls_for_user_intent(misrouted, "Close, clock-rs.", valid)
    assert len(fixed_close) == 1
    assert fixed_close[0]["function"]["name"] == "linux_desktop__close_window"
    assert json.loads(fixed_close[0]["function"]["arguments"]) == {"query": "clock-rs"}

    # 4. "Stop the clock-rs, stop the program." triggers retry if 3B outputs plain text
    assert _should_retry_fake_action("Stop clock-rs.", True, "Stop the clock-rs, stop the program.")

    # 5. "Open YouTube Music and play Billie Jeans." routes to play_music
    ytm_calls = extract_tool_calls_from_output(
        '<tool_call>{"name":"linux_desktop__open_application","arguments":{"app_name":"youtube music"}}</tool_call>',
        valid,
    )
    routed_music = repair_tool_calls_for_user_intent(ytm_calls, "Open YouTube Music and play Billie Jeans.", valid)
    assert len(routed_music) == 1
    assert routed_music[0]["function"]["name"] == "linux_desktop__play_music"
    assert json.loads(routed_music[0]["function"]["arguments"]) == {"query": "Billie Jeans", "app": "youtube music"}

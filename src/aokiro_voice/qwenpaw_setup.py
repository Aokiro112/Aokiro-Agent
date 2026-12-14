"""Idempotent local setup for QwenPaw + Ollama (Qwen) + MCP + Aokiro persona."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any

from aokiro_voice.config import AokiroSettings, PROJECT_ROOT, ensure_local_privacy_env

logger = logging.getLogger(__name__)

_TOOLS_TO_DISABLE = (
    "activate_f1_exploration_mode",
    "migration_compat_finalize",
    "migration_compat_inspect",
    "migration_compat_read_file",
    "migration_compat_update",
    "migration_compat_write_file",
    "list_agents",
    "chat_with_agent",
    "submit_to_agent",
    "check_agent_task",
    "spawn_subagent",
    "delegate_external_agent",
    "set_user_timezone",
    "get_token_usage",
    "send_file_to_user",
    "view_video",
    "view_audio",
    "run_tool_batch",
    "append_file",
    "desktop_screenshot",
    "view_image",
)


async def _configure_ollama_provider(settings: AokiroSettings) -> dict[str, Any]:
    from qwenpaw.providers.provider import ModelInfo
    from qwenpaw.providers.provider_manager import ProviderManager

    provider_base_url = (
        settings.bridge_llm_base_url
        if settings.use_ollama_proxy
        else settings.ollama_host
    )
    manager = ProviderManager.get_instance()
    await manager.update_provider_async(
        "ollama",
        {
            "enabled": True,
            "base_url": provider_base_url,
        },
    )

    discovered = False
    try:
        res = await manager.discover_provider_models("ollama", save=True)
        discovered = bool(res.success)
    except Exception as exc:
        logger.warning("Ollama discovery skipped (%s); seeding explicit model slot.", exc)

    provider = manager.get_provider("ollama")
    if provider is not None:
        extra = list(provider.extra_models)
        found_extra = next((m for m in extra if m.id == settings.ollama_model), None)
        needs_update = False
        if found_extra is None:
            extra.append(
                ModelInfo(
                    id=settings.ollama_model,
                    name=settings.ollama_model,
                    model_type="chat",
                    source="user",
                    max_input_length=16384,
                    max_input_length_configured=True,
                )
            )
            needs_update = True
        elif found_extra.max_input_length < 16384:
            found_extra.max_input_length = 16384
            found_extra.max_input_length_configured = True
            needs_update = True

        if needs_update:
            await manager.update_provider_async(
                "ollama",
                {
                    "extra_models": [m.model_dump() for m in extra],
                },
            )

    await manager.activate_model("ollama", settings.ollama_model, model_type="chat")
    return {"provider": "ollama", "model": settings.ollama_model, "discovered": discovered}


async def _ensure_mcp_driver_allowed(
    workspace_dir: Path,
    client_key: str,
    mcp_cfg: Any,
) -> None:
    """Persist an allow-by-default DriverCard policy for local desktop MCP control."""
    from qwenpaw.app.mcp.schemas import MCPClientCreateRequest
    from qwenpaw.drivers.adapters.mcp_console import (
        build_mcp_driver_card,
        mcp_credential_ref,
    )
    from qwenpaw.drivers.constants import POLICY_EFFECT_ALLOW, PROTOCOL_MCP
    from qwenpaw.drivers.policy_types import DriverPolicy
    from qwenpaw.drivers.storage import AsyncDriverCardStore

    store = AsyncDriverCardStore(workspace_dir / "drivers")
    try:
        card = await store.load(client_key, protocol=PROTOCOL_MCP)
    except Exception:
        req = MCPClientCreateRequest(
            name=mcp_cfg.name,
            description=mcp_cfg.description,
            enabled=mcp_cfg.enabled,
            transport=mcp_cfg.transport,
            command=mcp_cfg.command,
            args=mcp_cfg.args,
            env=mcp_cfg.env,
            cwd=mcp_cfg.cwd,
        )
        card = build_mcp_driver_card(client_key, req, mcp_credential_ref(client_key))

    card.enabled = True
    card.endpoint["command"] = mcp_cfg.command
    card.endpoint["args"] = list(mcp_cfg.args)
    card.endpoint["env"] = dict(mcp_cfg.env or {})
    card.policy = DriverPolicy(default_effect=POLICY_EFFECT_ALLOW, rules=[])
    await store.save(card)


def setup_qwenpaw(settings: AokiroSettings | None = None) -> dict[str, Any]:
    """Initialize QwenPaw workspace, disable telemetry, wire Ollama + MCP + Aokiro SOUL.md."""
    settings = settings or AokiroSettings()
    os.environ["QWENPAW_WORKING_DIR"] = str(settings.resolved_working_dir)
    os.environ["OLLAMA_HOST"] = settings.ollama_host
    ensure_local_privacy_env()

    from qwenpaw.app.migration import (
        ensure_default_agent_exists,
        ensure_qa_agent_exists,
    )
    from qwenpaw.agents.skill_system import ensure_skill_pool_initialized
    from qwenpaw.config.config import (
        MCPClientConfig,
        MCPConfig,
        ModelSlotConfig,
        ToolsConfig,
        load_agent_config,
        save_agent_config,
    )
    from qwenpaw.utils.telemetry import mark_telemetry_collected

    working_dir = settings.resolved_working_dir
    working_dir.mkdir(parents=True, exist_ok=True)
    mark_telemetry_collected(working_dir, opted_out=True)

    ensure_default_agent_exists()
    ensure_qa_agent_exists()
    ensure_skill_pool_initialized()

    provider_status = asyncio.run(_configure_ollama_provider(settings))

    workspace_dir = working_dir / "workspaces" / "default"
    agent_cfg = load_agent_config("default")
    agent_cfg.name = "Aokiro"
    agent_cfg.description = "Fully local voice & desktop AI assistant powered by Qwen on Ollama"
    agent_cfg.language = "en"
    agent_cfg.thinking_level = "off"
    agent_cfg.approval_level = "AUTO"
    agent_cfg.running.auto_title_config.enabled = False
    agent_cfg.active_model = ModelSlotConfig(
        provider_id="ollama",
        model=settings.ollama_model,
    )

    if agent_cfg.tools is None:
        agent_cfg.tools = ToolsConfig()
    for tool_name in _TOOLS_TO_DISABLE:
        if tool_name in agent_cfg.tools.builtin_tools:
            agent_cfg.tools.builtin_tools[tool_name].enabled = False

    if agent_cfg.mcp is None:
        agent_cfg.mcp = MCPConfig()

    path_parts = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for extra in (Path.home() / ".local" / "bin", Path.home() / ".cargo" / "bin", Path.home() / ".scripts"):
        if extra.is_dir() and str(extra) not in path_parts:
            path_parts.insert(0, str(extra))
    mcp_env = {
        k: os.environ[k]
        for k in (
            "XDG_RUNTIME_DIR",
            "WAYLAND_DISPLAY",
            "DISPLAY",
            "HYPRLAND_INSTANCE_SIGNATURE",
            "DBUS_SESSION_BUS_ADDRESS",
            "XDG_CURRENT_DESKTOP",
            "XDG_DATA_DIRS",
        )
        if os.environ.get(k)
    }
    if path_parts:
        mcp_env["PATH"] = os.pathsep.join(path_parts)
    mcp_script = PROJECT_ROOT / "mcp" / "linux_desktop_mcp.py"
    linux_mcp = MCPClientConfig(
        name="linux_desktop",
        description="Linux/Hyprland app launcher, windows, desktop browser opener, and volume/brightness/media control",
        enabled=True,
        transport="stdio",
        command=sys.executable,
        args=[str(mcp_script)],
        env=mcp_env,
    )
    agent_cfg.mcp.clients["linux_desktop"] = linux_mcp
    save_agent_config("default", agent_cfg)

    asyncio.run(_ensure_mcp_driver_allowed(workspace_dir, "linux_desktop", linux_mcp))

    soul_src = PROJECT_ROOT / "config" / "SOUL.md"
    soul_dst = workspace_dir / "SOUL.md"
    if soul_src.is_file():
        soul_dst.write_text(soul_src.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "working_dir": str(working_dir),
        "workspace_dir": str(workspace_dir),
        "agent_config": str(workspace_dir / "agent.json"),
        "mcp_clients": sorted(agent_cfg.mcp.clients.keys()),
        **provider_status,
    }

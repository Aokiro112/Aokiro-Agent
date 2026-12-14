"""Configuration and local asset discovery for Aokiro Voice Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _default_piper_search_dirs() -> list[Path]:
    return [
        PROJECT_ROOT / "models" / "piper",
        Path("~/.local/share/aokiro-voice/models/piper").expanduser(),
        Path("~/.local/share/jarvis/models/piper").expanduser(),
        Path("~/.local/share/piper").expanduser(),
    ]


def discover_piper_model(lang_hint: str = "en", explicit: str = "") -> str:
    """Locate an existing local Piper ONNX voice model if present."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)

    hint = lang_hint.lower()
    for directory in _default_piper_search_dirs():
        if not directory.is_dir():
            continue
        candidates = sorted(directory.glob("*.onnx"))
        for candidate in candidates:
            if hint in candidate.name.lower():
                return str(candidate)
        if hint == "en" and candidates:
            return str(candidates[0])
    return ""


class AokiroSettings(BaseSettings):
    """Runtime settings loadable from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # QwenPaw & Ollama
    qwenpaw_host: str = Field(default="127.0.0.1", validation_alias="QWENPAW_HOST")
    qwenpaw_port: int = Field(default=8088, validation_alias="QWENPAW_PORT")
    qwenpaw_working_dir: str = Field(
        default="~/.qwenpaw",
        validation_alias="QWENPAW_WORKING_DIR",
    )
    ollama_host: str = Field(
        default="http://127.0.0.1:11434",
        validation_alias="OLLAMA_HOST",
    )
    ollama_q8_host: str = Field(
        default="http://127.0.0.1:11439",
        validation_alias="AOKIRO_OLLAMA_Q8_HOST",
    )
    use_ollama_proxy: bool = Field(
        default=True,
        validation_alias="AOKIRO_USE_OLLAMA_PROXY",
    )
    ollama_model: str = Field(
        default="qwen2.5-coder:3b",
        validation_alias="AOKIRO_OLLAMA_MODEL",
    )
    qwenpaw_session_id: str = Field(
        default="aokiro-voice",
        validation_alias="AOKIRO_SESSION_ID",
    )

    # Voice Bridge Server (WebSocket + HTTP for Electron OpenAI Dots UI)
    bridge_host: str = Field(default="127.0.0.1", validation_alias="AOKIRO_BRIDGE_HOST")
    bridge_port: int = Field(default=8766, validation_alias="AOKIRO_BRIDGE_PORT")

    # Wake word & conversation loop
    wake_word: str = Field(default="aokiro", validation_alias="AOKIRO_WAKE_WORD")
    wake_custom_onnx: str = Field(default="", validation_alias="AOKIRO_WAKE_CUSTOM_ONNX")
    followup_seconds: float = Field(default=5.0, validation_alias="AOKIRO_FOLLOWUP_SECONDS")
    sample_rate: int = Field(default=16000, validation_alias="AOKIRO_SAMPLE_RATE")
    vad_threshold: float = Field(default=0.45, validation_alias="AOKIRO_VAD_THRESHOLD")
    silence_timeout_s: float = Field(default=1.1, validation_alias="AOKIRO_SILENCE_TIMEOUT_S")
    max_utterance_s: float = Field(default=18.0, validation_alias="AOKIRO_MAX_UTTERANCE_S")
    barge_in_enabled: bool = Field(default=True, validation_alias="AOKIRO_BARGE_IN")
    barge_in_ms: int = Field(default=320, validation_alias="AOKIRO_BARGE_IN_MS")

    # STT (pinned to CPU INT8 to preserve 4GB VRAM for Ollama Qwen)
    whisper_model: str = Field(default="small", validation_alias="AOKIRO_WHISPER_MODEL")
    whisper_device: Literal["cpu", "cuda", "auto"] = Field(
        default="cpu",
        validation_alias="AOKIRO_WHISPER_DEVICE",
    )
    whisper_compute_type: str = Field(
        default="int8",
        validation_alias="AOKIRO_WHISPER_COMPUTE_TYPE",
    )
    whisper_cpu_threads: int = Field(
        default=6,
        validation_alias="AOKIRO_WHISPER_CPU_THREADS",
    )
    whisper_beam_size: int = Field(default=1, validation_alias="AOKIRO_WHISPER_BEAM_SIZE")
    whisper_language: str = Field(default="en", validation_alias="AOKIRO_WHISPER_LANGUAGE")
    whisper_translate_commands: bool = Field(
        default=True,
        validation_alias="AOKIRO_WHISPER_TRANSLATE_COMMANDS",
    )

    # TTS (Piper ONNX CPU)
    piper_en_model: str = Field(default="", validation_alias="AOKIRO_PIPER_EN_MODEL")
    piper_hi_model: str = Field(default="", validation_alias="AOKIRO_PIPER_HI_MODEL")
    tts_speed: float = Field(default=1.06, validation_alias="AOKIRO_TTS_SPEED")
    tts_volume: float = Field(default=0.92, validation_alias="AOKIRO_TTS_VOLUME")

    @property
    def qwenpaw_base_url(self) -> str:
        return f"http://{self.qwenpaw_host}:{self.qwenpaw_port}"

    @property
    def bridge_llm_base_url(self) -> str:
        return f"http://{self.bridge_host}:{self.bridge_port}/llm"

    @property
    def resolved_working_dir(self) -> Path:
        return Path(self.qwenpaw_working_dir).expanduser().resolve()

    def resolved_piper_en_model(self) -> str:
        return discover_piper_model("en", self.piper_en_model)

    def resolved_piper_hi_model(self) -> str:
        return discover_piper_model("hi_", self.piper_hi_model)


def ensure_local_privacy_env() -> None:
    """Disable remote telemetry before importing QwenPaw modules."""
    os.environ.setdefault("QWENPAW_TELEMETRY_DISABLED", "true")

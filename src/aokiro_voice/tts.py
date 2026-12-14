"""Local CPU Piper ONNX Text-to-Speech with English & Hindi auto-selection."""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from aokiro_voice.config import AokiroSettings

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


class LocalPiperTTS:
    """Fast CPU-bound neural TTS via piper-tts ONNX models."""

    def __init__(self, settings: AokiroSettings) -> None:
        self.settings = settings
        self._en_voice: Any = None
        self._hi_voice: Any = None
        self._lock = threading.Lock()

    def _load_voice(self, model_path: str) -> Any:
        if not model_path:
            return None
        p = Path(model_path).expanduser()
        if not p.is_file():
            return None
        try:
            from piper_tts import PiperVoice

            return PiperVoice.load(str(p))
        except Exception as exc:
            logger.warning("Failed to load Piper voice %s: %s", p, exc)
            return None

    def is_available(self) -> bool:
        return bool(self.settings.resolved_piper_en_model())

    def synthesize_sync(self, text: str) -> tuple[np.ndarray, int]:
        """Synthesize a sentence synchronously into float32 PCM + sample rate."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32), 22050

        use_hindi = bool(_DEVANAGARI_RE.search(cleaned))
        with self._lock:
            if use_hindi and self._hi_voice is None:
                self._hi_voice = self._load_voice(self.settings.resolved_piper_hi_model())
            if self._en_voice is None:
                self._en_voice = self._load_voice(self.settings.resolved_piper_en_model())
            voice = self._hi_voice if (use_hindi and self._hi_voice is not None) else self._en_voice

        if voice is None:
            raise RuntimeError(
                "No Piper .onnx voice model found. Place one in ~/.local/share/aokiro-voice/models/piper/ "
                "or set AOKIRO_PIPER_EN_MODEL."
            )

        from piper_tts.config import SynthesisConfig

        speed = max(0.6, min(1.8, self.settings.tts_speed))
        vol = max(0.1, min(1.5, self.settings.tts_volume))
        syn_cfg = SynthesisConfig(length_scale=1.0 / speed, volume=vol, normalize_audio=True)

        chunks: list[np.ndarray] = []
        sample_rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22050))
        for audio_chunk in voice.synthesize(cleaned, syn_config=syn_cfg):
            sample_rate = int(audio_chunk.sample_rate)
            pcm = np.asarray(audio_chunk.audio_float_array, dtype=np.float32)
            if pcm.size > 0:
                chunks.append(pcm)

        if not chunks:
            return np.zeros(0, dtype=np.float32), sample_rate
        return np.concatenate(chunks), sample_rate

    async def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        return await asyncio.to_thread(self.synthesize_sync, text)

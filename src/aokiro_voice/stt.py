"""Local CPU INT8 Speech-to-Text via faster-whisper."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class LocalWhisperSTT:
    """Thread-safe wrapper around faster-whisper for English/Hindi/Hinglish transcription."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 6,
        beam_size: int = 2,
        language: str = "",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.beam_size = beam_size
        self.language = language.strip() or None
        self._model: Any = None
        self._lock = threading.Lock()

    def load(self) -> bool:
        if self._model is not None:
            return True
        with self._lock:
            if self._model is not None:
                return True
            try:
                from faster_whisper import WhisperModel

                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                        local_files_only=True,
                    )
                except Exception:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                    )
                return True
            except Exception as exc:
                logger.warning("Failed to load faster-whisper (%s): %s", self.model_size, exc)
                self._model = None
                return False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def transcribe(
        self,
        audio_float32: np.ndarray,
        initial_prompt: str = "Aokiro and clock-rs.",
        language: str | None = None,
        task: str = "transcribe",
        use_default_language: bool = True,
    ) -> str:
        """Transcribe 16kHz float32 audio synchronously (optionally translating non-English speech to English)."""
        if audio_float32.size < 1600:  # < 100ms
            return ""
        if not self.load():
            return ""

        lang_arg = self.language if (use_default_language and language is None) else language
        audio = np.asarray(audio_float32, dtype=np.float32).reshape(-1)
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                beam_size=self.beam_size,
                language=lang_arg,
                task=task,
                initial_prompt=initial_prompt,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = " ".join(
                seg.text.strip()
                for seg in segments
                if seg.text.strip() and float(getattr(seg, "no_speech_prob", 0.0) or 0.0) <= 0.68
            )
        return text.strip()

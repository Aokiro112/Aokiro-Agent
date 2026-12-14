"""Offline 'aokiro' wake-word detection and inline command extraction."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np

from aokiro_voice.stt import LocalWhisperSTT

logger = logging.getLogger(__name__)

# Common phonetic transcriptions Whisper may emit for "Aokiro"
DEFAULT_WAKE_ALIASES = frozenset(
    {
        "aokiro",
        "okiro",
        "akiro",
        "aukiro",
        "aokira",
        "akira",
        "ao kiro",
        "o kiro",
        "a kiro",
        "okero",
        "okhiro",
        "awkiro",
        "aokero",
        "oh kiro",
        "al kiro",
        "aw kiro",
        "our kiro",
        "ok hero",
        "oh hero",
        "a hero",
        "hey kiro",
        "aye kiro",
        "kiro",
    }
)

_CLEAN_TOKEN_RE = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class WakeMatchResult:
    triggered: bool
    command_text: str = ""
    raw_transcript: str = ""
    matched_token: str = ""


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def extract_wake_command(
    transcript: str,
    wake_word: str = "aokiro",
    aliases: frozenset[str] = DEFAULT_WAKE_ALIASES,
) -> WakeMatchResult:
    """Check if transcript contains the wake word and extract any trailing command.

    Supports both:
    - Bare wake word: "Aokiro" / "Hey Aokiro" -> triggered=True, command_text=""
    - One-shot command: "Aokiro, open Firefox" -> triggered=True, command_text="open Firefox"
    """
    raw = transcript.strip()
    if not raw:
        return WakeMatchResult(triggered=False, raw_transcript="")

    target = wake_word.strip().lower()
    all_targets = {target, *aliases}

    normalized = _CLEAN_TOKEN_RE.sub(" ", raw.lower())
    words = [w for w in normalized.split() if w]
    if not words:
        return WakeMatchResult(triggered=False, raw_transcript=raw)

    # Search single tokens and adjacent two-word pairs (e.g., "ao kiro", "o kiro")
    # Preserve raw character boundaries using regex spans on the original transcript
    raw_matches = list(re.finditer(r"[^\s,;:.!?]+", raw))

    for idx, match in enumerate(raw_matches):
        token = _CLEAN_TOKEN_RE.sub("", match.group(0)).lower()
        if not token:
            continue

        matched = ""
        end_pos = match.end()

        if token in all_targets or (len(token) >= 4 and (_similarity(token, target) >= 0.72 or token.endswith(("kiro", "kero")))):
            matched = token
        elif idx + 1 < len(raw_matches):
            next_tok = _CLEAN_TOKEN_RE.sub("", raw_matches[idx + 1].group(0)).lower()
            pair = f"{token} {next_tok}".strip()
            joined = f"{token}{next_tok}"
            if pair in all_targets or _similarity(joined, target) >= 0.75:
                matched = pair
                end_pos = raw_matches[idx + 1].end()

        if matched:
            trailing = raw[end_pos:].lstrip(" ,;:.!?-–—")
            return WakeMatchResult(
                triggered=True,
                command_text=trailing.strip(),
                raw_transcript=raw,
                matched_token=matched,
            )

    return WakeMatchResult(triggered=False, raw_transcript=raw)


class AokiroWakeWordDetector:
    """Offline wake-word spotter supporting optional custom ONNX + Whisper phonetic match."""

    def __init__(
        self,
        stt: LocalWhisperSTT,
        wake_word: str = "aokiro",
        custom_onnx_path: str = "",
        onnx_threshold: float = 0.5,
    ) -> None:
        self.stt = stt
        self.wake_word = wake_word.strip() or "aokiro"
        self.custom_onnx_path = custom_onnx_path.strip()
        self.onnx_threshold = onnx_threshold
        self._oww_model: Any = None
        self._oww_key: str = ""
        self._load_custom_onnx()

    def _load_custom_onnx(self) -> None:
        if not self.custom_onnx_path:
            return
        p = Path(self.custom_onnx_path).expanduser()
        if not p.is_file():
            logger.warning("Custom wake-word ONNX not found at %s", p)
            return
        try:
            from openwakeword.model import Model  # type: ignore

            self._oww_model = Model(wakeword_model_paths=[str(p)])
            if self._oww_model.models:
                self._oww_key = next(iter(self._oww_model.models.keys()))
            logger.info("Loaded custom wake-word ONNX model: %s", p)
        except Exception as exc:
            logger.warning("Could not load custom ONNX wake-word (%s): %s", p, exc)
            self._oww_model = None

    def check_onnx_chunk(self, pcm_int16: np.ndarray) -> bool:
        if self._oww_model is None or not self._oww_key:
            return False
        preds = self._oww_model.predict(pcm_int16)
        return float(preds.get(self._oww_key, 0.0)) >= self.onnx_threshold

    def detect_utterance(self, audio_float32: np.ndarray) -> WakeMatchResult:
        """Transcribe a VAD-gated speech segment and test for 'aokiro'."""
        prompt = f"{self.wake_word.title()}, hey {self.wake_word}, ok {self.wake_word}."
        transcript = self.stt.transcribe(audio_float32, initial_prompt=prompt)
        return extract_wake_command(transcript, wake_word=self.wake_word)

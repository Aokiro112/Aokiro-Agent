"""Streaming Silero VAD v6 (ONNX CPU) with adaptive RMS fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class StreamingSileroVAD:
    """Stateful chunk-by-chunk Silero VAD v6 runner (<1ms per 32ms frame on CPU)."""

    CHUNK_SAMPLES = 512
    CONTEXT_SAMPLES = 64

    def __init__(self, threshold: float = 0.45, sample_rate: int = 16000) -> None:
        self.threshold = threshold
        self.sample_rate = sample_rate
        self._session: Any = None
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._noise_floor = 0.008
        self._init_model()

    def _init_model(self) -> None:
        try:
            import faster_whisper
            import onnxruntime as ort

            vad_path = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
            if not vad_path.is_file():
                logger.warning("silero_vad_v6.onnx not found at %s; using RMS fallback.", vad_path)
                return

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.log_severity_level = 4
            self._session = ort.InferenceSession(
                str(vad_path),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )
        except Exception as exc:
            logger.warning("Silero ONNX VAD unavailable (%s); using RMS fallback.", exc)
            self._session = None

    @property
    def using_silero(self) -> bool:
        return self._session is not None

    def reset(self) -> None:
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._context.fill(0.0)

    def speech_probability(self, pcm_float32: np.ndarray) -> float:
        """Compute speech probability [0.0, 1.0] for an audio chunk (16kHz float32)."""
        if pcm_float32.size == 0:
            return 0.0
        audio = np.asarray(pcm_float32, dtype=np.float32).reshape(-1)

        if self._session is not None:
            try:
                if audio.size < self.CHUNK_SAMPLES:
                    audio = np.pad(audio, (0, self.CHUNK_SAMPLES - audio.size))
                max_prob = 0.0
                for start in range(0, audio.size - self.CHUNK_SAMPLES + 1, self.CHUNK_SAMPLES):
                    frame = audio[start : start + self.CHUNK_SAMPLES].reshape(1, self.CHUNK_SAMPLES)
                    model_in = np.concatenate([self._context, frame], axis=1)
                    self._context = frame[:, -self.CONTEXT_SAMPLES :]
                    probs, self._h, self._c = self._session.run(
                        None,
                        {"input": model_in, "h": self._h, "c": self._c},
                    )
                    prob = float(np.asarray(probs).reshape(-1)[0])
                    if prob > max_prob:
                        max_prob = prob
                return max(0.0, min(1.0, max_prob))
            except Exception as exc:
                logger.debug("Silero inference error, falling back to RMS: %s", exc)

        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < self._noise_floor * 1.8:
            self._noise_floor = 0.95 * self._noise_floor + 0.05 * max(0.003, rms)
        ratio = rms / max(0.004, self._noise_floor)
        return max(0.0, min(1.0, (ratio - 1.5) / 4.0))

    def is_speech(self, pcm_float32: np.ndarray) -> bool:
        return self.speech_probability(pcm_float32) >= self.threshold

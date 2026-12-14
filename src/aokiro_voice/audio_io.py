"""PipeWire/PortAudio microphone capture, interruptible playback, and 4-band audio analyzer."""

from __future__ import annotations

import asyncio
import logging
import math
import queue
import threading
import time
from typing import Callable

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)


def compute_4band_levels(samples: np.ndarray, sample_rate: int = 16000) -> tuple[float, list[float]]:
    """Compute overall RMS and 4 normalized [0..1] frequency bands for the 4 OpenAI dots."""
    if samples.size == 0:
        return 0.0, [0.0, 0.0, 0.0, 0.0]

    x = np.asarray(samples, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(x * x)))
    norm_rms = min(1.0, rms * 5.2)

    n = x.size
    if n < 32:
        val = round(norm_rms, 4)
        return round(norm_rms, 4), [val, val, val, val]

    win = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / max(1, sample_rate))

    # 4 vocal/music bands driving the 4 dots smoothly
    band_edges = [(80.0, 280.0), (280.0, 850.0), (850.0, 2400.0), (2400.0, 6500.0)]
    bands: list[float] = []
    for lo, hi in band_edges:
        mask = (freqs >= lo) & (freqs < hi)
        if not np.any(mask):
            bands.append(round(norm_rms * 0.6, 4))
            continue
        mag = float(np.mean(spec[mask])) / max(1.0, n * 0.12)
        level = math.tanh(mag * 1.9)
        bands.append(round(max(0.0, min(1.0, level)), 4))

    return round(norm_rms, 4), bands


def make_wake_chime(sample_rate: int = 22050) -> np.ndarray:
    """Generate a crisp, gentle two-tone chime when 'aokiro' wakes up."""
    dur1 = int(0.075 * sample_rate)
    dur2 = int(0.115 * sample_rate)
    t1 = np.linspace(0, 0.075, dur1, endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 0.115, dur2, endpoint=False, dtype=np.float32)
    env1 = np.sin(np.pi * t1 / 0.075).astype(np.float32)
    env2 = np.sin(np.pi * t2 / 0.115).astype(np.float32)
    tone1 = 0.16 * np.sin(2 * np.pi * 784.0 * t1) * env1
    tone2 = 0.18 * np.sin(2 * np.pi * 1046.5 * t2) * env2
    return np.concatenate([tone1, tone2]).astype(np.float32)


def resample_audio(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or audio.size == 0:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(src_rate, dst_rate)
    up = dst_rate // g
    down = src_rate // g
    return resample_poly(np.asarray(audio, dtype=np.float32), up, down).astype(np.float32)


class AudioEngine:
    """Manages non-blocking mic capture (16kHz) and interruptible speaker playback."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        on_output_level: Callable[[float, list[float]], None] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.on_output_level = on_output_level

        self._mic_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=256)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._in_stream = None
        self._stop_playback = threading.Event()
        self._playing = threading.Event()
        self._playback_lock = threading.Lock()
        self._playback_end_ts: float = 0.0

    @property
    def is_playing(self) -> bool:
        return self._playing.is_set()

    @property
    def recently_played(self) -> bool:
        return self._playing.is_set() or (time.monotonic() - self._playback_end_ts) < 0.45

    def start_input(self, loop: asyncio.AbstractEventLoop) -> bool:
        """Start capturing 16kHz mono PCM frames from default PipeWire/PortAudio input."""
        self._loop = loop
        try:
            import sounddevice as sd

            def callback(indata, frames, _time_info, status):
                if status:
                    logger.debug("Mic input status: %s", status)
                chunk = np.array(indata[:, 0], dtype=np.float32, copy=True)
                if self._loop and not self._loop.is_closed():
                    def _push():
                        try:
                            self._mic_queue.put_nowait(chunk)
                        except asyncio.QueueFull:
                            try:
                                self._mic_queue.get_nowait()
                                self._mic_queue.put_nowait(chunk)
                            except asyncio.QueueEmpty:
                                pass

                    self._loop.call_soon_threadsafe(_push)

            self._in_stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.frame_samples,
                callback=callback,
            )
            self._in_stream.start()
            return True
        except Exception as exc:
            logger.warning("Audio input unavailable (%s); running without live microphone.", exc)
            self._in_stream = None
            return False

    def stop_input(self) -> None:
        if self._in_stream is not None:
            try:
                self._in_stream.stop()
                self._in_stream.close()
            except Exception:
                pass
            self._in_stream = None

    async def read_mic_frame(self) -> np.ndarray:
        return await self._mic_queue.get()

    def clear_mic_queue(self) -> None:
        while True:
            try:
                self._mic_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def interrupt_playback(self) -> None:
        """Immediately stop ongoing TTS audio playback (for barge-in)."""
        self._stop_playback.set()

    def reset_playback_interrupt(self) -> None:
        self._stop_playback.clear()

    def play_pcm_sync(self, pcm: np.ndarray, sample_rate: int) -> bool:
        """Play float32 PCM synchronously while emitting 4-band levels; returns False if interrupted."""
        if pcm.size == 0:
            return True
        try:
            import sounddevice as sd
        except Exception as exc:
            logger.warning("sounddevice unavailable for playback: %s", exc)
            return False

        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        block_size = max(256, int(sample_rate * 0.03))  # ~30ms visual updates
        with self._playback_lock:
            self._playing.set()
            try:
                with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
                    for idx in range(0, audio.size, block_size):
                        if self._stop_playback.is_set():
                            return False
                        chunk = audio[idx : idx + block_size]
                        if self.on_output_level is not None:
                            rms, bands = compute_4band_levels(chunk, sample_rate=sample_rate)
                            self.on_output_level(rms, bands)
                        stream.write(chunk.reshape(-1, 1))
                return not self._stop_playback.is_set()
            except Exception as exc:
                logger.warning("Audio playback error: %s", exc)
                return False
            finally:
                self._playing.clear()
                self._playback_end_ts = time.monotonic()
                if self.on_output_level is not None:
                    self.on_output_level(0.0, [0.0, 0.0, 0.0, 0.0])

    async def play_pcm(self, pcm: np.ndarray, sample_rate: int) -> bool:
        return await asyncio.to_thread(self.play_pcm_sync, pcm, sample_rate)

    async def play_wake_chime(self) -> None:
        chime = make_wake_chime(22050)
        await self.play_pcm(chime, 22050)

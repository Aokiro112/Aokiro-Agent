"""Tests for 4-band audio analyzer, chime generation, and local Piper TTS."""

from __future__ import annotations

import numpy as np
import pytest

from aokiro_voice.audio_io import compute_4band_levels, make_wake_chime, resample_audio
from aokiro_voice.config import AokiroSettings
from aokiro_voice.tts import LocalPiperTTS


def test_compute_4band_levels_bounds() -> None:
    rms_zero, bands_zero = compute_4band_levels(np.zeros(512, dtype=np.float32), 16000)
    assert rms_zero == 0.0
    assert bands_zero == [0.0, 0.0, 0.0, 0.0]

    t = np.linspace(0, 0.032, 512, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 500.0 * t)
    rms, bands = compute_4band_levels(tone, 16000)
    assert rms > 0.1
    assert len(bands) == 4
    assert all(0.0 <= b <= 1.0 for b in bands)
    assert bands[1] > bands[3]  # 500Hz energy sits in band 1 (280-850Hz)


def test_wake_chime_and_resample() -> None:
    chime = make_wake_chime(22050)
    assert chime.dtype == np.float32
    assert chime.size > 2000
    resampled = resample_audio(chime, 22050, 16000)
    assert abs(resampled.size - int(chime.size * 16000 / 22050)) <= 4


def test_local_piper_tts_if_model_present() -> None:
    settings = AokiroSettings()
    tts = LocalPiperTTS(settings)
    if not tts.is_available():
        pytest.skip("No local Piper ONNX model available on this machine")
    pcm, sr = tts.synthesize_sync("Aokiro is online.")
    assert sr >= 16000
    assert pcm.dtype == np.float32
    assert pcm.size > 1000

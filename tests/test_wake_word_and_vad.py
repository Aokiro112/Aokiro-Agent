"""Tests for offline 'aokiro' wake-word extraction and Silero VAD v6 runner."""

from __future__ import annotations

import numpy as np

from aokiro_voice.vad import StreamingSileroVAD
from aokiro_voice.wake_word import extract_wake_command


def test_wake_word_bare_triggers() -> None:
    for phrase in ("Aokiro", "Hey Aokiro!", "ok okiro", "Hey ao kiro", "ok hero", "oh hero"):
        res = extract_wake_command(phrase, wake_word="aokiro")
        assert res.triggered is True, phrase
        assert res.command_text == ""


def test_wake_word_one_shot_command_extraction() -> None:
    res = extract_wake_command("Aokiro, open Firefox and check GPU usage", wake_word="aokiro")
    assert res.triggered is True
    assert res.command_text == "open Firefox and check GPU usage"

    res_fuzzy = extract_wake_command("Hey akiro: volume set to 40%", wake_word="aokiro")
    assert res_fuzzy.triggered is True
    assert res_fuzzy.command_text == "volume set to 40%"


def test_wake_word_ignores_unrelated_speech() -> None:
    res = extract_wake_command("Open the terminal and run pytest", wake_word="aokiro")
    assert res.triggered is False
    assert res.command_text == ""


def test_silero_vad_v6_loads_and_scores_silence() -> None:
    vad = StreamingSileroVAD(threshold=0.45, sample_rate=16000)
    assert vad.using_silero is True
    silence = np.zeros(1024, dtype=np.float32)
    prob = vad.speech_probability(silence)
    assert 0.0 <= prob < 0.3
    assert vad.is_speech(silence) is False

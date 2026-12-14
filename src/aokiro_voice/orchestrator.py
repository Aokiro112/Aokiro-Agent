"""Full-duplex local voice agent orchestrator tying Silero VAD, 'aokiro' wake word, QwenPaw, and Piper TTS."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import deque

import numpy as np

from aokiro_voice.audio_io import AudioEngine, compute_4band_levels
from aokiro_voice.bridge_server import BridgeHub
from aokiro_voice.config import AokiroSettings
from aokiro_voice.qwenpaw_client import (
    ChatStreamCallbacks,
    QwenPawClient,
    SentenceStreamChunker,
    clean_text_for_tts,
)
from aokiro_voice.stt import LocalWhisperSTT
from aokiro_voice.tts import LocalPiperTTS
from aokiro_voice.vad import StreamingSileroVAD
from aokiro_voice.wake_word import AokiroWakeWordDetector, extract_wake_command

logger = logging.getLogger(__name__)

_SILENCE_HALLUCINATIONS = frozenset({"thank you", "thanks", "you", "bye", "mm", "hmm", "uh", "um", "yeah", "oh"})


def _is_valid_command_transcript(text: str) -> bool:
    norm = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return len(norm) >= 2 and norm not in _SILENCE_HALLUCINATIONS


class VoiceOrchestrator:
    """Coordinates wake word -> VAD/STT -> QwenPaw SSE -> streaming Piper TTS + barge-in."""

    def __init__(self, settings: AokiroSettings, hub: BridgeHub) -> None:
        self.settings = settings
        self.hub = hub
        self.qwenpaw = QwenPawClient(
            base_url=settings.qwenpaw_base_url,
            session_id=settings.qwenpaw_session_id,
        )
        self.vad = StreamingSileroVAD(
            threshold=settings.vad_threshold,
            sample_rate=settings.sample_rate,
        )
        self.stt = LocalWhisperSTT(
            model_size=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            cpu_threads=settings.whisper_cpu_threads,
            beam_size=settings.whisper_beam_size,
            language=settings.whisper_language,
        )
        self.wake_detector = AokiroWakeWordDetector(
            stt=self.stt,
            wake_word=settings.wake_word,
            custom_onnx_path=settings.wake_custom_onnx,
        )
        self.tts = LocalPiperTTS(settings)
        self.audio = AudioEngine(
            sample_rate=settings.sample_rate,
            frame_samples=512,
            on_output_level=self._on_output_audio_level,
        )

        self._manual_wake_event = asyncio.Event()
        self._cancel_event = asyncio.Event()
        self._active_turn_task: asyncio.Task[str] | None = None
        self._running = False
        self._followup_until = 0.0
        self._last_mic_emit = 0.0

        self.hub.on_trigger_listen = self.trigger_manual_listen
        self.hub.on_stop_turn = self.cancel_current_turn
        self.hub.on_toggle_mute = self._on_mute_changed
        self.hub.on_text_chat = self.run_text_turn

    def _on_output_audio_level(self, rms: float, bands: list[float]) -> None:
        self.hub.broadcast_threadsafe(
            "audio_level",
            {"source": "tts", "rms": rms, "bands": bands},
        )

    async def _on_mute_changed(self, muted: bool) -> None:
        if muted:
            await self.cancel_current_turn()

    async def trigger_manual_listen(self) -> None:
        """Triggered when user clicks the OpenAI dots UI or presses Alt+A."""
        if self.hub.state in ("thinking", "tool_use", "speaking"):
            await self.cancel_current_turn()
        self.hub.muted = False
        self._manual_wake_event.set()

    async def cancel_current_turn(self) -> None:
        """Stop active TTS playback and cancel in-flight QwenPaw generation."""
        self._cancel_event.set()
        self.audio.interrupt_playback()
        await self.qwenpaw.stop_chat()
        if self._active_turn_task and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        await self.hub.set_state("idle")

    async def run_text_turn(self, text: str) -> str:
        """Process a user prompt (from voice STT or text input) through QwenPaw + optional TTS."""
        if self._active_turn_task and not self._active_turn_task.done():
            await self.cancel_current_turn()

        self._cancel_event.clear()
        self.audio.reset_playback_interrupt()
        self.hub.last_transcript = text
        await self.hub.broadcast("transcript", {"text": text})
        await self.hub.set_state("thinking")

        task = asyncio.create_task(self._execute_turn(text))
        self._active_turn_task = task
        try:
            return await task
        except asyncio.CancelledError:
            return ""
        finally:
            if self._active_turn_task is task:
                self._active_turn_task = None

    async def _execute_turn(self, text: str) -> str:
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        chunker = SentenceStreamChunker()
        tts_available = self.tts.is_available()

        async def tts_worker() -> None:
            if not tts_available:
                while True:
                    item = await sentence_queue.get()
                    if item is None:
                        break
                return

            first_spoken = False
            while True:
                sentence = await sentence_queue.get()
                if sentence is None or self._cancel_event.is_set():
                    break
                if not first_spoken:
                    first_spoken = True
                    await self.hub.set_state("speaking")
                try:
                    pcm, sr = await self.tts.synthesize(sentence)
                    if self._cancel_event.is_set():
                        break
                    ok = await self.audio.play_pcm(pcm, sr)
                    if not ok:
                        break
                except Exception as exc:
                    logger.warning("TTS synthesis/playback error: %s", exc)

        async def on_delta(delta: str) -> None:
            if self._cancel_event.is_set():
                return
            for sentence in chunker.feed(delta):
                await sentence_queue.put(sentence)

        async def on_tool_start(name: str, _data: dict) -> None:
            self.hub.active_tool = name
            await self.hub.set_state("tool_use", detail=name)
            await self.hub.broadcast("tool_start", {"tool": name})

        async def on_tool_finish(name: str) -> None:
            self.hub.active_tool = ""
            await self.hub.broadcast("tool_finish", {"tool": name})
            if not self._cancel_event.is_set():
                await self.hub.set_state("thinking")

        speaker_task = asyncio.create_task(tts_worker())
        reply = ""
        try:
            reply = await self.qwenpaw.stream_chat(
                text,
                ChatStreamCallbacks(
                    on_text_delta=on_delta,
                    on_tool_start=on_tool_start,
                    on_tool_finish=on_tool_finish,
                ),
            )
            tail = chunker.flush()
            if tail and not self._cancel_event.is_set():
                await sentence_queue.put(tail)
        except Exception as exc:
            logger.error("QwenPaw turn error: %s", exc)
            await self.hub.set_state("error", detail=str(exc))
            fallback = clean_text_for_tts(
                "I could not reach QwenPaw right now. Please make sure Ollama and QwenPaw are running."
            )
            await sentence_queue.put(fallback)
        finally:
            await sentence_queue.put(None)
            await speaker_task
            self.audio.clear_mic_queue()

        if reply:
            self.hub.last_response = reply
            await self.hub.broadcast("response", {"text": reply})

        if not self._cancel_event.is_set():
            self._followup_until = time.monotonic() + self.settings.followup_seconds
        await self.hub.set_state("idle")
        return reply

    def _transcribe_command(self, audio_float32: np.ndarray) -> str:
        """Transcribe user command, translating Hindi/Hinglish speech cleanly to English when enabled."""
        if self.settings.whisper_translate_commands:
            return self.stt.transcribe(
                audio_float32,
                language=None,
                task="translate",
                use_default_language=False,
            )
        return self.stt.transcribe(audio_float32)

    async def _capture_utterance(
        self,
        *,
        max_wait_start_s: float,
        max_duration_s: float,
        silence_timeout_s: float,
        min_speech_frames: int = 6,
        emit_levels: bool = True,
    ) -> np.ndarray | None:
        """Capture one VAD-segmented utterance from the microphone."""
        frame_dur = 512.0 / self.settings.sample_rate  # 0.032s
        pre_roll: deque[np.ndarray] = deque(maxlen=16)
        captured: list[np.ndarray] = []
        started = False
        speech_frames = 0
        silence_elapsed = 0.0
        total_elapsed = 0.0
        wait_elapsed = 0.0

        self.vad.reset()
        while self._running:
            if self.hub.muted:
                await asyncio.sleep(0.05)
                return None

            if not started and self._manual_wake_event.is_set():
                # Manual trigger resets waiting clock
                self._manual_wake_event.clear()
                wait_elapsed = 0.0

            try:
                frame = await asyncio.wait_for(self.audio.read_mic_frame(), timeout=0.15)
            except asyncio.TimeoutError:
                wait_elapsed += 0.15
                if not started and wait_elapsed >= max_wait_start_s:
                    return None
                continue

            # Ignore mic energy immediately after TTS stops to avoid echo self-trigger
            if self.audio.recently_played:
                continue

            if emit_levels:
                now = time.monotonic()
                if now - self._last_mic_emit >= 0.033:
                    self._last_mic_emit = now
                    rms, bands = compute_4band_levels(frame, self.settings.sample_rate)
                    await self.hub.broadcast(
                        "audio_level",
                        {"source": "mic", "rms": rms, "bands": bands},
                    )

            # Fast custom ONNX wake word hook if user supplies an aokiro.onnx later
            if not started and self.wake_detector._oww_model is not None:
                pcm16 = np.clip(frame * 32767.0, -32768, 32767).astype(np.int16)
                if self.wake_detector.check_onnx_chunk(pcm16):
                    return np.array([], dtype=np.float32)  # Bare wake signal

            is_speech = self.vad.is_speech(frame)

            if not started:
                pre_roll.append(frame)
                if is_speech:
                    started = True
                    speech_frames = 1
                    captured.extend(pre_roll)
                    captured.append(frame)
                    total_elapsed = len(captured) * frame_dur
                else:
                    wait_elapsed += frame_dur
                    if wait_elapsed >= max_wait_start_s:
                        return None
            else:
                captured.append(frame)
                total_elapsed += frame_dur
                if is_speech:
                    speech_frames += 1
                    silence_elapsed = 0.0
                else:
                    silence_elapsed += frame_dur

                if silence_elapsed >= silence_timeout_s or total_elapsed >= max_duration_s:
                    break

        if not captured or speech_frames < min_speech_frames:
            return None
        return np.concatenate(captured)

    async def _barge_in_watcher(self) -> None:
        """Monitor mic during TTS playback; interrupt if user speaks steadily."""
        speech_ms = 0.0
        frame_ms = 1000.0 * 512.0 / self.settings.sample_rate
        while self._running:
            if not self.settings.barge_in_enabled or not self.audio.is_playing or self.hub.muted:
                speech_ms = 0.0
                await asyncio.sleep(0.06)
                continue
            try:
                frame = await asyncio.wait_for(self.audio.read_mic_frame(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            # Require a slightly stronger voice signal over speaker bleed
            prob = self.vad.speech_probability(frame)
            rms = float(np.sqrt(np.mean(frame * frame)))
            if prob >= max(0.62, self.settings.vad_threshold + 0.15) and rms >= 0.025:
                speech_ms += frame_ms
                if speech_ms >= self.settings.barge_in_ms:
                    logger.info("User barge-in detected; stopping playback.")
                    await self.cancel_current_turn()
                    self._manual_wake_event.set()
                    speech_ms = 0.0
            else:
                speech_ms = max(0.0, speech_ms - frame_ms * 0.5)

    async def run(self) -> None:
        """Main continuous loop: idle wake-word -> listening -> QwenPaw -> speaking -> follow-up."""
        self._running = True
        loop = asyncio.get_running_loop()
        self.hub.bind_loop(loop)

        # Warm Whisper model off the event loop so first wake response is snappy
        await asyncio.to_thread(self.stt.load)
        mic_ok = self.audio.start_input(loop)
        if not mic_ok:
            logger.warning("No microphone active. Bridge remains online for UI/text chat.")
            while self._running:
                await asyncio.sleep(0.5)
            return

        barge_task = asyncio.create_task(self._barge_in_watcher())
        try:
            await self.hub.set_state("idle")
            while self._running:
                if self.hub.muted:
                    await asyncio.sleep(0.1)
                    continue

                # Wait if a turn is currently processing
                if self._active_turn_task and not self._active_turn_task.done():
                    await asyncio.sleep(0.08)
                    continue

                in_followup = time.monotonic() < self._followup_until

                # 1. Manual wake button / hotkey or active follow-up conversation window
                if self._manual_wake_event.is_set() or in_followup:
                    was_manual = self._manual_wake_event.is_set()
                    self._manual_wake_event.clear()
                    await self.hub.set_state("listening")
                    if was_manual:
                        await self.audio.play_wake_chime()
                        self.audio.clear_mic_queue()

                    cmd_audio = await self._capture_utterance(
                        max_wait_start_s=6.0 if was_manual else max(1.0, self._followup_until - time.monotonic()),
                        max_duration_s=self.settings.max_utterance_s,
                        silence_timeout_s=self.settings.silence_timeout_s,
                        min_speech_frames=8,
                        emit_levels=True,
                    )
                    if cmd_audio is None or cmd_audio.size == 0:
                        self._followup_until = 0.0
                        await self.hub.set_state("idle")
                        continue

                    await self.hub.set_state("thinking")
                    transcript = await asyncio.to_thread(self._transcribe_command, cmd_audio)
                    if not _is_valid_command_transcript(transcript):
                        await self.hub.set_state("idle")
                        continue
                    wake_check = extract_wake_command(transcript, wake_word=self.settings.wake_word)
                    if wake_check.triggered and not wake_check.command_text:
                        logger.info("Wake word refresh inside active window (%r)", transcript)
                        await self.audio.play_wake_chime()
                        self.audio.clear_mic_queue()
                        self._followup_until = time.monotonic() + max(6.0, self.settings.followup_seconds)
                        continue
                    clean_prompt = wake_check.command_text if wake_check.triggered else transcript
                    logger.info("Voice command transcript: %r", clean_prompt)
                    await self.run_text_turn(clean_prompt)
                    continue

                # 2. Idle wake-word detection loop ("aokiro")
                utt = await self._capture_utterance(
                    max_wait_start_s=0.6,
                    max_duration_s=3.2,
                    silence_timeout_s=0.55,
                    min_speech_frames=5,
                    emit_levels=False,
                )
                if utt is None:
                    continue

                if utt.size == 0:
                    # Custom ONNX wake triggered
                    self._manual_wake_event.set()
                    continue

                result = await asyncio.to_thread(self.wake_detector.detect_utterance, utt)
                if not result.triggered:
                    continue

                logger.info("Wake word '%s' triggered (%r)", result.matched_token, result.raw_transcript)
                await self.audio.play_wake_chime()
                self.audio.clear_mic_queue()

                if result.command_text:
                    # Re-decode one-shot speech with translate=True if Hinglish/Hindi words are present
                    cmd_text = result.command_text
                    if self.settings.whisper_translate_commands:
                        translated = await asyncio.to_thread(self._transcribe_command, utt)
                        t_match = extract_wake_command(translated, wake_word=self.settings.wake_word)
                        if t_match.triggered and _is_valid_command_transcript(t_match.command_text):
                            cmd_text = t_match.command_text
                    if _is_valid_command_transcript(cmd_text):
                        logger.info("One-shot command transcript: %r", cmd_text)
                        await self.run_text_turn(cmd_text)
                    else:
                        self._manual_wake_event.set()
                else:
                    # Bare "Aokiro" -> open active listening window
                    self._manual_wake_event.set()
        finally:
            self._running = False
            barge_task.cancel()
            self.audio.stop_input()
            await self.qwenpaw.close()

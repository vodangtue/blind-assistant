"""Interruptible Vietnamese Audio Manager (TTS, Safety Interrupt, Radar Beeps, STT).

Key guarantees:
- Non-blocking: TTS synthesis & playback run on a dedicated daemon worker thread.
- Hard Interrupt: `interrupt()` stops active Agent speech immediately (<20ms) and
  clears stale queued agent utterances so Safety Interrupt warnings play first.
- Graceful Offline Fallback: Caches synthesized MP3s in memory and falls back to
  synthesized alert tones + console output if `edge-tts` or internet is unavailable.
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

PRIORITY_SAFETY = 0
PRIORITY_RADAR = 1
PRIORITY_AGENT = 2

try:
    import pygame

    _PYGAME_AVAILABLE = True
except Exception:
    _PYGAME_AVAILABLE = False

try:
    import edge_tts

    _EDGE_TTS_AVAILABLE = True
except Exception:
    _EDGE_TTS_AVAILABLE = False


@dataclass(order=True)
class _SpeechItem:
    priority: int
    seq: int
    generation: int
    text: str = field(compare=False)
    source: str = field(compare=False)  # "safety" | "radar" | "agent"
    rate: str = field(compare=False)


class AudioManager:
    """Thread-safe audio manager supporting Safety Interrupts and Radar tones."""

    def __init__(self, voice: str = config.TTS_VOICE) -> None:
        self.voice = voice
        self._lock = threading.Lock()
        self._queue: "queue.PriorityQueue[_SpeechItem]" = queue.PriorityQueue()
        self._seq: int = 0
        self._generation: int = 0

        self._is_speaking: bool = False
        self._current_source: Optional[str] = None
        self._last_spoken: str = ""
        self._interrupt_event = threading.Event()
        self._running = False
        self._worker: Optional[threading.Thread] = None

        # Audio cache: (text, rate) -> MP3 bytes (helps offline & reduces latency)
        self._tts_cache: Dict[Tuple[str, str], bytes] = {}
        self._beep_cache: Dict[int, "pygame.mixer.Sound"] = {}
        self._last_radar_beep_ts: float = 0.0

        self._mixer_ready = False
        self._beep_channel = None
        self._init_mixer()

    def _init_mixer(self) -> None:
        if not _PYGAME_AVAILABLE:
            logger.warning("pygame is not installed; audio playback will be muted.")
            return
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=24000, size=-16, channels=1, buffer=512)
            pygame.mixer.set_num_channels(4)
            self._beep_channel = pygame.mixer.Channel(1)
            self._mixer_ready = True
            logger.info("pygame.mixer initialized for interruptible audio.")
        except Exception as exc:
            logger.warning("Failed to initialize pygame.mixer (%s); running headless audio.", exc)
            self._mixer_ready = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(
            target=self._worker_loop, name="AudioManagerThread", daemon=True
        )
        self._worker.start()

    def stop(self) -> None:
        self._running = False
        self.interrupt()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        if self._mixer_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self._mixer_ready = False

    # ------------------------------------------------------------------
    # State Queries
    # ------------------------------------------------------------------
    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def is_agent_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking and self._current_source == "agent"

    @property
    def last_spoken(self) -> str:
        with self._lock:
            return self._last_spoken

    # ------------------------------------------------------------------
    # Public Speech & Interrupt API
    # ------------------------------------------------------------------
    def interrupt(self) -> None:
        """Immediately halt active speech playback and discard pending utterances."""
        with self._lock:
            self._generation += 1
            self._interrupt_event.set()
            # Drain all queued items
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break

        if self._mixer_ready:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

    def safety_interrupt_speak(self, text: str) -> None:
        """Hard-interrupt any active speech (especially Agent TTS) and speak urgent warning."""
        if not text:
            return
        self.interrupt()
        self.play_tone(freq_hz=1150, duration_ms=90)
        self._enqueue(text, priority=PRIORITY_SAFETY, source="safety", rate=config.TTS_SAFETY_RATE)

    def speak_safety(self, text: str, urgent: bool = False) -> None:
        """Speak an obstacle warning. If `urgent`, interrupts current speech."""
        if not text:
            return
        if urgent:
            self.safety_interrupt_speak(text)
        else:
            # Don't cut off an urgent safety message, and skip if already busy with safety
            with self._lock:
                if self._is_speaking and self._current_source == "safety":
                    return
            self._enqueue(text, priority=PRIORITY_SAFETY, source="safety", rate=config.TTS_SAFETY_RATE)

    def speak_radar(self, text: str) -> None:
        """Speak directional Radar guidance without blocking urgent safety alerts."""
        if not text:
            return
        with self._lock:
            if self._is_speaking and self._current_source in {"safety", "agent"}:
                return
        self._enqueue(text, priority=PRIORITY_RADAR, source="radar", rate=config.TTS_RATE)

    def speak_agent(self, text: str) -> None:
        """Speak Loop 2 Conversational Agent response (interruptible by Loop 1)."""
        if not text:
            return
        self._enqueue(text, priority=PRIORITY_AGENT, source="agent", rate=config.TTS_RATE)

    def _enqueue(self, text: str, priority: int, source: str, rate: str) -> None:
        with self._lock:
            self._seq += 1
            item = _SpeechItem(
                priority=priority,
                seq=self._seq,
                generation=self._generation,
                text=text.strip(),
                source=source,
                rate=rate,
            )
            self._queue.put(item)

    # ------------------------------------------------------------------
    # Radar Beep Feedback (Non-blocking on dedicated mixer channel)
    # ------------------------------------------------------------------
    def maybe_play_radar_beep(self, interval_sec: Optional[float], freq_hz: Optional[int]) -> None:
        """Play a short directional radar beep if `interval_sec` has elapsed."""
        if interval_sec is None or freq_hz is None:
            return
        now = time.monotonic()
        if (now - self._last_radar_beep_ts) < interval_sec:
            return
        self._last_radar_beep_ts = now
        self.play_tone(freq_hz=freq_hz, duration_ms=65)

    def play_tone(self, freq_hz: int = 880, duration_ms: int = 70, volume: float = 0.35) -> None:
        """Play a short synthesized sine-wave tone without interrupting TTS music."""
        if not self._mixer_ready or self._beep_channel is None:
            return
        # Bucket frequencies to nearest 40 Hz to reuse cached Sound objects
        bucket_hz = int(round(freq_hz / 40.0) * 40)
        sound = self._beep_cache.get(bucket_hz)
        if sound is None:
            sound = self._synthesize_tone(bucket_hz, duration_ms, volume)
            if sound is not None:
                self._beep_cache[bucket_hz] = sound
        if sound is not None:
            try:
                self._beep_channel.play(sound)
            except Exception:
                pass

    @staticmethod
    def _synthesize_tone(
        freq_hz: int, duration_ms: int, volume: float
    ) -> Optional["pygame.mixer.Sound"]:
        if not _PYGAME_AVAILABLE:
            return None
        try:
            sample_rate = 24000
            n_samples = max(1, int(sample_rate * (duration_ms / 1000.0)))
            t = np.linspace(0.0, duration_ms / 1000.0, n_samples, endpoint=False)
            wave = np.sin(2.0 * math.pi * freq_hz * t)

            # Smooth 5ms fade-in/out envelope to prevent clicks
            fade = min(n_samples // 4, int(sample_rate * 0.005))
            if fade > 0:
                env = np.ones(n_samples, dtype=np.float32)
                env[:fade] = np.linspace(0.0, 1.0, fade)
                env[-fade:] = np.linspace(1.0, 0.0, fade)
                wave = wave * env

            pcm = np.clip(wave * volume * 32767.0, -32768, 32767).astype(np.int16)
            return pygame.mixer.Sound(buffer=pcm.tobytes())
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Worker Thread: Synthesis + Interruptible Playback
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        while self._running:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue

            with self._lock:
                if item.generation != self._generation:
                    continue
                self._interrupt_event.clear()
                self._is_speaking = True
                self._current_source = item.source
                self._last_spoken = item.text

            try:
                self._speak_item(item)
            except Exception as exc:
                logger.warning("TTS playback error: %s", exc)
            finally:
                with self._lock:
                    self._is_speaking = False
                    self._current_source = None

    def _speak_item(self, item: _SpeechItem) -> None:
        logger.info("[TTS:%s] %s", item.source.upper(), item.text)

        audio_bytes = self._get_or_synthesize_mp3(item.text, item.rate)

        # Abort if interrupted during synthesis
        with self._lock:
            if item.generation != self._generation or not self._running:
                return

        if audio_bytes is None or not self._mixer_ready:
            # Offline / headless fallback: emit tone for safety & log transcript
            if item.source == "safety":
                self.play_tone(freq_hz=1000, duration_ms=120)
            return

        try:
            buf = io.BytesIO(audio_bytes)
            pygame.mixer.music.load(buf, "mp3")
            pygame.mixer.music.play()

            # Poll playback at 25ms resolution so `interrupt()` cuts speech immediately
            while pygame.mixer.music.get_busy():
                if self._interrupt_event.is_set() or not self._running:
                    pygame.mixer.music.stop()
                    break
                time.sleep(0.025)
        except Exception as exc:
            logger.warning("pygame.mixer.music playback failed: %s", exc)

    def _get_or_synthesize_mp3(self, text: str, rate: str) -> Optional[bytes]:
        cache_key = (text, rate)
        cached = self._tts_cache.get(cache_key)
        if cached is not None:
            return cached

        if not _EDGE_TTS_AVAILABLE:
            return None

        try:
            mp3_bytes = asyncio.run(self._edge_tts_synthesize(text, rate))
            if mp3_bytes:
                # Keep cache bounded
                if len(self._tts_cache) > 128:
                    self._tts_cache.pop(next(iter(self._tts_cache)))
                self._tts_cache[cache_key] = mp3_bytes
            return mp3_bytes
        except Exception as exc:
            logger.warning("edge-tts synthesis failed (offline?): %s", exc)
            return None

    async def _edge_tts_synthesize(self, text: str, rate: str) -> bytes:
        communicate = edge_tts.Communicate(text=text, voice=self.voice, rate=rate)
        chunks = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                chunks.extend(chunk["data"])
        return bytes(chunks)


# ---------------------------------------------------------------------------
# Vietnamese Speech-to-Text Helper (with graceful fallback to CLI text)
# ---------------------------------------------------------------------------
def listen_vietnamese(
    timeout: float = config.STT_TIMEOUT_SEC,
    phrase_time_limit: float = config.STT_PHRASE_LIMIT_SEC,
) -> Tuple[Optional[str], Optional[str]]:
    """Capture Vietnamese speech from the default microphone.

    Returns (transcript, error_message). On failure (missing package, no mic,
    timeout, or offline), returns (None, reason) so callers can fall back to text.
    """
    try:
        import speech_recognition as sr
    except Exception:
        return None, "SpeechRecognition chưa được cài đặt"

    recognizer = sr.Recognizer()
    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(
                source, timeout=timeout, phrase_time_limit=phrase_time_limit
            )
    except Exception as exc:
        return None, f"Không thể truy cập micro ({exc})"

    try:
        text = recognizer.recognize_google(audio, language=config.STT_LANGUAGE)
        return text.strip(), None
    except sr.UnknownValueError:
        return None, "Không nhận diện được giọng nói"
    except Exception as exc:
        return None, f"Lỗi nhận diện giọng nói ({exc})"

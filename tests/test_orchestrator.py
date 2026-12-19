"""End-to-end Orchestrator state machine test with mocked audio, wakeword, and Gemini Live session."""

from __future__ import annotations

import asyncio

import pytest

from ai_speaker.ai.gemini_live import LiveSessionCallbacks
from ai_speaker.audio.capture import PreRollRingBuffer
from ai_speaker.config import AppConfig
from ai_speaker.core.orchestrator import AiSpeakerOrchestrator
from ai_speaker.core.state import SpeakerState
from ai_speaker.wakeword.base import WakeWordEngine, WakeWordMatch


class FakeCapture:
    def __init__(self) -> None:
        self.preroll = PreRollRingBuffer(16000, 500)
        self.frame_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.muted = False

    def start(self, loop) -> None:
        pass

    def stop(self) -> None:
        pass

    def set_muted(self, muted: bool) -> None:
        self.muted = muted


class FakePlayer:
    def __init__(self) -> None:
        self.chimes: list[str] = []
        self.pcm_chunks: list[bytes] = []
        self.flush_count = 0
        self.is_playing = False

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def play_chime(self, kind: str = "wake") -> None:
        self.chimes.append(kind)

    def enqueue_pcm(self, pcm_bytes: bytes, sample_rate: int | None = None) -> None:
        self.pcm_chunks.append(pcm_bytes)
        self.is_playing = True

    def flush(self) -> None:
        self.flush_count += 1
        self.is_playing = False


class FakeMedia:
    def __init__(self) -> None:
        self.voice_paused = False

    def pause_for_voice(self) -> None:
        self.voice_paused = True

    def resume_after_voice(self) -> None:
        self.voice_paused = False

    def stop(self) -> dict:
        return {"ok": True}

    def status(self) -> dict:
        return {"playing": False, "paused": False, "file": None}


class FakeHw:
    def __init__(self) -> None:
        self.connected = False
        self.led_history: list[SpeakerState] = []

    def connect(self) -> bool:
        return False

    def close(self) -> None:
        pass

    def set_state_led(self, state: SpeakerState) -> None:
        self.led_history.append(state)

    def get_doa(self):
        return None

    def is_hardware_muted(self):
        return False


class FakeWakeWord(WakeWordEngine):
    def __init__(self) -> None:
        self.triggered = False

    def initialize(self) -> None:
        pass

    def process_pcm16(self, pcm_bytes: bytes):
        if not self.triggered and pcm_bytes.startswith(b"WAKE"):
            self.triggered = True
            return WakeWordMatch(keyword="헤이 버니")
        return None

    def reset(self) -> None:
        pass


class FakeLiveSession:
    def __init__(self, _cfg, _reg, callbacks: LiveSessionCallbacks) -> None:
        self.callbacks = callbacks
        self.is_open = False
        self.sent_audio: list[bytes] = []

    async def open(self) -> None:
        self.is_open = True

    async def send_audio(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        self.sent_audio.append(pcm_bytes)

    async def send_text(self, text: str) -> None:
        pass

    async def close(self) -> None:
        self.is_open = False


@pytest.mark.asyncio
async def test_orchestrator_wake_barge_in_and_followup_timeout():
    cfg = AppConfig()
    cfg.audio.barge_in_enabled = True
    cfg.audio.neural_aec_enabled = False
    cfg.mcp_servers = []
    cfg.rakazo.enabled = False
    cfg.philips_hue.enabled = False
    cfg.spotify.enabled = False
    cfg.gemini.no_speech_timeout_sec = 0.15
    cfg.gemini.followup_timeout_sec = 0.15

    capture = FakeCapture()
    player = FakePlayer()
    media = FakeMedia()
    hw = FakeHw()
    ww = FakeWakeWord()
    created_sessions: list[FakeLiveSession] = []

    def session_factory(gcfg, reg, cbs):
        s = FakeLiveSession(gcfg, reg, cbs)
        created_sessions.append(s)
        return s

    orch = AiSpeakerOrchestrator(
        config=cfg,
        wakeword_enabled=True,
        capture=capture,
        player=player,
        media=media,
        hw=hw,
        wakeword=ww,
        session_factory=session_factory,
    )

    runner = asyncio.create_task(orch.run())
    await asyncio.sleep(0.05)

    # 1. Trigger wake word -> should pause media, play wake chime, enter LISTENING
    capture.preroll.append(b"\x10\x00" * 100)
    await capture.frame_queue.put(b"WAKE" + b"\x00" * 636)
    await asyncio.sleep(0.05)

    assert len(created_sessions) == 1
    assert orch.state == SpeakerState.LISTENING
    assert media.voice_paused is True
    assert "wake" in player.chimes
    # Pre-roll audio should have been forwarded
    assert len(created_sessions[0].sent_audio) >= 1

    # 2. Model streams audio -> SPEAKING
    created_sessions[0].callbacks.on_audio_chunk(b"\x22\x00" * 200)
    assert orch.state == SpeakerState.SPEAKING
    assert player.is_playing is True

    # 3. User interrupts (Barge-in) -> player flushed & back to LISTENING
    created_sessions[0].callbacks.on_interrupted()
    assert player.flush_count >= 1
    assert player.is_playing is False
    assert orch.state == SpeakerState.LISTENING

    # 4. Follow-up silence timeout -> session closed, IDLE, media resumed
    await asyncio.sleep(0.35)
    assert orch.state == SpeakerState.IDLE
    assert created_sessions[0].is_open is False
    assert media.voice_paused is False
    assert "end" in player.chimes

    orch.request_stop()
    await runner


@pytest.mark.asyncio
async def test_orchestrator_waits_for_post_tool_announcement_and_drops_duplicate_turn():
    cfg = AppConfig()
    cfg.audio.barge_in_enabled = False
    cfg.audio.neural_aec_enabled = False
    cfg.mcp_servers = []
    cfg.rakazo.enabled = False
    cfg.philips_hue.enabled = False
    cfg.spotify.enabled = False
    cfg.gemini.no_speech_timeout_sec = 5.0
    cfg.gemini.followup_timeout_sec = 5.0

    capture = FakeCapture()
    player = FakePlayer()
    media = FakeMedia()
    hw = FakeHw()
    ww = FakeWakeWord()
    created_sessions: list[FakeLiveSession] = []

    def session_factory(gcfg, reg, cbs):
        s = FakeLiveSession(gcfg, reg, cbs)
        created_sessions.append(s)
        return s

    orch = AiSpeakerOrchestrator(
        config=cfg,
        wakeword_enabled=True,
        capture=capture,
        player=player,
        media=media,
        hw=hw,
        wakeword=ww,
        session_factory=session_factory,
    )

    runner = asyncio.create_task(orch.run())
    await asyncio.sleep(0.05)

    # Trigger wake word
    await capture.frame_queue.put(b"WAKE" + b"\x00" * 636)
    await asyncio.sleep(0.05)
    session = created_sessions[0]
    assert orch.state == SpeakerState.LISTENING

    # Tool (e.g. spotify_play) starts and requests end_conversation
    session.callbacks.on_tool_start("spotify_play")
    orch._request_end_conversation()
    # Immediate empty turn_complete before Gemini speaks must NOT close session prematurely
    session.callbacks.on_turn_complete()
    await asyncio.sleep(0.15)
    assert session.is_open is True
    assert orch.state == SpeakerState.LISTENING

    # Mic audio must be gated once end_conversation is requested
    sent_before = len(session.sent_audio)
    await capture.frame_queue.put(b"\x01\x00" * 320)
    await asyncio.sleep(0.05)
    assert len(session.sent_audio) == sent_before

    # Now Gemini speaks its single confirmation
    session.callbacks.on_audio_chunk(b"\x33\x00" * 100)
    assert orch.state == SpeakerState.SPEAKING
    session.callbacks.on_turn_complete()
    assert orch._end_turn_completed is True

    # A duplicate second turn from Gemini while first confirmation drains must be dropped
    chunks_after_first = len(player.pcm_chunks)
    session.callbacks.on_audio_chunk(b"\x44\x00" * 100)
    assert len(player.pcm_chunks) == chunks_after_first

    # Once playback finishes, session closes promptly
    player.is_playing = False
    await asyncio.sleep(0.15)
    assert session.is_open is False
    assert orch.state == SpeakerState.IDLE

    orch.request_stop()
    await runner

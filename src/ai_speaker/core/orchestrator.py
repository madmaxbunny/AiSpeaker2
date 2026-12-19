"""Main AI Speaker Orchestrator: state machine, wake word, Live session, Audio Focus, LEDs."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from ai_speaker.ai.gemini_live import GeminiLiveSession, LiveSessionCallbacks
from ai_speaker.audio.capture import AudioCapture
from ai_speaker.audio.diagnostics import AudioDiagnosticsTap
from ai_speaker.audio.media import LocalMediaPlayer
from ai_speaker.audio.neural_aec import BluetoothNeuralAEC
from ai_speaker.audio.playback import FlushableAudioPlayer
from ai_speaker.config import AppConfig
from ai_speaker.core.state import SpeakerState
from ai_speaker.hardware.xvf3800 import XVF3800Controller
from ai_speaker.tools.local_tools import register_local_tools
from ai_speaker.tools.mcp_bridge import McpBridgeManager
from ai_speaker.tools.philips_hue import register_philips_hue_tools
from ai_speaker.tools.rakazo_bridge import RakazoBridge, register_rakazo_tools
from ai_speaker.tools.registry import ToolRegistry
from ai_speaker.tools.spotify import SpotifyController, register_spotify_tools
from ai_speaker.wakeword.base import WakeWordEngine
from ai_speaker.wakeword.sherpa_kws import SherpaKoreanWakeWord

logger = logging.getLogger(__name__)


class AiSpeakerOrchestrator:
    """Coordinates continuous audio capture, wake word detection, Gemini Live sessions, and tools."""

    def __init__(
        self,
        config: AppConfig,
        wakeword_enabled: bool = True,
        capture: AudioCapture | None = None,
        player: FlushableAudioPlayer | None = None,
        media: LocalMediaPlayer | None = None,
        hw: XVF3800Controller | None = None,
        wakeword: WakeWordEngine | None = None,
        session_factory: Callable[[GeminiConfigLike, ToolRegistry, LiveSessionCallbacks], Any] | None = None,
    ) -> None:
        self.config = config
        self.wakeword_enabled = wakeword_enabled and (config.wakeword.engine.lower() != "none")
        self.state = SpeakerState.IDLE

        self.diagnostics = AudioDiagnosticsTap(
            output_dir=config.resolve_path(config.diagnostics.output_dir),
            sample_rate=config.audio.hardware_output_rate,
            enabled=config.diagnostics.enabled,
            max_files=config.diagnostics.max_files,
        )
        self.capture = capture or AudioCapture(config.audio)
        self.player = player or FlushableAudioPlayer(config.audio, diagnostics=self.diagnostics)
        self.media = media or LocalMediaPlayer(
            config.audio.media_dir,
            aliases=config.audio.media_aliases,
        )
        self.hw = hw or XVF3800Controller(
            vendor_id=config.hardware.vendor_id,
            product_id=config.hardware.product_id,
            led_brightness=config.hardware.led_brightness,
            enabled=config.hardware.xvf3800_enabled,
        )
        self.wakeword: WakeWordEngine | None = wakeword
        self.neural_aec = BluetoothNeuralAEC(
            model_dir=config.resolve_path(config.audio.neural_aec_model_dir),
            sample_rate=config.audio.input_sample_rate,
            initial_delay_ms=config.audio.neural_aec_initial_delay_ms,
            enabled=config.audio.neural_aec_enabled,
        )
        self._neural_aec_was_active = False
        self._session_factory = session_factory or GeminiLiveSession

        self.registry = ToolRegistry()
        self.mcp_manager = McpBridgeManager(config.mcp_servers)
        self.rakazo_bridge: RakazoBridge | None = None
        self.spotify: SpotifyController | None = None
        self._timer_tasks: list[asyncio.Task] = []

        self._session: Any | None = None
        self._stop_event = asyncio.Event()
        self._end_session_requested = False
        self._end_session_requested_at = 0.0
        self._end_response_received = False
        self._end_turn_completed = False
        self._session_started_at = 0.0
        self._last_activity_at = 0.0
        self._playback_ended_at = 0.0
        self._had_model_response = False
        self._pending_announcements: deque[str] = deque()

    def _set_state(self, new_state: SpeakerState) -> None:
        if self.state == new_state:
            return
        logger.info("State: %s -> %s", self.state.value, new_state.value)
        self.state = new_state
        self.hw.set_state_led(new_state)

    def request_stop(self) -> None:
        self._stop_event.set()

    def _is_music_playing(self) -> bool:
        local_playing = bool(self.media.status().get("playing"))
        spotify_playing = bool(
            self.spotify is not None and self.spotify.soloist.state.is_playing
        )
        return local_playing or spotify_playing

    def _sync_capture_profile(self) -> None:
        """Switch mic channel dynamically: FL linear raw mic (3,0) during music, FR ASR beam when quiet/talking."""
        music_in_idle = self.state == SpeakerState.IDLE and self._is_music_playing()
        if hasattr(self.capture, "set_active_channel"):
            if music_in_idle:
                # FL (ch0) = XVF3800 linear raw mic (3,0): 360-deg pickup, +4.7dB better WebRTC AEC3
                self.capture.set_active_channel(0, gain=3.0)
            else:
                # FR (ch1) = XVF3800 4-mic ASR beamformer for quiet room & active Gemini Live speech
                self.capture.set_active_channel(self.config.audio.input_channel, gain=1.0)
        if self.wakeword is not None and hasattr(self.wakeword, "set_music_playing"):
            self.wakeword.set_music_playing(music_in_idle)
        if not music_in_idle and self._neural_aec_was_active:
            self.neural_aec.reset_stream_state()
        self._neural_aec_was_active = music_in_idle

    def _request_end_conversation(self) -> None:
        logger.info("Tool requested end_conversation; will return to IDLE after turn.")
        self._end_session_requested = True
        self._end_session_requested_at = time.monotonic()
        self._end_response_received = False
        self._end_turn_completed = False

    async def _enqueue_announcement(self, message: str) -> None:
        logger.info("Queued announcement: %s", message)
        self._pending_announcements.append(message)

    async def startup(self) -> None:
        loop = asyncio.get_running_loop()

        # 1. Hardware USB control (LED, DOA, ASR gain, Mute GPI) — optional/graceful
        if self.hw.connect():
            if hasattr(self.hw, "configure_for_asr"):
                self.hw.configure_for_asr(self.config.hardware.asr_gain)
        self.hw.set_state_led(SpeakerState.IDLE)

        # 2. Register Fast-path & Heavy-path tools
        def _on_local_media_play() -> None:
            if self.spotify is not None:
                self.spotify.soloist.cancel_voice_resume()

        self._timer_tasks = register_local_tools(
            self.registry,
            media_player=self.media,
            on_end_conversation=self._request_end_conversation,
            on_timer_fired=self._enqueue_announcement,
            diagnostics=self.diagnostics,
            on_local_media_play=_on_local_media_play,
        )
        register_philips_hue_tools(self.registry, self.config.philips_hue)
        self.spotify = register_spotify_tools(
            self.registry,
            self.config.spotify,
            on_start_playback=self.media.stop,
            on_stop_playback=self.media.stop,
            on_end_conversation=self._request_end_conversation,
        )
        if self.spotify is not None:
            await self.spotify.start()
        self.rakazo_bridge = register_rakazo_tools(
            self.registry,
            self.config.rakazo,
            on_task_completed=self._enqueue_announcement,
        )
        mcp_count = await self.mcp_manager.connect_and_register(self.registry)
        logger.info(
            "ToolRegistry ready: %d total tools (%d from MCP): %s",
            len(self.registry.tool_names),
            mcp_count,
            self.registry.tool_names,
        )

        # 3. Initialize local Korean Wake Word engine if enabled
        if self.wakeword_enabled and self.wakeword is None:
            model_dir = self.config.resolve_path(self.config.wakeword.model_dir)
            vad_path = self.config.resolve_path(self.config.wakeword.vad_model_path)
            self.wakeword = SherpaKoreanWakeWord(
                config=self.config.wakeword,
                model_dir=model_dir,
                vad_model_path=vad_path,
                sample_rate=self.config.audio.input_sample_rate,
            )
            self.wakeword.initialize()

        # 4. Start persistent audio output, input, and optional neural BT AEC streams
        self.player.start()
        self.capture.start(loop)
        self.neural_aec.start()
        logger.info(
            "AI Speaker started (wakeword=%s). Listening...",
            "enabled" if self.wakeword_enabled else "disabled (direct MVP mode)",
        )

    async def run(self) -> None:
        await self.startup()
        mute_task = asyncio.create_task(self._mute_monitor_loop(), name="xvf-mute-monitor")
        try:
            if not self.wakeword_enabled:
                # Direct MVP conversation mode (Phase 1)
                await self._open_live_session(send_preroll=False)

            while not self._stop_event.is_set():
                # Deliver queued Rakazo/Timer announcements only when IDLE
                if self.state == SpeakerState.IDLE and self._pending_announcements:
                    text = self._pending_announcements.popleft()
                    await self._deliver_announcement(text)
                    continue

                try:
                    frame = await asyncio.wait_for(self.capture.frame_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    await self._check_session_timeouts()
                    continue

                if self.state == SpeakerState.MUTED:
                    continue

                if self.state == SpeakerState.IDLE:
                    self._sync_capture_profile()
                    if self.wakeword is not None:
                        ww_frame = (
                            self.neural_aec.process_pcm16(frame)
                            if (self._neural_aec_was_active and self.neural_aec.is_ready)
                            else frame
                        )
                        match = self.wakeword.process_pcm16(ww_frame)
                        if match is not None:
                            logger.info("[wake word 감지] 세션 시작: %s", match.keyword)
                            await self._open_live_session(send_preroll=True)
                else:
                    # Active Gemini Live session: stream 16kHz PCM
                    if self._session is not None and self._session.is_open:
                        if self._should_send_mic_audio():
                            await self._session.send_audio(frame, self.config.audio.input_sample_rate)
                    else:
                        await self._close_live_session(play_end_chime=False)
                    await self._check_session_timeouts()
        finally:
            mute_task.cancel()
            try:
                await mute_task
            except asyncio.CancelledError:
                pass
            await self.shutdown()

    async def _open_live_session(self, send_preroll: bool = True) -> None:
        if self._session is not None and self._session.is_open:
            return

        # Audio Focus: pause local music (e.g. dream.mp3) and Spotify while talking
        local_was_playing = bool(self.media.status().get("playing"))
        self.media.pause_for_voice()
        spotify_was_paused = False
        if self.spotify is not None:
            spotify_was_paused = await self.spotify.soloist.pause_for_voice()
        paused_music = local_was_playing or spotify_was_paused
        if paused_music:
            # Drop pre-pause audio containing music/wakeword bleed so Gemini hears clean Korean speech
            self.capture.preroll.clear()
            send_preroll = False
        # Wake speaker AUX noise-gate immediately so it is 100% awake before AI speaks
        if hasattr(self.player, "start_session_keepalive"):
            self.player.start_session_keepalive()
        self.player.play_chime("wake")
        self._set_state(SpeakerState.LISTENING)
        self._sync_capture_profile()
        self._end_session_requested = False
        self._end_session_requested_at = 0.0
        self._end_response_received = False
        self._end_turn_completed = False
        self._had_model_response = False

        doa = self.hw.get_doa()
        if doa and doa.active_angle_deg is not None:
            logger.info("XVF3800 DOA active speaker angle: %.1f deg", doa.active_angle_deg)

        callbacks = LiveSessionCallbacks(
            on_audio_chunk=self._on_model_audio,
            on_interrupted=self._on_barge_in,
            on_turn_complete=self._on_turn_complete,
            on_tool_start=self._on_tool_start,
            on_text_transcript=lambda txt: logger.info("Gemini transcript: %s", txt),
            on_output_transcript=self.diagnostics.add_transcript_chunk,
        )
        session = self._session_factory(self.config.gemini, self.registry, callbacks)
        try:
            await session.open()
        except Exception as exc:
            logger.error("Failed to open Gemini Live session: %s", exc)
            self.player.play_chime("error")
            if hasattr(self.player, "stop_session_keepalive"):
                self.player.stop_session_keepalive()
            self._set_state(SpeakerState.IDLE)
            self.media.resume_after_voice()
            if self.spotify is not None:
                await self.spotify.soloist.resume_after_voice()
            return

        self._session = session
        now = time.monotonic()
        self._session_started_at = now
        self._last_activity_at = now

        if send_preroll:
            preroll_pcm = self.capture.preroll.snapshot()
            if preroll_pcm:
                await session.send_audio(preroll_pcm, self.config.audio.input_sample_rate)

    async def _close_live_session(self, play_end_chime: bool = True) -> None:
        session = self._session
        self._session = None
        if session is not None:
            await session.close()
        self.player.flush()
        if play_end_chime and self.state != SpeakerState.MUTED:
            self.player.play_chime("end")
        if hasattr(self.player, "stop_session_keepalive"):
            self.player.stop_session_keepalive()
        if self.wakeword is not None:
            self.wakeword.reset()
        if self.state != SpeakerState.MUTED:
            self._set_state(SpeakerState.IDLE)
        self.media.resume_after_voice()
        if self.spotify is not None:
            await self.spotify.soloist.resume_after_voice()

    def _should_send_mic_audio(self) -> bool:
        """Gate mic upload during AI playback or post-tool session wrap-up to prevent echo/re-triggers."""
        if self._end_session_requested:
            return False
        if self.config.audio.barge_in_enabled:
            return True
        if self.state == SpeakerState.SPEAKING or self.player.is_playing:
            self._playback_ended_at = time.monotonic()
            return False
        tail_sec = self.config.audio.echo_tail_ms / 1000.0
        if (time.monotonic() - self._playback_ended_at) < tail_sec:
            return False
        return True

    def _on_model_audio(self, pcm24k_bytes: bytes) -> None:
        if self._end_session_requested and self._end_turn_completed:
            return
        if self._end_session_requested:
            self._end_response_received = True
        self._had_model_response = True
        self._last_activity_at = time.monotonic()
        if self.state != SpeakerState.SPEAKING:
            self._set_state(SpeakerState.SPEAKING)
        self.player.enqueue_pcm(pcm24k_bytes, sample_rate=self.config.audio.output_sample_rate)

    def _on_barge_in(self) -> None:
        if not self.config.audio.barge_in_enabled:
            return
        self.player.flush()
        self._last_activity_at = time.monotonic()
        self._set_state(SpeakerState.LISTENING)

    def _on_tool_start(self, tool_name: str) -> None:
        self._last_activity_at = time.monotonic()
        self._set_state(SpeakerState.THINKING)

    def _on_turn_complete(self) -> None:
        self._last_activity_at = time.monotonic()
        if hasattr(self.player, "finish_turn"):
            self.player.finish_turn()
        if self._end_session_requested and self._end_response_received:
            self._end_turn_completed = True
        if self.state == SpeakerState.SPEAKING or self.state == SpeakerState.THINKING:
            self._set_state(SpeakerState.LISTENING)

    async def _check_session_timeouts(self) -> None:
        if self._session is None or self.state == SpeakerState.IDLE:
            return
        now = time.monotonic()

        # 1. Explicit end_conversation (or music play/stop auto-end) — wait until post-tool response finishes
        if self._end_session_requested and not self.player.is_playing:
            grace_elapsed = (now - self._end_session_requested_at) >= 2.5
            if self._end_turn_completed or (
                self.state == SpeakerState.LISTENING and grace_elapsed
            ):
                logger.info("Ending session after end_conversation playback completed.")
                await self._close_live_session(play_end_chime=True)
                return

        # 2. Maximum session duration guard (cost safety)
        if (now - self._session_started_at) >= self.config.gemini.max_session_sec:
            logger.info("Max session duration (%.0fs) reached; returning to IDLE.", self.config.gemini.max_session_sec)
            await self._close_live_session(play_end_chime=True)
            return

        # 3. Skip idle silence timer while audio is actively playing or tool is running
        if self.state in (SpeakerState.SPEAKING, SpeakerState.THINKING) or self.player.is_playing:
            self._last_activity_at = now
            return

        # 4. In wakeword mode, enforce no-speech (fast) or follow-up silence timeouts
        if self.wakeword_enabled:
            timeout = (
                self.config.gemini.followup_timeout_sec
                if self._had_model_response
                else self.config.gemini.no_speech_timeout_sec
            )
            if (now - self._last_activity_at) >= timeout:
                logger.info("Session silence timeout (%.1fs) reached; returning to IDLE.", timeout)
                await self._close_live_session(play_end_chime=True)

    async def _deliver_announcement(self, text: str) -> None:
        """Briefly open a Gemini Live turn to speak a background notification (Rakazo / Timer)."""
        logger.info("Delivering voice announcement: %s", text)
        self.media.pause_for_voice()
        if self.spotify is not None:
            await self.spotify.soloist.pause_for_voice()
        if hasattr(self.player, "start_session_keepalive"):
            self.player.start_session_keepalive()
            await asyncio.sleep(self.config.audio.cold_wake_ms / 1000.0)
        self.player.play_chime("notify")
        await asyncio.sleep(0.25)

        done_event = asyncio.Event()

        def _on_done() -> None:
            done_event.set()

        callbacks = LiveSessionCallbacks(
            on_audio_chunk=self._on_model_audio,
            on_interrupted=self.player.flush,
            on_turn_complete=_on_done,
        )
        session = self._session_factory(self.config.gemini, ToolRegistry(), callbacks)
        try:
            await session.open()
            await session.send_text(f"다음 알림을 사용자에게 친절하고 간결하게 1~2문장으로 읽어주세요: {text}")
            await asyncio.wait_for(done_event.wait(), timeout=20.0)
            while self.player.is_playing:
                await asyncio.sleep(0.1)
        except Exception as exc:
            logger.warning("Failed to deliver voice announcement: %s", exc)
        finally:
            await session.close()
            if hasattr(self.player, "stop_session_keepalive"):
                self.player.stop_session_keepalive()
            self._set_state(SpeakerState.IDLE)
            self.media.resume_after_voice()
            if self.spotify is not None:
                await self.spotify.soloist.resume_after_voice()

    async def _mute_monitor_loop(self) -> None:
        interval = max(0.2, self.config.hardware.poll_mute_interval_sec)
        while not self._stop_event.is_set():
            try:
                # Sync runtime diagnostics flag (toggled via ops/diag.py on/off without restart)
                self.diagnostics.sync_from_disk()
                if self.hw.connected:
                    muted = self.hw.is_hardware_muted()
                    if muted is True and self.state != SpeakerState.MUTED:
                        logger.info("XVF3800 hardware Mute button pressed.")
                        self.capture.set_muted(True)
                        await self._close_live_session(play_end_chime=False)
                        self._set_state(SpeakerState.MUTED)
                    elif muted is False and self.state == SpeakerState.MUTED:
                        logger.info("XVF3800 hardware Mute released.")
                        self.capture.set_muted(False)
                        self._set_state(SpeakerState.IDLE)
            except Exception as exc:
                logger.debug("Background monitor poll error: %s", exc)
            await asyncio.sleep(interval)

    async def shutdown(self) -> None:
        logger.info("Shutting down AI Speaker...")
        await self._close_live_session(play_end_chime=False)
        for task in list(self._timer_tasks):
            task.cancel()
        if self.rakazo_bridge is not None:
            await self.rakazo_bridge.close()
        if self.spotify is not None:
            await self.spotify.close()
        await self.mcp_manager.close()
        self.media.stop()
        self.neural_aec.stop()
        self.capture.stop()
        self.player.stop()
        if self.wakeword is not None:
            self.wakeword.close()
        self.hw.set_state_led(SpeakerState.IDLE)
        self.hw.close()
        logger.info("AI Speaker shutdown complete.")


GeminiConfigLike = Any

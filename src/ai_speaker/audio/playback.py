"""Smooth, jitter-buffered, flushable audio playback (24kHz -> 16kHz) and chime synthesis.

On Linux/Raspberry Pi with PipeWire (`pw-cat`), uses turn-scoped native C `pw-cat --playback`
fed without artificial `time.sleep()` pacing — PipeWire's real-time audio clock and kernel
pipe backpressure guarantee glitch-free playback identical to `pw-play`, immune to Python GIL
and timer drift. Falls back to `sounddevice.OutputStream` on non-PipeWire systems.
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import subprocess
import threading

import numpy as np

from ai_speaker.audio.devices import resolve_audio_device
from ai_speaker.audio.diagnostics import AudioDiagnosticsTap
from ai_speaker.config import AudioConfig

logger = logging.getLogger(__name__)


def resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """One-shot resample mono int16 PCM bytes from `src_rate` to `dst_rate`."""
    if not pcm_bytes or src_rate == dst_rate:
        return pcm_bytes
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    if samples.size == 0:
        return b""

    try:
        import soxr  # type: ignore

        f32 = samples.astype(np.float32) / 32768.0
        resampled = soxr.resample(f32, src_rate, dst_rate, quality="HQ")
        out_i16 = np.clip(resampled * 32768.0, -32768, 32767).astype(np.int16)
        return out_i16.tobytes()
    except ImportError:
        dst_len = max(1, int(round(samples.size * dst_rate / src_rate)))
        x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
        interp = np.interp(x_new, x_old, samples.astype(np.float32))
        out_i16 = np.clip(np.round(interp), -32768, 32767).astype(np.int16)
        return out_i16.tobytes()


class _StreamingResampler:
    """Stateful streaming 24kHz -> 16kHz resampler (zero boundary clicks between WebSocket chunks)."""

    def __init__(self, src_rate: int, dst_rate: int) -> None:
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._soxr_stream = None
        self._reset_impl()

    def _reset_impl(self) -> None:
        self._soxr_stream = None
        if self.src_rate == self.dst_rate:
            return
        try:
            import soxr  # type: ignore

            self._soxr_stream = soxr.ResampleStream(
                self.src_rate, self.dst_rate, num_channels=1, dtype="int16", quality="HQ"
            )
        except Exception:
            self._soxr_stream = None

    def process(self, pcm_bytes: bytes, last: bool = False) -> bytes:
        if self.src_rate == self.dst_rate:
            return pcm_bytes
        if not pcm_bytes and not last:
            return b""
        samples = np.frombuffer(pcm_bytes, dtype=np.int16) if pcm_bytes else np.zeros(0, dtype=np.int16)
        if self._soxr_stream is not None:
            out = self._soxr_stream.resample_chunk(samples, last=last)
            if last:
                self._reset_impl()
            return np.ascontiguousarray(out, dtype=np.int16).tobytes()
        if not pcm_bytes:
            return b""
        return resample_pcm16(pcm_bytes, self.src_rate, self.dst_rate)

    def reset(self) -> None:
        self._reset_impl()


def synthesize_chime(kind: str, sample_rate: int = 16000) -> bytes:
    """Synthesize a soft two-tone sine chime (int16 mono PCM) for UX feedback."""
    patterns: dict[str, list[tuple[float, float]]] = {
        "wake": [(587.33, 0.08), (880.0, 0.12)],      # D5 -> A5 (ascending)
        "end": [(659.25, 0.08), (440.0, 0.12)],       # E5 -> A4 (descending)
        "notify": [(783.99, 0.07), (1046.5, 0.11)],   # G5 -> C6 (bright)
        "error": [(330.0, 0.10), (261.63, 0.15)],     # E4 -> C4 (soft low)
    }
    notes = patterns.get(kind, patterns["wake"])
    segments: list[np.ndarray] = []
    amplitude = 0.18

    for freq, dur in notes:
        n = int(sample_rate * dur)
        t = np.arange(n, dtype=np.float32) / sample_rate
        wave = np.sin(2.0 * math.pi * freq * t) * amplitude
        fade = min(n // 4, int(sample_rate * 0.015))
        if fade > 0:
            env = np.ones(n, dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            wave *= env
        segments.append(np.clip(wave * 32767.0, -32768, 32767).astype(np.int16))

    return np.concatenate(segments).tobytes()


class FlushableAudioPlayer:
    """Jitter-buffered, stateful-resampled output player with native PipeWire pw-cat backend."""

    def __init__(
        self,
        config: AudioConfig,
        diagnostics: AudioDiagnosticsTap | None = None,
    ) -> None:
        self.config = config
        self.diagnostics = diagnostics
        self._hw_rate = config.hardware_output_rate
        self._channels = 2
        self._prebuffer_bytes = int(self._hw_rate * (config.prebuffer_ms / 1000.0)) * 2
        self._lead_in_bytes = int(self._hw_rate * (config.lead_in_ms / 1000.0)) * 2
        self._keepalive_enabled = bool(config.keepalive_enabled)
        self._keepalive_freq = float(config.keepalive_freq_hz)
        self._keepalive_amp = max(0, min(4000, int(config.keepalive_amp)))
        self._keepalive_phase = 0
        self._resampler = _StreamingResampler(config.output_sample_rate, self._hw_rate)
        self._resampler_lock = threading.Lock()

        # Shared queue/buffer state
        self._buf = bytearray()
        self._primed = False
        self._turn_started = False
        self._turn_finished = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        # Backend handles
        self._use_pipewire = False
        self._pw_proc: subprocess.Popen | None = None
        self._pw_worker: threading.Thread | None = None
        self._ka_proc: subprocess.Popen | None = None
        self._ka_thread: threading.Thread | None = None
        self._ka_stop = threading.Event()
        self._stream = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        if shutil.which("pw-cat"):
            self._start_pipewire_worker()
        else:
            self._start_sounddevice()

    # ------------------------------------------------------------------
    # PipeWire turn-scoped native C pw-cat backend (zero sleep, zero drift)
    # ------------------------------------------------------------------
    def _pw_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        return env

    def _spawn_pw_cat(self) -> subprocess.Popen:
        cmd = [
            "pw-cat",
            "--playback",
            "--raw",
            "--rate",
            str(self._hw_rate),
            "--channels",
            "1",
            "--format",
            "s16",
            "--latency",
            "120ms",
            "-",
        ]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=self._pw_env(),
        )

    def _start_pipewire_worker(self) -> None:
        self._use_pipewire = True
        self._running = True
        self._pw_worker = threading.Thread(
            target=self._pw_turn_worker,
            name="pw-turn-playback",
            daemon=True,
        )
        self._pw_worker.start()
        logger.info(
            "FlushableAudioPlayer started via PipeWire turn-scoped pw-cat (hw_rate=%dHz, prebuffer=%dms, lead_in=%dms, soxr=%s)",
            self._hw_rate,
            self.config.prebuffer_ms,
            self.config.lead_in_ms,
            self._resampler._soxr_stream is not None,
        )

    def _pw_turn_worker(self) -> None:
        """Drain buffered speech directly into pw-cat using OS pipe backpressure (zero time.sleep)."""
        while self._running:
            # 1. Wait until a turn/chime is primed (prebuffer met OR turn_finished)
            with self._cond:
                while self._running:
                    ready = bool(self._buf) and (
                        len(self._buf) >= self._prebuffer_bytes or self._turn_finished
                    )
                    if ready:
                        break
                    self._cond.wait(timeout=0.1)

                if not self._running:
                    break
                self._primed = True
                is_diag_turn = self._turn_started
                proc = self._spawn_pw_cat()
                self._pw_proc = proc

            # 2. Stream all chunks for this turn directly to pw-cat.stdin (no artificial sleep!)
            try:
                while self._running and proc.poll() is None:
                    with self._cond:
                        while self._running and not self._buf and not self._turn_finished:
                            if self._pw_proc is not proc:
                                break
                            self._cond.wait(timeout=0.05)

                        if not self._running or self._pw_proc is not proc:
                            break

                        if self._buf:
                            chunk = bytes(self._buf)
                            self._buf.clear()
                            done = False
                        elif self._turn_finished:
                            chunk = b""
                            done = True
                        else:
                            continue

                    if chunk and proc.stdin is not None:
                        try:
                            proc.stdin.write(chunk)
                            proc.stdin.flush()
                            if is_diag_turn and self.diagnostics is not None:
                                self.diagnostics.record_output_frame(chunk, is_underrun=False)
                        except BrokenPipeError:
                            break

                    if done:
                        break

                # 3. Signal EOF so pw-cat smoothly drains its internal PipeWire buffer & exits
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            finally:
                with self._cond:
                    if self._pw_proc is proc:
                        self._pw_proc = None
                        self._primed = False
                        self._turn_started = False
                        self._turn_finished = False
                if is_diag_turn:
                    self._finalize_diag_async()

    # ------------------------------------------------------------------
    # Sounddevice fallback backend (macOS / non-PipeWire / unit tests)
    # ------------------------------------------------------------------
    def _start_sounddevice(self) -> None:
        import sounddevice as sd

        resolved = resolve_audio_device(
            self.config.device_match,
            direction="output",
            preferred_channels=2,
        )
        self._channels = max(1, min(2, resolved.channels))
        blocksize = int(self._hw_rate * self.config.output_chunk_ms / 1000)

        def _callback(outdata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                logger.warning("AudioPlayer PortAudio status: %s", status)
            needed_bytes = frames * 2
            chunk = self._pop_mono_bytes(needed_bytes)
            mono = np.frombuffer(chunk, dtype=np.int16)
            if self._channels == 2:
                outdata[:, 0] = mono
                outdata[:, 1] = mono
            else:
                outdata[:, 0] = mono

        self._stream = sd.OutputStream(
            device=resolved.index,
            samplerate=self._hw_rate,
            channels=self._channels,
            dtype="int16",
            blocksize=blocksize,
            latency="high",
            callback=_callback,
        )
        self._stream.start()
        self._running = True
        logger.info(
            "FlushableAudioPlayer started via sounddevice (device=%s, hw_rate=%dHz, channels=%d, prebuffer=%dms, soxr=%s)",
            resolved.name,
            self._hw_rate,
            self._channels,
            self.config.prebuffer_ms,
            self._resampler._soxr_stream is not None,
        )

    def start_session_keepalive(self) -> None:
        """Keep external speaker AUX noise-gate open throughout an active conversation session.

        Runs as a separate PipeWire stream mixed natively in C by PipeWire. Starts on wake word
        so the ~1s speaker wake-up completes in parallel while Gemini connects & user speaks.
        """
        if not self._use_pipewire or not self._keepalive_enabled or self._keepalive_amp <= 0:
            return
        if self._ka_thread is not None and self._ka_thread.is_alive():
            return
        self._ka_stop.clear()
        self._ka_thread = threading.Thread(
            target=self._keepalive_loop,
            name="pw-speaker-keepalive",
            daemon=True,
        )
        self._ka_thread.start()
        logger.debug(
            "Speaker session keepalive started (%.0fHz, amp=%d).",
            self._keepalive_freq,
            self._keepalive_amp,
        )

    def stop_session_keepalive(self) -> None:
        """Fade out and stop the session keepalive stream when returning to IDLE."""
        self._ka_stop.set()
        proc = self._ka_proc
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
            except Exception:
                pass
        if self._ka_thread is not None and self._ka_thread.is_alive():
            self._ka_thread.join(timeout=1.0)
        self._ka_thread = None
        self._ka_proc = None

    def _keepalive_loop(self) -> None:
        proc = self._spawn_pw_cat()
        self._ka_proc = proc
        # Generate exact 1.0s periodic buffer (integer cycles of 60Hz at 16kHz -> seamless loop)
        n = self._hw_rate  # 1.0s = 16000 samples = 60 exact cycles
        t = np.arange(n, dtype=np.float32) / self._hw_rate
        base = np.sin(2.0 * np.pi * self._keepalive_freq * t) * float(self._keepalive_amp)
        fade = int(self._hw_rate * 0.03)
        first = base.copy()
        first[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        chunk_first = np.clip(np.round(first), -32768, 32767).astype(np.int16).tobytes()
        chunk_loop = np.clip(np.round(base), -32768, 32767).astype(np.int16).tobytes()
        # Write in 100ms slices so stop_session_keepalive responds promptly
        slice_bytes = int(self._hw_rate * 0.1) * 2
        try:
            assert proc.stdin is not None
            # Send initial first-second slices (fade-in)
            for off in range(0, len(chunk_first), slice_bytes):
                if self._ka_stop.is_set() or proc.poll() is not None:
                    break
                proc.stdin.write(chunk_first[off : off + slice_bytes])
                proc.stdin.flush()
            while not self._ka_stop.is_set() and proc.poll() is None:
                for off in range(0, len(chunk_loop), slice_bytes):
                    if self._ka_stop.is_set() or proc.poll() is not None:
                        break
                    proc.stdin.write(chunk_loop[off : off + slice_bytes])
                    proc.stdin.flush()
        except Exception:
            pass
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            if self._ka_proc is proc:
                self._ka_proc = None

    def _idle_bytes(self, needed_bytes: int) -> bytes:
        """Return silence or low-frequency keepalive wave for lead-in / sounddevice idle frames."""
        if not self._keepalive_enabled or self._keepalive_amp <= 0:
            return b"\x00" * needed_bytes
        n_samples = needed_bytes // 2
        idx = np.arange(self._keepalive_phase, self._keepalive_phase + n_samples, dtype=np.float32)
        self._keepalive_phase = (self._keepalive_phase + n_samples) % self._hw_rate
        wave = np.round(
            np.sin(2.0 * math.pi * self._keepalive_freq * idx / self._hw_rate) * float(self._keepalive_amp)
        ).astype(np.int16)
        return wave.tobytes()

    def _finalize_diag_async(self) -> None:
        if self.diagnostics is not None and self.diagnostics.enabled:
            threading.Thread(
                target=self.diagnostics.finish_and_save_turn,
                name="diag-save",
                daemon=True,
            ).start()

    def _pop_mono_bytes(self, needed_bytes: int) -> bytes:
        """Pull PCM bytes for callback-based playback (sounddevice backend & unit tests)."""
        save_turn = False
        with self._lock:
            if not self._buf:
                idle = self._idle_bytes(needed_bytes)
                if self._turn_started and self._primed and not self._turn_finished:
                    if self.diagnostics is not None:
                        self.diagnostics.record_output_frame(idle, is_underrun=True)
                elif self._turn_started and self._turn_finished:
                    self._primed = False
                    self._turn_started = False
                    self._turn_finished = False
                    save_turn = True
                else:
                    self._primed = False
                out = idle
            elif not self._primed:
                if len(self._buf) < self._prebuffer_bytes and not self._turn_finished:
                    out = self._idle_bytes(needed_bytes)
                else:
                    self._primed = True
                    out, save_turn = self._drain_locked(needed_bytes)
            else:
                out, save_turn = self._drain_locked(needed_bytes)

        if save_turn:
            self._finalize_diag_async()
        return out

    def _drain_locked(self, needed_bytes: int) -> tuple[bytes, bool]:
        if len(self._buf) >= needed_bytes:
            out = bytes(self._buf[:needed_bytes])
            del self._buf[:needed_bytes]
            if self.diagnostics is not None and self._turn_started:
                self.diagnostics.record_output_frame(out, is_underrun=False)
            return out, False

        partial = bytes(self._buf)
        self._buf.clear()
        pad = self._idle_bytes(needed_bytes - len(partial))
        out = partial + pad
        if self._turn_finished:
            if self.diagnostics is not None and self._turn_started:
                self.diagnostics.record_output_frame(partial, is_underrun=False)
            self._primed = False
            self._turn_started = False
            self._turn_finished = False
            return out, True

        if self.diagnostics is not None and self._turn_started:
            self.diagnostics.record_output_frame(out, is_underrun=True)
        return out, False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def enqueue_pcm(self, pcm_bytes: bytes, sample_rate: int | None = None) -> None:
        """Queue mono int16 PCM bytes using stateful resampling outside the audio buffer lock."""
        if not pcm_bytes:
            return
        src_rate = sample_rate or self.config.output_sample_rate
        with self._resampler_lock:
            if src_rate == self.config.output_sample_rate:
                converted = self._resampler.process(pcm_bytes, last=False)
            else:
                converted = resample_pcm16(pcm_bytes, src_rate, self._hw_rate)

        with self._cond:
            if not self._turn_started:
                self._turn_started = True
                if self.diagnostics is not None:
                    self.diagnostics.begin_turn()
                if self._lead_in_bytes > 0:
                    self._buf.extend(self._idle_bytes(self._lead_in_bytes))
            if converted:
                self._buf.extend(converted)
                self._turn_finished = False
            self._cond.notify_all()

    def finish_turn(self) -> None:
        """Flush final samples from stateful resampler and release pre-buffer gate."""
        with self._resampler_lock:
            tail = self._resampler.process(b"", last=True)
        with self._cond:
            if tail:
                self._buf.extend(tail)
            self._turn_finished = True
            self._cond.notify_all()

    def play_chime(self, kind: str = "wake") -> None:
        chime_pcm = synthesize_chime(kind, sample_rate=self._hw_rate)
        if self._use_pipewire:
            # Play short chime via dedicated non-blocking pw-cat so it never collides with speech turn
            threading.Thread(
                target=self._play_pw_oneshot,
                args=(chime_pcm,),
                name=f"pw-chime-{kind}",
                daemon=True,
            ).start()
            return

        with self._cond:
            if self._lead_in_bytes > 0 and not self._buf:
                self._buf.extend(self._idle_bytes(self._lead_in_bytes))
            self._buf.extend(chime_pcm)
            self._turn_finished = True
            self._cond.notify_all()

    def _play_pw_oneshot(self, pcm_bytes: bytes) -> None:
        try:
            proc = self._spawn_pw_cat()
            payload = (self._idle_bytes(self._lead_in_bytes) if self._lead_in_bytes > 0 else b"") + pcm_bytes
            proc.communicate(input=payload, timeout=5.0)
        except Exception as exc:
            logger.debug("One-shot chime playback error: %s", exc)

    def flush(self) -> None:
        """Immediately discard all queued audio (called on Barge-in / interrupted / shutdown)."""
        with self._resampler_lock:
            self._resampler.reset()
        proc_to_kill = None
        with self._cond:
            self._buf.clear()
            self._primed = False
            self._turn_started = False
            self._turn_finished = False
            proc_to_kill = self._pw_proc
            self._pw_proc = None
            self._cond.notify_all()

        if proc_to_kill is not None:
            try:
                if proc_to_kill.stdin:
                    proc_to_kill.stdin.close()
                proc_to_kill.terminate()
                proc_to_kill.wait(timeout=1.0)
            except Exception:
                try:
                    proc_to_kill.kill()
                except Exception:
                    pass
        logger.debug("FlushableAudioPlayer flushed.")

    @property
    def is_playing(self) -> bool:
        with self._lock:
            pw_active = self._pw_proc is not None and self._pw_proc.poll() is None
            return bool(self._buf) or pw_active

    def stop(self) -> None:
        self._running = False
        self.stop_session_keepalive()
        self.flush()
        with self._cond:
            self._cond.notify_all()
        if self._pw_worker is not None and self._pw_worker.is_alive():
            self._pw_worker.join(timeout=2.0)
            self._pw_worker = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing AudioPlayer stream: %s", exc)
            self._stream = None
        logger.info("FlushableAudioPlayer stopped.")

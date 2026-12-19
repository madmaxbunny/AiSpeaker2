"""Continuous 16kHz Mono audio capture with Pre-roll Ring Buffer."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import threading
from collections import deque

import numpy as np

from ai_speaker.audio.devices import resolve_audio_device
from ai_speaker.config import AudioConfig

logger = logging.getLogger(__name__)


class PreRollRingBuffer:
    """Thread-safe circular buffer storing the last N milliseconds of PCM16 mono audio."""

    def __init__(self, sample_rate: int = 16000, duration_ms: int = 1500) -> None:
        self.sample_rate = sample_rate
        self.duration_ms = duration_ms
        self.max_bytes = int(sample_rate * (duration_ms / 1000.0)) * 2  # int16 = 2 bytes
        self._buf = bytearray()
        self._lock = threading.Lock()

    def append(self, pcm_bytes: bytes) -> None:
        if not pcm_bytes or self.max_bytes <= 0:
            return
        with self._lock:
            self._buf.extend(pcm_bytes)
            overflow = len(self._buf) - self.max_bytes
            if overflow > 0:
                del self._buf[:overflow]

    def snapshot(self) -> bytes:
        with self._lock:
            return bytes(self._buf)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()


class AudioCapture:
    """Persistent sounddevice InputStream pushing 16kHz int16 mono frames to an asyncio.Queue."""

    def __init__(
        self,
        config: AudioConfig,
        queue_maxsize: int = 200,
    ) -> None:
        self.config = config
        self.preroll = PreRollRingBuffer(
            sample_rate=config.input_sample_rate,
            duration_ms=config.preroll_ms,
        )
        self.frame_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=queue_maxsize)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream = None
        self._pw_proc: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._running = False
        self._muted = False
        self._active_channel = min(config.input_channel, max(1, config.input_channels) - 1)
        self._input_gain = 1.0

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self.preroll.clear()

    def set_active_channel(self, channel: int, gain: float = 1.0) -> None:
        """Switch active input channel & digital gain dynamically (e.g. FL linear mic during BT music)."""
        channels = max(1, self.config.input_channels)
        ch = max(0, min(int(channel), channels - 1))
        g = max(0.1, min(10.0, float(gain)))
        if ch == self._active_channel and abs(g - self._input_gain) < 1e-3:
            return
        self._active_channel = ch
        self._input_gain = g
        logger.info("AudioCapture active channel switched: ch=%d, gain=%.2fx", ch, g)

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        if self._running:
            return
        self._loop = loop
        if shutil.which("pw-cat"):
            self._start_pipewire()
        else:
            self._start_sounddevice()

    def _start_pipewire(self) -> None:
        """Capture 16kHz 2ch PCM via native C PipeWire pw-cat (shares device cleanly with PipeWire)."""
        channels = max(1, self.config.input_channels)
        selected_ch = min(self.config.input_channel, channels - 1)
        block_frames = int(self.config.input_sample_rate * self.config.block_ms / 1000)
        bytes_per_block = block_frames * channels * 2

        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        cmd = [
            "pw-cat",
            "--record",
            "--raw",
            "--rate",
            str(self.config.input_sample_rate),
            "--channels",
            str(channels),
            "--format",
            "s16",
            "--latency",
            f"{self.config.block_ms}ms",
            "-",
        ]
        self._pw_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._running = True

        def _reader() -> None:
            assert self._pw_proc is not None and self._pw_proc.stdout is not None
            stdout = self._pw_proc.stdout
            while self._running:
                raw = stdout.read(bytes_per_block)
                if not raw:
                    break
                if self._muted:
                    continue
                if len(raw) < bytes_per_block:
                    continue
                if channels > 1:
                    arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
                    ch = min(self._active_channel, channels - 1)
                    mono = arr[:, ch]
                else:
                    mono = np.frombuffer(raw, dtype=np.int16)
                gain = self._input_gain
                if abs(gain - 1.0) > 1e-3:
                    scaled = np.clip(mono.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)
                    pcm_bytes = np.ascontiguousarray(scaled, dtype=np.int16).tobytes()
                else:
                    pcm_bytes = np.ascontiguousarray(mono, dtype=np.int16).tobytes()
                self.preroll.append(pcm_bytes)
                if self._loop is not None and not self._loop.is_closed():
                    self._loop.call_soon_threadsafe(self._enqueue_nowait, pcm_bytes)

        self._reader_thread = threading.Thread(target=_reader, name="pw-capture-reader", daemon=True)
        self._reader_thread.start()
        logger.info(
            "AudioCapture started via PipeWire pw-cat (rate=%dHz, channels=%d, selected_ch=%d, block=%dms)",
            self.config.input_sample_rate,
            channels,
            selected_ch,
            self.config.block_ms,
        )

    def _start_sounddevice(self) -> None:
        import sounddevice as sd

        resolved = resolve_audio_device(
            self.config.device_match,
            direction="input",
            preferred_channels=self.config.input_channels,
        )
        channels = max(1, resolved.channels)
        selected_ch = min(self.config.input_channel, channels - 1)
        blocksize = int(self.config.input_sample_rate * self.config.block_ms / 1000)

        def _callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            if status:
                logger.debug("AudioCapture status: %s", status)
            if self._muted:
                return
            if indata.ndim == 2:
                ch = min(self._active_channel, indata.shape[1] - 1)
                mono = indata[:, ch]
            else:
                mono = indata
            gain = self._input_gain
            if abs(gain - 1.0) > 1e-3:
                mono = np.clip(mono.astype(np.float32) * gain, -32768.0, 32767.0).astype(np.int16)
            pcm_bytes = np.ascontiguousarray(mono, dtype=np.int16).tobytes()
            self.preroll.append(pcm_bytes)
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._enqueue_nowait, pcm_bytes)

        self._stream = sd.InputStream(
            device=resolved.index,
            samplerate=self.config.input_sample_rate,
            channels=channels,
            dtype="int16",
            blocksize=blocksize,
            callback=_callback,
        )
        self._stream.start()
        self._running = True
        logger.info(
            "AudioCapture started via sounddevice (device=%s, rate=%dHz, channels=%d, selected_ch=%d, block=%dms)",
            resolved.name,
            self.config.input_sample_rate,
            channels,
            selected_ch,
            self.config.block_ms,
        )

    def _enqueue_nowait(self, pcm_bytes: bytes) -> None:
        if self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self.frame_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            pass

    def stop(self) -> None:
        self._running = False
        if self._pw_proc is not None:
            try:
                self._pw_proc.terminate()
                self._pw_proc.wait(timeout=2)
            except Exception:
                try:
                    self._pw_proc.kill()
                except Exception:
                    pass
            self._pw_proc = None
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
            self._reader_thread = None
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing AudioCapture stream: %s", exc)
            self._stream = None
        logger.info("AudioCapture stopped.")

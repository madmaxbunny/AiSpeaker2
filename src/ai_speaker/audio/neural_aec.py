"""Real-time Bluetooth Delay-Aligned Neural Acoustic Echo Cancellation (GCC-PHAT + DTLN-AEC-128).

Why this exists alongside PipeWire WebRTC AEC3:
- Bluetooth A2DP speakers (e.g. SBC codec) introduce ~150-230ms acoustic delay, packet jitter,
  clock drift, and nonlinear speaker distortion that limit linear AEC to ~10-15 dB ERLE.
- This module captures the active PipeWire default output sink monitor (`stream.capture.sink=true`),
  continuously measures the exact Bluetooth acoustic delay via GCC-PHAT cross-correlation,
  time-aligns the far-end reference to the microphone stream, and runs the lightweight
  MIT-licensed DTLN-AEC-128 ONNX model (~5% total CPU on Raspberry Pi 5) to suppress residual
  nonlinear & reverberant music echo while preserving simultaneous near-end speech ("헤이 버니").
- Only active during IDLE music playback; completely bypassed (0% CPU) when quiet or in Gemini Live.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def estimate_delay_gcc_phat(
    mic: np.ndarray,
    ref: np.ndarray,
    sample_rate: int = 16000,
    max_delay_ms: float = 420.0,
) -> tuple[int, float]:
    """Estimate acoustic lag (samples, ref -> mic) and Peak-to-Sidelobe Ratio (PSR) via GCC-PHAT.

    Positive lag `k` means `mic[t]` correlates with `ref[t - k]` (speaker sound arrives `k` samples
    after being sent to the output sink).
    """
    n = min(mic.size, ref.size)
    if n < 2048:
        return 0, 0.0

    m = mic[-n:].astype(np.float32, copy=False)
    r = ref[-n:].astype(np.float32, copy=False)
    m = m - float(np.mean(m))
    r = r - float(np.mean(r))

    if float(np.std(r)) < 1e-4 or float(np.std(m)) < 1e-4:
        return 0, 0.0

    fft_len = 1 << (2 * n - 1).bit_length()
    spec_m = np.fft.rfft(m, fft_len)
    spec_r = np.fft.rfft(r, fft_len)
    cross = spec_m * np.conj(spec_r)
    denom = np.abs(cross) + 1e-8
    gcc = np.fft.irfft(cross / denom, fft_len)

    max_lag = min(int(sample_rate * max_delay_ms / 1000.0), n // 2)
    if max_lag <= 0:
        return 0, 0.0

    window = np.abs(gcc[:max_lag])
    best_lag = int(np.argmax(window))
    peak = float(window[best_lag])

    # Exclude +/-12 samples around peak when computing noise floor for PSR
    lo = max(0, best_lag - 12)
    hi = min(window.size, best_lag + 13)
    if lo > 0 or hi < window.size:
        sidelobes = np.concatenate((window[:lo], window[hi:]))
        floor = float(np.std(sidelobes)) + 1e-9
    else:
        floor = float(np.std(window)) + 1e-9

    psr = peak / floor
    return best_lag, psr


class PipeWireSinkMonitor:
    """Captures the active PipeWire default output sink (e.g. Bluetooth speaker) at 16kHz mono."""

    def __init__(
        self,
        sample_rate: int = 16000,
        block_ms: int = 20,
        history_sec: float = 2.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.block_ms = block_ms
        self._max_samples = int(sample_rate * history_sec)
        self._buf = np.zeros(self._max_samples, dtype=np.float32)
        self._write_pos = 0
        self._lock = threading.Lock()
        self._last_rx_at = 0.0
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._running = False

    def start(self) -> bool:
        if self._running:
            return True
        if not shutil.which("pw-cat"):
            logger.info("PipeWireSinkMonitor skipped (pw-cat not found).")
            return False

        block_frames = int(self.sample_rate * self.block_ms / 1000)
        bytes_per_block = block_frames * 2  # mono int16

        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        cmd = [
            "pw-cat",
            "--record",
            "--raw",
            "--rate",
            str(self.sample_rate),
            "--channels",
            "1",
            "--format",
            "s16",
            "--latency",
            f"{self.block_ms}ms",
            "-P",
            "stream.capture.sink=true",
            "-",
        ]
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
            )
        except Exception as exc:
            logger.warning("Failed to start PipeWireSinkMonitor: %s", exc)
            return False

        self._running = True

        def _reader() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            stdout = self._proc.stdout
            while self._running:
                raw = stdout.read(bytes_per_block)
                if not raw:
                    break
                if len(raw) < bytes_per_block:
                    continue
                samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                self.push_samples(samples)

        self._thread = threading.Thread(target=_reader, name="pw-sink-monitor", daemon=True)
        self._thread.start()
        logger.info("PipeWireSinkMonitor started (16kHz mono default-sink loopback).")
        return True

    def push_samples(self, samples: np.ndarray) -> None:
        """Append new far-end reference samples into the circular history buffer."""
        n = samples.size
        if n == 0:
            return
        with self._lock:
            cap = self._max_samples
            if n >= cap:
                self._buf[:] = samples[-cap:]
                self._write_pos += n
            else:
                pos = self._write_pos % cap
                first = min(n, cap - pos)
                self._buf[pos : pos + first] = samples[:first]
                rem = n - first
                if rem > 0:
                    self._buf[:rem] = samples[first:]
                self._write_pos += n
            self._last_rx_at = time.monotonic()

    def get_write_pos(self) -> tuple[int, float]:
        with self._lock:
            return self._write_pos, self._last_rx_at

    def read_range(self, start_pos: int, num_samples: int) -> np.ndarray:
        """Read `num_samples` starting at absolute monotonic sample index `start_pos`."""
        if num_samples <= 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            if self._last_rx_at == 0.0 or (time.monotonic() - self._last_rx_at) > 0.25:
                return np.zeros(num_samples, dtype=np.float32)
            cap = self._max_samples
            oldest = max(0, self._write_pos - cap)
            end_pos = start_pos + num_samples
            if start_pos < oldest or end_pos > self._write_pos:
                return np.zeros(num_samples, dtype=np.float32)
            idx = start_pos % cap
            first = min(num_samples, cap - idx)
            if first == num_samples:
                return self._buf[idx : idx + num_samples].copy()
            return np.concatenate((self._buf[idx:], self._buf[: num_samples - first]))

    def get_recent(self, num_samples: int, delay_samples: int = 0) -> np.ndarray:
        """Read `num_samples` ending `delay_samples` before the newest reference sample."""
        with self._lock:
            end = self._write_pos - max(0, int(delay_samples))
        return self.read_range(end - num_samples, num_samples)

    def stop(self) -> None:
        self._running = False
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None


class BluetoothNeuralAEC:
    """Real-time GCC-PHAT delay aligner + DTLN-AEC-128 ONNX neural echo canceller."""

    BLOCK_LEN = 512
    BLOCK_SHIFT = 128

    def __init__(
        self,
        model_dir: Path,
        sample_rate: int = 16000,
        initial_delay_ms: float = 180.0,
        max_delay_ms: float = 420.0,
        enabled: bool = True,
        sink_monitor: PipeWireSinkMonitor | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.sample_rate = sample_rate
        self.max_delay_ms = max_delay_ms
        self.enabled = enabled
        self._monitor = sink_monitor or PipeWireSinkMonitor(sample_rate=sample_rate)
        self._owns_monitor = sink_monitor is None

        # ONNX runtime sessions
        self._s1 = None
        self._s2 = None
        self._in1_names: list[str] = []
        self._in2_names: list[str] = []
        self._ready = False

        # Adaptive delay tracking state (ref -> mic lag in samples)
        # Keep a 40ms (640-sample) jitter safety margin on the sink monitor cursor so reads are
        # 100% sample-contiguous; GCC-PHAT automatically absorbs this fixed margin.
        self._cursor_margin = int(sample_rate * 0.04)
        self._ref_read_pos: int | None = None
        self._delay_samples = max(
            0, int(round(sample_rate * initial_delay_ms / 1000.0)) - self._cursor_margin
        )
        self._delay_locked = False
        self._jump_candidate: int | None = None
        self._est_window = int(sample_rate * 1.5)  # 1.5s correlation window
        self._est_interval = int(sample_rate * 0.5)  # re-estimate every 0.5s
        self._since_last_est = 0
        self._mic_hist = np.zeros(self._est_window, dtype=np.float32)
        self._ref_hist = np.zeros(self._est_window, dtype=np.float32)

        # DTLN-AEC streaming overlap-add & LSTM states
        self._in_buf = np.zeros(self.BLOCK_LEN, dtype=np.float32)
        self._lpb_buf = np.zeros(self.BLOCK_LEN, dtype=np.float32)
        self._out_buf = np.zeros(self.BLOCK_LEN, dtype=np.float32)
        self._states_1 = np.zeros((1, 2, 128, 2), dtype=np.float32)
        self._states_2 = np.zeros((1, 2, 128, 2), dtype=np.float32)

        # Frame-size adapter (20ms=320 samples <-> 8ms=128 samples hop)
        self._pending_mic: deque[float] = deque()
        self._pending_lpb: deque[float] = deque()
        self._pending_out: deque[float] = deque([0.0] * self.BLOCK_SHIFT)

    @property
    def is_ready(self) -> bool:
        return self._ready and self.enabled

    @property
    def delay_ms(self) -> float:
        return (self._delay_samples + self._cursor_margin) * 1000.0 / self.sample_rate

    def start(self) -> bool:
        if not self.enabled:
            logger.info("BluetoothNeuralAEC disabled in config.")
            return False

        m1 = self.model_dir / "model_128_1.onnx"
        m2 = self.model_dir / "model_128_2.onnx"
        if not (m1.is_file() and m2.is_file()):
            logger.warning(
                "BluetoothNeuralAEC models not found in %s (run ops/download_models.py); disabled.",
                self.model_dir,
            )
            return False

        try:
            import onnxruntime as ort  # type: ignore

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._s1 = ort.InferenceSession(str(m1), opts, providers=["CPUExecutionProvider"])
            self._s2 = ort.InferenceSession(str(m2), opts, providers=["CPUExecutionProvider"])
            self._in1_names = [i.name for i in self._s1.get_inputs()]
            self._in2_names = [i.name for i in self._s2.get_inputs()]
        except Exception as exc:
            logger.warning("BluetoothNeuralAEC failed to load ONNX models (%s); disabled.", exc)
            return False

        if self._owns_monitor:
            if not self._monitor.start():
                return False

        self._ready = True
        logger.info(
            "BluetoothNeuralAEC ready (DTLN-AEC-128 ONNX, initial_delay=%.1fms).",
            self.delay_ms,
        )
        return True

    def reset_stream_state(self) -> None:
        """Reset LSTM & overlap-add buffers when transitioning out of music playback."""
        self._ref_read_pos = None
        self._in_buf.fill(0.0)
        self._lpb_buf.fill(0.0)
        self._out_buf.fill(0.0)
        self._states_1.fill(0.0)
        self._states_2.fill(0.0)
        self._pending_mic.clear()
        self._pending_lpb.clear()
        self._pending_out.clear()
        self._pending_out.extend([0.0] * self.BLOCK_SHIFT)

    def _update_delay_estimate(self, mic_chunk: np.ndarray, ref_unaligned: np.ndarray) -> None:
        n = mic_chunk.size
        if n >= self._est_window:
            self._mic_hist[:] = mic_chunk[-self._est_window :]
            self._ref_hist[:] = ref_unaligned[-self._est_window :]
        else:
            self._mic_hist[:-n] = self._mic_hist[n:]
            self._mic_hist[-n:] = mic_chunk
            self._ref_hist[:-n] = self._ref_hist[n:]
            self._ref_hist[-n:] = ref_unaligned

        self._since_last_est += n
        if self._since_last_est < self._est_interval:
            return
        self._since_last_est = 0

        ref_rms = float(np.sqrt(np.mean(self._ref_hist**2)))
        mic_rms = float(np.sqrt(np.mean(self._mic_hist**2)))
        if ref_rms < 0.004 or mic_rms < 0.0015:
            return

        lag, psr = estimate_delay_gcc_phat(
            self._mic_hist,
            self._ref_hist,
            sample_rate=self.sample_rate,
            max_delay_ms=self.max_delay_ms,
        )
        if psr < 6.5:
            return

        prev_lag = self._delay_samples
        if not self._delay_locked:
            self._delay_samples = lag
            self._delay_locked = True
            self._jump_candidate = None
            logger.info(
                "BluetoothNeuralAEC delay locked: %.1f ms (%d samples, PSR=%.1f)",
                self.delay_ms,
                self._delay_samples,
                psr,
            )
            return

        diff = abs(lag - prev_lag)
        if diff <= 1600:  # <= 100ms drift/jitter: smooth EMA tracking
            self._delay_samples = int(round(0.7 * prev_lag + 0.3 * lag))
            self._jump_candidate = None
        else:
            # Large sudden jump (e.g. BT speaker reconnected): require 2 consistent readings
            if self._jump_candidate is not None and abs(lag - self._jump_candidate) <= 400:
                self._delay_samples = lag
                self._jump_candidate = None
            else:
                self._jump_candidate = lag
                return

        if abs(self._delay_samples - prev_lag) >= 80:  # log changes >= 5ms
            logger.info(
                "BluetoothNeuralAEC delay updated: %.1f ms (%d samples, PSR=%.1f)",
                self.delay_ms,
                self._delay_samples,
                psr,
            )

    def _run_dtln_block(self, mic_hop: np.ndarray, lpb_hop: np.ndarray) -> np.ndarray:
        assert self._s1 is not None and self._s2 is not None
        bs = self.BLOCK_SHIFT
        self._in_buf[:-bs] = self._in_buf[bs:]
        self._in_buf[-bs:] = mic_hop
        self._lpb_buf[:-bs] = self._lpb_buf[bs:]
        self._lpb_buf[-bs:] = lpb_hop

        in_fft = np.fft.rfft(self._in_buf)
        in_mag = np.abs(in_fft).reshape(1, 1, -1).astype(np.float32)
        in_phase = np.angle(in_fft)
        lpb_mag = np.abs(np.fft.rfft(self._lpb_buf)).reshape(1, 1, -1).astype(np.float32)

        mask, self._states_1 = self._s1.run(
            None,
            {
                self._in1_names[0]: in_mag,
                self._in1_names[1]: self._states_1,
                self._in1_names[2]: lpb_mag,
            },
        )
        est_fft = in_mag * mask * np.exp(1j * in_phase)
        est_blk = np.fft.irfft(est_fft.squeeze()).reshape(1, 1, -1).astype(np.float32)
        lpb_blk = self._lpb_buf.reshape(1, 1, -1).astype(np.float32)

        out_blk, self._states_2 = self._s2.run(
            None,
            {
                self._in2_names[0]: est_blk,
                self._in2_names[1]: self._states_2,
                self._in2_names[2]: lpb_blk,
            },
        )
        self._out_buf[:-bs] = self._out_buf[bs:]
        self._out_buf[-bs:] = 0.0
        self._out_buf += out_blk.squeeze()
        return self._out_buf[:bs].copy()

    def process_pcm16(self, mic_pcm16: bytes, ref_override: np.ndarray | None = None) -> bytes:
        """Process one int16 mono mic frame using real-time delay-aligned DTLN-AEC-128."""
        if not self.is_ready or not mic_pcm16:
            return mic_pcm16

        mic_f = np.frombuffer(mic_pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        n = mic_f.size
        if n == 0:
            return mic_pcm16

        if ref_override is not None:
            ref_unaligned = ref_override[:n].astype(np.float32, copy=False)
            ref_aligned = ref_unaligned
        else:
            wpos, last_rx = self._monitor.get_write_pos()
            if last_rx == 0.0 or (time.monotonic() - last_rx) > 0.25 or wpos < (n + self._cursor_margin):
                self._ref_read_pos = None
                return mic_pcm16
            target_end = wpos - self._cursor_margin
            if (
                self._ref_read_pos is None
                or abs((self._ref_read_pos + n) - target_end) > int(self.sample_rate * 0.06)
            ):
                self._ref_read_pos = target_end - n
            start_pos = self._ref_read_pos
            self._ref_read_pos += n
            ref_unaligned = self._monitor.read_range(start_pos, n)
            self._update_delay_estimate(mic_f, ref_unaligned)
            ref_aligned = self._monitor.read_range(start_pos - self._delay_samples, n)

        # If output sink is silent, bypass DTLN-AEC cleanly (preserve raw audio & save CPU)
        if float(np.max(np.abs(ref_aligned))) < 1e-4 and float(np.max(np.abs(ref_unaligned))) < 1e-4:
            return mic_pcm16

        self._pending_mic.extend(mic_f.tolist())
        self._pending_lpb.extend(ref_aligned.tolist())

        bs = self.BLOCK_SHIFT
        while len(self._pending_mic) >= bs and len(self._pending_lpb) >= bs:
            m_hop = np.fromiter((self._pending_mic.popleft() for _ in range(bs)), dtype=np.float32, count=bs)
            l_hop = np.fromiter((self._pending_lpb.popleft() for _ in range(bs)), dtype=np.float32, count=bs)
            cleaned = self._run_dtln_block(m_hop, l_hop)
            self._pending_out.extend(cleaned.tolist())

        if len(self._pending_out) < n:
            return mic_pcm16

        out_f = np.fromiter((self._pending_out.popleft() for _ in range(n)), dtype=np.float32, count=n)
        out_i16 = np.clip(np.round(out_f * 32768.0), -32768, 32767).astype(np.int16)
        return out_i16.tobytes()

    def stop(self) -> None:
        self._ready = False
        if self._owns_monitor:
            self._monitor.stop()
        self._s1 = None
        self._s2 = None

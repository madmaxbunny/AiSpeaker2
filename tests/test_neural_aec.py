"""Tests for GCC-PHAT Bluetooth delay estimator, PipeWireSinkMonitor ring buffer, and DTLN-AEC."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_speaker.audio.neural_aec import (
    BluetoothNeuralAEC,
    PipeWireSinkMonitor,
    estimate_delay_gcc_phat,
)


def test_gcc_phat_detects_exact_bluetooth_delay():
    rng = np.random.default_rng(42)
    sr = 16000
    n = sr * 2  # 2 seconds
    ref = rng.normal(0.0, 0.2, size=n).astype(np.float32)

    true_delay = 2880  # 180.0 ms
    mic = np.zeros(n, dtype=np.float32)
    mic[true_delay:] = 0.6 * ref[:-true_delay]
    # Add light room reflection & noise
    mic[true_delay + 45 :] += -0.2 * ref[: -(true_delay + 45)]
    mic += rng.normal(0.0, 0.02, size=n).astype(np.float32)

    est_lag, psr = estimate_delay_gcc_phat(mic, ref, sample_rate=sr)
    assert abs(est_lag - true_delay) <= 1
    assert psr > 15.0


def test_sink_monitor_circular_buffer_contiguity():
    mon = PipeWireSinkMonitor(sample_rate=16000, history_sec=0.05)  # 800-sample cap
    # Push 1000 samples in 200-sample chunks so buffer wraps around
    for k in range(5):
        chunk = np.arange(k * 200, (k + 1) * 200, dtype=np.float32)
        mon.push_samples(chunk)

    wpos, _ = mon.get_write_pos()
    assert wpos == 1000

    # Read across wrap boundary [700:900]
    seg = mon.read_range(700, 200)
    assert np.allclose(seg, np.arange(700, 900, dtype=np.float32))

    # Out-of-range (overwritten) returns zeros
    old = mon.read_range(50, 100)
    assert np.all(old == 0.0)


def test_bluetooth_neural_aec_graceful_when_missing_models(tmp_path):
    aec = BluetoothNeuralAEC(model_dir=tmp_path / "missing", enabled=True)
    assert aec.start() is False
    assert aec.is_ready is False
    pcm = (np.ones(320, dtype=np.int16) * 500).tobytes()
    assert aec.process_pcm16(pcm) == pcm


def test_bluetooth_neural_aec_live_onnx_echo_suppression():
    model_dir = Path(__file__).resolve().parents[1] / "models" / "dtln-aec-128"
    if not (model_dir / "model_128_1.onnx").is_file():
        return  # Skip ONNX runtime check on machines without downloaded weights

    mon = PipeWireSinkMonitor(sample_rate=16000, history_sec=2.0)
    # Intentionally start with a WRONG initial delay (100ms vs true 180ms) to verify GCC-PHAT auto-lock!
    aec = BluetoothNeuralAEC(
        model_dir=model_dir,
        sample_rate=16000,
        initial_delay_ms=100.0,
        enabled=True,
        sink_monitor=mon,
    )
    assert aec.start() is True
    assert aec.is_ready is True

    sr = 16000
    n = sr * 3  # 3.0s
    t = np.arange(n, dtype=np.float32) / sr
    # Harmonic music-like signal (multi-frequency modulated chords + light percussion texture)
    rng = np.random.default_rng(7)
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 2.5 * t)
    ref = (
        env
        * (
            0.22 * np.sin(2.0 * np.pi * 220.0 * t + 0.5 * np.sin(2.0 * np.pi * 4.0 * t))
            + 0.16 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 660.0 * t)
            + 0.08 * np.sin(2.0 * np.pi * 1100.0 * t)
        )
        + rng.normal(0.0, 0.015, size=n)
    ).astype(np.float32)

    # Create nonlinear delayed Bluetooth echo at 180ms (2880 samples)
    delay = 2880
    echo = np.zeros(n, dtype=np.float32)
    echo[delay:] = 0.5 * np.tanh(ref[:-delay] * 1.4)

    # Stream in 20ms (320-sample) chunks like real PipeWire capture
    out_chunks: list[np.ndarray] = []
    for off in range(0, n - 320, 320):
        mon.push_samples(ref[off : off + 320])
        mic_i16 = np.clip(echo[off : off + 320] * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        cleaned_bytes = aec.process_pcm16(mic_i16)
        out_chunks.append(np.frombuffer(cleaned_bytes, dtype=np.int16).astype(np.float32) / 32768.0)

    cleaned = np.concatenate(out_chunks)
    assert aec._delay_locked is True
    assert abs(aec.delay_ms - 180.0) <= 2.0

    # Evaluate ERLE after GCC-PHAT lock & LSTM convergence (>1.8s)
    in_rms = float(np.sqrt(np.mean(echo[28800 : len(cleaned)] ** 2)))
    out_rms = float(np.sqrt(np.mean(cleaned[28800:] ** 2)))
    erle_db = 20.0 * np.log10((in_rms + 1e-9) / (out_rms + 1e-9))
    assert erle_db > 15.0, f"Expected >15 dB echo suppression, got {erle_db:.1f} dB"
    aec.stop()

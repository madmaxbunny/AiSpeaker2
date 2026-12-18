"""Tests for runtime-toggleable AudioDiagnosticsTap and FlushableAudioPlayer integration."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ai_speaker.audio.diagnostics import AudioDiagnosticsTap
from ai_speaker.audio.playback import FlushableAudioPlayer
from ai_speaker.config import AudioConfig


def test_diagnostics_runtime_toggle_via_flag_file(tmp_path: Path):
    diag_dir = tmp_path / "diagnostics"
    tap = AudioDiagnosticsTap(output_dir=diag_dir, sample_rate=16000, enabled=False, max_files=3)
    assert tap.enabled is False

    # External CLI flips runtime flag file to 'on'
    (diag_dir / ".diag_enabled").write_text("on\n", encoding="utf-8")
    assert tap.sync_from_disk() is True
    assert tap.enabled is True

    # External CLI flips runtime flag file back to 'off'
    (diag_dir / ".diag_enabled").write_text("off\n", encoding="utf-8")
    assert tap.sync_from_disk() is False
    assert tap.enabled is False


def test_player_tap_records_wav_report_and_underruns(tmp_path: Path):
    diag_dir = tmp_path / "diagnostics"
    tap = AudioDiagnosticsTap(output_dir=diag_dir, sample_rate=16000, enabled=True, max_files=2)
    cfg = AudioConfig(
        hardware_output_rate=16000,
        output_sample_rate=16000,
        prebuffer_ms=40,
        lead_in_ms=50,
        keepalive_enabled=False,
    )
    player = FlushableAudioPlayer(cfg, diagnostics=tap)

    # Generate 0.25s sine wave (4000 samples = 8000 bytes)
    t = np.arange(4000, dtype=np.float32) / 16000.0
    sine = (np.sin(2.0 * np.pi * 440.0 * t) * 10000.0).astype(np.int16).tobytes()

    player.enqueue_pcm(sine, sample_rate=16000)
    tap.add_transcript_chunk("대한민국의 수도는 서울입니다.")

    # Drain everything + trigger 1 simulated mid-turn underrun before finish_turn()
    for _ in range(8):
        player._pop_mono_bytes(1280)
    # One extra pop while buffer is empty and turn not finished -> recorded as underrun!
    player._pop_mono_bytes(1280)

    # Finish turn & drain final check
    player.finish_turn()
    player._pop_mono_bytes(1280)

    # Wait briefly for daemon thread to write WAV + JSON
    for _ in range(20):
        reports = tap.get_latest_reports(limit=5)
        if reports:
            break
        time.sleep(0.05)

    assert len(reports) == 1
    rep = reports[0]
    assert rep["expected_transcript"] == "대한민국의 수도는 서울입니다."
    assert rep["callback_underrun_count"] >= 1
    assert rep["onset_ms"] >= 40.0
    assert Path(rep["wav_path"]).is_file()

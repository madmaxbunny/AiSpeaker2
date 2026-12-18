"""Runtime-toggleable internal audio output tap and DSP quality analyzer.

Captures the exact final 16kHz PCM stream emitted by FlushableAudioPlayer right
before it reaches the audio hardware, tracks real-time callback underruns, and
saves rotating WAV + JSON analysis artifacts without requiring external mic recording.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import threading
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TurnQualityReport:
    timestamp: str
    wav_path: str
    sample_rate: int
    duration_sec: float
    onset_ms: float
    first_200ms_rms_dbfs: float
    body_rms_dbfs: float
    peak_dbfs: float
    clipped_samples: int
    callback_underrun_count: int
    callback_underrun_ms: float
    expected_transcript: str
    verdict: str
    recommendations: list[str]


def _rms_dbfs(samples: np.ndarray) -> float:
    if samples.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
    if rms <= 1e-6:
        return -96.0
    return round(20.0 * math.log10(rms / 32768.0), 1)


def analyze_pcm16_turn(
    pcm_bytes: bytes,
    sample_rate: int,
    underrun_count: int,
    underrun_ms: float,
    expected_transcript: str = "",
    wav_path: str = "",
    timestamp: str = "",
) -> TurnQualityReport:
    """Compute objective DSP metrics on the final digital audio output of a turn."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    n = samples.size
    duration_sec = round(n / sample_rate, 3) if n else 0.0

    peak = int(np.max(np.abs(samples))) if n else 0
    peak_dbfs = round(20.0 * math.log10(peak / 32768.0), 1) if peak > 0 else -96.0
    clipped = int(np.sum(np.abs(samples) >= 32767)) if n else 0

    # Find first 10ms window exceeding -40 dBFS (speech onset)
    win = max(1, int(sample_rate * 0.01))
    onset_sample = n
    threshold_amp = 32768.0 * (10.0 ** (-40.0 / 20.0))  # ~327
    for idx in range(0, n, win):
        seg = samples[idx : idx + win]
        if seg.size and float(np.sqrt(np.mean(seg.astype(np.float32) ** 2))) >= threshold_amp:
            onset_sample = idx
            break
    onset_ms = round((onset_sample / sample_rate) * 1000.0, 1) if n else 0.0

    # Compare first 200ms after onset vs overall speech body
    s_start = min(onset_sample, n)
    s_200 = min(s_start + int(sample_rate * 0.2), n)
    first_200_db = _rms_dbfs(samples[s_start:s_200])
    body_db = _rms_dbfs(samples[s_start:])

    recs: list[str] = []
    if underrun_count > 0:
        recs.append(
            f"실시간 재생 언더런 {underrun_count}회({underrun_ms:.0f}ms) 발생 → config.yaml의 prebuffer_ms를 상향하세요."
        )
    if clipped > 10:
        recs.append(f"디지털 클리핑 {clipped}샘플 감지 → 출력 게인/볼륨을 낮추세요.")
    if onset_ms < 40.0 and duration_sec > 0.3:
        recs.append(
            f"음성 시작 선행 여유가 {onset_ms:.0f}ms로 매우 짧음 → 스피커 앰프 첫 글자 잘림 방지를 위해 lead_in_ms를 120~200ms로 유지하세요."
        )
    if first_200_db < body_db - 10.0 and body_db > -40.0:
        recs.append(
            f"초반 200ms 음량({first_200_db}dBFS)이 본문({body_db}dBFS)보다 낮음 → 첫 음절 감쇠 여부 확인 필요."
        )

    if not recs:
        verdict = "OK (디지털 출력 정상 — 언더런/클리핑 없음)"
        recs.append(
            "디지털 출력 파형은 정상입니다. 만약 귀로만 첫 글자가 잘린다면 외부 스피커 앰프 절전 뮤트 영향이므로 lead_in_ms 또는 keepalive 강도를 높이세요."
        )
    else:
        verdict = "WARN (개선 포인트 감지)"

    return TurnQualityReport(
        timestamp=timestamp or dt.datetime.now().isoformat(timespec="seconds"),
        wav_path=wav_path,
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        onset_ms=onset_ms,
        first_200ms_rms_dbfs=first_200_db,
        body_rms_dbfs=body_db,
        peak_dbfs=peak_dbfs,
        clipped_samples=clipped,
        callback_underrun_count=underrun_count,
        callback_underrun_ms=round(underrun_ms, 1),
        expected_transcript=expected_transcript.strip(),
        verdict=verdict,
        recommendations=recs,
    )


class AudioDiagnosticsTap:
    """Thread-safe runtime-toggleable digital tap for FlushableAudioPlayer."""

    STATE_FILENAME = ".diag_enabled"

    def __init__(
        self,
        output_dir: Path,
        sample_rate: int = 16000,
        enabled: bool = False,
        max_files: int = 20,
    ) -> None:
        self.output_dir = output_dir
        self.sample_rate = sample_rate
        self.max_files = max(1, max_files)
        self._state_file = output_dir / self.STATE_FILENAME
        self._lock = threading.Lock()
        self._enabled = enabled
        self._turn_pcm = bytearray()
        self._recording_turn = False
        self._underrun_count = 0
        self._underrun_samples = 0
        self._transcript_parts: list[str] = []
        self._last_report: TurnQualityReport | None = None

        # Sync initial flag file if it already exists on disk
        self.sync_from_disk(init_default=enabled)

    def sync_from_disk(self, init_default: bool | None = None) -> bool:
        """Read runtime toggle flag file so external CLI (ops/diag.py) toggles mode live."""
        try:
            if self._state_file.is_file():
                val = self._state_file.read_text(encoding="utf-8").strip().lower()
                new_enabled = val in ("1", "true", "on", "yes")
                with self._lock:
                    if new_enabled != self._enabled:
                        self._enabled = new_enabled
                        logger.info("Audio diagnostics mode changed via runtime flag -> %s", "ON" if new_enabled else "OFF")
                        if not new_enabled:
                            self._reset_turn_locked()
            elif init_default is not None:
                self.set_enabled(init_default, persist=True)
        except Exception as exc:
            logger.debug("Diagnostics flag sync failed: %s", exc)
        return self._enabled

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool, persist: bool = True) -> bool:
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled:
                self._reset_turn_locked()
        if persist:
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                self._state_file.write_text("on\n" if enabled else "off\n", encoding="utf-8")
            except Exception as exc:
                logger.warning("Failed to persist diagnostics flag: %s", exc)
        logger.info("Audio diagnostics mode -> %s", "ON" if self._enabled else "OFF")
        return self._enabled

    def _reset_turn_locked(self) -> None:
        self._turn_pcm.clear()
        self._recording_turn = False
        self._underrun_count = 0
        self._underrun_samples = 0
        self._transcript_parts.clear()

    def begin_turn(self) -> None:
        with self._lock:
            if not self._enabled:
                return
            self._reset_turn_locked()
            self._recording_turn = True

    def add_transcript_chunk(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self._enabled and self._recording_turn:
                self._transcript_parts.append(text)

    def record_output_frame(self, pcm_bytes: bytes, is_underrun: bool = False) -> None:
        """Called from FlushableAudioPlayer._pop_mono_bytes() on every active output frame."""
        if not self._enabled or not pcm_bytes:
            return
        with self._lock:
            if not self._recording_turn:
                return
            self._turn_pcm.extend(pcm_bytes)
            if is_underrun:
                self._underrun_count += 1
                self._underrun_samples += len(pcm_bytes) // 2

    def finish_and_save_turn(self) -> TurnQualityReport | None:
        """Finalize current turn capture, write WAV + JSON report, and enforce ring rotation."""
        with self._lock:
            if not self._enabled or not self._recording_turn or not self._turn_pcm:
                self._reset_turn_locked()
                return None
            pcm = bytes(self._turn_pcm)
            underruns = self._underrun_count
            underrun_ms = (self._underrun_samples / self.sample_rate) * 1000.0
            transcript = "".join(self._transcript_parts)
            self._reset_turn_locked()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        wav_file = self.output_dir / f"turn_{stamp}.wav"
        json_file = self.output_dir / f"turn_{stamp}.json"

        with wave.open(str(wav_file), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm)

        report = analyze_pcm16_turn(
            pcm_bytes=pcm,
            sample_rate=self.sample_rate,
            underrun_count=underruns,
            underrun_ms=underrun_ms,
            expected_transcript=transcript,
            wav_path=str(wav_file),
        )
        json_file.write_text(
            json.dumps(asdict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._last_report = report
        self._rotate_files()
        logger.info(
            "[진단 저장] %s (%.2fs, onset=%.0fms, underruns=%d, verdict=%s)",
            wav_file.name,
            report.duration_sec,
            report.onset_ms,
            report.callback_underrun_count,
            report.verdict,
        )
        return report

    def _rotate_files(self) -> None:
        wavs = sorted(self.output_dir.glob("turn_*.wav"))
        excess = len(wavs) - self.max_files
        for old_wav in wavs[: max(0, excess)]:
            old_json = old_wav.with_suffix(".json")
            for p in (old_wav, old_json):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def get_latest_reports(self, limit: int = 5) -> list[dict[str, Any]]:
        if not self.output_dir.is_dir():
            return []
        files = sorted(self.output_dir.glob("turn_*.json"), reverse=True)[:limit]
        reports = []
        for f in files:
            try:
                reports.append(json.loads(f.read_text(encoding="utf-8")))
            except Exception:
                pass
        return reports

    def status(self) -> dict[str, Any]:
        wav_count = len(list(self.output_dir.glob("turn_*.wav"))) if self.output_dir.is_dir() else 0
        return {
            "enabled": self._enabled,
            "output_dir": str(self.output_dir),
            "saved_turns": wav_count,
            "max_files": self.max_files,
            "latest_verdict": self._last_report.verdict if self._last_report else None,
        }

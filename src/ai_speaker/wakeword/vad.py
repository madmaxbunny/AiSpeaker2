"""Silero VAD (via sherpa-onnx) with lightweight RMS energy fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class VoiceActivityGate:
    """First-stage lightweight VAD gate to skip KWS inference during silence."""

    def __init__(
        self,
        model_path: Path | None = None,
        sample_rate: int = 16000,
        threshold: float = 0.45,
        energy_fallback_rms: float = 0.008,
    ) -> None:
        self.model_path = model_path
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.energy_fallback_rms = energy_fallback_rms
        self._vad = None
        self._window_size = 512  # Silero VAD 16kHz window (32ms)
        self._buf = np.zeros(0, dtype=np.float32)

    def initialize(self) -> None:
        if self.model_path is None or not self.model_path.is_file():
            logger.info(
                "Silero VAD model not found at %s; using lightweight RMS energy gate.",
                self.model_path,
            )
            return
        try:
            import sherpa_onnx  # type: ignore

            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(self.model_path)
            cfg.silero_vad.threshold = self.threshold
            cfg.silero_vad.min_silence_duration = 0.25
            cfg.silero_vad.min_speech_duration = 0.1
            cfg.silero_vad.window_size = self._window_size
            cfg.sample_rate = self.sample_rate
            cfg.num_threads = 1
            cfg.provider = "cpu"
            self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
            logger.info("Silero VAD initialized (%s, threshold=%.2f)", self.model_path, self.threshold)
        except Exception as exc:
            logger.warning("Failed to initialize Silero VAD (%s); using RMS energy gate.", exc)
            self._vad = None

    def is_speech(self, samples_f32: np.ndarray) -> bool:
        if samples_f32.size == 0:
            return False
        if self._vad is None:
            rms = float(np.sqrt(np.mean(samples_f32 * samples_f32)))
            return rms >= self.energy_fallback_rms

        self._buf = np.concatenate([self._buf, samples_f32])
        detected = False
        while self._buf.size >= self._window_size:
            window = self._buf[: self._window_size]
            self._buf = self._buf[self._window_size :]
            self._vad.accept_waveform(window)
            if self._vad.is_speech_detected():
                detected = True
            while not self._vad.empty():
                self._vad.pop()
        return detected

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        if self._vad is not None:
            try:
                self._vad.reset()
            except Exception:
                pass

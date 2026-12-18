"""Abstract interface for interchangeable local Wake Word engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class WakeWordMatch:
    keyword: str
    raw_result: str = ""


class WakeWordEngine(ABC):
    """Interface allowing sherpa-onnx KWS or future openWakeWord drop-in swaps."""

    @abstractmethod
    def initialize(self) -> None:
        """Load models and allocate stream state."""

    @abstractmethod
    def process_pcm16(self, pcm_bytes: bytes) -> WakeWordMatch | None:
        """Feed 16kHz mono int16 PCM bytes and return WakeWordMatch if triggered."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal streaming state (called after trigger or session end)."""

    def close(self) -> None:
        """Release resources if needed."""

"""AI Speaker runtime states."""

from __future__ import annotations

from enum import Enum


class SpeakerState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    MUTED = "MUTED"

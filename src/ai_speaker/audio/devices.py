"""Name-based PipeWire / PortAudio device resolution for reSpeaker XVF3800."""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ResolvedAudioDevice:
    index: int | None
    name: str
    channels: int
    default_samplerate: float


def list_audio_devices() -> list[dict]:
    """Return PortAudio device descriptors."""
    import sounddevice as sd

    devices = sd.query_devices()
    return [dict(d, index=i) for i, d in enumerate(devices)]


def resolve_audio_device(
    device_match: str,
    direction: str,
    preferred_channels: int = 2,
) -> ResolvedAudioDevice:
    """Find input/output device matching `device_match`, with PipeWire default fallback.

    Using PipeWire's 'pipewire'/'default' node when direct ALSA device is owned by
    WirePlumber avoids ALSA busy errors while still routing directly to XVF3800.
    """
    import sounddevice as sd

    key = "max_input_channels" if direction == "input" else "max_output_channels"
    devices = sd.query_devices()

    # 1. Prefer PipeWire/Pulse virtual sink/source if present (shares device cleanly with wpctl/pw-play)
    # unless an explicit non-PipeWire ALSA match is needed.
    # Actually: check direct match first, then pipewire/pulse/default.
    match_lower = device_match.lower()
    direct_candidates: list[tuple[int, dict]] = []
    pipewire_candidates: list[tuple[int, dict]] = []

    for idx, dev in enumerate(devices):
        max_ch = int(dev.get(key, 0))
        if max_ch <= 0:
            continue
        name = str(dev.get("name", ""))
        name_lower = name.lower()
        if match_lower and match_lower in name_lower:
            direct_candidates.append((idx, dev))
        elif name_lower in ("pipewire", "pulse", "default"):
            pipewire_candidates.append((idx, dev))

    # Prefer PipeWire node when available because WirePlumber sets XVF3800 as default
    # and allows concurrent playback (chimes, media, Live API) without ALSA EBUSY.
    if pipewire_candidates:
        # Rank: pipewire > default > pulse
        priority = {"pipewire": 0, "default": 1, "pulse": 2}
        pipewire_candidates.sort(key=lambda item: priority.get(str(item[1]["name"]).lower(), 99))
        idx, dev = pipewire_candidates[0]
        channels = min(preferred_channels, int(dev[key]))
        logger.info(
            "Resolved %s device via PipeWire node [%d] %s (ch=%d)",
            direction,
            idx,
            dev["name"],
            channels,
        )
        return ResolvedAudioDevice(
            index=idx,
            name=str(dev["name"]),
            channels=channels,
            default_samplerate=float(dev.get("default_samplerate", 16000.0)),
        )

    if direct_candidates:
        idx, dev = direct_candidates[0]
        channels = min(preferred_channels, int(dev[key]))
        logger.info(
            "Resolved %s device directly [%d] %s (ch=%d)",
            direction,
            idx,
            dev["name"],
            channels,
        )
        return ResolvedAudioDevice(
            index=idx,
            name=str(dev["name"]),
            channels=channels,
            default_samplerate=float(dev.get("default_samplerate", 16000.0)),
        )

    logger.warning(
        "No matching %s device for '%s'; falling back to system default.",
        direction,
        device_match,
    )
    return ResolvedAudioDevice(
        index=None,
        name="system-default",
        channels=1,
        default_samplerate=16000.0,
    )

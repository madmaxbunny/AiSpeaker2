"""Tests for XVF3800 USB control wire format, LED state mapping, DOA, and Mute GPI."""

from __future__ import annotations

import math
import struct

from ai_speaker.core.state import SpeakerState
from ai_speaker.hardware.xvf3800 import (
    CONTROL_SUCCESS,
    LedEffect,
    XVF3800Controller,
    pack_param_values,
    unpack_param_response,
)


class FakeUsbDevice:
    def __init__(self) -> None:
        self.writes: list[tuple[int, int, bytes]] = []
        self.read_responses: dict[tuple[int, int], bytes] = {}

    def ctrl_transfer(self, bmRequestType, bRequest, wValue, wIndex, data_or_length, timeout):
        if bmRequestType == 0x40:  # OUT
            self.writes.append((wIndex, wValue, bytes(data_or_length)))
            return len(data_or_length)
        # IN
        key = (wIndex, wValue & 0x7F)
        return self.read_responses[key]


def test_pack_unpack_roundtrip():
    raw_u32 = bytes([CONTROL_SUCCESS]) + pack_param_values("uint32", [0x0088FF])
    assert unpack_param_response("uint32", 1, raw_u32) == (0x0088FF,)

    raw_u8 = bytes([CONTROL_SUCCESS]) + pack_param_values("uint8", [2, 0, 6])
    assert unpack_param_response("uint8", 3, raw_u8) == (2, 0, 6)


def test_xvf3800_controller_reads_and_led_states():
    dev = FakeUsbDevice()
    dev.read_responses[(48, 0)] = bytes([CONTROL_SUCCESS, 2, 0, 6])  # VERSION
    dev.read_responses[(36, 0)] = bytes([CONTROL_SUCCESS, 0, 1, 1])  # GPI_READ_VALUES (muted=True)
    dev.read_responses[(33, 75)] = bytes([CONTROL_SUCCESS]) + struct.pack(
        "<4f", 0.0, math.pi / 2, math.pi, math.pi / 2
    )
    dev.read_responses[(33, 80)] = bytes([CONTROL_SUCCESS]) + struct.pack(
        "<4f", 0.0, 0.2, 0.1, 0.85
    )

    ctrl = XVF3800Controller(usb_dev=dev, led_brightness=120)
    assert ctrl.get_firmware_version() == "2.0.6"
    assert ctrl.is_hardware_muted() is True

    doa = ctrl.get_doa()
    assert doa is not None
    assert doa.active_angle_deg == 90.0

    ctrl.set_state_led(SpeakerState.LISTENING)
    assert (20, 12, bytes([LedEffect.DOA])) in dev.writes

    ctrl.set_state_led(SpeakerState.MUTED)
    assert (20, 12, bytes([LedEffect.SINGLE_COLOR])) in dev.writes

    ctrl.configure_for_asr(1.8)
    # Must route FL to linear amplified raw mic 0 (3, 0) for WebRTC AEC3 during Bluetooth playback
    assert (35, 15, bytes([3, 0])) in dev.writes

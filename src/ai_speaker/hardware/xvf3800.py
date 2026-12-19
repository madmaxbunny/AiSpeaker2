"""Direct USB Vendor Control interface for Seeed Studio reSpeaker XVF3800 4-Mic Array.

Protocol constants match the official Seeed/XMOS xvf_host.py specification
(VID 0x2886, PID 0x001A, USB Vendor Control transfers).
"""

from __future__ import annotations

import logging
import math
import struct
import threading
import time
from dataclasses import dataclass
from typing import Any

from ai_speaker.core.state import SpeakerState

logger = logging.getLogger(__name__)

CONTROL_SUCCESS = 0
SERVICER_COMMAND_RETRY = 64

# (resid, cmdid, count, access, data_type)
XVF3800_PARAMETERS: dict[str, tuple[int, int, int, str, str]] = {
    "VERSION": (48, 0, 3, "ro", "uint8"),
    "BLD_MSG": (48, 1, 50, "ro", "char"),
    "AEC_ASROUTONOFF": (33, 35, 1, "rw", "int32"),
    "AEC_ASROUTGAIN": (33, 36, 1, "rw", "float"),
    "AEC_AZIMUTH_VALUES": (33, 75, 4, "ro", "radians"),
    "AEC_SPENERGY_VALUES": (33, 80, 4, "ro", "float"),
    "AUDIO_MGR_MIC_GAIN": (35, 0, 1, "rw", "float"),
    "AUDIO_MGR_SELECTED_AZIMUTHS": (35, 11, 2, "ro", "radians"),
    "AUDIO_MGR_OP_L": (35, 15, 2, "rw", "uint8"),
    "AUDIO_MGR_OP_R": (35, 19, 2, "rw", "uint8"),
    "LED_EFFECT": (20, 12, 1, "rw", "uint8"),
    "LED_BRIGHTNESS": (20, 13, 1, "rw", "uint8"),
    "LED_GAMMIFY": (20, 14, 1, "rw", "uint8"),
    "LED_SPEED": (20, 15, 1, "rw", "uint8"),
    "LED_COLOR": (20, 16, 1, "rw", "uint32"),
    "LED_DOA_COLOR": (20, 17, 2, "rw", "uint32"),
    "LED_RING_COLOR": (20, 19, 12, "rw", "uint32"),
    "GPO_READ_VALUES": (20, 0, 5, "ro", "uint8"),
    "GPI_READ_VALUES": (36, 0, 3, "ro", "uint8"),
}


class LedEffect:
    OFF = 0
    BREATH = 1
    RAINBOW = 2
    SINGLE_COLOR = 3
    DOA = 4
    RING = 5


@dataclass
class DoaTelemetry:
    azimuth_degrees: list[float]
    speech_energy: list[float]
    active_angle_deg: float | None


def pack_param_values(data_type: str, values: list[Any]) -> bytes:
    """Serialize host parameter values according to XVF3800 wire format."""
    if data_type in ("float", "radians"):
        return b"".join(struct.pack("<f", float(v)) for v in values)
    if data_type == "uint8":
        return bytes(int(v) & 0xFF for v in values)
    if data_type == "uint32":
        return b"".join(struct.pack("<I", int(v)) for v in values)
    if data_type == "int32":
        return b"".join(struct.pack("<i", int(v)) for v in values)
    if data_type == "char":
        if len(values) == 1 and isinstance(values[0], str):
            return values[0].encode("utf-8")
        return bytes(values)
    return b"".join(struct.pack("<i", int(v)) for v in values)


def unpack_param_response(data_type: str, count: int, raw: bytes) -> Any:
    """Deserialize XVF3800 response bytes (excluding leading status byte)."""
    payload = raw[1:]
    if data_type == "uint8":
        return tuple(struct.unpack(f"<{count}B", payload[:count]))
    if data_type == "char":
        return payload[:count].rstrip(b"\x00").decode("utf-8", errors="ignore")
    if data_type in ("float", "radians"):
        return tuple(struct.unpack(f"<{count}f", payload[: count * 4]))
    if data_type == "uint32":
        return tuple(struct.unpack(f"<{count}I", payload[: count * 4]))
    if data_type == "int32":
        return tuple(struct.unpack(f"<{count}i", payload[: count * 4]))
    return tuple(payload)


def response_length(data_type: str, count: int) -> int:
    if data_type in ("uint8", "char"):
        return count + 1
    if data_type in ("float", "radians", "uint32", "int32"):
        return count * 4 + 1
    return count * 2 + 1


class XVF3800Controller:
    """Thread-safe controller for reSpeaker XVF3800 LED, DOA, channel mux, and Mute GPI.

    Gracefully degrades to a no-op stub when USB access is disabled, unavailable,
    or lacks permissions (so tests and non-Pi environments never crash).
    """

    TIMEOUT_MS = 5000

    def __init__(
        self,
        vendor_id: int = 0x2886,
        product_id: int = 0x001A,
        led_brightness: int = 128,
        enabled: bool = True,
        usb_dev: Any | None = None,
    ) -> None:
        self.vendor_id = vendor_id
        self.product_id = product_id
        self.led_brightness = max(0, min(255, led_brightness))
        self.enabled = enabled
        self._dev: Any | None = usb_dev
        self._lock = threading.Lock()
        self._connected = usb_dev is not None

    @property
    def connected(self) -> bool:
        return self._connected and self._dev is not None

    def connect(self) -> bool:
        if not self.enabled:
            logger.info("XVF3800 USB control disabled in config.")
            return False
        if self._dev is not None:
            self._connected = True
            return True
        try:
            import usb.core  # type: ignore

            dev = usb.core.find(idVendor=self.vendor_id, idProduct=self.product_id)
            if dev is None:
                logger.warning(
                    "XVF3800 USB device (%04x:%04x) not found.",
                    self.vendor_id,
                    self.product_id,
                )
                return False
            self._dev = dev
            self._connected = True
            ver = self.get_firmware_version()
            logger.info("XVF3800 USB control connected (firmware=%s).", ver)
            return True
        except Exception as exc:
            logger.warning(
                "XVF3800 USB control unavailable (%s). Check udev rules (99-respeaker-xvf3800.rules).",
                exc,
            )
            self._connected = False
            return False

    def close(self) -> None:
        with self._lock:
            if self._dev is not None:
                try:
                    import usb.util  # type: ignore

                    usb.util.dispose_resources(self._dev)
                except Exception:
                    pass
                self._dev = None
            self._connected = False

    def write_param(self, name: str, values: list[Any]) -> bool:
        if not self.connected:
            return False
        spec = XVF3800_PARAMETERS.get(name)
        if spec is None:
            raise KeyError(f"Unknown XVF3800 parameter: {name}")
        resid, cmdid, count, access, data_type = spec
        if access == "ro":
            raise ValueError(f"Parameter {name} is read-only")
        if len(values) != count:
            raise ValueError(f"Parameter {name} expects {count} value(s), got {len(values)}")

        payload = pack_param_values(data_type, values)
        bm_request_type = 0x40  # CTRL_OUT | CTRL_TYPE_VENDOR | CTRL_RECIPIENT_DEVICE
        with self._lock:
            try:
                self._dev.ctrl_transfer(
                    bm_request_type, 0, cmdid, resid, payload, self.TIMEOUT_MS
                )
                return True
            except Exception as exc:
                logger.debug("XVF3800 write %s failed: %s", name, exc)
                return False

    def read_param(self, name: str) -> Any | None:
        if not self.connected:
            return None
        spec = XVF3800_PARAMETERS.get(name)
        if spec is None:
            raise KeyError(f"Unknown XVF3800 parameter: {name}")
        resid, cmdid, count, _access, data_type = spec
        wvalue = 0x80 | cmdid
        length = response_length(data_type, count)
        bm_request_type = 0xC0  # CTRL_IN | CTRL_TYPE_VENDOR | CTRL_RECIPIENT_DEVICE

        with self._lock:
            try:
                for _ in range(50):
                    raw = bytes(
                        self._dev.ctrl_transfer(
                            bm_request_type, 0, wvalue, resid, length, self.TIMEOUT_MS
                        )
                    )
                    if not raw:
                        return None
                    status = raw[0]
                    if status == CONTROL_SUCCESS:
                        return unpack_param_response(data_type, count, raw)
                    if status == SERVICER_COMMAND_RETRY:
                        time.sleep(0.01)
                        continue
                    logger.debug("XVF3800 read %s returned status=%d", name, status)
                    return None
            except Exception as exc:
                logger.debug("XVF3800 read %s failed: %s", name, exc)
                return None
        return None

    def get_firmware_version(self) -> str | None:
        val = self.read_param("VERSION")
        if not val:
            return None
        return ".".join(str(x) for x in val)

    def get_channel_mapping(self) -> dict[str, tuple[int, int] | None]:
        return {
            "L": self.read_param("AUDIO_MGR_OP_L"),
            "R": self.read_param("AUDIO_MGR_OP_R"),
        }

    def configure_for_asr(self, asr_gain: float = 3.0) -> None:
        """Configure XVF3800 dual-channel output:

        - Channel L (index 0): Category 3, Source 0 (Linear Amplified Raw Mic 0 — omnidirectional,
          -41ms lower latency, optimal linear echo path for PipeWire WebRTC AEC3 during Bluetooth music).
        - Channel R (index 1): Dedicated 4-mic ASR beam output (7, 3) with tuned gain for quiet/dialog.
        """
        if not self.connected:
            return
        gain = max(0.5, min(20.0, float(asr_gain)))
        ok1 = self.write_param("AEC_ASROUTONOFF", [1])
        ok2 = self.write_param("AEC_ASROUTGAIN", [gain])
        ok3 = self.write_param("AUDIO_MGR_OP_L", [3, 0])
        logger.info(
            "XVF3800 dual-channel configured (FL=linear_mic0(3,0) [%s], FR=ASR_beam ASROUTONOFF=1 [%s] ASROUTGAIN=%.1f [%s])",
            ok3,
            ok1,
            gain,
            ok2,
        )

    def get_doa(self) -> DoaTelemetry | None:
        azimuths = self.read_param("AEC_AZIMUTH_VALUES")
        energies = self.read_param("AEC_SPENERGY_VALUES")
        if azimuths is None or energies is None:
            return None
        deg_list = [
            round(math.degrees(rad) % 360.0, 1) if not math.isnan(rad) else -1.0
            for rad in azimuths
        ]
        energy_list = [round(float(e), 4) for e in energies]
        # Index 3 is the auto-selected beam; fallback to highest speech energy beam
        active_angle = None
        if len(deg_list) >= 4 and deg_list[3] >= 0 and energy_list[3] > 0:
            active_angle = deg_list[3]
        elif energy_list:
            best_idx = max(range(len(energy_list)), key=lambda i: energy_list[i])
            if energy_list[best_idx] > 0 and deg_list[best_idx] >= 0:
                active_angle = deg_list[best_idx]
        return DoaTelemetry(
            azimuth_degrees=deg_list,
            speech_energy=energy_list,
            active_angle_deg=active_angle,
        )

    def is_hardware_muted(self) -> bool | None:
        """Read onboard Mute GPI pin state (index 0 = Pin X1D09)."""
        vals = self.read_param("GPI_READ_VALUES")
        if not vals:
            return None
        return bool(vals[0] == 0)  # Active-low mute button state

    def set_state_led(self, state: SpeakerState) -> None:
        """Update the 12x WS2812 RGB LED ring to reflect speaker state."""
        if not self.connected:
            return
        try:
            if state == SpeakerState.IDLE:
                # Subtle dim DOA tracking so user can visually see the mic is alive & tracking voice
                idle_brightness = max(24, self.led_brightness // 3)
                self.write_param("LED_BRIGHTNESS", [idle_brightness])
                self.write_param("LED_DOA_COLOR", [0x001122, 0x0088AA])
                self.write_param("LED_EFFECT", [LedEffect.DOA])
            elif state == SpeakerState.LISTENING:
                # Bright cyan/white DOA direction pointer during active Gemini conversation
                self.write_param("LED_BRIGHTNESS", [min(255, max(self.led_brightness, 180))])
                self.write_param("LED_DOA_COLOR", [0x0055AA, 0xFFFFFF])
                self.write_param("LED_EFFECT", [LedEffect.DOA])
            elif state == SpeakerState.THINKING:
                # Spinning rainbow / active processing feedback
                self.write_param("LED_BRIGHTNESS", [self.led_brightness])
                self.write_param("LED_SPEED", [2])
                self.write_param("LED_EFFECT", [LedEffect.RAINBOW])
            elif state == SpeakerState.SPEAKING:
                # Soft blue/cyan breathing while AI speaks
                self.write_param("LED_BRIGHTNESS", [self.led_brightness])
                self.write_param("LED_COLOR", [0x0088FF])
                self.write_param("LED_SPEED", [1])
                self.write_param("LED_EFFECT", [LedEffect.BREATH])
            elif state == SpeakerState.MUTED:
                self.write_param("LED_BRIGHTNESS", [self.led_brightness])
                self.write_param("LED_COLOR", [0xFF0000])
                self.write_param("LED_EFFECT", [LedEffect.SINGLE_COLOR])
        except Exception as exc:
            logger.debug("Failed to update XVF3800 LED for state %s: %s", state, exc)

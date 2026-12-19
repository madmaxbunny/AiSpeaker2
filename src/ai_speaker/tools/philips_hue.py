"""Async Philips Hue Bridge controller (ported & upgraded from ref/AiSpeaker PhilipsHueService)."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from ai_speaker.config import PhilipsHueConfig
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Convenience presets mapping Korean/English color names -> (hue 0..65535, sat 0..254)
COLOR_PRESETS: dict[str, tuple[int, int]] = {
    "빨강": (0, 254),
    "빨간색": (0, 254),
    "red": (0, 254),
    "주황": (5500, 254),
    "주황색": (5500, 254),
    "orange": (5500, 254),
    "노랑": (12750, 254),
    "노란색": (12750, 254),
    "yellow": (12750, 254),
    "초록": (25500, 254),
    "초록색": (25500, 254),
    "green": (25500, 254),
    "파랑": (46920, 254),
    "파란색": (46920, 254),
    "blue": (46920, 254),
    "보라": (52000, 254),
    "보라색": (52000, 254),
    "purple": (52000, 254),
    "분홍": (56100, 200),
    "분홍색": (56100, 200),
    "pink": (56100, 200),
    "흰색": (34000, 0),
    "하양": (34000, 0),
    "white": (34000, 0),
    "따뜻한색": (8000, 140),
    "전구색": (8000, 140),
    "warm": (8000, 140),
}


def _is_placeholder(value: str) -> bool:
    v = value.strip().lower()
    if not v:
        return True
    return v.startswith("your_") or v.endswith("_here") or v in {"changeme", "placeholder", "example"}


def is_hue_configured(config: PhilipsHueConfig) -> bool:
    """Return True only when Philips Hue is enabled with real (non-placeholder) host & username."""
    if not config.enabled:
        return False
    return not _is_placeholder(config.host) and not _is_placeholder(config.username)


class PhilipsHueClient:
    """Non-blocking HTTP client for local Philips Hue Bridge v1 REST API."""

    def __init__(self, config: PhilipsHueConfig, client: httpx.AsyncClient | None = None) -> None:
        self.config = config
        self._client = client

    def _state_url(self, light_id: int | None) -> str:
        lid = light_id if light_id is not None else self.config.default_light_id
        return f"http://{self.config.host}/api/{self.config.username}/lights/{lid}/state"

    async def _put_state(self, payload: dict[str, Any], light_id: int | None = None) -> dict[str, Any]:
        if not self.config.enabled:
            return {"ok": False, "error": "Philips Hue 연동이 비활성화되어 있습니다."}
        if _is_placeholder(self.config.host) or _is_placeholder(self.config.username):
            return {
                "ok": False,
                "error": "Philips Hue 설정(HUE_HOST 또는 .env의 HUE_USERNAME)이 완료되지 않았습니다.",
            }

        url = self._state_url(light_id)
        try:
            if self._client is not None:
                resp = await self._client.put(url, json=payload, timeout=self.config.timeout_sec)
            else:
                async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
                    resp = await client.put(url, json=payload)

            ok = 200 <= resp.status_code < 300
            logger.info("Philips Hue PUT %s -> %d (%s)", payload, resp.status_code, resp.text[:120])
            return {"ok": ok, "status_code": resp.status_code, "response": resp.text}
        except Exception as exc:
            logger.warning("Philips Hue request failed: %s", exc)
            return {"ok": False, "error": f"Hue 브리지 통신 실패: {exc}"}

    async def set_power(self, on: bool, light_id: int | None = None) -> dict[str, Any]:
        return await self._put_state({"on": bool(on)}, light_id=light_id)

    async def set_brightness(self, brightness_percent: int, light_id: int | None = None) -> dict[str, Any]:
        pct = max(0, min(100, int(brightness_percent)))
        bri = max(1, min(254, int(round(pct * 254 / 100)))) if pct > 0 else 0
        payload = {"on": pct > 0, "bri": bri} if pct > 0 else {"on": False}
        result = await self._put_state(payload, light_id=light_id)
        result["brightness_percent"] = pct
        return result

    async def set_color(
        self,
        color_name: str | None = None,
        hue: int | None = None,
        saturation: int | None = None,
        light_id: int | None = None,
    ) -> dict[str, Any]:
        if color_name:
            preset = COLOR_PRESETS.get(color_name.strip().lower())
            if preset is not None:
                hue, saturation = preset
        if hue is None:
            return {"ok": False, "error": f"알 수 없는 색상입니다: {color_name}"}
        h = max(0, min(65535, int(hue)))
        s = max(0, min(254, int(saturation if saturation is not None else 254)))
        result = await self._put_state({"on": True, "hue": h, "sat": s}, light_id=light_id)
        result["hue"] = h
        result["saturation"] = s
        return result


def register_philips_hue_tools(
    registry: ToolRegistry,
    config: PhilipsHueConfig,
    client: PhilipsHueClient | None = None,
) -> PhilipsHueClient | None:
    if not config.enabled:
        return None
    if client is None and not is_hue_configured(config):
        logger.info(
            "Philips Hue tools skipped (HUE_HOST or HUE_USERNAME not configured in .env)."
        )
        return None
    hue_client = client or PhilipsHueClient(config)

    async def _power(args: dict[str, Any]) -> dict[str, Any]:
        return await hue_client.set_power(
            on=bool(args.get("on", True)),
            light_id=args.get("light_id"),
        )

    async def _brightness(args: dict[str, Any]) -> dict[str, Any]:
        return await hue_client.set_brightness(
            brightness_percent=int(args.get("brightness_percent", 80)),
            light_id=args.get("light_id"),
        )

    async def _color(args: dict[str, Any]) -> dict[str, Any]:
        return await hue_client.set_color(
            color_name=args.get("color_name"),
            hue=args.get("hue"),
            saturation=args.get("saturation"),
            light_id=args.get("light_id"),
        )

    registry.register(
        name="hue_set_power",
        description="필립스 휴(Philips Hue) 스마트 전등을 켜거나 끕니다.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "on": {"type": "BOOLEAN", "description": "true면 켜기, false면 끄기"},
                "light_id": {"type": "INTEGER", "description": "조명 ID (생략 시 기본 조명)"},
            },
            "required": ["on"],
        },
        handler=_power,
        source="philips_hue",
    )
    registry.register(
        name="hue_set_brightness",
        description="필립스 휴 스마트 전등의 밝기를 0~100%로 조절합니다.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "brightness_percent": {
                    "type": "INTEGER",
                    "description": "밝기 퍼센트 (0~100)",
                },
                "light_id": {"type": "INTEGER", "description": "조명 ID (생략 시 기본 조명)"},
            },
            "required": ["brightness_percent"],
        },
        handler=_brightness,
        source="philips_hue",
    )
    registry.register(
        name="hue_set_color",
        description="필립스 휴 스마트 전등의 색상을 변경합니다 (예: 빨간색, 파란색, 따뜻한색, 흰색 또는 hue/saturation 값).",
        parameters={
            "type": "OBJECT",
            "properties": {
                "color_name": {
                    "type": "STRING",
                    "description": "색상 이름 (빨강, 주황, 노랑, 초록, 파랑, 보라, 분홍, 흰색, 따뜻한색 등)",
                },
                "hue": {"type": "INTEGER", "description": "직접 지정 시 Hue 값 (0~65535)"},
                "saturation": {"type": "INTEGER", "description": "채도 값 (0~254)"},
                "light_id": {"type": "INTEGER", "description": "조명 ID (생략 시 기본 조명)"},
            },
        },
        handler=_color,
        source="philips_hue",
    )
    return hue_client

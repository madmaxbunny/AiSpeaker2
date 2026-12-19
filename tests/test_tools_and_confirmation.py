"""Tests for ToolRegistry 2-step confirmation guard, Philips Hue, and Rakazo bridge."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from ai_speaker.config import PhilipsHueConfig, RakazoConfig
from ai_speaker.tools.philips_hue import PhilipsHueClient, register_philips_hue_tools
from ai_speaker.tools.rakazo_bridge import RakazoBridge, register_rakazo_tools
from ai_speaker.tools.registry import ToolRegistry


@pytest.mark.asyncio
async def test_two_step_confirmation_guard():
    registry = ToolRegistry()
    executed: list[dict] = []

    async def fake_send(args: dict):
        executed.append(args)
        return {"ok": True, "sent": True}

    registry.register(
        name="external_send_message",
        description="Send external message",
        parameters={
            "type": "object",
            "properties": {
                "chat_id": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["chat_id", "message"],
        },
        handler=fake_send,
        require_confirmation=True,
        source="mcp:messenger",
    )

    # First call without confirmed=True must NOT execute
    res1 = await registry.execute(
        "external_send_message", {"chat_id": "room1", "message": "안녕"}
    )
    assert res1["ok"] is False
    assert res1["status"] == "confirmation_required"
    assert len(executed) == 0

    # Second call with confirmed=True executes and strips confirmed from handler args
    res2 = await registry.execute(
        "external_send_message",
        {"chat_id": "room1", "message": "안녕", "confirmed": True},
    )
    assert res2["ok"] is True
    assert executed == [{"chat_id": "room1", "message": "안녕"}]


@pytest.mark.asyncio
async def test_philips_hue_tools():
    captured_requests: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured_requests.append((str(request.url), json.loads(request.content.decode())))
        return httpx.Response(200, json=[{"success": True}])

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        hue_cfg = PhilipsHueConfig(
            enabled=True, host="192.0.2.10", default_light_id=3, username="secret-user"
        )
        hue_client = PhilipsHueClient(hue_cfg, client=http_client)
        registry = ToolRegistry()
        register_philips_hue_tools(registry, hue_cfg, client=hue_client)

        r1 = await registry.execute("hue_set_power", {"on": True})
        assert r1["ok"] is True
        r2 = await registry.execute("hue_set_brightness", {"brightness_percent": 50})
        assert r2["ok"] is True
        r3 = await registry.execute("hue_set_color", {"color_name": "파란색"})
        assert r3["ok"] is True

    assert captured_requests[0] == (
        "http://192.0.2.10/api/secret-user/lights/3/state",
        {"on": True},
    )
    assert captured_requests[1][1] == {"on": True, "bri": 127}
    assert captured_requests[2][1] == {"on": True, "hue": 46920, "sat": 254}


def test_philips_hue_skips_unconfigured_or_placeholder():
    registry = ToolRegistry()
    # Placeholder username in .env must NOT register hue_* tools
    cfg_placeholder = PhilipsHueConfig(
        enabled=True,
        host="192.0.2.10",
        username="your_hue_bridge_username_here",
    )
    assert register_philips_hue_tools(registry, cfg_placeholder) is None
    assert registry.tool_names == []

    # Empty host must also skip
    cfg_no_host = PhilipsHueConfig(enabled=True, host="", username="real-token-123")
    assert register_philips_hue_tools(registry, cfg_no_host) is None
    assert registry.tool_names == []


@pytest.mark.asyncio
async def test_rakazo_delegate_and_completion_poll():
    announcements: list[str] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "job-42", "status": "queued"})
        poll_count += 1
        return httpx.Response(200, json={"status": "completed", "summary": "뉴스 요약 완료"})

    async def on_done(msg: str) -> None:
        announcements.append(msg)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        rcfg = RakazoConfig(enabled=True, base_url="http://127.0.0.1:3100", poll_interval_sec=0.05)
        bridge = RakazoBridge(rcfg, on_task_completed=on_done, client=http_client)
        registry = ToolRegistry()
        register_rakazo_tools(registry, rcfg, bridge=bridge)

        res = await registry.execute("delegate_to_rakazo", {"instruction": "네이버 뉴스 요약"})
        assert res["ok"] is True
        assert res["task_id"] == "job-42"

        await asyncio.sleep(0.15)
        await bridge.close()

    assert poll_count >= 1
    assert len(announcements) == 1
    assert "뉴스 요약 완료" in announcements[0]


@pytest.mark.asyncio
async def test_local_media_alias_resolution(tmp_path):
    from ai_speaker.audio.media import LocalMediaPlayer
    from ai_speaker.tools.local_tools import register_local_tools

    dream_mp3 = tmp_path / "dream.mp3"
    dream_mp3.write_bytes(b"fake-mp3")

    player = LocalMediaPlayer(
        media_dir=str(tmp_path),
        aliases={"테스트 음악": str(dream_mp3), "test music": str(dream_mp3)},
    )
    assert player._resolve_file("테스트 음악") == dream_mp3
    assert player._resolve_file("테스트음악") == dream_mp3
    assert player._resolve_file("TEST MUSIC") == dream_mp3
    assert player._resolve_file(str(dream_mp3)) == dream_mp3

    played: list[str] = []

    def fake_play(filename: str) -> dict:
        resolved = player._resolve_file(filename)
        assert resolved == dream_mp3
        played.append(str(resolved))
        return {"ok": True, "file": str(resolved)}

    player.play = fake_play  # type: ignore[method-assign]
    registry = ToolRegistry()
    register_local_tools(registry, media_player=player, on_end_conversation=lambda: None)

    res = await registry.execute("local_media_control", {"action": "play", "filename": "테스트 음악"})
    assert res == {"ok": True, "file": str(dream_mp3)}
    assert played == [str(dream_mp3)]

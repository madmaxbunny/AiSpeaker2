"""Tests for official Spotify Soloist WebSocket client and Spotify Web API search integration."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import websockets

from ai_speaker.config import SpotifyConfig
from ai_speaker.tools.registry import ToolRegistry
from ai_speaker.tools.spotify import (
    SoloistClient,
    SpotifyController,
    SpotifyWebApiClient,
    register_spotify_tools,
)


@pytest.mark.asyncio
async def test_spotify_web_api_client_credentials_search_and_401_retry():
    token_calls = 0
    search_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls, search_calls
        if str(request.url) == "https://accounts.spotify.com/api/token":
            token_calls += 1
            assert request.headers["Authorization"].startswith("Basic ")
            return httpx.Response(
                200,
                json={"access_token": f"tok-{token_calls}", "expires_in": 3600},
            )
        if request.url.path == "/v1/search":
            search_calls += 1
            if search_calls == 1:
                return httpx.Response(401, json={"error": {"message": "expired"}})
            assert request.headers["Authorization"] == "Bearer tok-2"
            assert request.url.params["q"] == "아이유 밤편지"
            assert request.url.params["type"] == "track"
            assert request.url.params["market"] == "KR"
            return httpx.Response(
                200,
                json={
                    "tracks": {
                        "items": [
                            {
                                "uri": "spotify:track:abc123",
                                "name": "밤편지",
                                "artists": [{"name": "아이유"}],
                                "album": {"name": "Palette"},
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = SpotifyConfig(client_id="cid", client_secret="csec", market="KR")
        api = SpotifyWebApiClient(cfg, client=http_client)
        results = await api.search("아이유 밤편지", kind="track", limit=5)

    assert token_calls == 2
    assert search_calls == 2
    assert results == [
        {
            "type": "track",
            "uri": "spotify:track:abc123",
            "name": "밤편지",
            "artists": ["아이유"],
            "album": "Palette",
        }
    ]


@pytest.mark.asyncio
async def test_spotify_web_api_pkce_refresh_token_without_secret():
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://accounts.spotify.com/api/token":
            body = request.content.decode()
            assert "grant_type=refresh_token" in body
            assert "refresh_token=rtok-1" in body
            assert "client_id=cid" in body
            assert "Authorization" not in request.headers
            return httpx.Response(200, json={"access_token": "pkce-tok", "expires_in": 3600})
        return httpx.Response(
            200,
            json={
                "playlists": {
                    "items": [
                        {
                            "uri": "spotify:playlist:pl1",
                            "name": "잔잔한 재즈",
                            "owner": {"display_name": "Spotify"},
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = SpotifyConfig(client_id="cid", refresh_token="rtok-1")
        api = SpotifyWebApiClient(cfg, client=http_client)
        assert api.is_configured is True
        results = await api.search("잔잔한 재즈", kind="playlist")

    assert results == [
        {
            "type": "playlist",
            "uri": "spotify:playlist:pl1",
            "name": "잔잔한 재즈",
            "owner": "Spotify",
        }
    ]


@pytest.mark.asyncio
async def test_soloist_ws_tools_and_audio_focus():
    received_commands: list[dict] = []

    async def fake_soloist_server(ws):
        await ws.send(
            json.dumps(
                {
                    "type": "auth_state",
                    "logged_in": True,
                    "is_active": False,
                    "device_name": "Bunny Speaker",
                }
            )
        )
        await ws.send(
            json.dumps(
                {
                    "type": "playback_state",
                    "is_playing": False,
                    "is_paused": True,
                    "volume": 80,
                    "track": {
                        "uri": "spotify:track:old",
                        "name": "이전 곡",
                        "artists": ["가수A"],
                        "album": "앨범A",
                    },
                }
            )
        )
        async for raw in ws:
            msg = json.loads(raw)
            received_commands.append(msg)
            cmd = msg.get("command")
            await ws.send(json.dumps({"type": "command_result", "command": cmd, "ok": True}))

    def api_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://accounts.spotify.com/api/token":
            return httpx.Response(200, json={"access_token": "t", "expires_in": 3600})
        return httpx.Response(
            200,
            json={
                "tracks": {
                    "items": [
                        {
                            "uri": "spotify:track:iu-01",
                            "name": "밤편지",
                            "artists": [{"name": "아이유"}],
                            "album": {"name": "Palette"},
                        }
                    ]
                }
            },
        )

    local_stopped: list[bool] = []
    async with websockets.serve(fake_soloist_server, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = SpotifyConfig(
            enabled=True,
            soloist_ws_url=f"ws://127.0.0.1:{port}",
            client_id="cid",
            client_secret="csec",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(api_handler)) as http_client:
            soloist = SoloistClient(ws_url=cfg.soloist_ws_url, timeout_sec=3.0)
            web_api = SpotifyWebApiClient(cfg, client=http_client)
            ctrl = SpotifyController(
                cfg,
                soloist=soloist,
                web_api=web_api,
                on_start_playback=lambda: local_stopped.append(True),
            )
            await ctrl.start()
            await asyncio.sleep(0.1)

            registry = ToolRegistry()
            end_calls: list[bool] = []
            register_spotify_tools(
                registry,
                cfg,
                controller=ctrl,
                on_stop_playback=lambda: local_stopped.append(False),
                on_end_conversation=lambda: end_calls.append(True),
            )

            # 1. Search & play triggers activate (since inactive) + play(uri), stops local media, and requests session end
            res = await registry.execute("spotify_play", {"query": "아이유 밤편지", "kind": "track"})
            assert res["ok"] is True
            assert res["played"]["uri"] == "spotify:track:iu-01"
            assert local_stopped == [True]
            assert len(end_calls) == 1
            assert [c["command"] for c in received_commands[:2]] == ["activate", "play"]
            assert received_commands[1]["uri"] == "spotify:track:iu-01"

            # 2. Audio Focus pauses while speaking, then resumes when returning to IDLE
            received_commands.clear()
            assert await soloist.pause_for_voice() is True
            assert [c["command"] for c in received_commands] == ["pause"]
            await soloist.resume_after_voice()
            assert [c["command"] for c in received_commands] == ["pause", "play"]

            # 3. Repeat track sends exact two Soloist commands
            received_commands.clear()
            r_rep = await registry.execute("spotify_control", {"action": "repeat_track"})
            assert r_rep["ok"] is True
            assert received_commands == [
                {"type": "command", "command": "set_repeat_context", "enabled": False},
                {"type": "command", "command": "set_repeat_track", "enabled": True},
            ]

            # 4. Manual pause/stop also stops local media, requests session end, and prevents Audio Focus auto-resume
            received_commands.clear()
            assert await soloist.pause_for_voice() is True
            r_pause = await registry.execute("spotify_control", {"action": "pause"})
            assert r_pause["ok"] is True
            assert local_stopped[-1] is False
            assert len(end_calls) == 2
            received_commands.clear()
            await soloist.resume_after_voice()
            assert received_commands == []

            # 5. Status reports current track & device
            r_status = await registry.execute("spotify_control", {"action": "status"})
            assert r_status["ok"] is True
            assert r_status["device_name"] == "Bunny Speaker"
            assert r_status["track"]["name"] == "이전 곡"

            await ctrl.close()


def test_soloist_v2_nested_playback_state_parsing():
    client = SoloistClient()
    client._handle_event_raw(
        json.dumps(
            {
                "type": "playback_state",
                "status": "playing",
                "is_active": True,
                "volume": 80,
                "options": {"shuffle": True, "repeat": "track"},
                "context": {"uri": "spotify:playlist:xyz"},
                "item": {
                    "uri": "spotify:track:3XTcTwWPQZg9Ob0u4RBIfP",
                    "decorations": {
                        "identity": {"name": "기다리다"},
                        "parent": {
                            "entity": {
                                "decorations": {"identity": {"name": "Audition (Time2Rock)"}}
                            }
                        },
                        "creators": [
                            {"entity": {"decorations": {"identity": {"name": "Younha"}}}}
                        ],
                    },
                },
            }
        )
    )
    assert client.state.is_playing is True
    assert client.state.is_paused is False
    assert client.state.is_active is True
    assert client.state.volume == 80
    assert client.state.shuffle is True
    assert client.state.repeat_track is True
    assert client.state.track_name == "기다리다"
    assert client.state.artist_names == ["Younha"]
    assert client.state.album_name == "Audition (Time2Rock)"
    assert client.state.context_uri == "spotify:playlist:xyz"


@pytest.mark.asyncio
async def test_spotify_search_skips_unplayable_and_merges_korean_compound_title():
    queries_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://accounts.spotify.com/api/token":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        q = request.url.params["q"]
        queries_seen.append(q)
        if q == "이무진 청춘 만화":
            return httpx.Response(
                200,
                json={
                    "tracks": {
                        "items": [
                            {
                                "uri": "spotify:track:bad1",
                                "name": "Mommy jump",
                                "artists": [{"name": "Mommy Son"}],
                                "is_playable": False,
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "tracks": {
                    "items": [
                        {
                            "uri": "spotify:track:2ZTU8atPwouhoQSvxv9aQj",
                            "name": "Coming Of Age Story",
                            "artists": [{"name": "LEE MU JIN"}],
                            "album": {"name": "Youth"},
                            "is_playable": True,
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = SpotifyConfig(client_id="cid", client_secret="csec", market="KR")
        api = SpotifyWebApiClient(cfg, client=http_client)
        res = await api.search("이무진 청춘 만화", kind="track", limit=5)

    assert queries_seen == ["이무진 청춘 만화", "이무진 청춘만화"]
    assert len(res) == 1
    assert res[0]["uri"] == "spotify:track:2ZTU8atPwouhoQSvxv9aQj"
    assert res[0]["name"] == "Coming Of Age Story"


@pytest.mark.asyncio
async def test_spotify_structured_artist_and_title_search():
    queries_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://accounts.spotify.com/api/token":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        queries_seen.append(request.url.params["q"])
        return httpx.Response(
            200,
            json={
                "tracks": {
                    "items": [
                        {
                            "uri": "spotify:track:2ZTU8atPwouhoQSvxv9aQj",
                            "name": "Coming Of Age Story",
                            "artists": [{"name": "LEE MU JIN"}],
                            "album": {"name": "Youth"},
                            "is_playable": True,
                        }
                    ]
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        cfg = SpotifyConfig(client_id="cid", client_secret="csec", market="KR")
        api = SpotifyWebApiClient(cfg, client=http_client)
        res = await api.search("청춘 만화", kind="track", artist="이무진")

    assert queries_seen == ["artist:이무진 track:청춘만화"]
    assert res[0]["uri"] == "spotify:track:2ZTU8atPwouhoQSvxv9aQj"

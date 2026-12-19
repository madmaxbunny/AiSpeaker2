"""Official Spotify Soloist (local WebSocket) + Official Spotify Web API (/v1/search) integration."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from ai_speaker.config import SpotifyConfig
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_API_BASE = "https://api.spotify.com/v1"


@dataclass
class SoloistState:
    """In-memory snapshot of Spotify Soloist state updated by WebSocket events."""

    connected: bool = False
    logged_in: bool = False
    is_active: bool = False
    device_name: str = ""
    is_playing: bool = False
    is_paused: bool = False
    volume: int | None = None
    shuffle: bool = False
    repeat_context: bool = False
    repeat_track: bool = False
    track_uri: str = ""
    track_name: str = ""
    artist_names: list[str] = field(default_factory=list)
    album_name: str = ""
    context_uri: str = ""

    def to_summary(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "logged_in": self.logged_in,
            "is_active": self.is_active,
            "device_name": self.device_name,
            "is_playing": self.is_playing,
            "is_paused": self.is_paused,
            "volume": self.volume,
            "shuffle": self.shuffle,
            "repeat_context": self.repeat_context,
            "repeat_track": self.repeat_track,
            "track": {
                "uri": self.track_uri,
                "name": self.track_name,
                "artists": list(self.artist_names),
                "album": self.album_name,
            }
            if self.track_name or self.track_uri
            else None,
        }


class SpotifyWebApiClient:
    """Official Spotify Web API client for catalog search (Client Credentials or OAuth Refresh Token)."""

    def __init__(
        self,
        config: SpotifyConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=config.timeout_sec)
        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

    @property
    def is_configured(self) -> bool:
        has_client_creds = bool(self.config.client_id and self.config.client_secret)
        has_refresh = bool(self.config.client_id and self.config.refresh_token)
        return has_client_creds or has_refresh

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _get_access_token(self, force_refresh: bool = False) -> str:
        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._access_token and now < self._token_expires_at:
                return self._access_token

            if self.config.refresh_token and self.config.client_id:
                data: dict[str, str] = {
                    "grant_type": "refresh_token",
                    "refresh_token": self.config.refresh_token,
                    "client_id": self.config.client_id,
                }
                headers: dict[str, str] = {}
                if self.config.client_secret:
                    basic = base64.b64encode(
                        f"{self.config.client_id}:{self.config.client_secret}".encode("utf-8")
                    ).decode("ascii")
                    headers["Authorization"] = f"Basic {basic}"
                resp = await self._client.post(SPOTIFY_TOKEN_URL, data=data, headers=headers)
            elif self.config.client_id and self.config.client_secret:
                basic = base64.b64encode(
                    f"{self.config.client_id}:{self.config.client_secret}".encode("utf-8")
                ).decode("ascii")
                resp = await self._client.post(
                    SPOTIFY_TOKEN_URL,
                    data={"grant_type": "client_credentials"},
                    headers={"Authorization": f"Basic {basic}"},
                )
            else:
                raise RuntimeError(
                    "Spotify 검색 API 인증 정보가 없습니다. .env에 SPOTIFY_CLIENT_ID와 "
                    "SPOTIFY_CLIENT_SECRET(또는 SPOTIFY_REFRESH_TOKEN)을 설정해 주세요."
                )

            resp.raise_for_status()
            payload = resp.json()
            token = str(payload.get("access_token", "")).strip()
            if not token:
                raise RuntimeError("Spotify 토큰 응답에 access_token이 없습니다.")
            expires_in = int(payload.get("expires_in", 3600))
            self._access_token = token
            self._token_expires_at = now + max(60, expires_in - 60)
            return token

    async def _api_get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        token = await self._get_access_token(force_refresh=False)
        resp = await self._client.get(
            f"{SPOTIFY_API_BASE}{path}",
            params=params,
            headers={"Authorization": f"Bearer {token}"},
        )
        if resp.status_code == 401:
            token = await self._get_access_token(force_refresh=True)
            resp = await self._client.get(
                f"{SPOTIFY_API_BASE}{path}",
                params=params,
                headers={"Authorization": f"Bearer {token}"},
            )
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def _compact_korean_title(text: str) -> str:
        """Merge spaces only when all words are pure Hangul (e.g. '청춘 만화' -> '청춘만화')."""
        parts = text.strip().split()
        if len(parts) >= 2 and all(
            all("\uac00" <= ch <= "\ud7a3" for ch in part) for part in parts
        ):
            return "".join(parts)
        return text.strip()

    async def search(
        self,
        query: str,
        kind: str = "track",
        limit: int = 5,
        artist: str = "",
    ) -> list[dict[str, Any]]:
        """Search Spotify catalog via official GET /v1/search (max 10 items per Dev Mode policy)."""
        clean_q = query.strip()
        clean_artist = artist.strip()
        if not clean_q and not clean_artist:
            return []
        valid_kinds = {"track", "artist", "album", "playlist"}
        target_kind = kind.strip().lower()
        if target_kind not in valid_kinds:
            target_kind = "track"

        # Spotify 2026 Development Mode caps search limit at 10
        clamped_limit = max(1, min(10, int(limit)))

        # Structured artist + title search avoids Korean spacing mismatches and unrelated hits
        if clean_artist and clean_q and target_kind in ("track", "album"):
            compact_q = self._compact_korean_title(clean_q)
            candidates: list[str] = []
            for expr in (
                f"artist:{clean_artist} {target_kind}:{compact_q}",
                f"artist:{clean_artist} {target_kind}:{clean_q}",
                f"{clean_artist} {compact_q}",
                f"{clean_artist} {clean_q}",
            ):
                if expr not in candidates:
                    candidates.append(expr)
            for expr in candidates:
                found = await self._search_once(expr, target_kind, clamped_limit)
                if found:
                    return found
            return []

        effective_q = clean_q or clean_artist
        params: dict[str, Any] = {
            "q": effective_q,
            "type": target_kind,
            "limit": clamped_limit,
        }
        if self.config.market:
            params["market"] = self.config.market

        data = await self._api_get("/search", params=params)
        bucket_key = f"{target_kind}s"
        raw_items = (data.get(bucket_key) or {}).get("items") or []

        results: list[dict[str, Any]] = []
        skipped_unplayable = 0
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("uri"):
                continue
            if target_kind == "track" and item.get("is_playable") is False:
                skipped_unplayable += 1
                continue
            artists = [
                a.get("name", "")
                for a in (item.get("artists") or [])
                if isinstance(a, dict) and a.get("name")
            ]
            entry: dict[str, Any] = {
                "type": target_kind,
                "uri": item["uri"],
                "name": item.get("name", ""),
            }
            if artists:
                entry["artists"] = artists
            if target_kind == "track" and isinstance(item.get("album"), dict):
                entry["album"] = item["album"].get("name", "")
            if target_kind == "playlist" and isinstance(item.get("owner"), dict):
                entry["owner"] = item["owner"].get("display_name", "")
            results.append(entry)

        # Korean ASR often inserts spaces inside compound titles (e.g. "이무진 청춘 만화" -> "이무진 청춘만화"),
        # causing Spotify to return unrelated/unplayable top hits. Retry once with merged tail tokens.
        parts = effective_q.split()
        if (
            target_kind == "track"
            and len(parts) >= 3
            and (not results or skipped_unplayable > 0)
            and all("\uac00" <= ch <= "\ud7a3" for ch in parts[-2] + parts[-1])
        ):
            merged_q = " ".join([*parts[:-2], parts[-2] + parts[-1]])
            if merged_q != effective_q:
                merged_items = await self._search_once(merged_q, target_kind, clamped_limit)
                if merged_items:
                    return merged_items
        return results

    async def _search_once(
        self,
        query: str,
        target_kind: str,
        clamped_limit: int,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {
            "q": query,
            "type": target_kind,
            "limit": clamped_limit,
        }
        if self.config.market:
            params["market"] = self.config.market
        data = await self._api_get("/search", params=params)
        raw_items = (data.get(f"{target_kind}s") or {}).get("items") or []
        out: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict) or not item.get("uri"):
                continue
            if target_kind == "track" and item.get("is_playable") is False:
                continue
            artists = [
                a.get("name", "")
                for a in (item.get("artists") or [])
                if isinstance(a, dict) and a.get("name")
            ]
            entry: dict[str, Any] = {
                "type": target_kind,
                "uri": item["uri"],
                "name": item.get("name", ""),
            }
            if artists:
                entry["artists"] = artists
            if target_kind == "track" and isinstance(item.get("album"), dict):
                entry["album"] = item["album"].get("name", "")
            if target_kind == "playlist" and isinstance(item.get("owner"), dict):
                entry["owner"] = item["owner"].get("display_name", "")
            out.append(entry)
        return out


class SoloistClient:
    """Async client for official Spotify Soloist local WebSocket API (ws://127.0.0.1:9090)."""

    def __init__(
        self,
        ws_url: str = "ws://127.0.0.1:9090",
        timeout_sec: float = 5.0,
        ws_connector: Any | None = None,
    ) -> None:
        self.ws_url = ws_url
        self.timeout_sec = timeout_sec
        self._ws_connector = ws_connector
        self.state = SoloistState()

        self._ws: Any | None = None
        self._listen_task: asyncio.Task | None = None
        self._stop_event = asyncio.Event()
        self._cmd_lock = asyncio.Lock()
        self._pending_result: asyncio.Future[dict[str, Any]] | None = None

        self._paused_by_voice = False
        self._paused_manually = False

    async def start(self) -> None:
        if self._listen_task is not None and not self._listen_task.done():
            return
        self._stop_event.clear()
        self._listen_task = asyncio.create_task(self._connection_loop(), name="soloist-ws-client")

    async def close(self) -> None:
        self._stop_event.set()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        if self._listen_task is not None:
            self._listen_task.cancel()
            try:
                await self._listen_task
            except asyncio.CancelledError:
                pass
            self._listen_task = None
        self.state.connected = False

    async def _connect_ws(self) -> Any:
        if self._ws_connector is not None:
            return await self._ws_connector(self.ws_url)
        import websockets  # type: ignore

        return await websockets.connect(self.ws_url, open_timeout=self.timeout_sec)

    async def _connection_loop(self) -> None:
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                ws = await self._connect_ws()
                self._ws = ws
                self.state.connected = True
                backoff = 1.0
                logger.info("Connected to Spotify Soloist WebSocket (%s).", self.ws_url)
                try:
                    async for raw in ws:
                        self._handle_event_raw(raw)
                finally:
                    self.state.connected = False
                    if self._ws is ws:
                        self._ws = None
                    if self._pending_result is not None and not self._pending_result.done():
                        self._pending_result.set_exception(
                            ConnectionError("Soloist WebSocket disconnected")
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.state.connected = False
                logger.debug("Spotify Soloist WS unavailable (%s); retrying in %.0fs", exc, backoff)
                try:
                    await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(15.0, backoff * 2.0)

    def _handle_event_raw(self, raw: str | bytes) -> None:
        try:
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else raw
            data = json.loads(text)
        except Exception:
            return
        if not isinstance(data, dict):
            return

        evt_type = str(data.get("type", ""))
        if evt_type == "auth_state":
            self.state.logged_in = bool(data.get("logged_in", False))
            self.state.is_active = bool(data.get("is_active", False))
            if data.get("device_name"):
                self.state.device_name = str(data["device_name"])
        elif evt_type in ("playback_state", "playback_changed", "track_changed"):
            self._apply_playback_payload(data)
        elif evt_type == "volume_changed":
            if "volume" in data and data["volume"] is not None:
                self.state.volume = int(data["volume"])
        elif evt_type == "device_changed":
            if "is_active" in data:
                self.state.is_active = bool(data["is_active"])
            if data.get("device_name"):
                self.state.device_name = str(data["device_name"])
        elif evt_type in ("command_result", "error"):
            if self._pending_result is not None and not self._pending_result.done():
                self._pending_result.set_result(data)

    def _apply_playback_payload(self, data: dict[str, Any]) -> None:
        # Soloist 2.x official schema: status="playing"|"paused"|"stopped", item={uri, decorations:{...}}, options={shuffle, repeat}
        status_str = data.get("status")
        if isinstance(status_str, str):
            low = status_str.lower()
            self.state.is_playing = low == "playing"
            self.state.is_paused = low == "paused"
        if "is_active" in data and data["is_active"] is not None:
            self.state.is_active = bool(data["is_active"])
        if "is_playing" in data:
            self.state.is_playing = bool(data["is_playing"])
        if "is_paused" in data:
            self.state.is_paused = bool(data["is_paused"])
        if "playing" in data and "is_playing" not in data:
            self.state.is_playing = bool(data["playing"])
        if "paused" in data and "is_paused" not in data:
            self.state.is_paused = bool(data["paused"])
        if "volume" in data and data["volume"] is not None:
            self.state.volume = int(data["volume"])

        options = data.get("options")
        if isinstance(options, dict):
            if "shuffle" in options:
                self.state.shuffle = bool(options["shuffle"])
            rep = options.get("repeat")
            if isinstance(rep, str):
                rep_l = rep.lower()
                self.state.repeat_track = rep_l == "track"
                self.state.repeat_context = rep_l == "context"
        if "shuffle" in data:
            self.state.shuffle = bool(data["shuffle"])
        if "repeat_context" in data:
            self.state.repeat_context = bool(data["repeat_context"])
        if "repeat_track" in data:
            self.state.repeat_track = bool(data["repeat_track"])

        ctx = data.get("context")
        if isinstance(ctx, dict) and ctx.get("uri"):
            self.state.context_uri = str(ctx["uri"])
        elif "context_uri" in data and data["context_uri"] is not None:
            self.state.context_uri = str(data["context_uri"])

        # Soloist 2.x nested item.decorations schema
        item = data.get("item")
        if isinstance(item, dict):
            self.state.track_uri = str(item.get("uri") or "")
            dec = item.get("decorations") if isinstance(item.get("decorations"), dict) else {}
            ident = dec.get("identity") if isinstance(dec.get("identity"), dict) else {}
            if ident.get("name"):
                self.state.track_name = str(ident["name"])
            parent = dec.get("parent") if isinstance(dec.get("parent"), dict) else {}
            p_ent = parent.get("entity") if isinstance(parent.get("entity"), dict) else {}
            p_dec = p_ent.get("decorations") if isinstance(p_ent.get("decorations"), dict) else {}
            p_id = p_dec.get("identity") if isinstance(p_dec.get("identity"), dict) else {}
            if p_id.get("name"):
                self.state.album_name = str(p_id["name"])
            creators = dec.get("creators")
            if isinstance(creators, list):
                c_names: list[str] = []
                for c in creators:
                    if not isinstance(c, dict):
                        continue
                    c_ent = c.get("entity") if isinstance(c.get("entity"), dict) else {}
                    c_dec = c_ent.get("decorations") if isinstance(c_ent.get("decorations"), dict) else {}
                    c_id = c_dec.get("identity") if isinstance(c_dec.get("identity"), dict) else {}
                    if c_id.get("name"):
                        c_names.append(str(c_id["name"]))
                if c_names:
                    self.state.artist_names = c_names

        # Flat track schema fallback
        track = data.get("track")
        if isinstance(track, dict):
            self.state.track_uri = str(track.get("uri") or "")
            self.state.track_name = str(track.get("name") or track.get("title") or "")
            artists = track.get("artists") or track.get("artist_names") or []
            if isinstance(artists, list):
                names: list[str] = []
                for a in artists:
                    if isinstance(a, str) and a:
                        names.append(a)
                    elif isinstance(a, dict) and a.get("name"):
                        names.append(str(a["name"]))
                self.state.artist_names = names
            elif isinstance(track.get("artist"), str) and track["artist"]:
                self.state.artist_names = [track["artist"]]
            album = track.get("album")
            if isinstance(album, dict):
                self.state.album_name = str(album.get("name") or "")
            elif isinstance(album, str):
                self.state.album_name = album
            elif isinstance(track.get("album_name"), str):
                self.state.album_name = track["album_name"]

    async def send_command(self, command: str, **params: Any) -> dict[str, Any]:
        """Send a Soloist WebSocket command and wait for command_result / error."""
        if not self.state.connected or self._ws is None:
            return {
                "ok": False,
                "error": "Spotify Soloist 서비스에 연결되어 있지 않습니다.",
            }

        payload: dict[str, Any] = {"type": "command", "command": command}
        for k, v in params.items():
            if v is not None:
                payload[k] = v

        async with self._cmd_lock:
            if self._ws is None:
                return {"ok": False, "error": "Spotify Soloist 연결이 끊어졌습니다."}
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
            self._pending_result = fut
            try:
                await self._ws.send(json.dumps(payload))
                resp = await asyncio.wait_for(fut, timeout=self.timeout_sec)
            except asyncio.TimeoutError:
                return {"ok": False, "error": f"Soloist 명령({command}) 응답 시간 초과"}
            except Exception as exc:
                return {"ok": False, "error": f"Soloist 명령({command}) 전송 실패: {exc}"}
            finally:
                if self._pending_result is fut:
                    self._pending_result = None

        if resp.get("type") == "error":
            return {"ok": False, "error": str(resp.get("message") or "Soloist 오류")}
        if resp.get("ok") is False:
            return {"ok": False, "error": str(resp.get("error") or resp.get("message") or "실패")}
        return {"ok": True, "result": resp}

    async def ensure_ready_for_playback(self) -> dict[str, Any] | None:
        """Return an error dict if Soloist is disconnected or not yet paired via Spotify Connect."""
        if not self.state.connected:
            return {
                "ok": False,
                "error": "Spotify Soloist가 실행 중이지 않습니다. spotify-soloist 서비스를 확인해 주세요.",
            }
        if not self.state.logged_in:
            dev = self.state.device_name or "Bunny Speaker"
            return {
                "ok": False,
                "error": (
                    f"Spotify 계정이 아직 연결되지 않았습니다. 휴대폰이나 PC 스포티파이 앱에서 "
                    f"'{dev}' 기기를 한 번 선택해 연결해 주세요."
                ),
            }
        if not self.state.is_active:
            act = await self.send_command("activate")
            if act.get("ok"):
                self.state.is_active = True
        return None

    async def play_uri(self, uri: str, shuffle: bool | None = None) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        if shuffle is not None:
            await self.send_command("set_shuffle", enabled=bool(shuffle))
        self._paused_by_voice = False
        self._paused_manually = False
        res = await self.send_command("play", uri=uri)
        if res.get("ok"):
            self.state.is_playing = True
            self.state.is_paused = False
        return res

    async def pause_manual(self) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        self._paused_manually = True
        self._paused_by_voice = False
        res = await self.send_command("pause")
        if res.get("ok"):
            self.state.is_paused = True
        return res

    async def resume_manual(self) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        self._paused_manually = False
        self._paused_by_voice = False
        res = await self.send_command("play")
        if res.get("ok"):
            self.state.is_playing = True
            self.state.is_paused = False
        return res

    async def skip_next(self) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        self._paused_manually = False
        self._paused_by_voice = False
        return await self.send_command("skip_next")

    async def skip_prev(self) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        self._paused_manually = False
        self._paused_by_voice = False
        return await self.send_command("skip_prev")

    async def set_volume(self, percent: int) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        vol = max(0, min(100, int(percent)))
        return await self.send_command("set_volume", volume=vol)

    async def set_shuffle(self, enabled: bool) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        return await self.send_command("set_shuffle", enabled=bool(enabled))

    async def set_repeat(self, mode: str) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        m = mode.strip().lower()
        if m == "track":
            r1 = await self.send_command("set_repeat_context", enabled=False)
            r2 = await self.send_command("set_repeat_track", enabled=True)
            return r2 if r1.get("ok") else r1
        if m == "context":
            r1 = await self.send_command("set_repeat_context", enabled=True)
            r2 = await self.send_command("set_repeat_track", enabled=False)
            return r2 if r1.get("ok") else r1
        r1 = await self.send_command("set_repeat_context", enabled=False)
        r2 = await self.send_command("set_repeat_track", enabled=False)
        return r2 if r1.get("ok") else r1

    async def add_to_queue(self, uri: str) -> dict[str, Any]:
        err = await self.ensure_ready_for_playback()
        if err is not None:
            return err
        return await self.send_command("add_to_queue", uri=uri)

    # ------------------------------------------------------------------
    # Audio Focus integration (called by AiSpeakerOrchestrator)
    # ------------------------------------------------------------------
    async def pause_for_voice(self) -> bool:
        """Pause Spotify playback while an AI voice session is active. Returns True if paused."""
        if (
            self.state.connected
            and self.state.logged_in
            and self.state.is_playing
            and not self.state.is_paused
            and not self._paused_manually
        ):
            res = await self.send_command("pause")
            if res.get("ok"):
                self._paused_by_voice = True
                self.state.is_paused = True
                logger.info("Audio Focus: paused Spotify Soloist for voice session.")
                return True
        return False

    async def resume_after_voice(self) -> None:
        """Resume Spotify playback after returning to IDLE if it was paused for voice."""
        if (
            self.state.connected
            and self.state.logged_in
            and self._paused_by_voice
            and not self._paused_manually
        ):
            res = await self.send_command("play")
            if res.get("ok"):
                self._paused_by_voice = False
                self.state.is_playing = True
                self.state.is_paused = False
                logger.info("Audio Focus: resumed Spotify Soloist after voice session.")

    def cancel_voice_resume(self) -> None:
        """Prevent auto-resuming Spotify when local media takes over playback."""
        self._paused_by_voice = False


class SpotifyController:
    """Facade combining Spotify Soloist playback with official Spotify Web API search."""

    def __init__(
        self,
        config: SpotifyConfig,
        soloist: SoloistClient | None = None,
        web_api: SpotifyWebApiClient | None = None,
        on_start_playback: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.soloist = soloist or SoloistClient(
            ws_url=config.soloist_ws_url,
            timeout_sec=config.timeout_sec,
        )
        self.web_api = web_api or SpotifyWebApiClient(config)
        self._on_start_playback = on_start_playback

    async def start(self) -> None:
        if not self.config.enabled:
            return
        await self.soloist.start()

    async def close(self) -> None:
        await self.soloist.close()
        await self.web_api.close()

    async def search_and_play(
        self,
        query: str,
        kind: str = "track",
        shuffle: bool | None = None,
        artist: str = "",
    ) -> dict[str, Any]:
        q = query.strip()
        art = artist.strip()
        if not q and not art:
            return {"ok": False, "error": "재생할 곡이나 아티스트, 플레이리스트 이름을 알려주세요."}

        # Direct Spotify URI (e.g. spotify:track:...) works even without Web API search
        if q.startswith("spotify:"):
            if self._on_start_playback is not None:
                self._on_start_playback()
            res = await self.soloist.play_uri(q, shuffle=shuffle)
            if not res.get("ok"):
                return res
            return {"ok": True, "uri": q, "source": "direct_uri"}

        if not self.web_api.is_configured:
            return {
                "ok": False,
                "error": (
                    "스포티파이 검색 API 키가 아직 설정되지 않았습니다. "
                    ".env 파일에 SPOTIFY_CLIENT_ID와 SPOTIFY_CLIENT_SECRET을 입력해 주세요."
                ),
            }

        try:
            items = await self.web_api.search(q, kind=kind, limit=5, artist=art)
        except Exception as exc:
            logger.warning("Spotify Web API search failed: %s", exc)
            return {"ok": False, "error": f"스포티파이 검색 중 오류가 발생했습니다: {exc}"}

        if not items:
            label = f"{art} {q}".strip()
            return {"ok": False, "error": f"'{label}'에 해당하는 스포티파이 검색 결과를 찾지 못했습니다."}

        top = items[0]
        if self._on_start_playback is not None:
            self._on_start_playback()
        res = await self.soloist.play_uri(top["uri"], shuffle=shuffle)
        if not res.get("ok"):
            return res

        return {
            "ok": True,
            "played": top,
            "alternatives": items[1:3],
        }


def register_spotify_tools(
    registry: ToolRegistry,
    config: SpotifyConfig,
    controller: SpotifyController | None = None,
    on_start_playback: Callable[[], None] | None = None,
    on_stop_playback: Callable[[], None] | None = None,
    on_end_conversation: Callable[[], None] | None = None,
) -> SpotifyController | None:
    """Register Spotify Soloist + Web API tools in ToolRegistry."""
    if not config.enabled:
        logger.info("Spotify integration disabled in config.")
        return None

    ctrl = controller or SpotifyController(config, on_start_playback=on_start_playback)

    async def _spotify_play(args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", "")).strip()
        artist = str(args.get("artist", "")).strip()
        kind = str(args.get("kind", "track")).strip().lower() or "track"
        shuffle = args.get("shuffle")
        shuffle_val = bool(shuffle) if shuffle is not None else None
        res = await ctrl.search_and_play(query=query, kind=kind, shuffle=shuffle_val, artist=artist)
        if res.get("ok") and on_end_conversation is not None:
            on_end_conversation()
        return res

    async def _spotify_control(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "status")).strip().lower()
        if action in ("pause", "stop"):
            if on_stop_playback is not None:
                on_stop_playback()
            res = await ctrl.soloist.pause_manual()
            if res.get("ok") and on_end_conversation is not None:
                on_end_conversation()
            return res
        if action in ("resume", "play"):
            if ctrl._on_start_playback is not None:
                ctrl._on_start_playback()
            res = await ctrl.soloist.resume_manual()
            if res.get("ok") and on_end_conversation is not None:
                on_end_conversation()
            return res
        if action == "next":
            return await ctrl.soloist.skip_next()
        if action in ("prev", "previous"):
            return await ctrl.soloist.skip_prev()
        if action == "volume":
            return await ctrl.soloist.set_volume(int(args.get("volume", 60)))
        if action == "shuffle_on":
            return await ctrl.soloist.set_shuffle(True)
        if action == "shuffle_off":
            return await ctrl.soloist.set_shuffle(False)
        if action == "repeat_track":
            return await ctrl.soloist.set_repeat("track")
        if action == "repeat_context":
            return await ctrl.soloist.set_repeat("context")
        if action == "repeat_off":
            return await ctrl.soloist.set_repeat("off")
        if action == "add_to_queue":
            q = str(args.get("query", "")).strip()
            if not q:
                return {"ok": False, "error": "대기열에 추가할 곡 이름을 알려주세요."}
            if q.startswith("spotify:"):
                return await ctrl.soloist.add_to_queue(q)
            if not ctrl.web_api.is_configured:
                return {"ok": False, "error": "스포티파이 검색 API 키가 설정되지 않았습니다."}
            try:
                items = await ctrl.web_api.search(q, kind="track", limit=3)
            except Exception as exc:
                return {"ok": False, "error": f"스포티파이 검색 실패: {exc}"}
            if not items:
                return {"ok": False, "error": f"'{q}' 곡을 찾지 못했습니다."}
            res = await ctrl.soloist.add_to_queue(items[0]["uri"])
            if not res.get("ok"):
                return res
            return {"ok": True, "queued": items[0]}
        # Default: status
        return {"ok": True, **ctrl.soloist.state.to_summary()}

    registry.register(
        name="spotify_play",
        description=(
            "스포티파이(Spotify)에서 곡, 아티스트, 앨범, 플레이리스트를 검색해 라즈베리파이 스피커로 즉시 재생합니다. "
            "가수와 곡 제목이 함께 언급되면 반드시 artist(가수명)와 query(곡 제목)를 분리해 전달하세요 "
            "(예: artist='이무진', query='청춘만화'). 절대 가수명과 곡명을 한 단어로 붙이지 마세요. "
            "재생 안내 시에는 도구 결과의 played 항목에 반환된 실제 곡명과 아티스트를 말씀하세요."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "검색할 곡 제목, 앨범명, 플레이리스트명 또는 spotify:... URI (예: '청춘만화', '밤편지', '잔잔한 재즈')",
                },
                "artist": {
                    "type": "STRING",
                    "description": "가수/아티스트명 (언급된 경우 반드시 분리 입력, 예: '이무진', '아이유')",
                },
                "kind": {
                    "type": "STRING",
                    "description": "검색 유형: track(곡, 기본값), artist(아티스트), album(앨범), playlist(플레이리스트)",
                },
                "shuffle": {
                    "type": "BOOLEAN",
                    "description": "셔플 재생 여부 (선택)",
                },
            },
            "required": ["query"],
        },
        handler=_spotify_play,
        source="spotify",
    )

    registry.register(
        name="spotify_control",
        description=(
            "스포티파이 재생 제어(일시정지, 재개, 다음 곡, 이전 곡, 셔플, 반복, 대기열 추가) "
            "및 현재 재생 중인 곡 정보(status)를 조회합니다."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "description": (
                        "동작: status, pause, stop, resume, next, prev, volume, "
                        "shuffle_on, shuffle_off, repeat_track, repeat_context, repeat_off, add_to_queue"
                    ),
                },
                "volume": {
                    "type": "INTEGER",
                    "description": "action=volume일 때 스포티파이 볼륨 (0~100)",
                },
                "query": {
                    "type": "STRING",
                    "description": "action=add_to_queue일 때 추가할 곡명 또는 spotify:track:... URI",
                },
            },
            "required": ["action"],
        },
        handler=_spotify_control,
        source="spotify",
    )

    return ctrl

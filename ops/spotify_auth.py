#!/usr/bin/env python3
"""Optional one-time Spotify OAuth2 PKCE helper (uses http://127.0.0.1:8888/callback).

Generates a persistent SPOTIFY_REFRESH_TOKEN so Spotify Web API search works even
without a Client Secret (and optionally enables personal playlist access).
"""

from __future__ import annotations

import base64
import hashlib
import os
import secrets
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx
from dotenv import load_dotenv

REDIRECT_URI = "http://127.0.0.1:8888/callback"
SCOPES = "user-read-private playlist-read-private user-library-read"


def _pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def main() -> None:
    env_file = Path(__file__).resolve().parents[1] / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    client_id = os.environ.get("SPOTIFY_CLIENT_ID", "").strip()
    if not client_id:
        print("ERROR: SPOTIFY_CLIENT_ID가 .env에 설정되어 있지 않습니다.", file=sys.stderr)
        sys.exit(1)

    verifier, challenge = _pkce_pair()
    state = secrets.token_urlsafe(16)
    auth_url = "https://accounts.spotify.com/authorize?" + urllib.parse.urlencode(
        {
            "client_id": client_id,
            "response_type": "code",
            "redirect_uri": REDIRECT_URI,
            "scope": SCOPES,
            "state": state,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
        }
    )

    print("1) 아래 URL을 브라우저에서 열어 Spotify 로그인 및 승인을 완료하세요:\n")
    print(auth_url)
    print("\n2) 승인 후 http://127.0.0.1:8888/callback 으로 리다이렉트되길 대기 중...")
    print("   (SSH 원격 실행 시: ssh -L 8888:127.0.0.1:8888 rpi5 로 포트포워딩 후 접속)\n")

    captured: dict[str, str] = {}

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                captured["code"] = qs["code"][0]
                captured["state"] = (qs.get("state") or [""])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write("<h3>Spotify 인증 완료! 이 창을 닫으셔도 됩니다.</h3>".encode("utf-8"))
            else:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"Missing code")

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 8888), _Handler)
    try:
        while "code" not in captured:
            server.handle_request()
    finally:
        server.server_close()

    if captured.get("state") != state:
        print("ERROR: OAuth state 불일치", file=sys.stderr)
        sys.exit(1)

    resp = httpx.post(
        "https://accounts.spotify.com/api/token",
        data={
            "grant_type": "authorization_code",
            "code": captured["code"],
            "redirect_uri": REDIRECT_URI,
            "client_id": client_id,
            "code_verifier": verifier,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    tokens = resp.json()
    refresh_token = tokens.get("refresh_token", "").strip()
    if not refresh_token:
        print("ERROR: refresh_token이 응답에 포함되지 않았습니다.", file=sys.stderr)
        sys.exit(1)

    print("\n✅ 발급 성공! 아래 줄을 .env 파일에 추가하세요:\n")
    print(f"SPOTIFY_REFRESH_TOKEN={refresh_token}")


if __name__ == "__main__":
    main()

"""Tests for config.yaml + .env loading."""

from __future__ import annotations

from pathlib import Path

from ai_speaker.config import load_config


def test_load_default_project_config(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("HUE_HOST", "192.0.2.10")
    monkeypatch.setenv("HUE_USERNAME", "test-hue-user")
    monkeypatch.setenv("RAKAZO_API_TOKEN", "test-rakazo-tok")
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "test-sp-id")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "test-sp-secret")

    cfg_path = Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = load_config(cfg_path)

    assert cfg.audio.input_sample_rate == 16000
    assert cfg.audio.input_channel == 1
    assert cfg.audio.output_sample_rate == 24000
    assert cfg.audio.preroll_ms == 300
    assert cfg.audio.media_aliases.get("테스트 음악") == "/home/khlim/dream.mp3"
    assert "/home/khlim/dream.mp3" in cfg.gemini.system_instruction
    assert cfg.wakeword.engine == "sherpa-onnx"
    assert cfg.wakeword.keywords[0].text == "헤이 버니"
    assert cfg.gemini.model == "gemini-4-live"
    assert cfg.gemini.api_key == "test-gem-key"
    assert cfg.philips_hue.host == "192.0.2.10"
    assert cfg.philips_hue.username == "test-hue-user"
    assert cfg.rakazo.api_token == "test-rakazo-tok"
    assert cfg.spotify.enabled is True
    assert cfg.spotify.soloist_ws_url == "ws://127.0.0.1:9090"
    assert cfg.spotify.client_id == "test-sp-id"
    assert cfg.spotify.client_secret == "test-sp-secret"
    assert len(cfg.mcp_servers) == 1
    assert cfg.mcp_servers[0].url == "http://127.0.0.1:8765/mcp"
    assert "kakaotalk_send_message" in cfg.mcp_servers[0].require_confirmation

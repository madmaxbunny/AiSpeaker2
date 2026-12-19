"""Typed configuration loader combining config.yaml and .env secrets."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass
class AudioConfig:
    device_match: str = "reSpeaker XVF3800"
    input_sample_rate: int = 16000
    input_channels: int = 2
    input_channel: int = 1
    output_sample_rate: int = 24000
    hardware_output_rate: int = 16000
    block_ms: int = 20
    preroll_ms: int = 300
    output_chunk_ms: int = 40
    prebuffer_ms: int = 400
    lead_in_ms: int = 150
    cold_wake_ms: int = 1000
    keepalive_enabled: bool = True
    keepalive_freq_hz: float = 60.0
    keepalive_amp: int = 1200
    barge_in_enabled: bool = False
    echo_tail_ms: int = 400
    neural_aec_enabled: bool = True
    neural_aec_model_dir: str = "models/dtln-aec-128"
    neural_aec_initial_delay_ms: float = 180.0
    media_dir: str = "/home/khlim"
    media_aliases: dict[str, str] = field(default_factory=dict)


@dataclass
class WakeWordKeyword:
    text: str
    tokens: str = ""
    boost: float = 2.0
    threshold: float = 0.35
    aliases: list[str] = field(default_factory=list)


@dataclass
class WakeWordConfig:
    engine: str = "sherpa-onnx"
    mode: str = "sense_voice"        # "sense_voice" (recommended) | "asr_fuzzy" | "kws"
    model_dir: str = "models/sense-voice"
    language: str = "ko"             # SenseVoice language hint ("ko" or "" for auto)
    vad_enabled: bool = True
    vad_model_path: str = "models/silero_vad.onnx"
    vad_threshold: float = 0.25
    similarity_threshold: float = 0.72
    pre_speech_ms: int = 500
    num_threads: int = 2
    cooldown_sec: float = 1.5
    keywords: list[WakeWordKeyword] = field(
        default_factory=lambda: [WakeWordKeyword(text="헤이 버니")]
    )


@dataclass
class GeminiVadConfig:
    disabled: bool = False
    start_sensitivity: str = "HIGH"
    end_sensitivity: str = "LOW"
    prefix_padding_ms: int = 150
    silence_duration_ms: int = 600


@dataclass
class GeminiConfig:
    model: str = "gemini-4-live"
    api_version: str = "v1beta"
    voice: str = "Aoede"
    language_code: str = "ko-KR"
    thinking_level: str = "MINIMAL"
    system_instruction: str = (
        "당신은 라즈베리파이 5 기반의 친근하고 유능한 한국어 AI 스피커입니다. "
        "간결하고 자연스러운 한국어 구어체로 답변하세요."
    )
    vad: GeminiVadConfig = field(default_factory=GeminiVadConfig)
    no_speech_timeout_sec: float = 6.0
    followup_timeout_sec: float = 12.0
    max_session_sec: float = 300.0
    api_key: str = ""


@dataclass
class HardwareConfig:
    xvf3800_enabled: bool = True
    vendor_id: int = 0x2886
    product_id: int = 0x001A
    led_brightness: int = 128
    asr_gain: float = 3.0
    poll_mute_interval_sec: float = 0.3


@dataclass
class McpServerConfig:
    name: str
    url: str
    enabled: bool = True
    timeout_sec: float = 15.0
    require_confirmation: list[str] = field(default_factory=list)


@dataclass
class RakazoConfig:
    enabled: bool = True
    base_url: str = "http://127.0.0.1:3100"
    delegate_endpoint: str = "/api/tasks"
    status_endpoint: str = "/api/tasks/{task_id}"
    timeout_sec: float = 15.0
    poll_interval_sec: float = 3.0
    api_token: str = ""


@dataclass
class PhilipsHueConfig:
    enabled: bool = True
    host: str = ""
    default_light_id: int = 3
    timeout_sec: float = 5.0
    username: str = ""


@dataclass
class SpotifyConfig:
    enabled: bool = True
    soloist_ws_url: str = "ws://127.0.0.1:9090"
    device_name: str = "Bunny Speaker"
    market: str = "KR"
    timeout_sec: float = 8.0
    client_id: str = ""
    client_secret: str = ""
    refresh_token: str = ""


@dataclass
class DiagnosticsConfig:
    enabled: bool = False
    output_dir: str = "diagnostics"
    max_files: int = 20


@dataclass
class AppConfig:
    base_dir: Path = field(default_factory=Path.cwd)
    audio: AudioConfig = field(default_factory=AudioConfig)
    wakeword: WakeWordConfig = field(default_factory=WakeWordConfig)
    gemini: GeminiConfig = field(default_factory=GeminiConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    mcp_servers: list[McpServerConfig] = field(default_factory=list)
    rakazo: RakazoConfig = field(default_factory=RakazoConfig)
    philips_hue: PhilipsHueConfig = field(default_factory=PhilipsHueConfig)
    spotify: SpotifyConfig = field(default_factory=SpotifyConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        return p if p.is_absolute() else (self.base_dir / p)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def load_config(
    config_path: str | Path = "config.yaml",
    env_path: str | Path | None = None,
) -> AppConfig:
    """Load config.yaml and overlay secrets from .env / environment variables."""
    cfg_file = Path(config_path).resolve()
    base_dir = cfg_file.parent if cfg_file.exists() else Path.cwd()

    dotenv_file = Path(env_path) if env_path else (base_dir / ".env")
    if dotenv_file.exists():
        load_dotenv(dotenv_file, override=False)

    raw: dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    audio = _merge_dataclass(AudioConfig, raw.get("audio"))

    ww_raw = dict(raw.get("wakeword") or {})
    kw_list = [
        _merge_dataclass(WakeWordKeyword, item)
        for item in ww_raw.pop("keywords", [])
        if isinstance(item, dict)
    ]
    wakeword = _merge_dataclass(WakeWordConfig, ww_raw)
    if kw_list:
        wakeword.keywords = kw_list

    gem_raw = dict(raw.get("gemini") or {})
    vad_cfg = _merge_dataclass(GeminiVadConfig, gem_raw.pop("vad", None))
    gemini = _merge_dataclass(GeminiConfig, gem_raw)
    gemini.vad = vad_cfg
    gemini.api_key = os.environ.get("GEMINI_API_KEY", gemini.api_key).strip()

    hardware = _merge_dataclass(HardwareConfig, raw.get("hardware"))

    mcp_servers = [
        _merge_dataclass(McpServerConfig, item)
        for item in (raw.get("mcp_servers") or [])
        if isinstance(item, dict)
    ]

    rakazo = _merge_dataclass(RakazoConfig, raw.get("rakazo"))
    rakazo.api_token = os.environ.get("RAKAZO_API_TOKEN", rakazo.api_token).strip()

    philips_hue = _merge_dataclass(PhilipsHueConfig, raw.get("philips_hue"))
    philips_hue.host = os.environ.get("HUE_HOST", philips_hue.host).strip()
    philips_hue.username = os.environ.get("HUE_USERNAME", philips_hue.username).strip()

    spotify = _merge_dataclass(SpotifyConfig, raw.get("spotify"))
    spotify.client_id = os.environ.get("SPOTIFY_CLIENT_ID", spotify.client_id).strip()
    spotify.client_secret = os.environ.get("SPOTIFY_CLIENT_SECRET", spotify.client_secret).strip()
    spotify.refresh_token = os.environ.get("SPOTIFY_REFRESH_TOKEN", spotify.refresh_token).strip()

    diagnostics = _merge_dataclass(DiagnosticsConfig, raw.get("diagnostics"))

    return AppConfig(
        base_dir=base_dir,
        audio=audio,
        wakeword=wakeword,
        gemini=gemini,
        hardware=hardware,
        mcp_servers=mcp_servers,
        rakazo=rakazo,
        philips_hue=philips_hue,
        spotify=spotify,
        diagnostics=diagnostics,
    )

"""CLI entrypoint for Raspberry Pi 5 + XVF3800 AI Speaker."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys

from ai_speaker.audio.devices import list_audio_devices, resolve_audio_device
from ai_speaker.config import AppConfig, load_config
from ai_speaker.core.orchestrator import AiSpeakerOrchestrator
from ai_speaker.core.state import SpeakerState
from ai_speaker.hardware.xvf3800 import XVF3800Controller
from ai_speaker.tools.mcp_bridge import McpBridgeManager
from ai_speaker.tools.registry import ToolRegistry


async def run_hardware_check(config: AppConfig) -> int:
    """Verify XVF3800 USB control, audio device resolution, and MCP reachability."""
    print("=== 1. Audio Devices (PortAudio / PipeWire) ===")
    try:
        in_dev = resolve_audio_device(config.audio.device_match, "input", config.audio.input_channels)
        out_dev = resolve_audio_device(config.audio.device_match, "output", 2)
        print(f"  Input : [{in_dev.index}] {in_dev.name} (ch={in_dev.channels}, default_sr={in_dev.default_samplerate})")
        print(f"  Output: [{out_dev.index}] {out_dev.name} (ch={out_dev.channels}, default_sr={out_dev.default_samplerate})")
    except Exception as exc:
        print(f"  [ERROR] Audio device check failed: {exc}")

    print("\n=== 2. XVF3800 USB Control (LED / DOA / Channel Mux) ===")
    hw = XVF3800Controller(
        vendor_id=config.hardware.vendor_id,
        product_id=config.hardware.product_id,
        led_brightness=config.hardware.led_brightness,
        enabled=config.hardware.xvf3800_enabled,
    )
    if hw.connect():
        print(f"  Firmware   : {hw.get_firmware_version()}")
        print(f"  Channel Mux: {hw.get_channel_mapping()}")
        print(f"  DOA        : {hw.get_doa()}")
        print(f"  HW Muted   : {hw.is_hardware_muted()}")
        hw.set_state_led(SpeakerState.LISTENING)
        await asyncio.sleep(0.5)
        hw.set_state_led(SpeakerState.IDLE)
        hw.close()
    else:
        print("  [WARN] XVF3800 USB control not connected (check 99-respeaker-xvf3800.rules).")

    print("\n=== 3. MCP Servers ===")
    reg = ToolRegistry()
    mcp = McpBridgeManager(config.mcp_servers)
    count = await mcp.connect_and_register(reg)
    print(f"  Registered MCP tools ({count}): {reg.tool_names}")
    await mcp.close()

    def _secret_state(val: str) -> str:
        if not val:
            return "MISSING"
        if val.startswith("your_") and val.endswith("_here"):
            return "PLACEHOLDER (.env 입력 필요)"
        return "SET"

    print("\n=== 4. Configuration Summary ===")
    print(f"  Gemini Model    : {config.gemini.model} (api_key={_secret_state(config.gemini.api_key)})")
    print(f"  Wake Word       : {config.wakeword.engine} -> {[k.text for k in config.wakeword.keywords]}")
    print(f"  Philips Hue     : enabled={config.philips_hue.enabled}, host={config.philips_hue.host}, user={_secret_state(config.philips_hue.username)}")
    print(f"  Rakazo          : enabled={config.rakazo.enabled}, base_url={config.rakazo.base_url}")
    print(
        f"  Spotify Soloist : enabled={config.spotify.enabled}, ws={config.spotify.soloist_ws_url}, "
        f"client_id={_secret_state(config.spotify.client_id)}, "
        f"client_secret={_secret_state(config.spotify.client_secret)}, "
        f"refresh_token={_secret_state(config.spotify.refresh_token)}"
    )
    return 0


async def run_daemon(config: AppConfig, no_wakeword: bool) -> int:
    orch = AiSpeakerOrchestrator(config=config, wakeword_enabled=not no_wakeword)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, orch.request_stop)
        except NotImplementedError:
            pass
    await orch.run()
    return 0


def cli() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 5 + XVF3800 AI Speaker")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--env", default=None, help="Optional path to .env file")
    parser.add_argument(
        "--no-wakeword",
        action="store_true",
        help="Bypass local wake word and immediately open a Gemini Live session (Phase 1 MVP mode)",
    )
    parser.add_argument(
        "--check-hw",
        action="store_true",
        help="Run hardware, audio, XVF3800 USB, and MCP connectivity diagnostics and exit",
    )
    parser.add_argument(
        "--list-audio",
        action="store_true",
        help="Print all PortAudio devices and exit",
    )
    parser.add_argument("--log-level", default="INFO", help="Logging level (DEBUG, INFO, WARNING)")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.list_audio:
        for dev in list_audio_devices():
            print(f"[{dev['index']:2d}] {dev['name']} (in={dev['max_input_channels']}, out={dev['max_output_channels']})")
        sys.exit(0)

    config = load_config(config_path=args.config, env_path=args.env)
    if args.check_hw:
        rc = asyncio.run(run_hardware_check(config))
        sys.exit(rc)

    rc = asyncio.run(run_daemon(config, no_wakeword=args.no_wakeword))
    sys.exit(rc)


if __name__ == "__main__":
    cli()

#!/usr/bin/env python3
"""
Raspberry Pi 5 + XVF3800 AI Speaker Resource & Health Monitor (Zero-Dependency).

Supports both local execution on Raspberry Pi (--local) and remote SSH checks
from macOS/Linux (--host rpi5).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_HOST = "rpi5"
DEFAULT_USER = ""  # Empty -> respect ~/.ssh/config alias (e.g. rpi5 -> khlim@192.168.0.x)
SPEC_FILE = Path(__file__).resolve().parent / "hardware_spec.yaml"

FALLBACK_SPEC: dict[str, Any] = {
    "project": {"name": "ai-speaker", "version": "0.2.0"},
    "target_host": {
        "ssh_alias": "rpi5",
        "ip": "192.168.0.x",
        "tailscale_ip": "100.123.212.x",
        "user": "khlim",
        "hostname": "Maxbunny",
        "deploy_path": "/home/khlim/AI/ai-speaker",
        "systemd_user_service": "ai-speaker.service",
    },
    "hardware": {
        "board": "Raspberry Pi 5 (BCM2712 aarch64)",
        "cpu": "4-core ARM Cortex-A76 @ 2.4GHz",
        "ram": "8GB LPDDR4X",
    },
    "audio_devices": {
        "respeaker": {
            "usb_vid_pid": "2886:001a",
            "name": "Seeed Studio reSpeaker XVF3800 4-Mic Array",
            "capture_format": "16000Hz S16_LE 2ch (FL, FR)",
            "playback_format": "16000Hz S16_LE 2ch (FL, FR)",
            "speaker_connected": "Direct to XVF3800 output (HW AEC enabled)",
        }
    },
    "services": {
        "spotify_soloist_ws_port": 9090,
        "rakazo_default_port": 3100,
    },
    "monitoring_thresholds": {
        "cpu_warn_percent": 80.0,
        "ram_warn_percent": 85.0,
        "disk_warn_percent": 90.0,
        "temp_warn_celsius": 70.0,
        "temp_critical_celsius": 80.0,
    },
}

REMOTE_METRICS_SCRIPT = r"""
if command -v vcgencmd >/dev/null 2>&1; then
    TEMP=$(vcgencmd measure_temp | sed -E "s/temp=([0-9.]+)'C/\1/")
    THROTTLED=$(vcgencmd get_throttled | cut -d= -f2)
else
    TEMP=$(awk '{printf "%.1f", $1/1000}' /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo "0.0")
    THROTTLED="unknown"
fi

CPU_IDLE=$(top -bn2 -d 0.5 | grep "%Cpu" | tail -n 1 | awk -F'id' '{print $1}' | awk '{print $NF}' | tr -d ',%')
if [ -n "$CPU_IDLE" ]; then
    CPU_USAGE=$(awk -v idle="$CPU_IDLE" 'BEGIN {printf "%.1f", 100.0 - idle}')
else
    CPU_USAGE="0.0"
fi

RAM_TOTAL=$(free -m | awk '/Mem:/ {print $2}')
RAM_USED=$(free -m | awk '/Mem:/ {print $3}')
RAM_AVAIL=$(free -m | awk '/Mem:/ {print $7}')
RAM_PCT=$(awk -v u="$RAM_USED" -v t="$RAM_TOTAL" 'BEGIN {if (t>0) printf "%.1f", (u/t)*100; else print "0.0"}')

DISK_TOTAL=$(df -h / | awk 'NR==2 {print $2}')
DISK_USED=$(df -h / | awk 'NR==2 {print $3}')
DISK_AVAIL=$(df -h / | awk 'NR==2 {print $4}')
DISK_PCT=$(df / | awk 'NR==2 {print $5}' | tr -d '%')

UPTIME=$(uptime -p 2>/dev/null || uptime)

if lsusb -d 2886:001a >/dev/null 2>&1; then
    XVF_USB="connected"
else
    XVF_USB="disconnected"
fi

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
SPEAKER_SVC=$(systemctl --user is-active ai-speaker.service 2>/dev/null || echo "inactive")
SOLOIST_SVC=$(systemctl --user is-active spotify-soloist.service 2>/dev/null || echo "inactive")
if ss -tln 2>/dev/null | grep -q ":9090 "; then
    SOLOIST_PORT="listening"
else
    SOLOIST_PORT="closed"
fi

echo "TEMP=$TEMP"
echo "THROTTLED=$THROTTLED"
echo "CPU_USAGE=$CPU_USAGE"
echo "RAM_TOTAL=$RAM_TOTAL"
echo "RAM_USED=$RAM_USED"
echo "RAM_AVAIL=$RAM_AVAIL"
echo "RAM_PCT=$RAM_PCT"
echo "DISK_TOTAL=$DISK_TOTAL"
echo "DISK_USED=$DISK_USED"
echo "DISK_AVAIL=$DISK_AVAIL"
echo "DISK_PCT=$DISK_PCT"
echo "UPTIME=$UPTIME"
echo "XVF_USB=$XVF_USB"
echo "SPEAKER_SVC=$SPEAKER_SVC"
echo "SOLOIST_SVC=$SOLOIST_SVC"
echo "SOLOIST_PORT=$SOLOIST_PORT"
"""


def load_spec(filepath: Path) -> dict[str, Any]:
    if filepath.exists():
        try:
            import yaml  # type: ignore

            with filepath.open("r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    return loaded
        except Exception:
            pass
    return FALLBACK_SPEC


def decode_throttled(hex_str: str) -> tuple[bool, str]:
    """Return (has_active_issue, human_readable_summary)."""
    try:
        val = int(hex_str, 16)
    except ValueError:
        return False, f"unknown ({hex_str})"

    active_flags = []
    past_flags = []
    if val & 0x1:
        active_flags.append("under-voltage")
    if val & 0x2:
        active_flags.append("freq-capped")
    if val & 0x4:
        active_flags.append("throttled")
    if val & 0x8:
        active_flags.append("soft-temp-limit")

    if val & 0x10000:
        past_flags.append("past under-voltage")
    if val & 0x20000:
        past_flags.append("past freq-capped")
    if val & 0x40000:
        past_flags.append("past throttled")
    if val & 0x80000:
        past_flags.append("past soft-temp-limit")

    if active_flags:
        return True, f"{hex_str} (ACTIVE: {', '.join(active_flags)})"
    if past_flags:
        return False, f"{hex_str} (OK now; history: {', '.join(past_flags)})"
    return False, f"{hex_str} (clean)"


def run_metrics_script(host: str, user: str, local: bool) -> dict[str, str]:
    if local:
        cmd = ["bash", "-c", REMOTE_METRICS_SCRIPT]
    else:
        target = f"{user}@{host}" if user else host
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", target, REMOTE_METRICS_SCRIPT]

    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {res.stderr.strip()}")

    data: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip()
    return data


def print_health_report(host: str, user: str, local: bool, spec: dict[str, Any]) -> int:
    metrics = run_metrics_script(host, user, local)
    thresholds = spec.get("monitoring_thresholds", {})

    cpu_warn = float(thresholds.get("cpu_warn_percent", 80.0))
    ram_warn = float(thresholds.get("ram_warn_percent", 85.0))
    disk_warn = float(thresholds.get("disk_warn_percent", 90.0))
    temp_warn = float(thresholds.get("temp_warn_celsius", 70.0))
    temp_crit = float(thresholds.get("temp_critical_celsius", 80.0))

    temp_val = float(metrics.get("TEMP", 0.0) or 0.0)
    cpu_val = float(metrics.get("CPU_USAGE", 0.0) or 0.0)
    ram_pct = float(metrics.get("RAM_PCT", 0.0) or 0.0)
    disk_pct = float(metrics.get("DISK_PCT", 0.0) or 0.0)

    alerts: list[str] = []

    if temp_val >= temp_crit:
        temp_str = f"\033[31mCRITICAL ({temp_val:.1f}°C >= {temp_crit}°C)\033[0m"
        alerts.append(f"CRITICAL TEMPERATURE: {temp_val:.1f}°C")
    elif temp_val >= temp_warn:
        temp_str = f"\033[33mWARNING ({temp_val:.1f}°C >= {temp_warn}°C)\033[0m"
        alerts.append(f"HIGH TEMPERATURE: {temp_val:.1f}°C")
    else:
        temp_str = f"\033[32mOK ({temp_val:.1f}°C)\033[0m"

    if cpu_val >= cpu_warn:
        cpu_str = f"\033[33mWARNING ({cpu_val:.1f}%)\033[0m"
        alerts.append(f"HIGH CPU USAGE: {cpu_val:.1f}%")
    else:
        cpu_str = f"\033[32mOK ({cpu_val:.1f}%)\033[0m"

    if ram_pct >= ram_warn:
        ram_str = f"\033[33mWARNING ({ram_pct:.1f}%)\033[0m"
        alerts.append(f"HIGH RAM USAGE: {ram_pct:.1f}%")
    else:
        ram_str = (
            f"\033[32mOK ({ram_pct:.1f}% - "
            f"{metrics.get('RAM_USED')}MB / {metrics.get('RAM_TOTAL')}MB)\033[0m"
        )

    if disk_pct >= disk_warn:
        disk_str = f"\033[33mWARNING ({disk_pct:.0f}%)\033[0m"
        alerts.append(f"HIGH DISK USAGE: {disk_pct:.0f}%")
    else:
        disk_str = f"\033[32mOK ({disk_pct:.0f}% - Free: {metrics.get('DISK_AVAIL')})\033[0m"

    active_throttle, throttle_desc = decode_throttled(metrics.get("THROTTLED", "unknown"))
    if active_throttle:
        throttle_str = f"\033[31m{throttle_desc}\033[0m"
        alerts.append(f"ACTIVE POWER/THERMAL THROTTLE: {throttle_desc}")
    else:
        throttle_str = f"\033[32m{throttle_desc}\033[0m"

    xvf_usb = metrics.get("XVF_USB", "unknown")
    if xvf_usb != "connected":
        xvf_str = f"\033[31m{xvf_usb}\033[0m"
        alerts.append("XVF3800 USB (2886:001a) NOT DETECTED")
    else:
        xvf_str = "\033[32mconnected (2886:001a)\033[0m"

    speaker_svc = metrics.get("SPEAKER_SVC", "unknown")
    soloist_svc = metrics.get("SOLOIST_SVC", "unknown")
    soloist_port = metrics.get("SOLOIST_PORT", "unknown")

    label = "local" if local else (f"{user}@{host}" if user else host)
    print("=" * 68)
    print(f"RASPBERRY PI 5 + XVF3800 HEALTH MONITOR ({label})")
    print("=" * 68)
    print(f"Uptime:        {metrics.get('UPTIME', 'N/A')}")
    print(f"Temperature:   {temp_str}")
    print(f"Power/Throttle:{' '}{throttle_str}")
    print(f"CPU Load:      {cpu_str}")
    print(f"RAM Usage:     {ram_str}")
    print(f"Disk Space:    {disk_str}")
    print("-" * 68)
    print(f"XVF3800 USB:   {xvf_str}")
    print(f"AI Speaker:    {speaker_svc} (systemd --user)")
    print(f"Spotify Soloist: {soloist_svc} (ws 9090: {soloist_port})")
    print("=" * 68)

    if alerts:
        print("ALERTS:")
        for alert in alerts:
            print(f"  - {alert}")
        print("=" * 68)
        return 1
    print("System status healthy.")
    print("=" * 68)
    return 0


def print_hardware_spec(spec: dict[str, Any]) -> None:
    print("=" * 68)
    print("RASPBERRY PI 5 + XVF3800 HARDWARE SPECIFICATION")
    print("=" * 68)
    hw = spec.get("hardware", {})
    target = spec.get("target_host", {})
    respeaker = spec.get("audio_devices", {}).get("respeaker", {})
    print(f"Board:         {hw.get('board')}")
    print(f"CPU / RAM:     {hw.get('cpu')} / {hw.get('ram')}")
    print(f"Host:          {target.get('user')}@{target.get('ip')} ({target.get('hostname')})")
    print(f"Tailscale IP:  {target.get('tailscale_ip')}")
    print(f"Deploy Path:   {target.get('deploy_path')}")
    print(f"Mic/Speaker:   {respeaker.get('name')} ({respeaker.get('usb_vid_pid')})")
    print(f"Audio Format:  In={respeaker.get('capture_format')} / Out={respeaker.get('playback_format')}")
    print("=" * 68)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pi 5 + XVF3800 Health Monitor")
    parser.add_argument("--local", action="store_true", help="Run directly on the Raspberry Pi")
    parser.add_argument("--host", default=DEFAULT_HOST, help="SSH host or alias (default: rpi5)")
    parser.add_argument("--user", default=DEFAULT_USER, help="SSH user (empty uses ~/.ssh/config)")
    parser.add_argument("--spec", action="store_true", help="Print hardware spec summary")
    parser.add_argument("--watch", type=int, help="Refresh interval in seconds")
    args = parser.parse_args()

    spec = load_spec(SPEC_FILE)
    if args.spec:
        print_hardware_spec(spec)
        return

    if args.watch:
        try:
            while True:
                os.system("clear" if os.name != "nt" else "cls")
                print_health_report(args.host, args.user, args.local, spec)
                time.sleep(args.watch)
        except KeyboardInterrupt:
            print("\nMonitoring stopped.")
    else:
        rc = print_health_report(args.host, args.user, args.local, spec)
        sys.exit(rc)


if __name__ == "__main__":
    main()

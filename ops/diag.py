#!/usr/bin/env python3
"""
Runtime controller & analyzer for AI Speaker internal audio diagnostics mode.

Toggle diagnostic mode LIVE without restarting ai-speaker.service:
    python3 ops/diag.py on              # Enable internal audio tap on rpi5
    python3 ops/diag.py off             # Disable internal audio tap on rpi5
    python3 ops/diag.py status          # Show runtime diagnostics state & saved turns
    python3 ops/diag.py report          # Print latest DSP quality reports
    python3 ops/diag.py report --asr    # Also run local SenseVoice ASR on captured WAVs

Add `--local` when executing directly on the Raspberry Pi.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_HOST = "rpi5"
DEFAULT_PI_DIR = "/home/khlim/AI/ai-speaker"


def _run_remote(host: str, cmd: str) -> str:
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"SSH error ({res.returncode}): {res.stderr.strip()}")
    return res.stdout.strip()


def _local_diag_dir(base_dir: Path) -> Path:
    return base_dir / "diagnostics"


def cmd_toggle(args: argparse.Namespace, state: str) -> None:
    if args.local:
        d = _local_diag_dir(Path(args.dir))
        d.mkdir(parents=True, exist_ok=True)
        (d / ".diag_enabled").write_text(f"{state}\n", encoding="utf-8")
        print(f"[local] diagnostics mode -> {state.upper()} ({d / '.diag_enabled'})")
    else:
        script = f"mkdir -p '{args.dir}/diagnostics' && echo '{state}' > '{args.dir}/diagnostics/.diag_enabled'"
        _run_remote(args.host, script)
        print(f"[{args.host}] diagnostics mode -> {state.upper()} (applied live without restart)")


def cmd_status(args: argparse.Namespace) -> None:
    if args.local:
        d = _local_diag_dir(Path(args.dir))
        flag = (d / ".diag_enabled").read_text(encoding="utf-8").strip() if (d / ".diag_enabled").is_file() else "off"
        wavs = sorted(d.glob("turn_*.wav")) if d.is_dir() else []
        print(f"Diagnostics Mode : {flag.upper()}")
        print(f"Directory        : {d}")
        print(f"Saved Turns      : {len(wavs)}")
        if wavs:
            print(f"Latest File      : {wavs[-1].name}")
    else:
        script = (
            f"d='{args.dir}/diagnostics'; "
            f"flag=$(cat \"$d/.diag_enabled\" 2>/dev/null || echo off); "
            f"cnt=$(ls -1 \"$d\"/turn_*.wav 2>/dev/null | wc -l); "
            f"latest=$(ls -1t \"$d\"/turn_*.wav 2>/dev/null | head -n 1); "
            f"echo \"FLAG=$flag\"; echo \"COUNT=$cnt\"; echo \"LATEST=$latest\""
        )
        out = _run_remote(args.host, script)
        info = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        print(f"Diagnostics Mode : {info.get('FLAG', 'off').upper()} ({args.host})")
        print(f"Directory        : {args.dir}/diagnostics")
        print(f"Saved Turns      : {info.get('COUNT', '0')}")
        if info.get("LATEST"):
            print(f"Latest File      : {Path(info['LATEST']).name}")


def _print_reports(reports: list[dict]) -> None:
    if not reports:
        print("저장된 진단 리포트가 없습니다. 먼저 `python3 ops/diag.py on` 후 대화를 진행하세요.")
        return
    for idx, r in enumerate(reports, start=1):
        print("=" * 68)
        print(f"[{idx}] {r.get('timestamp')}  |  {Path(r.get('wav_path', '')).name}")
        print("-" * 68)
        print(f"  Verdict     : {r.get('verdict')}")
        print(f"  Duration    : {r.get('duration_sec')}s  |  Onset: {r.get('onset_ms')}ms")
        print(
            f"  Levels      : first200ms={r.get('first_200ms_rms_dbfs')} dBFS, "
            f"body={r.get('body_rms_dbfs')} dBFS, peak={r.get('peak_dbfs')} dBFS, "
            f"clipped={r.get('clipped_samples')}"
        )
        print(
            f"  Underruns   : {r.get('callback_underrun_count')} "
            f"({r.get('callback_underrun_ms')} ms)"
        )
        if r.get("expected_transcript"):
            print(f"  Expected    : {r.get('expected_transcript')}")
        if r.get("sense_voice_heard") is not None:
            print(f"  Self-ASR    : {r.get('sense_voice_heard')}")
        for rec in r.get("recommendations", []):
            print(f"  -> {rec}")
    print("=" * 68)


def cmd_report(args: argparse.Namespace) -> None:
    py_snippet = f"""
import json, wave
from pathlib import Path
import numpy as np

d = Path({args.dir!r}) / "diagnostics"
files = sorted(d.glob("turn_*.json"), reverse=True)[:{args.latest}]
reports = [json.loads(f.read_text(encoding="utf-8")) for f in files]

if {bool(args.asr)!r} and reports:
    import sherpa_onnx
    m_dir = Path({args.dir!r}) / "models" / "sense-voice"
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(m_dir / "model.int8.onnx"),
        tokens=str(m_dir / "tokens.txt"),
        num_threads=2,
        sample_rate=16000,
        language="ko",
        use_itn=False,
        provider="cpu",
    )
    for r in reports:
        wav_p = Path(r.get("wav_path", ""))
        if wav_p.is_file():
            with wave.open(str(wav_p), "rb") as wf:
                raw = wf.readframes(wf.getnframes())
                sr = wf.getframerate()
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            s = rec.create_stream()
            s.accept_waveform(sr, samples)
            rec.decode_stream(s)
            r["sense_voice_heard"] = s.result.text.strip()

print(json.dumps(reports, ensure_ascii=False))
"""
    if args.local:
        res = subprocess.run([sys.executable, "-c", py_snippet], capture_output=True, text=True, check=True)
        reports = json.loads(res.stdout or "[]")
    else:
        remote_cmd = f"cd '{args.dir}' && .venv/bin/python - <<'EOF'\n{py_snippet}\nEOF"
        out = _run_remote(args.host, remote_cmd)
        reports = json.loads(out or "[]")

    _print_reports(reports)


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Speaker Runtime Audio Diagnostics Controller")
    parser.add_argument("action", choices=["on", "off", "status", "report"], help="Command to execute")
    parser.add_argument("--local", action="store_true", help="Execute directly on Raspberry Pi")
    parser.add_argument("--host", default=DEFAULT_HOST, help="SSH host alias (default: rpi5)")
    parser.add_argument("--dir", default=DEFAULT_PI_DIR, help="AI Speaker directory on target")
    parser.add_argument("--latest", type=int, default=3, help="Number of latest reports to display")
    parser.add_argument("--asr", action="store_true", help="Run local SenseVoice self-ASR on captured WAVs")
    args = parser.parse_args()

    if args.action in ("on", "off"):
        cmd_toggle(args, args.action)
    elif args.action == "status":
        cmd_status(args)
    elif args.action == "report":
        cmd_report(args)


if __name__ == "__main__":
    main()

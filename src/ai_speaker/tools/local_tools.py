"""Fast-path local device tools: wpctl volume, local media, timers, time, end_conversation."""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os
import subprocess
from collections.abc import Awaitable, Callable
from typing import Any

from ai_speaker.audio.diagnostics import AudioDiagnosticsTap
from ai_speaker.audio.media import LocalMediaPlayer
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _wpctl_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return env


def set_speaker_volume(percent: int) -> dict[str, Any]:
    clamped = max(0, min(100, int(percent)))
    ratio = clamped / 100.0
    try:
        subprocess.run(
            ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{ratio:.2f}"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_wpctl_env(),
            timeout=3,
        )
        return {"ok": True, "volume_percent": clamped}
    except Exception as exc:
        return {"ok": False, "error": f"볼륨 조절 실패: {exc}"}


def get_speaker_volume() -> dict[str, Any]:
    try:
        res = subprocess.run(
            ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_wpctl_env(),
            timeout=3,
        )
        raw = res.stdout.strip()
        parts = raw.split()
        pct = int(round(float(parts[1]) * 100)) if len(parts) >= 2 else -1
        return {"ok": True, "volume_percent": pct, "raw": raw}
    except Exception as exc:
        return {"ok": False, "error": f"볼륨 조회 실패: {exc}"}


def register_local_tools(
    registry: ToolRegistry,
    media_player: LocalMediaPlayer,
    on_end_conversation: Callable[[], None],
    on_timer_fired: Callable[[str], Awaitable[None]] | None = None,
    diagnostics: AudioDiagnosticsTap | None = None,
    on_local_media_play: Callable[[], None] | None = None,
) -> list[asyncio.Task]:
    """Register built-in local speaker tools and return list tracking active timer tasks."""
    timer_tasks: list[asyncio.Task] = []

    def _get_current_time(_args: dict[str, Any]) -> dict[str, Any]:
        now = dt.datetime.now()
        weekdays = ["월", "화", "수", "목", "금", "토", "일"]
        return {
            "ok": True,
            "datetime": now.strftime("%Y-%m-%d %H:%M:%S"),
            "weekday_ko": weekdays[now.weekday()] + "요일",
        }

    def _set_volume(args: dict[str, Any]) -> dict[str, Any]:
        return set_speaker_volume(int(args.get("percent", 70)))

    def _get_volume(_args: dict[str, Any]) -> dict[str, Any]:
        return get_speaker_volume()

    def _media_control(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action", "status")).lower()
        filename = str(args.get("filename", "")).strip()
        if action == "play":
            if not filename:
                return {"ok": False, "error": "재생할 파일 이름을 알려주세요."}
            res = media_player.play(filename)
            if res.get("ok") and on_local_media_play is not None:
                on_local_media_play()
            return res
        if action == "stop":
            return media_player.stop()
        if action == "pause":
            return media_player.pause_manual()
        if action == "resume":
            return media_player.resume_manual()
        return {"ok": True, **media_player.status()}

    async def _set_timer(args: dict[str, Any]) -> dict[str, Any]:
        seconds = max(1, int(args.get("seconds", 60)))
        label = str(args.get("label", "타이머")).strip() or "타이머"

        async def _countdown() -> None:
            try:
                await asyncio.sleep(seconds)
                logger.info("Timer fired: %s (%ds)", label, seconds)
                if on_timer_fired is not None:
                    await on_timer_fired(f"{label} {seconds}초 타이머가 완료되었습니다.")
            except asyncio.CancelledError:
                pass

        task = asyncio.create_task(_countdown(), name=f"timer-{label}")
        timer_tasks.append(task)
        task.add_done_callback(lambda t: timer_tasks.remove(t) if t in timer_tasks else None)
        return {"ok": True, "seconds": seconds, "label": label}

    def _end_conversation(_args: dict[str, Any]) -> dict[str, Any]:
        on_end_conversation()
        return {"ok": True, "action": "ending_session"}

    registry.register(
        name="get_current_time",
        description="현재 날짜, 시각, 요일을 조회합니다.",
        parameters={"type": "OBJECT", "properties": {}},
        handler=_get_current_time,
        source="local",
    )
    registry.register(
        name="set_volume",
        description="스피커 출력 볼륨을 0~100% 사이로 설정합니다.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "percent": {"type": "INTEGER", "description": "볼륨 퍼센트 (0~100)"},
            },
            "required": ["percent"],
        },
        handler=_set_volume,
        source="local",
    )
    registry.register(
        name="get_volume",
        description="현재 스피커 출력 볼륨(%)을 조회합니다.",
        parameters={"type": "OBJECT", "properties": {}},
        handler=_get_volume,
        source="local",
    )
    registry.register(
        name="local_media_control",
        description=(
            "라즈베리파이 로컬 음악 파일(예: /home/khlim/dream.mp3)을 재생, 일시정지, 재개, 정지하거나 상태를 확인합니다. "
            "사용자가 '테스트 음악'을 요청하면 filename='/home/khlim/dream.mp3'로 재생하세요."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "action": {
                    "type": "STRING",
                    "description": "동작: play, pause, resume, stop, status 중 하나",
                },
                "filename": {
                    "type": "STRING",
                    "description": "action=play일 때 재생할 파일명 또는 절대 경로 (예: /home/khlim/dream.mp3, '테스트 음악' 요청 시 '/home/khlim/dream.mp3')",
                },
            },
            "required": ["action"],
        },
        handler=_media_control,
        source="local",
    )
    registry.register(
        name="set_timer",
        description="지정한 초 뒤에 알려주는 로컬 타이머를 설정합니다.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "seconds": {"type": "INTEGER", "description": "타이머 시간(초)"},
                "label": {"type": "STRING", "description": "타이머 이름 (예: 라면, 휴식)"},
            },
            "required": ["seconds"],
        },
        handler=_set_timer,
        source="local",
    )
    registry.register(
        name="end_conversation",
        description="사용자가 대화를 종료하려 할 때 호출하여 대기(IDLE) 모드로 전환합니다.",
        parameters={"type": "OBJECT", "properties": {}},
        handler=_end_conversation,
        source="local",
    )

    if diagnostics is not None:
        def _diagnostics_control(args: dict[str, Any]) -> dict[str, Any]:
            action = str(args.get("action", "status")).lower()
            if action == "on":
                diagnostics.set_enabled(True, persist=True)
                return {"ok": True, **diagnostics.status()}
            if action == "off":
                diagnostics.set_enabled(False, persist=True)
                return {"ok": True, **diagnostics.status()}
            if action == "report":
                reports = diagnostics.get_latest_reports(limit=3)
                return {"ok": True, "count": len(reports), "reports": reports}
            return {"ok": True, **diagnostics.status()}

        registry.register(
            name="diagnostics_control",
            description=(
                "AI 스피커의 내부 음성 출력 진단 모드(녹음 및 품질 자동 분석)를 런타임에 켜거나 끄고, "
                "상태나 최근 음질 분석 리포트를 조회합니다."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "action": {
                        "type": "STRING",
                        "description": "동작: on(켜기), off(끄기), status(상태), report(최근 분석 리포트) 중 하나",
                    }
                },
                "required": ["action"],
            },
            handler=_diagnostics_control,
            source="local",
        )

    return timer_tasks

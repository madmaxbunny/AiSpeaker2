"""Local media playback controller with Audio Focus (pause/resume during voice sessions)."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


class LocalMediaPlayer:
    """Manages background local audio playback (pw-play / ffplay) routed through PipeWire."""

    def __init__(
        self,
        media_dir: str = "/home/khlim",
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.media_dir = Path(media_dir)
        self.aliases: dict[str, str] = {
            self._normalize_alias(k): v for k, v in (aliases or {}).items()
        }
        self._proc: subprocess.Popen | None = None
        self._current_file: Path | None = None
        self._paused_by_voice = False
        self._paused_manually = False

    @staticmethod
    def _normalize_alias(name: str) -> str:
        return "".join(name.strip().lower().split())

    def _resolve_file(self, filename: str) -> Path | None:
        norm = self._normalize_alias(filename)
        if norm in self.aliases:
            filename = self.aliases[norm]
        p = Path(filename)
        if p.is_absolute() and p.is_file():
            return p
        candidate = self.media_dir / filename
        if candidate.is_file():
            return candidate
        # Case-insensitive fallback match in media_dir
        if self.media_dir.is_dir():
            needle = filename.lower()
            for entry in self.media_dir.iterdir():
                if entry.is_file() and needle in entry.name.lower():
                    return entry
        return None

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def play(self, filename: str) -> dict:
        target = self._resolve_file(filename)
        if target is None:
            return {"ok": False, "error": f"파일을 찾을 수 없습니다: {filename}"}

        self.stop()
        cmd = self._build_player_cmd(target)
        if not cmd:
            return {"ok": False, "error": "사용 가능한 오디오 플레이어(pw-play/ffplay)가 없습니다."}

        env = os.environ.copy()
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self._current_file = target
        self._paused_by_voice = False
        self._paused_manually = False
        logger.info("LocalMediaPlayer started: %s (pid=%d)", target.name, self._proc.pid)
        return {"ok": True, "file": str(target), "pid": self._proc.pid}

    @staticmethod
    def _build_player_cmd(target: Path) -> list[str] | None:
        if shutil.which("pw-play"):
            return ["pw-play", str(target)]
        if shutil.which("ffplay"):
            return ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(target)]
        return None

    def stop(self) -> dict:
        if self._is_alive() and self._proc is not None:
            try:
                if self._paused_by_voice or self._paused_manually:
                    self._proc.send_signal(signal.SIGCONT)
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        stopped_file = str(self._current_file) if self._current_file else None
        self._proc = None
        self._current_file = None
        self._paused_by_voice = False
        self._paused_manually = False
        return {"ok": True, "stopped": stopped_file}

    def pause_manual(self) -> dict:
        if not self._is_alive() or self._proc is None:
            return {"ok": False, "error": "재생 중인 음악이 없습니다."}
        self._proc.send_signal(signal.SIGSTOP)
        self._paused_manually = True
        return {"ok": True, "paused": str(self._current_file)}

    def resume_manual(self) -> dict:
        if not self._is_alive() or self._proc is None:
            return {"ok": False, "error": "재생 중인 음악이 없습니다."}
        self._proc.send_signal(signal.SIGCONT)
        self._paused_manually = False
        self._paused_by_voice = False
        return {"ok": True, "resumed": str(self._current_file)}

    def pause_for_voice(self) -> None:
        """Audio Focus: pause local music while an AI voice session is active."""
        if self._is_alive() and self._proc is not None and not self._paused_manually:
            try:
                self._proc.send_signal(signal.SIGSTOP)
                self._paused_by_voice = True
                logger.info("Audio Focus: paused local media for voice session.")
            except Exception as exc:
                logger.debug("Failed to pause local media: %s", exc)

    def resume_after_voice(self) -> None:
        """Audio Focus: resume local music after voice session returns to IDLE."""
        if self._is_alive() and self._proc is not None and self._paused_by_voice and not self._paused_manually:
            try:
                self._proc.send_signal(signal.SIGCONT)
                self._paused_by_voice = False
                logger.info("Audio Focus: resumed local media after voice session.")
            except Exception as exc:
                logger.debug("Failed to resume local media: %s", exc)

    def status(self) -> dict:
        alive = self._is_alive()
        return {
            "playing": alive and not self._paused_manually and not self._paused_by_voice,
            "paused": alive and (self._paused_manually or self._paused_by_voice),
            "file": str(self._current_file) if alive and self._current_file else None,
        }

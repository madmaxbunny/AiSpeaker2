"""Async Gemini Live API bidirectional audio session using the official google-genai SDK."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ai_speaker.config import GeminiConfig
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class LiveSessionCallbacks:
    on_audio_chunk: Callable[[bytes], None]
    on_interrupted: Callable[[], None]
    on_turn_complete: Callable[[], None]
    on_tool_start: Callable[[str], None] | None = None
    on_text_transcript: Callable[[str], None] | None = None
    on_output_transcript: Callable[[str], None] | None = None


def build_live_config(config: GeminiConfig, registry: ToolRegistry) -> dict[str, Any]:
    """Construct LiveConnectConfig dict compatible with google-genai v1beta."""
    decls = registry.to_gemini_declarations()
    speech_cfg: dict[str, Any] = {
        "voice_config": {
            "prebuilt_voice_config": {
                "voice_name": config.voice,
            }
        }
    }
    if config.language_code:
        speech_cfg["language_code"] = config.language_code

    live_cfg: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "system_instruction": {
            "parts": [{"text": config.system_instruction}],
        },
        "speech_config": speech_cfg,
        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": config.vad.disabled,
                "start_of_speech_sensitivity": f"START_SENSITIVITY_{config.vad.start_sensitivity.upper()}",
                "end_of_speech_sensitivity": f"END_SENSITIVITY_{config.vad.end_sensitivity.upper()}",
                "prefix_padding_ms": config.vad.prefix_padding_ms,
                "silence_duration_ms": config.vad.silence_duration_ms,
            }
        },
    }
    if config.thinking_level:
        live_cfg["thinking_config"] = {"thinking_level": config.thinking_level}
    if decls:
        live_cfg["tools"] = [{"function_declarations": decls}]
    return live_cfg


class GeminiLiveSession:
    """Manages one bidirectional WebSocket session with Gemini Live API."""

    def __init__(
        self,
        config: GeminiConfig,
        registry: ToolRegistry,
        callbacks: LiveSessionCallbacks,
    ) -> None:
        self.config = config
        self.registry = registry
        self.callbacks = callbacks
        self._session = None
        self._cm = None
        self._recv_task: asyncio.Task | None = None
        self._closed = asyncio.Event()

    @property
    def is_open(self) -> bool:
        return self._session is not None and not self._closed.is_set()

    async def open(self) -> None:
        if not self.config.api_key:
            raise RuntimeError("GEMINI_API_KEY가 설정되지 않았습니다 (.env 파일을 확인하세요).")

        from google import genai  # type: ignore

        client = genai.Client(
            api_key=self.config.api_key,
            http_options={"api_version": self.config.api_version},
        )
        live_cfg = build_live_config(self.config, self.registry)
        try:
            self._cm = client.aio.live.connect(model=self.config.model, config=live_cfg)
            self._session = await self._cm.__aenter__()
        except Exception as exc:
            if "language_code" in live_cfg.get("speech_config", {}):
                logger.warning(
                    "Gemini Live connect failed with language_code=%s (%s); retrying without language_code.",
                    self.config.language_code,
                    exc,
                )
                live_cfg["speech_config"].pop("language_code", None)
                self._cm = client.aio.live.connect(model=self.config.model, config=live_cfg)
                self._session = await self._cm.__aenter__()
            else:
                raise
        self._closed.clear()
        self._recv_task = asyncio.create_task(self._receive_loop(), name="gemini-live-recv")
        logger.info(
            "Gemini Live session opened (model=%s, voice=%s, lang=%s)",
            self.config.model,
            self.config.voice,
            live_cfg.get("speech_config", {}).get("language_code", "auto"),
        )

    async def send_audio(self, pcm16_bytes: bytes, sample_rate: int = 16000) -> None:
        if not self.is_open or not pcm16_bytes:
            return
        from google.genai import types  # type: ignore

        try:
            await self._session.send_realtime_input(
                audio=types.Blob(
                    data=pcm16_bytes,
                    mime_type=f"audio/pcm;rate={sample_rate}",
                )
            )
        except Exception as exc:
            logger.warning("Failed sending audio chunk to Gemini Live: %s", exc)
            self._closed.set()

    async def send_text(self, text: str) -> None:
        if not self.is_open or not text:
            return
        try:
            await self._session.send_realtime_input(text=text)
        except Exception as exc:
            logger.warning("Failed sending text to Gemini Live: %s", exc)
            self._closed.set()

    async def _receive_loop(self) -> None:
        assert self._session is not None
        try:
            while not self._closed.is_set():
                async for message in self._session.receive():
                    if self._closed.is_set():
                        break
                    await self._handle_message(message)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Gemini Live receive loop ended: %s", exc)
        finally:
            self._closed.set()

    async def _handle_message(self, message: Any) -> None:
        server_content = getattr(message, "server_content", None)

        # 1. Interruption / Barge-in signal
        interrupted = bool(getattr(message, "interrupted", False)) or bool(
            server_content and getattr(server_content, "interrupted", False)
        )
        if interrupted:
            logger.info("Gemini Live: user interrupted (Barge-in).")
            self.callbacks.on_interrupted()

        # 2. Model audio / text output
        if server_content is not None:
            model_turn = getattr(server_content, "model_turn", None)
            if model_turn is not None:
                for part in getattr(model_turn, "parts", None) or []:
                    inline_data = getattr(part, "inline_data", None)
                    if inline_data is not None and getattr(inline_data, "data", None):
                        self.callbacks.on_audio_chunk(bytes(inline_data.data))
                    text = getattr(part, "text", None)
                    if text and self.callbacks.on_text_transcript:
                        self.callbacks.on_text_transcript(text)

            in_tr = getattr(server_content, "input_transcription", None)
            if in_tr and getattr(in_tr, "text", None):
                logger.info("User (Gemini heard): %s", in_tr.text)

            out_tr = getattr(server_content, "output_transcription", None)
            if out_tr and getattr(out_tr, "text", None):
                logger.info("Gemini (spoke): %s", out_tr.text)
                if self.callbacks.on_output_transcript:
                    self.callbacks.on_output_transcript(out_tr.text)

            if getattr(server_content, "turn_complete", False):
                self.callbacks.on_turn_complete()

        # 3. Function / MCP / Rakazo tool calls
        tool_call = getattr(message, "tool_call", None)
        if tool_call is not None:
            function_calls = getattr(tool_call, "function_calls", None) or []
            responses: list[dict[str, Any]] = []
            for fc in function_calls:
                fname = fc.name
                fargs = dict(fc.args or {}) if getattr(fc, "args", None) else {}
                logger.info("Tool call from Gemini: %s(%s)", fname, fargs)
                if self.callbacks.on_tool_start:
                    self.callbacks.on_tool_start(fname)
                result = await self.registry.execute(fname, fargs)
                responses.append(
                    {
                        "id": getattr(fc, "id", None),
                        "name": fname,
                        "response": result,
                    }
                )
            if responses and self._session is not None and not self._closed.is_set():
                await self._session.send_tool_response(function_responses=responses)

    async def wait_closed(self) -> None:
        await self._closed.wait()

    async def close(self) -> None:
        self._closed.set()
        if self._recv_task is not None and not self._recv_task.done():
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            self._recv_task = None

        if self._cm is not None:
            try:
                await self._cm.__aexit__(None, None, None)
            except Exception as exc:
                logger.debug("Error closing Gemini Live context: %s", exc)
            self._cm = None
            self._session = None
        logger.info("Gemini Live session closed.")

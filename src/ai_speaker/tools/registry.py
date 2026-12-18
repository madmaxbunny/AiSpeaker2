"""Unified ToolRegistry with Gemini FunctionDeclaration export and 2-step confirmation guard."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

ToolHandler = Callable[[dict[str, Any]], Awaitable[Any] | Any]


def sanitize_schema_for_gemini(schema: dict[str, Any] | None) -> dict[str, Any]:
    """Strip JSON-Schema keywords unsupported by Gemini FunctionDeclaration."""
    if not schema or not isinstance(schema, dict):
        return {"type": "OBJECT", "properties": {}}

    unsupported = {
        "$schema",
        "additionalProperties",
        "additional_properties",
        "default",
        "title",
        "$defs",
        "definitions",
    }
    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in unsupported:
            continue
        if k == "type" and isinstance(v, str):
            cleaned[k] = v.upper()
        elif k == "properties" and isinstance(v, dict):
            cleaned[k] = {
                pk: sanitize_schema_for_gemini(pv) if isinstance(pv, dict) else pv
                for pk, pv in v.items()
            }
        elif k == "items" and isinstance(v, dict):
            cleaned[k] = sanitize_schema_for_gemini(v)
        else:
            cleaned[k] = v

    if "type" not in cleaned:
        cleaned["type"] = "OBJECT"
    return cleaned


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    require_confirmation: bool = False
    source: str = "local"
    extra: dict[str, Any] = field(default_factory=dict)


class ToolRegistry:
    """Central registry for local, Philips Hue, MCP, and Rakazo tools."""

    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        require_confirmation: bool = False,
        source: str = "local",
    ) -> None:
        schema = sanitize_schema_for_gemini(parameters)
        if require_confirmation:
            props = dict(schema.get("properties") or {})
            props["confirmed"] = {
                "type": "BOOLEAN",
                "description": (
                    "사용자에게 실행 대상과 내용을 소리 내어 복창하고 명시적 동의를 받은 뒤에만 true로 설정하세요. "
                    "확인 전에는 false 또는 생략하세요."
                ),
            }
            schema["properties"] = props
            description = (
                f"{description} [주의: 실행 전 반드시 사용자에게 내용을 복창하고 동의를 받은 뒤 "
                "confirmed=true로 호출해야 합니다.]"
            )

        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            parameters=schema,
            handler=handler,
            require_confirmation=require_confirmation,
            source=source,
        )
        logger.debug("Registered tool '%s' (source=%s, confirm=%s)", name, source, require_confirmation)

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def to_gemini_declarations(self) -> list[dict[str, Any]]:
        """Return Gemini Live API compatible `function_declarations` list."""
        decls = []
        for tool in self._tools.values():
            decls.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            )
        return decls

    async def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        tool = self._tools.get(name)
        if tool is None:
            return {"ok": False, "error": f"등록되지 않은 도구입니다: {name}"}

        call_args = dict(args or {})

        # Two-step voice confirmation guard for high-impact tools (e.g. kakaotalk_send_message)
        if tool.require_confirmation:
            confirmed = bool(call_args.pop("confirmed", False))
            if not confirmed:
                logger.info(
                    "Confirmation required before executing '%s' with args=%s",
                    name,
                    call_args,
                )
                return {
                    "ok": False,
                    "status": "confirmation_required",
                    "message": (
                        "아직 실행하지 않았습니다. 사용자에게 대상과 내용을 정확히 복창하여 "
                        "보낼지 확인을 받은 뒤, 사용자가 동의하면 confirmed=true로 다시 호출하세요."
                    ),
                    "pending_args": call_args,
                }

        try:
            result = tool.handler(call_args)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, dict):
                return result
            return {"ok": True, "result": result}
        except Exception as exc:
            logger.exception("Tool '%s' execution failed", name)
            return {"ok": False, "error": str(exc)}

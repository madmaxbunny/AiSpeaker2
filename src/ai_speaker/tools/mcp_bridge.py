"""Streamable HTTP MCP client bridging local/remote MCP servers (e.g. KakaoTalk MCP :8765/mcp)."""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from typing import Any

from ai_speaker.config import McpServerConfig
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class McpBridgeManager:
    """Connects to configured Streamable HTTP MCP servers and exposes their tools in ToolRegistry."""

    def __init__(self, servers: list[McpServerConfig]) -> None:
        self.servers = [s for s in servers if s.enabled]
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}

    async def connect_and_register(self, registry: ToolRegistry) -> int:
        """Connect to all enabled MCP servers (gracefully skipping unreachable ones)."""
        total_registered = 0
        for cfg in self.servers:
            try:
                count = await self._connect_one(cfg, registry)
                total_registered += count
            except Exception as exc:
                logger.warning(
                    "MCP server '%s' (%s) unreachable; continuing without it: %s",
                    cfg.name,
                    cfg.url,
                    exc,
                )
        return total_registered

    async def _connect_one(self, cfg: McpServerConfig, registry: ToolRegistry) -> int:
        import httpx
        from mcp import ClientSession  # type: ignore
        import mcp.client.streamable_http as sh_mod  # type: ignore

        if hasattr(sh_mod, "streamable_http_client"):
            http_client = await self._stack.enter_async_context(
                httpx.AsyncClient(timeout=cfg.timeout_sec)
            )
            streams = await self._stack.enter_async_context(
                sh_mod.streamable_http_client(cfg.url, http_client=http_client)
            )
        else:
            streams = await self._stack.enter_async_context(
                sh_mod.streamablehttp_client(cfg.url, timeout=cfg.timeout_sec)
            )

        read_stream, write_stream = streams[0], streams[1]
        session = await self._stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._sessions[cfg.name] = session

        tools_resp = await session.list_tools()
        confirm_set = set(cfg.require_confirmation)
        registered = 0

        for tool in tools_resp.tools:
            tool_name = tool.name
            tool_desc = tool.description or f"MCP tool {tool_name} ({cfg.name})"
            input_schema = getattr(tool, "inputSchema", None) or {"type": "OBJECT", "properties": {}}

            def _make_handler(sess: Any, tname: str):
                async def _call(args: dict[str, Any]) -> dict[str, Any]:
                    res = await sess.call_tool(tname, arguments=args)
                    texts = []
                    for item in getattr(res, "content", []) or []:
                        text = getattr(item, "text", None)
                        if text is not None:
                            texts.append(text)
                        else:
                            texts.append(str(item))
                    return {
                        "ok": not bool(getattr(res, "isError", False)),
                        "output": "\n".join(texts),
                    }

                return _call

            registry.register(
                name=tool_name,
                description=tool_desc,
                parameters=input_schema,
                handler=_make_handler(session, tool_name),
                require_confirmation=(tool_name in confirm_set),
                source=f"mcp:{cfg.name}",
            )
            registered += 1

        logger.info("Connected MCP '%s' (%s): registered %d tool(s).", cfg.name, cfg.url, registered)
        return registered

    async def close(self) -> None:
        try:
            await self._stack.aclose()
        except Exception as exc:
            logger.debug("Error closing MCP sessions: %s", exc)
        self._sessions.clear()

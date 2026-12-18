"""Heavy-path asynchronous bridge to Rakazo autonomous agent platform."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ai_speaker.config import RakazoConfig
from ai_speaker.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class PendingRakazoTask:
    task_id: str
    instruction: str
    bot_name: str | None = None


class RakazoBridge:
    """Delegates long-running agent tasks to Rakazo and polls for completion."""

    def __init__(
        self,
        config: RakazoConfig,
        on_task_completed: Callable[[str], Awaitable[None]] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.on_task_completed = on_task_completed
        self._client = client
        self._pending: dict[str, PendingRakazoTask] = {}
        self._poller_task: asyncio.Task | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_token:
            headers["Authorization"] = f"Bearer {self.config.api_token}"
        return headers

    async def _request(self, method: str, path: str, json_body: dict | None = None) -> dict[str, Any]:
        url = self.config.base_url.rstrip("/") + "/" + path.lstrip("/")
        try:
            if self._client is not None:
                resp = await self._client.request(
                    method, url, json=json_body, headers=self._headers(), timeout=self.config.timeout_sec
                )
            else:
                async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
                    resp = await client.request(method, url, json=json_body, headers=self._headers())

            if resp.status_code >= 400:
                return {"ok": False, "status_code": resp.status_code, "error": resp.text[:300]}
            try:
                data = resp.json()
                if isinstance(data, dict):
                    return {"ok": True, **data}
                return {"ok": True, "data": data}
            except Exception:
                return {"ok": True, "text": resp.text}
        except Exception as exc:
            logger.warning("Rakazo request %s %s failed: %s", method, url, exc)
            return {
                "ok": False,
                "error": f"라카조 서버({self.config.base_url})에 연결할 수 없습니다: {exc}",
            }

    async def delegate_task(self, instruction: str, bot_name: str | None = None) -> dict[str, Any]:
        if not self.config.enabled:
            return {"ok": False, "error": "라카조 연동이 비활성화되어 있습니다."}

        payload: dict[str, Any] = {"instruction": instruction}
        if bot_name:
            payload["bot_name"] = bot_name

        res = await self._request("POST", self.config.delegate_endpoint, json_body=payload)
        if not res.get("ok"):
            return res

        task_id = str(res.get("task_id") or res.get("id") or "")
        if task_id:
            self._pending[task_id] = PendingRakazoTask(
                task_id=task_id,
                instruction=instruction,
                bot_name=bot_name,
            )
            self._ensure_poller()
        return {
            "ok": True,
            "task_id": task_id,
            "message": "라카조에게 작업을 전달했습니다. 완료되면 알려드릴게요.",
        }

    async def get_task_status(self, task_id: str) -> dict[str, Any]:
        path = self.config.status_endpoint.format(task_id=task_id)
        return await self._request("GET", path)

    def _ensure_poller(self) -> None:
        if self._poller_task is None or self._poller_task.done():
            self._poller_task = asyncio.create_task(self._poll_loop(), name="rakazo-poller")

    async def _poll_loop(self) -> None:
        while self._pending:
            await asyncio.sleep(self.config.poll_interval_sec)
            for task_id in list(self._pending.keys()):
                status_resp = await self.get_task_status(task_id)
                if not status_resp.get("ok"):
                    continue
                status = str(status_resp.get("status", "")).lower()
                if status in ("completed", "done", "succeeded", "failed", "error"):
                    task = self._pending.pop(task_id, None)
                    summary = status_resp.get("summary") or status_resp.get("result") or status
                    if self.on_task_completed is not None and task is not None:
                        msg = f"라카조 작업이 완료되었습니다. {summary}"
                        try:
                            await self.on_task_completed(msg)
                        except Exception as exc:
                            logger.debug("Rakazo completion callback error: %s", exc)

    async def close(self) -> None:
        if self._poller_task is not None and not self._poller_task.done():
            self._poller_task.cancel()
            try:
                await self._poller_task
            except asyncio.CancelledError:
                pass
        self._pending.clear()


def register_rakazo_tools(
    registry: ToolRegistry,
    config: RakazoConfig,
    on_task_completed: Callable[[str], Awaitable[None]] | None = None,
    bridge: RakazoBridge | None = None,
) -> RakazoBridge | None:
    if not config.enabled:
        return None
    rb = bridge or RakazoBridge(config, on_task_completed=on_task_completed)

    async def _delegate(args: dict[str, Any]) -> dict[str, Any]:
        instruction = str(args.get("instruction", "")).strip()
        if not instruction:
            return {"ok": False, "error": "전달할 작업 내용이 비어 있습니다."}
        return await rb.delegate_task(instruction=instruction, bot_name=args.get("bot_name"))

    async def _status(args: dict[str, Any]) -> dict[str, Any]:
        task_id = str(args.get("task_id", "")).strip()
        if not task_id:
            return {"ok": False, "error": "조회할 task_id가 필요합니다."}
        return await rb.get_task_status(task_id)

    registry.register(
        name="delegate_to_rakazo",
        description=(
            "브라우저 자동화, 웹 조사, 파일 작업, 스케줄 생성 등 시간이 걸리는 복합 에이전트 작업을 "
            "라카조(Rakazo)에 비동기로 위임합니다."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "instruction": {"type": "STRING", "description": "라카조에게 시킬 작업 지시 내용"},
                "bot_name": {"type": "STRING", "description": "특정 봇 지정 시 이름 (선택)"},
            },
            "required": ["instruction"],
        },
        handler=_delegate,
        source="rakazo",
    )
    registry.register(
        name="get_rakazo_task_status",
        description="라카조에 위임한 작업의 진행 상태와 결과를 조회합니다.",
        parameters={
            "type": "OBJECT",
            "properties": {
                "task_id": {"type": "STRING", "description": "delegate_to_rakazo로 받은 작업 ID"},
            },
            "required": ["task_id"],
        },
        handler=_status,
        source="rakazo",
    )
    return rb

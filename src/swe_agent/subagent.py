"""将独立的只读任务委派给子 Agent。"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from swe_agent.config import NonEmptyString, SessionConfig
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore
from swe_agent.tools_new.catalog import BUILTIN_TOOLS
from swe_agent.tools_new.execution import execute_tool
from swe_agent.tools_new.spec import ToolEnvironment, ToolSpec, function_tool_schema

if TYPE_CHECKING:
    from swe_agent.orchestrator import TurnResult


def build_subagent_config(parent: SessionConfig) -> SessionConfig:
    """继承父 Agent 的本轮配置，只保留已启用的只读内置工具和 Skill。"""
    read_tools = tuple(name for name in parent.enabled_builtin_tools if BUILTIN_TOOLS[name].effect == "read")
    return parent.model_copy(update={
        "enabled_builtin_tools": read_tools,
        "mcp": {},
        "max_subagents": 0,
    })


class DelegateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    tasks: list[NonEmptyString] = Field(min_length=1, description="每项写明任务和必要背景。子 Agent 看不到父会话历史。")


@dataclass
class DelegateTool:
    """同一轮的委派调用共用创建计数，等待审批时由编排器保存。"""

    store: SessionStore
    parent_id: str
    config: SessionConfig
    run_child: Callable[[str, str], Awaitable["TurnResult"]]
    created: int = 0

    def spec(self) -> ToolSpec:
        return ToolSpec(
            schema=function_tool_schema(
                "delegate_task",
                f"将独立的只读任务交给子 Agent 并发执行，按输入顺序返回结果。本轮最多创建 {self.config.max_subagents} 个子 Agent。",
                DelegateArgs,
            ),
            execute=partial(execute_tool, DelegateArgs, self.delegate),
            effect="read",
            risk_level="low",
        )

    async def delegate(self, environment: ToolEnvironment, tasks: list[str]) -> dict[str, Any]:
        remaining = self.config.max_subagents - self.created
        if len(tasks) > remaining:
            return {"success": False, "error": f"本轮还可创建 {remaining} 个子 Agent，本次未执行任何任务。"}

        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(self._run_one(environment, task)) for task in tasks]
        results = [job.result() for job in jobs]
        failed = sum(result["status"] != SessionStatus.COMPLETED for result in results)
        if failed:
            return {"success": False, "error": f"{failed} 个子任务未完成", "results": results}
        return {"success": True, "results": results}

    async def _run_one(self, environment: ToolEnvironment, task: str) -> dict[str, Any]:
        child_id = None
        try:
            child = self.store.create_session(
                uuid4().hex, environment.workspace_root, build_subagent_config(self.config),
                parent_session_id=self.parent_id,
            )
            child_id = child.session_id
            self.created += 1
            result = await self.run_child(child_id, task)
            return {"session_id": child_id, "status": result.status, "message": result.message}
        except Exception as exc:
            # 单项失败不影响其他任务。取消由 TaskGroup 传给所有仍在运行的子任务。
            return {"session_id": child_id, "status": SessionStatus.FAILED, "message": str(exc) or type(exc).__name__}

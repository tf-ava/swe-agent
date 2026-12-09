"""工具执行环境、工具规格和 Responses API 函数定义。"""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any, Literal, Protocol

from pydantic import BaseModel


class RunProcess(Protocol):
    async def __call__(
        self, command: str | Sequence[str], *, cwd: Path, timeout: int
    ) -> CompletedProcess[str]: ...


@dataclass(frozen=True, slots=True)
class ToolEnvironment:
    workspace_root: Path
    run_process: RunProcess


@dataclass(frozen=True, slots=True)
class ToolSpec:
    schema: dict[str, Any]
    execute: Callable[[ToolEnvironment, str, str], Awaitable[dict[str, str]]]
    effect: Literal["read", "write", "command"] | None
    risk_level: Literal["low", "medium", "high"] | None
    mcp_server: str | None = None
    mcp_tool: str | None = None


def function_tool_schema(
    name: str, description: str, argument_model: type[BaseModel]
) -> dict[str, Any]:
    """用按严格模式声明的参数模型组装完整工具定义。"""
    return {
        "type": "function",
        "name": name,
        "description": description,
        "strict": True,
        "parameters": argument_model.model_json_schema(),
    }

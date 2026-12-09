"""定义持久化的会话数据，不包含数据库操作或运行中的任务对象。"""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from swe_agent.config import SessionConfig


class SessionStatus(StrEnum):
    """会话最近一次执行的状态；空会话从 idle 开始。"""

    IDLE = "idle"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(slots=True)
class PendingTurn:
    """审批后继续本轮所需的进度。两个 ID 都是本地历史记录 ID。"""

    config: SessionConfig
    turn_start_id: int
    steps: int
    pending_call_item_id: int
    mcp_servers_hash: str = ""
    mcp_tools_hash: str = ""
    subagents_created: int = 0


@dataclass(slots=True)
class Session:
    """从数据库读取的会话快照；修改该对象不会自动写回数据库。"""

    session_id: str
    parent_session_id: str | None
    workspace_root: Path
    config: SessionConfig
    status: SessionStatus
    created_at: datetime
    updated_at: datetime
    summary: str | None
    summary_start_id: int | None
    summary_end_id: int | None
    token_usage: int
    pending_turn: PendingTurn | None


@dataclass(slots=True)
class StoredItem:
    """一条历史记录。所属回复和预览标记只供本地使用。"""

    item_id: int
    session_id: str
    response_id: str | None
    item: dict[str, Any]
    created_at: datetime
    output_is_preview: bool = False

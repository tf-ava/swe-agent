"""独立的 SQLite 持久化模块，不读取全局配置，不调用模型。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from pydantic import TypeAdapter

from swe_agent.config import AppPaths, SessionConfig, apply_config_overrides
from swe_agent.session import PendingTurn, Session, SessionStatus, StoredItem


_PENDING_TURN = TypeAdapter(PendingTurn)
# 按字符计，只影响历史预览，原文完整保留。
TOOL_PREVIEW_CHARS = 2048
_TABLE_COLUMNS = {
    "sessions": {
        "id", "parent_session_id", "workspace_root", "config_json", "status", "created_at", "updated_at",
        "summary", "summary_start_id", "summary_end_id", "token_usage", "pending_turn",
    },
    "messages": {"id", "session_id", "response_id", "item_json", "full_output", "created_at"},
}
_SCHEMA = (
    """
    CREATE TABLE sessions (
        id TEXT PRIMARY KEY NOT NULL,
        parent_session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
        workspace_root TEXT NOT NULL,
        config_json TEXT NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('idle', 'running', 'waiting_approval', 'completed', 'failed', 'cancelled')
        ),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        summary TEXT,
        summary_start_id INTEGER,
        summary_end_id INTEGER,
        token_usage INTEGER NOT NULL DEFAULT 0 CHECK (token_usage >= 0),
        pending_turn TEXT,
        CHECK (
            (summary IS NULL AND summary_start_id IS NULL AND summary_end_id IS NULL)
            OR (summary IS NOT NULL AND summary_start_id IS NOT NULL
                AND summary_end_id IS NOT NULL AND summary_start_id > 0
                AND summary_end_id >= summary_start_id)
        )
    )
    """,
    """
    CREATE TABLE messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        response_id TEXT,
        item_json TEXT NOT NULL,
        full_output TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX idx_sessions_parent ON sessions(parent_session_id)",
    "CREATE INDEX idx_messages_session_id_id ON messages(session_id, id)",
)


class SessionStoreError(RuntimeError):
    """数据库不可用、结构不兼容或已保存的数据无效。"""


class SessionNotFoundError(SessionStoreError):
    """指定的会话不存在，查询操作不会自动创建会话。"""


class SessionAlreadyExistsError(SessionStoreError):
    """会话 ID 已存在，创建操作不会覆盖它。"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _check_schema(conn: sqlite3.Connection) -> None:
    for table, required_columns in _TABLE_COLUMNS.items():
        columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if not required_columns.issubset(columns):
            raise SessionStoreError(f"Invalid database table: {table}")
    index_columns = [
        row[2] for row in conn.execute("PRAGMA index_info(idx_messages_session_id_id)")
    ]
    if index_columns != ["session_id", "id"]:
        raise SessionStoreError("Missing or invalid message index")


def initialize_database(paths: AppPaths) -> None:
    """为空数据库建表。已有数据库只检查结构，不覆盖数据。"""
    if not paths.data_dir.is_dir():
        raise SessionStoreError(f"Data directory does not exist: {paths.data_dir}")
    try:
        conn = sqlite3.connect(paths.database_file, timeout=5.0)
    except sqlite3.OperationalError as exc:
        raise SessionStoreError(f"Cannot open database: {paths.database_file}") from exc
    try:
        # 检查和建表放在同一事务中，避免并发初始化时重复建表。
        conn.execute("BEGIN IMMEDIATE")
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
        ).fetchall()
        if tables:
            _check_schema(conn)
        else:
            for statement in _SCHEMA:
                conn.execute(statement)
        conn.commit()
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.DatabaseError as exc:
        conn.rollback()
        raise SessionStoreError(f"Cannot initialize database: {paths.database_file}") from exc
    finally:
        conn.close()


class SessionStore:
    """以集中数据库为边界保存数据；构造和普通操作均不自动初始化。

    每次操作独立连接。写操作使用事务，返回的 Session 不携带数据库连接，
    也不会自动加载历史。全局默认配置应由创建会话的调用方显式传入。
    """

    def __init__(self, paths: AppPaths) -> None:
        self.db_path = paths.database_file.expanduser().resolve()
        with self._connect():
            pass

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            # mode=rw 要求文件已存在，防止普通连接悄悄创建数据库。
            conn = sqlite3.connect(self.db_path.as_uri() + "?mode=rw", uri=True, timeout=5.0)
        except sqlite3.OperationalError as exc:
            raise SessionStoreError(
                f"Cannot open database: {self.db_path}. Run 'swe-agent init' first."
            ) from exc
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            _check_schema(conn)
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn
            if write:
                conn.commit()
        except sqlite3.DatabaseError as exc:
            conn.rollback()
            raise SessionStoreError(f"Database operation failed: {self.db_path}") from exc
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _get_row(conn: sqlite3.Connection, session_id: str) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            raise SessionNotFoundError(f"Session does not exist: {session_id}")
        return row

    @staticmethod
    def _decode_session(row: sqlite3.Row) -> Session:
        try:
            config = SessionConfig.model_validate_json(row["config_json"])
            pending = row["pending_turn"]
            return Session(
                session_id=row["id"],
                parent_session_id=row["parent_session_id"],
                workspace_root=Path(row["workspace_root"]),
                config=config,
                status=SessionStatus(row["status"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
                summary=row["summary"],
                summary_start_id=row["summary_start_id"],
                summary_end_id=row["summary_end_id"],
                token_usage=row["token_usage"],
                pending_turn=_PENDING_TURN.validate_json(pending) if pending is not None else None,
            )
        except (ValueError, TypeError) as exc:
            raise SessionStoreError(f"Invalid stored session: {row['id']}") from exc

    def create_session(
        self, session_id: str, workspace_root: str | Path, config: SessionConfig,
        *, parent_session_id: str | None = None,
    ) -> Session:
        """保存完整配置并创建空会话；不写入系统提示词或对话消息。"""
        if not isinstance(session_id, str) or not session_id.strip() or session_id != session_id.strip():
            raise ValueError("session_id must be nonempty and have no surrounding whitespace")
        workspace = Path(workspace_root).expanduser().resolve()
        if not workspace.is_dir():
            raise ValueError(f"Workspace is not a directory: {workspace}")
        config = SessionConfig.model_validate(config.model_dump())
        with self._connect(write=True) as conn:
            if conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone():
                raise SessionAlreadyExistsError(f"Session already exists: {session_id}")
            if parent_session_id is not None:
                self._get_row(conn, parent_session_id)
            now = _now()
            conn.execute(
                """INSERT INTO sessions (
                    id, parent_session_id, workspace_root, config_json, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session_id, parent_session_id, str(workspace), config.model_dump_json(), SessionStatus.IDLE, now, now),
            )
            return self._decode_session(self._get_row(conn, session_id))

    def get_session(self, session_id: str) -> Session:
        """读取会话属性和配置，不加载历史，不访问全局 config 文件。"""
        with self._connect() as conn:
            return self._decode_session(self._get_row(conn, session_id))

    def list_sessions(self, *, limit: int = 50, offset: int = 0) -> list[Session]:
        """按最近更新时间倒序分页读取主会话，时间相同时以 ID 排序。"""
        self._check_integer(limit, minimum=1)
        self._check_integer(offset, minimum=0)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE parent_session_id IS NULL ORDER BY updated_at DESC, id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            return [self._decode_session(row) for row in rows]

    def list_child_sessions(self, session_id: str) -> list[dict[str, str]]:
        """按创建顺序列出子会话的 ID 和状态。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id AS session_id, status FROM sessions WHERE parent_session_id = ? ORDER BY created_at, id",
                (session_id,),
            )
            return [dict(row) for row in rows]

    @staticmethod
    def _deletion_targets(conn: sqlite3.Connection, session_id: str) -> dict[str, str]:
        """按外键的级联范围检查运行状态，返回会话 ID 和创建时间。"""
        rows = conn.execute(
            """WITH RECURSIVE targets(id) AS (
                SELECT id FROM sessions WHERE id = ?
                UNION ALL
                SELECT s.id FROM sessions s JOIN targets t ON s.parent_session_id = t.id
            )
            SELECT id, created_at, status FROM sessions JOIN targets USING (id)""",
            (session_id,),
        ).fetchall()
        if not rows:
            raise SessionNotFoundError(f"Session does not exist: {session_id}")
        for row in rows:
            if row["status"] == SessionStatus.RUNNING:
                raise SessionStoreError(f"会话 {row['id']} 正在运行，无法删除。")
        return {row["id"]: row["created_at"] for row in rows}

    def deletion_targets(self, session_id: str) -> dict[str, str]:
        """供调用方在删除前确认会话范围。"""
        with self._connect() as conn:
            return self._deletion_targets(conn, session_id)

    def delete_session(self, session_id: str, *, confirmed: Mapping[str, str] | None = None) -> None:
        """在同一事务中检查并删除会话，子会话和历史由外键一并删除。"""
        with self._connect(write=True) as conn:
            targets = self._deletion_targets(conn, session_id)
            if confirmed is not None and targets != confirmed:
                raise SessionStoreError("待删除的会话已变化，请重新确认。")
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def update_config(self, session_id: str, overrides: Mapping[str, object]) -> Session:
        """在同一事务中读取、校验并保存配置；无效覆盖不会产生部分修改。"""
        with self._connect(write=True) as conn:
            session = self._decode_session(self._get_row(conn, session_id))
            config = apply_config_overrides(session.config, overrides)
            conn.execute(
                "UPDATE sessions SET config_json = ?, updated_at = ? WHERE id = ?",
                (config.model_dump_json(), _now(), session_id),
            )
            return self._decode_session(self._get_row(conn, session_id))

    def append_item(self, session_id: str, item: dict[str, Any]) -> int:
        """追加用户输入或工具结果，返回本地记录 ID。"""
        if not isinstance(item, dict):
            raise ValueError("Expected a history item")
        kind = item.get("type", "message")
        if kind == "message":
            if item.get("role") != "user" or not isinstance(item.get("content"), (str, list)):
                raise ValueError("Expected a user message with content")
        elif kind == "function_call_output":
            if not isinstance(item.get("call_id"), str) or not item["call_id"].strip():
                raise ValueError("Tool output must contain a call_id")
            if not isinstance(item.get("output"), str):
                raise ValueError("Expected text output from a function tool")
        else:
            raise ValueError("Expected a user message or function_call_output")
        return self._write_items(session_id, [item], response_id=None)[0]

    def append_response(self, session_id: str, items: list[dict[str, Any]]) -> list[int]:
        """一次写入同一回复的全部输出，返回与原顺序对应的记录 ID。"""
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a nonempty list of response items")
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Expected a model output item")
            kind = item.get("type")
            if kind == "message":
                if item.get("role") != "assistant" or not isinstance(item.get("content"), list):
                    raise ValueError("Expected an assistant output message")
            elif kind == "function_call":
                if not all(isinstance(item.get(key), str) and item[key] for key in ("call_id", "name")):
                    raise ValueError("Function call must contain a call_id and name")
                if not isinstance(item.get("arguments"), str):
                    raise ValueError("Function call arguments must be a string")
            elif kind != "reasoning":
                raise ValueError(f"Unsupported model output: {kind}")
        return self._write_items(session_id, items, response_id=uuid4().hex)

    def _write_items(
        self, session_id: str, items: list[dict[str, Any]], response_id: str | None,
    ) -> list[int]:
        with self._connect(write=True) as conn:
            self._get_row(conn, session_id)
            now = _now()
            ids = [self._insert_item(conn, session_id, item, response_id, now) for item in items]
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            return ids

    @staticmethod
    def _insert_item(
        conn: sqlite3.Connection, session_id: str, item: dict[str, Any], response_id: str | None, now: str,
    ) -> int:
        full_output = None
        if item.get("type") == "function_call_output" and len(item["output"]) > TOOL_PREVIEW_CHARS:
            full_output = item["output"]
            item = {**item, "output": full_output[:TOOL_PREVIEW_CHARS]}
        cursor = conn.execute(
            """INSERT INTO messages (session_id, response_id, item_json, full_output, created_at)
            VALUES (?, ?, ?, ?, ?)""",
            (session_id, response_id, _dump(item), full_output, now),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def _decode_item(session_id: str, row: sqlite3.Row) -> StoredItem:
        try:
            item = json.loads(row["item_json"])
            if not isinstance(item, dict):
                raise ValueError("Expected an item object")
            return StoredItem(
                item_id=row["id"], session_id=session_id, response_id=row["response_id"],
                item=item, created_at=datetime.fromisoformat(row["created_at"]),
            )
        except (ValueError, TypeError) as exc:
            raise SessionStoreError(f"Invalid stored item: {row['id']}") from exc

    def load_items(
        self, session_id: str, *, after_id: int = 0, through_id: int | None = None,
        limit: int = 100, preview: bool = False,
    ) -> list[StoredItem]:
        """按 ID 顺序读取；预览模式下，大工具结果只取保存在 item 中的开头。"""
        self._check_integer(after_id, minimum=0)
        self._check_integer(limit, minimum=1)
        if through_id is not None:
            self._check_integer(through_id, minimum=0)
        body = "NULL" if preview else "full_output"
        with self._connect() as conn:
            self._get_row(conn, session_id)
            rows = conn.execute(
                f"""SELECT id, response_id, item_json, created_at, full_output IS NOT NULL AS has_body,
                {body} AS body FROM messages WHERE session_id = ? AND id > ?
                AND (? IS NULL OR id <= ?) ORDER BY id LIMIT ?""",
                (session_id, after_id, through_id, through_id, limit),
            ).fetchall()
            result = []
            for row in rows:
                record = self._decode_item(session_id, row)
                if row["body"] is not None:
                    record.item["output"] = row["body"]
                record.output_is_preview = preview and bool(row["has_body"])
                result.append(record)
            return result

    def _get_call(self, conn: sqlite3.Connection, session_id: str, item_id: int) -> StoredItem:
        row = conn.execute(
            "SELECT id, response_id, item_json, created_at FROM messages WHERE session_id = ? AND id = ?",
            (session_id, item_id),
        ).fetchone()
        if row is None:
            raise SessionStoreError("当前会话中没有这条工具调用记录")
        call = self._decode_item(session_id, row)
        if call.item.get("type") != "function_call" or call.response_id is None:
            raise SessionStoreError("指定的记录不是模型发出的工具调用")
        return call

    def load_remaining_calls(self, session_id: str, item_id: int) -> list[StoredItem]:
        """从指定调用开始，按原顺序读取同一次回复中的工具调用。"""
        with self._connect() as conn:
            first = self._get_call(conn, session_id, item_id)
            rows = conn.execute(
                """SELECT id, response_id, item_json, created_at FROM messages
                WHERE session_id = ? AND response_id = ? AND id > ? ORDER BY id""",
                (session_id, first.response_id, item_id),
            )
            calls = [first]
            for row in rows:
                record = self._decode_item(session_id, row)
                if record.item.get("type") == "function_call":
                    calls.append(record)
            return calls

    def read_tool_output(
        self, session_id: str, item_id: int, *, offset: int = 0, limit: int = TOOL_PREVIEW_CHARS,
    ) -> str:
        """按字符读取工具原文；offset 从零开始，超出末尾返回空串。"""
        self._check_integer(item_id, minimum=1)
        self._check_integer(offset, minimum=0)
        self._check_integer(limit, minimum=1)
        with self._connect() as conn:
            self._get_row(conn, session_id)
            # 普通长文本在数据库内切片。SQLite 的文本 substr 遇到空字符会
            # 提前结束，含空字符的原文交给 Python 按同样的字符偏移切片。
            row = conn.execute(
                """SELECT item_json, substr(full_output, ?, ?) AS part,
                       CASE WHEN instr(full_output, char(0)) > 0 THEN full_output END AS nul_text
                   FROM messages WHERE session_id = ? AND id = ?""",
                (offset + 1, limit, session_id, item_id),
            ).fetchone()
            if row is None:
                raise ValueError("Tool output not found in this session")
            if row["nul_text"] is not None:
                return row["nul_text"][offset:offset + limit]
            if row["part"] is not None:
                return row["part"]
            item = json.loads(row["item_json"])
            if item.get("type") != "function_call_output":
                raise ValueError("Record is not a tool output")
            return item["output"][offset:offset + limit]

    @staticmethod
    def _set_turn_status(
        conn: sqlite3.Connection, session_id: str, status: SessionStatus, pending: PendingTurn | None = None,
    ) -> None:
        pending_json = _PENDING_TURN.dump_json(pending).decode() if pending is not None else None
        conn.execute(
            "UPDATE sessions SET status = ?, pending_turn = ?, updated_at = ? WHERE id = ?",
            (status, pending_json, _now(), session_id),
        )

    def start_turn(self, session_id: str, question: str) -> int:
        """开始本轮并保存问题，返回这条用户消息的记录 ID。"""
        if not question.strip():
            raise ValueError("问题不能为空")
        with self._connect(write=True) as conn:
            status = self._get_row(conn, session_id)["status"]
            if status in (SessionStatus.RUNNING, SessionStatus.WAITING_APPROVAL):
                raise SessionStoreError("当前会话已有未结束的任务")
            self._set_turn_status(conn, session_id, SessionStatus.RUNNING)
            item = {"role": "user", "content": question}
            return self._insert_item(conn, session_id, item, None, _now())

    def append_followup(self, session_id: str, text: str) -> bool:
        """仅向运行中或等待审批的任务追加补充。任务已结束时返回 False。"""
        if not text.strip():
            raise ValueError("补充内容不能为空")
        with self._connect(write=True) as conn:
            status = self._get_row(conn, session_id)["status"]
            if status not in (SessionStatus.RUNNING, SessionStatus.WAITING_APPROVAL):
                return False
            now = _now()
            self._insert_item(conn, session_id, {"role": "user", "content": text}, None, now)
            conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
            return True

    def pause_turn(self, session_id: str, pending: PendingTurn) -> None:
        """在执行待批调用前保存进度。"""
        with self._connect(write=True) as conn:
            if self._get_row(conn, session_id)["status"] != SessionStatus.RUNNING:
                raise SessionStoreError("当前会话没有正在运行的任务")
            self._get_call(conn, session_id, pending.pending_call_item_id)
            self._set_turn_status(conn, session_id, SessionStatus.WAITING_APPROVAL, pending)

    def _get_pending_turn(self, conn: sqlite3.Connection, session_id: str) -> PendingTurn:
        session = self._decode_session(self._get_row(conn, session_id))
        if session.status != SessionStatus.WAITING_APPROVAL or session.pending_turn is None:
            raise SessionStoreError("当前会话没有待批调用")
        return session.pending_turn

    def resume_turn(self, session_id: str, call_id: str) -> PendingTurn:
        """核对用户指定的调用，恢复运行并将待批进度交给编排器。"""
        with self._connect(write=True) as conn:
            pending = self._get_pending_turn(conn, session_id)
            call = self._get_call(conn, session_id, pending.pending_call_item_id)
            if call.item["call_id"] != call_id:
                raise SessionStoreError("调用 ID 与当前待批调用不符")
            self._set_turn_status(conn, session_id, SessionStatus.RUNNING)
            return pending

    def cancel_pending_turn(
        self, session_id: str, pending_call_item_id: int, outputs: list[dict[str, str]],
    ) -> None:
        """确认待批调用没有变化，再一起保存跳过结果和取消状态。"""
        with self._connect(write=True) as conn:
            pending = self._get_pending_turn(conn, session_id)
            if pending.pending_call_item_id != pending_call_item_id:
                raise SessionStoreError("待批调用已变化，请重新查看")
            now = _now()
            for output in outputs:
                self._insert_item(conn, session_id, output, None, now)
            self._set_turn_status(conn, session_id, SessionStatus.CANCELLED)

    def try_complete_turn(self, session_id: str, last_request_item_id: int) -> bool:
        """在同一事务中检查补充并结束任务，避免两者之间插入新消息。"""
        with self._connect(write=True) as conn:
            if self._get_row(conn, session_id)["status"] != SessionStatus.RUNNING:
                raise SessionStoreError("当前会话没有正在运行的任务")
            followup = conn.execute(
                """SELECT 1 FROM messages WHERE session_id = ? AND id > ?
                AND json_extract(item_json, '$.role') = 'user' LIMIT 1""",
                (session_id, last_request_item_id),
            ).fetchone()
            if followup is not None:
                return False
            self._set_turn_status(conn, session_id, SessionStatus.COMPLETED)
            return True

    def finish_turn(self, session_id: str, status: SessionStatus) -> None:
        """结束正在运行的任务，也可以取消等待审批的任务。"""
        if status not in (SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.CANCELLED):
            raise ValueError("任务结束状态无效")
        with self._connect(write=True) as conn:
            current = self._get_row(conn, session_id)["status"]
            if current == SessionStatus.WAITING_APPROVAL:
                if status != SessionStatus.CANCELLED:
                    raise SessionStoreError("等待审批的任务只能恢复或取消")
            elif current != SessionStatus.RUNNING:
                raise SessionStoreError("当前会话没有正在运行的任务")
            self._set_turn_status(conn, session_id, status)

    def add_token_usage(self, session_id: str, tokens: int) -> None:
        self._check_integer(tokens, minimum=0)
        with self._connect(write=True) as conn:
            cursor = conn.execute(
                "UPDATE sessions SET token_usage = token_usage + ?, updated_at = ? WHERE id = ?",
                (tokens, _now(), session_id),
            )
            if not cursor.rowcount:
                raise SessionNotFoundError(f"Session does not exist: {session_id}")

    def save_summary(
        self, session_id: str, summary: str, start_id: int, end_id: int
    ) -> Session:
        """原子保存总结和覆盖范围；只校验范围归属，不选择压缩策略。"""
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Summary must not be empty")
        self._check_integer(start_id, minimum=1)
        self._check_integer(end_id, minimum=start_id)
        with self._connect(write=True) as conn:
            self._get_row(conn, session_id)
            for message_id in (start_id, end_id):
                if not conn.execute(
                    "SELECT 1 FROM messages WHERE session_id = ? AND id = ?",
                    (session_id, message_id),
                ).fetchone():
                    raise ValueError("Summary boundaries must belong to the session")
            conn.execute(
                """UPDATE sessions SET summary = ?, summary_start_id = ?, summary_end_id = ?,
                updated_at = ? WHERE id = ?""",
                (summary, start_id, end_id, _now(), session_id),
            )
            return self._decode_session(self._get_row(conn, session_id))

    @staticmethod
    def _check_integer(value: int, *, minimum: int) -> None:
        if type(value) is not int or value < minimum:
            raise ValueError(f"Expected an integer >= {minimum}")

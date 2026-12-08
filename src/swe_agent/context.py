"""准备本轮共用的内容，并在每次请求前接上最新的会话历史。"""

import json
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from pathlib import Path
from stat import S_ISREG
from typing import Any

from swe_agent.config import AppPaths, SessionConfig
from swe_agent.model_client import request_model
from swe_agent.prompt_new import SUMMARY_PROMPT, SYSTEM_PROMPT
from swe_agent.sandbox import CONTAINER_WORKSPACE
from swe_agent.session import Session, StoredItem
from swe_agent.session_store import TOOL_PREVIEW_CHARS, SessionStore
from swe_agent.tools_new.paths import resolve_workspace_path
from swe_agent.tools_new.spec import ToolSpec


PROJECT_INSTRUCTION_LIMIT = 16_000
EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


class ContextLimitError(ValueError):
    """请求太长或摘要不可用，编排器应报告原因。"""


def _estimated_tokens(items: list, tools: list) -> int:
    # 对兼容端点做本地粗估：每三个 UTF-8 字节约一个 token。
    payload = json.dumps({"input": items, "tools": tools}, ensure_ascii=False, separators=(",", ":"))
    return (len(payload.encode("utf-8")) + 2) // 3


def _history_after(store: SessionStore, session_id: str, after_id: int) -> list[StoredItem]:
    records = []
    while page := store.load_items(session_id, after_id=after_id):
        records.extend(page)
        after_id = page[-1].item_id
    return records


def _whole_groups_before(records: list[StoredItem], stop: int) -> int:
    """取 stop 之前最近的完整边界，保留跨过边界的回复及其全部工具结果。"""
    cut = 0
    pending = set()
    for i in range(stop):
        row = records[i]
        if row.item.get("type") == "function_call":
            pending.add(row.item["call_id"])
        elif row.item.get("type") == "function_call_output":
            pending.discard(row.item["call_id"])
        end = i + 1
        same_reply = row.response_id and end < len(records) and row.response_id == records[end].response_id
        if not pending and not same_reply:
            cut = end
    return cut


def _summary_item(summary: str) -> dict[str, str]:
    return {"role": "assistant", "content": f"之前的对话摘要：\n{summary}"}


def command_environment(config: SessionConfig) -> str:
    """模型和审批提示共用本轮的命令执行环境说明。"""
    if config.sandbox_image is None:
        return "命令执行环境：宿主机"
    access = "只读" if config.sandbox_read_only else "可读写"
    network = "允许" if config.sandbox_network else "禁止"
    return (
        f"命令执行环境：Linux Docker 容器（{config.sandbox_image}）\n"
        f"工作目录挂载到 {CONTAINER_WORKSPACE}（{access}），{network}联网。"
    )


def _environment_description(root: Path, config: SessionConfig) -> str:
    text = f"工作目录：{root}\n{command_environment(config)}"
    if config.sandbox_image is not None:
        text += (
            "\nrun_command 使用 /bin/sh。git_status、git_diff 和 search_text 也在容器内执行。"
            "\n文件读写工具在宿主机上执行。调用工具时优先使用相对于工作目录的路径。"
            "\n任务暂停或命令超时后，容器内的临时文件会丢失。"
        )
    return text


def _project_instructions(root: Path) -> str | None:
    path, _ = resolve_workspace_path(root, "AGENTS.md")
    try:
        if not S_ISREG(path.stat().st_mode):
            raise ValueError(f"项目指令需要是普通文件：{path}")
        with path.open(encoding="utf-8-sig") as stream:
            text = stream.read(PROJECT_INSTRUCTION_LIMIT + 1)
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"无法读取项目指令：{path}") from exc
    if len(text) > PROJECT_INSTRUCTION_LIMIT:
        text = text[:PROJECT_INSTRUCTION_LIMIT] + "\n[项目指令过长，后文已截断]"
    return f"项目指令（{path}）\n{text}"


def _system_prompt(prompt_file: Path | None) -> str:
    if prompt_file is None:
        return SYSTEM_PROMPT
    try:
        if not S_ISREG(prompt_file.stat().st_mode):
            raise ValueError(f"系统提示词需要是普通文件：{prompt_file}")
        prompt = prompt_file.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"无法读取系统提示词：{prompt_file}") from exc
    if not prompt.strip():
        raise ValueError(f"系统提示词文件为空：{prompt_file}")
    return prompt


class TurnContext:
    """每个 turn 创建一次。审批后重新启动时，从数据库恢复摘要和历史。"""

    def __init__(
        self, session: Session, config: SessionConfig, paths: AppPaths,
        tools: Mapping[str, ToolSpec], store: SessionStore, turn_start_id: int,
        *, on_event: EventCallback | None = None,
    ) -> None:
        self.session_id = session.session_id
        self.config = config
        self.paths = paths
        self.store = store
        self.on_event = on_event
        self.prefix = [
            {"role": "system", "content": _system_prompt(config.system_prompt_path(paths))},
            {"role": "developer", "content": _environment_description(session.workspace_root, config)},
        ]
        if config.load_project_instructions:
            instructions = _project_instructions(session.workspace_root)
            if instructions:
                self.prefix.append({"role": "user", "content": instructions})
        self.tool_schemas = [deepcopy(tools[name].schema) for name in sorted(tools)]

        # 调用方持有的会话快照可能早于上一次摘要。
        current = store.get_session(self.session_id)
        self.summary = current.summary
        self.history = _history_after(store, self.session_id, current.summary_end_id or 0)
        for index, record in enumerate(self.history):
            if record.item_id == turn_start_id and record.item.get("role") == "user":
                self.turn_start = index
                break
        else:
            raise ValueError("本轮起点必须是当前会话中尚未总结的用户消息")
        self.summary_start_id = current.summary_start_id or self.history[0].item_id

    @property
    def last_item_id(self) -> int:
        return self.history[-1].item_id

    def _read_new_items(self) -> None:
        new_items = _history_after(self.store, self.session_id, self.last_item_id)
        self.history.extend(new_items)

    async def build_request(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """接上新消息，按本轮预算准备 input 和 tools。"""
        self._read_new_items()
        budget = self.config.context_token_limit * 9 // 10
        header = self.prefix + ([_summary_item(self.summary)] if self.summary else [])
        items = header + [record.item for record in self.history]
        if _estimated_tokens(items, self.tool_schemas) <= budget:
            return deepcopy(items), deepcopy(self.tool_schemas)

        recent = max(0, len(self.history) - self.config.keep_recent_messages)
        preview_end = _whole_groups_before(self.history, recent)
        self._shorten_tool_outputs(preview_end)
        items = header + [record.item for record in self.history]
        if _estimated_tokens(items, self.tool_schemas) > budget:
            items = await self._summarize_old_history(preview_end, budget)
        return deepcopy(items), deepcopy(self.tool_schemas)

    def _shorten_tool_outputs(self, preview_end: int) -> None:
        for record in self.history[:preview_end]:
            item = record.item
            if record.output_is_preview or item.get("type") != "function_call_output":
                continue
            if len(item["output"]) > TOOL_PREVIEW_CHARS:
                preview = item["output"][:TOOL_PREVIEW_CHARS]
                record.item = {**item, "output": f"{preview}\n[原文见记录 {record.item_id}]"}
                record.output_is_preview = True

    async def _summarize_old_history(self, preview_end: int, budget: int) -> list[dict[str, Any]]:
        cut = _whole_groups_before(self.history, min(self.turn_start, preview_end))
        required = self.prefix + [record.item for record in self.history[cut:]]
        if not cut or _estimated_tokens(required, self.tool_schemas) > budget:
            raise ContextLimitError("本轮任务、近期历史或固定指令和工具已占满预算，无法通过总结旧历史腾出空间")

        summary = await self._request_summary(self.history[:cut], budget)
        # 等待摘要时可能收到新的用户补充。确认最终请求放得下，再保存摘要。
        self._read_new_items()
        items = self.prefix + [_summary_item(summary)] + [record.item for record in self.history[cut:]]
        if _estimated_tokens(items, self.tool_schemas) > budget:
            raise ContextLimitError("加入新摘要后，请求仍然超过本轮预算")
        self.store.save_summary(self.session_id, summary, self.summary_start_id, self.history[cut - 1].item_id)
        self.summary = summary
        del self.history[:cut]
        self.turn_start -= cut
        return items

    async def _request_summary(self, records: list[StoredItem], budget: int) -> str:
        # 摘要模型只读历史资料，不需要解读主模型的不透明推理项。
        history = [record.item for record in records if record.item.get("type") != "reasoning"]
        material = {"已有摘要": self.summary, "旧历史": history}
        summary_input = [
            {"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": json.dumps(material, ensure_ascii=False, separators=(",", ":"))},
        ]
        if _estimated_tokens(summary_input, []) > budget:
            raise ContextLimitError("一次摘要请求放不下已有摘要和选中的旧历史")
        if self.on_event is not None:
            await self.on_event({
                "type": "summary_started", "session_id": self.session_id, "model": self.config.compress_model,
            })
        reply = await request_model(self.config, self.paths, summary_input, summary=True)
        if reply.usage and reply.usage.get("total_tokens"):
            self.store.add_token_usage(self.session_id, reply.usage["total_tokens"])
        if reply.status != "completed":
            reason = reply.incomplete_reason or (reply.error or {}).get("message") or reply.status
            raise ContextLimitError(f"摘要未完成：{reason}")
        summary = "\n".join(
            part["text"] for item in reply.output if item.get("type") == "message"
            for part in item["content"] if part.get("type") == "output_text"
        ).strip()
        if not summary:
            raise ContextLimitError("摘要模型没有返回摘要正文")
        return summary

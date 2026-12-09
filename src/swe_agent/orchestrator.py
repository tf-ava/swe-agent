"""推进一轮对话，将模型回复和工具结果按顺序写入会话历史。"""

import asyncio
import json
import logging
from collections import deque
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any

from swe_agent.config import AppPaths, ReasoningEffort, SessionConfig, build_turn_config
from swe_agent.context import EventCallback, TurnContext, command_environment
from swe_agent.mcp_client import open_mcp_tools, pending_tools_hash
from swe_agent.model_client import request_model
from swe_agent.sandbox import DockerSandbox
from swe_agent.session import PendingTurn, Session, SessionStatus
from swe_agent.session_store import SessionStore, SessionStoreError
from swe_agent.skills import build_skill_tool
from swe_agent.subagent import DelegateTool
from swe_agent.tools_new.catalog import select_builtin_tools
from swe_agent.tools_new.execution import format_tool_output
from swe_agent.tools_new.process import run_process
from swe_agent.tools_new.spec import ToolEnvironment, ToolSpec


_RISK = {"none": 0, "low": 1, "medium": 2, "high": 3}
ToolCall = tuple[int, dict[str, Any]]


@dataclass(slots=True)
class TurnResult:
    status: SessionStatus
    message: str
    pending_call: dict[str, str] | None = None


def _waiting(call: dict[str, Any], config: SessionConfig) -> TurnResult:
    pending = {key: call[key] for key in ("call_id", "name", "arguments")}
    if call["name"] == "run_command":
        pending["environment"] = command_environment(config)
    return TurnResult(SessionStatus.WAITING_APPROVAL, "等待审批", pending)


def get_pending_approval(store: SessionStore, session: Session) -> TurnResult | None:
    """根据会话中保存的审批进度，取出当前需要展示的调用。"""
    if session.pending_turn is None:
        return None
    calls = store.load_remaining_calls(session.session_id, session.pending_turn.pending_call_item_id)
    return _waiting(calls[0].item, session.pending_turn.config)


def cancel_pending_turn(paths: AppPaths, session_id: str, call_id: str) -> None:
    """取消等待审批的任务，跳过当前调用和同批剩余调用。"""
    store = SessionStore(paths)
    pending = store.get_session(session_id).pending_turn
    if pending is None:
        raise SessionStoreError("当前会话没有待批调用")
    calls = store.load_remaining_calls(session_id, pending.pending_call_item_id)
    if calls[0].item["call_id"] != call_id:
        raise SessionStoreError("调用 ID 与当前待批调用不符")
    outputs = [
        format_tool_output(call.item["call_id"], {"success": False, "error": "任务已取消，已跳过调用"})
        for call in calls
    ]
    store.cancel_pending_turn(session_id, pending.pending_call_item_id, outputs)


def append_followup(paths: AppPaths, session_id: str, text: str) -> bool:
    """向当前任务追加补充。返回 False 时，调用方可以开始新一轮。"""
    return SessionStore(paths).append_followup(session_id, text)


async def run_turn(
    paths: AppPaths,
    session_id: str,
    question: str,
    *,
    model: str | None = None,
    reasoning_effort: ReasoningEffort | None = None,
    on_event: EventCallback | None = None,
) -> TurnResult:
    """开始新任务。会话正在等待审批时，只返回待批操作。"""
    store = SessionStore(paths)
    session = store.get_session(session_id)
    waiting = get_pending_approval(store, session)
    if waiting is not None:
        return waiting

    config = build_turn_config(session.config, model=model, reasoning_effort=reasoning_effort)
    turn_start_id = store.start_turn(session_id, question)
    return await _run_loop(paths, store, session, config, turn_start_id, on_event=on_event)


async def resume_turn(
    paths: AppPaths, session_id: str, call_id: str, *, approved: bool, on_event: EventCallback | None = None,
) -> TurnResult:
    """审批决定只适用于当前调用，后续调用仍按原配置判断。"""
    if not isinstance(approved, bool):
        raise ValueError("请明确批准或拒绝当前调用")
    store = SessionStore(paths)
    session = store.get_session(session_id)
    pending = store.resume_turn(session_id, call_id)
    return await _run_loop(
        paths, store, session, pending.config, pending.turn_start_id,
        pending=pending, approved=approved, on_event=on_event,
    )


async def _run_loop(
    paths: AppPaths, store: SessionStore, session: Session, config: SessionConfig, turn_start_id: int,
    *, pending: PendingTurn | None = None, approved: bool | None = None,
    on_event: EventCallback | None = None,
) -> TurnResult:
    session_id = session.session_id
    # 结果写入历史后就移除对应调用。取消时只需处理还没有结果的调用。
    calls: deque[ToolCall] = deque()
    steps = pending.steps if pending else 0
    resources = AsyncExitStack()
    try:
        # 先恢复调用队列。即使准备工具失败，也能为每个未完成的调用记录结果。
        if pending is not None:
            remaining = store.load_remaining_calls(session_id, pending.pending_call_item_id)
            calls.extend((record.item_id, record.item) for record in remaining)
            if approved is False:
                _fail_current(store, session_id, calls, "用户已拒绝")
                _skip_remaining(store, session_id, calls, "同批调用被拒绝")

        runner = run_process
        if config.sandbox_image is not None:
            sandbox = DockerSandbox(
                session.workspace_root, config.sandbox_image,
                read_only=config.sandbox_read_only, network=config.sandbox_network,
            )
            resources.push_async_callback(sandbox.close)
            runner = sandbox.run_process
        environment = ToolEnvironment(session.workspace_root, runner)
        tools = select_builtin_tools(config.enabled_builtin_tools)
        skill_tool = build_skill_tool(config.skill_dir_path(paths))
        if skill_tool is not None:
            tools[skill_tool.schema["name"]] = skill_tool

        delegate = None
        if config.max_subagents > 0 and config.auto_approve_level != "none" and session.parent_session_id is None:
            async def run_child(child_id: str, task: str) -> TurnResult:
                if on_event is not None:
                    await on_event({"type": "subagent_started", "session_id": child_id, "task": task})
                return await run_turn(paths, child_id, task, on_event=on_event)

            delegate = DelegateTool(
                store, session_id, config, run_child,
                created=pending.subagents_created if pending else 0,
            )
            tools["delegate_task"] = delegate.spec()

        mcp_tools, servers_hash = await resources.enter_async_context(open_mcp_tools(
            paths, config.mcp, expected_servers_hash=pending.mcp_servers_hash if pending else None,
        ))
        tools.update(mcp_tools)
        approved_id = None
        if pending is not None and approved:
            # 同批后续调用也可能使用 MCP，执行第一项之前一起核对。
            current_hash = pending_tools_hash(mcp_tools, (call["name"] for _, call in calls))
            if current_hash != pending.mcp_tools_hash:
                raise ValueError("等待审批期间，尚未执行的 MCP 工具发生变化")
            approved_id = pending.pending_call_item_id
        context = None
        while True:
            # 恢复时先处理上一批调用，即使本轮已经用完模型请求次数。
            if calls:
                await _process_calls(
                    store, session_id, environment, tools, config, calls, approved_id, on_event,
                )
                if calls:
                    item_id, call = calls[0]
                    tools_hash = pending_tools_hash(mcp_tools, (item["name"] for _, item in calls))
                    store.pause_turn(session_id, PendingTurn(
                        config, turn_start_id, steps, item_id,
                        mcp_servers_hash=servers_hash, mcp_tools_hash=tools_hash,
                        subagents_created=delegate.created if delegate else 0,
                    ))
                    return _waiting(call, config)

            if steps >= config.max_steps:
                result = TurnResult(SessionStatus.FAILED, f"已达到本轮步数上限（{config.max_steps} 步）")
                break

            if context is None:
                context = TurnContext(session, config, paths, tools, store, turn_start_id, on_event=on_event)
            items, schemas = await context.build_request()
            last_request_item_id = context.last_item_id
            if on_event is not None:
                await on_event({"type": "model_started", "session_id": session_id, "model": config.model})
            reply = await request_model(config, paths, items, tools=schemas)
            steps += 1
            if reply.usage and reply.usage.get("total_tokens"):
                store.add_token_usage(session_id, reply.usage["total_tokens"])
            ids = store.append_response(session_id, reply.output) if reply.output else []
            calls.extend((i, item) for i, item in zip(ids, reply.output) if item["type"] == "function_call")

            if reply.status != "completed":
                reason = reply.incomplete_reason or (reply.error or {}).get("message") or reply.status
                _skip_remaining(store, session_id, calls, "模型回复未完成")
                result = TurnResult(SessionStatus.FAILED, f"模型回复未完成：{reason}")
                break

            messages = (item for item in reply.output if item["type"] == "message")
            if not calls:
                answer = "\n".join(_message_text(item) for item in messages).strip()
                if not answer:
                    result = TurnResult(SessionStatus.FAILED, "模型没有返回回答或工具调用")
                    break
                if store.try_complete_turn(session_id, last_request_item_id):
                    return TurnResult(SessionStatus.COMPLETED, answer)
                continue
            if on_event is not None:
                for item in messages:
                    text = _message_text(item)
                    if text:
                        await on_event({"type": "assistant_message", "session_id": session_id, "text": text})
        store.finish_turn(session_id, result.status)
        return result
    except asyncio.CancelledError as exc:
        if exc.__cause__ is not None:
            logging.warning("取消任务时发生错误：%s", exc.__cause__)
        _skip_remaining(store, session_id, calls, "任务已取消")
        store.finish_turn(session_id, SessionStatus.CANCELLED)
        raise
    except Exception as exc:
        reason = str(exc) or type(exc).__name__
        _skip_remaining(store, session_id, calls, reason)
        store.finish_turn(session_id, SessionStatus.FAILED)
        return TurnResult(SessionStatus.FAILED, reason)
    finally:
        try:
            await resources.aclose()
        except Exception as exc:
            # 清理失败时保留任务结果和待批进度。
            logging.warning("关闭 MCP 服务或沙箱失败：%s", exc)


def _requires_approval(spec: ToolSpec, config: SessionConfig) -> bool:
    if config.auto_approve_level == "none":
        return True
    if spec.mcp_server is not None:
        return spec.mcp_tool not in config.mcp[spec.mcp_server].auto_approve
    return spec.risk_level is None or _RISK[spec.risk_level] > _RISK[config.auto_approve_level]


async def _process_calls(
    store: SessionStore, session_id: str, environment: ToolEnvironment,
    tools: dict[str, ToolSpec], config: SessionConfig,
    calls: deque[ToolCall], approved_id: int | None, on_event: EventCallback | None,
) -> None:
    """按顺序移除已处理的调用，遇到待批项时将它留在队首。"""
    while calls:
        item_id, call = calls[0]
        name = call["name"]
        call_id = call["call_id"]
        spec = tools.get(name)
        if spec is None:
            _fail_current(store, session_id, calls, f"本轮无法使用工具 {name}")
            continue
        if item_id != approved_id and _requires_approval(spec, config):
            return

        if on_event is not None:
            await on_event({
                "type": "tool_started", "session_id": session_id, "call_id": call_id,
                "name": name, "arguments": call["arguments"],
            })
        try:
            output = await spec.execute(environment, call_id, call["arguments"])
        except asyncio.CancelledError:
            _fail_current(store, session_id, calls, "工具执行被取消")
            raise
        except Exception as exc:
            output = format_tool_output(call_id, {"success": False, "error": str(exc) or type(exc).__name__})

        store.append_item(session_id, output)
        calls.popleft()
        if on_event is not None:
            await on_event({
                "type": "tool_finished", "session_id": session_id, "call_id": call_id,
                "result": json.loads(output["output"]),
            })
        # 文件工具可能全程同步执行。让其他协程有机会在下一次调用前取消任务。
        await asyncio.sleep(0)


def _fail_current(store: SessionStore, session_id: str, calls: deque[ToolCall], reason: str) -> None:
    _, call = calls[0]
    store.append_item(session_id, format_tool_output(call["call_id"], {"success": False, "error": reason}))
    calls.popleft()


def _skip_remaining(store: SessionStore, session_id: str, calls: deque[ToolCall], reason: str) -> None:
    while calls:
        _fail_current(store, session_id, calls, f"{reason}，已跳过调用")


def _message_text(item: dict[str, Any]) -> str:
    parts = []
    for part in item["content"]:
        if part["type"] == "output_text":
            parts.append(part["text"])
        elif part["type"] == "refusal":
            parts.append(part["refusal"])
    return "\n".join(parts).strip()

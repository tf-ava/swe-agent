"""在同一个终端接收输入、展示进度和控制当前任务。"""

import asyncio
from contextlib import suppress
from functools import partial
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.patch_stdout import patch_stdout

from swe_agent.cli_output import show_approval_details, show_progress
from swe_agent.config import AppPaths
from swe_agent.orchestrator import (
    TurnResult, append_followup, cancel_pending_turn, get_pending_approval, resume_turn, run_turn,
)
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore, SessionStoreError


async def _read_input(prompt: PromptSession) -> str | None:
    try:
        return (await prompt.prompt_async("> ")).strip()
    except KeyboardInterrupt:
        return None
    except EOFError:
        return "/exit"


def _show_result(workspace: Path, result: TurnResult) -> str | None:
    """展示结果。如需审批，记住展示给用户的调用 ID。"""
    if result.pending_call is not None:
        show_approval_details(workspace, result.pending_call)
        print("输入 /approve 批准、/reject 拒绝或 /stop 停止任务。")
        return result.pending_call["call_id"]
    print(result.message)
    return None


async def _cancel(task: asyncio.Task) -> None:
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


async def run_chat(paths: AppPaths, session_id: str) -> None:
    store = SessionStore(paths)
    session = store.get_session(session_id)
    if session.status == SessionStatus.RUNNING:
        raise SessionStoreError("当前会话已有正在运行的任务")

    print(f"会话：{session_id}\n工作目录：{session.workspace_root}")
    print("直接输入问题或补充要求。命令：/approve、/reject、/stop、/exit")
    waiting = get_pending_approval(store, session)
    pending_id = _show_result(session.workspace_root, waiting) if waiting else None

    prompt = PromptSession()
    progress = partial(show_progress, session_id)
    reading = None
    turn = None
    with patch_stdout():
        try:
            while True:
                if reading is None:
                    reading = asyncio.create_task(_read_input(prompt))
                tasks = [reading, turn] if turn is not None else [reading]
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)

                # 会话可能已暂停或结束，任务还在清理容器。先展示结果，再处理新输入。
                if turn is not None and (turn.done() or store.get_session(session_id).status != SessionStatus.RUNNING):
                    result = await turn
                    turn = None
                    pending_id = _show_result(session.workspace_root, result)
                if not reading.done():
                    continue
                text = reading.result()
                reading = None
                if text is None:
                    text = "/stop" if turn is not None else "/exit"
                if not text:
                    continue
                if text == "/exit":
                    break
                if text == "/stop":
                    if turn is not None:
                        await _cancel(turn)
                        turn = None
                    elif pending_id is not None:
                        cancel_pending_turn(paths, session_id, pending_id)
                        pending_id = None
                    else:
                        print("当前没有需要停止的任务。")
                        continue
                    print("任务已取消。")
                elif text in ("/approve", "/reject"):
                    if pending_id is None:
                        print("当前没有待批调用。")
                        continue
                    turn = asyncio.create_task(resume_turn(
                        paths, session_id, pending_id, approved=text == "/approve", on_event=progress,
                    ))
                    pending_id = None
                elif text.startswith("/"):
                    print(f"未知命令：{text}")
                elif (turn is not None or pending_id is not None) and append_followup(paths, session_id, text):
                    print("已记录补充。")
                else:
                    pending_id = None
                    turn = asyncio.create_task(run_turn(paths, session_id, text, on_event=progress))
        finally:
            if reading is not None:
                await _cancel(reading)
            if turn is not None:
                await _cancel(turn)

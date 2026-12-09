"""ask 和 chat 共用的终端展示。"""

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import typer


def parse_json(value: str) -> Any:
    """模型可能返回不完整的参数，仍需向用户展示原文。"""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _brief(value: str) -> str:
    line = " ".join(value.split())
    return line if len(line) <= 160 else line[:159] + "…"


async def show_progress(main_session_id: str, event: dict[str, Any]) -> None:
    kind = event["type"]
    if kind == "subagent_started":
        line = _brief(event["task"])
    elif kind == "model_started":
        line = f"正在请求模型：{event['model']}"
    elif kind == "summary_started":
        line = f"正在生成历史摘要：{event['model']}"
    elif kind == "assistant_message":
        line = event["text"]
    elif kind == "tool_started":
        line = f"正在执行 {event['name']}（{event['call_id']}）"
        args = parse_json(event["arguments"])
        if isinstance(args, dict):
            detail = args.get("path") or args.get("command") or args.get("query")
            if detail:
                line += " " + _brief(str(detail))
    elif kind == "tool_finished":
        result = event["result"]
        line = f"{event['call_id']} 执行成功"
        if not result.get("success"):
            reason = result.get("error") or result.get("stderr") or f"退出码 {result.get('exit_code')}"
            line = f"{event['call_id']} 执行失败：" + _brief(reason)
    else:
        return
    if event["session_id"] != main_session_id:
        line = textwrap.indent(line, f"[子 Agent {event['session_id'][:8]}] ")
    typer.echo(line, file=sys.stderr)


def show_approval_details(workspace: Path, call: dict[str, str]) -> None:
    typer.echo(f"等待审批：{call['name']}\n工作目录：{workspace}", file=sys.stderr)
    if "environment" in call:
        typer.echo(call["environment"], file=sys.stderr)
    args = parse_json(call["arguments"])
    if (
        call["name"] == "write_file" and isinstance(args, dict) and args.keys() == {"path", "content"}
        and isinstance(args["content"], str) and args["content"].replace("\n", "").replace("\t", "").isprintable()
    ):
        typer.echo(f"目标文件：{json.dumps(args['path'], ensure_ascii=False)}", file=sys.stderr)
        typer.echo("写入以下完整内容（已有文件将被覆盖）：", file=sys.stderr)
        typer.echo(textwrap.indent(args["content"], "    ") if args["content"] else "    （空文件）", file=sys.stderr)
    else:
        typer.echo(json.dumps(args, ensure_ascii=False, indent=2), file=sys.stderr)

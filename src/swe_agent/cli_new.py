"""新版本命令入口；仅处理命令参数、功能调用和终端输出。"""

import asyncio
import json
import os
import re
import shlex
from functools import partial
from pathlib import Path
from typing import Annotated, NoReturn

import typer
from pydantic import ValidationError

from swe_agent.bootstrap import initialize_app
from swe_agent.cli_output import parse_json, show_approval_details, show_progress
from swe_agent.config import ConfigError, load_app_config, resolve_app_paths
from swe_agent.session import SessionStatus, StoredItem
from swe_agent.session_store import SessionStore, SessionStoreError


app = typer.Typer(
    name="swe-agent",
    help="SWE Agent 命令行工具（重构中）。",
    no_args_is_help=True,
)
session_app = typer.Typer(help="创建、配置、查询和删除会话。", no_args_is_help=True)
app.add_typer(session_app, name="session")


@app.callback()
def root() -> None:
    """管理会话并在会话的工作目录中执行任务。"""


@app.command()
def init() -> None:
    """初始化数据目录、配置文件、密钥占位文件和数据库。"""
    try:
        paths = resolve_app_paths()
        initialize_app(paths)
    except (ConfigError, SessionStoreError, OSError) as exc:
        typer.echo(f"初始化失败：{exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("初始化完成，已有配置和会话数据已保留。")
    typer.echo(f"数据目录：{paths.data_dir}")
    typer.echo(f"配置文件：{paths.config_file}")
    typer.echo(f"密钥文件：{paths.env_file}")
    typer.echo(f"数据库：{paths.database_file}")
    typer.echo("请编辑 config.toml 中的模型和服务地址，并在 .env 中填写密钥。")
    typer.echo("使用 session create 创建会话，再用 ask 或 chat 指定会话并提问。")


def _quote_arg(value: str) -> str:
    """生成可复制的审批命令。Windows 使用 PowerShell 的单引号规则。"""
    if os.name != "nt":
        return shlex.quote(value)
    if re.fullmatch(r"[\w./-]+", value):
        return value
    # PowerShell 也将弯单引号识别为引号。
    return "'" + re.sub(r"['\u2018-\u201b]", r"\g<0>\g<0>", value) + "'"


def _show_approval(session_id: str, workspace: Path, call: dict[str, str]) -> None:
    show_approval_details(workspace, call)
    command = f"swe-agent ask --session {_quote_arg(session_id)}"
    call_id = _quote_arg(call["call_id"])
    typer.echo(f"\n批准：\n{command} --approve {call_id}\n拒绝：\n{command} --reject {call_id}", err=True)


@app.command()
def ask(
    session_id: Annotated[str, typer.Option("--session", help="已有会话的 ID。")],
    question: Annotated[str | None, typer.Argument(help="提交给模型的问题或任务。")] = None,
    approve: Annotated[str | None, typer.Option(help="批准指定的工具调用，传入调用 ID。")] = None,
    reject: Annotated[str | None, typer.Option(help="拒绝指定的工具调用，传入调用 ID。")] = None,
    model: Annotated[str | None, typer.Option(help="仅本轮使用的模型。")] = None,
    reasoning_effort: Annotated[str | None, typer.Option(help="仅本轮使用的推理强度。")] = None,
) -> None:
    """提交任务或处理待批调用。最终回答写入标准输出，进度写入标准错误。等待审批时退出码为 3。"""
    if sum(value is not None for value in (question, approve, reject)) != 1:
        raise typer.BadParameter("请在提问、--approve 和 --reject 中选择一项")
    if question is None and (model is not None or reasoning_effort is not None):
        raise typer.BadParameter("恢复任务时沿用原配置，不能指定 --model 或 --reasoning-effort")
    if any(value is not None and not value.strip() for value in (question, approve, reject)):
        raise typer.BadParameter("问题和调用 ID 不能为空")

    from swe_agent.orchestrator import resume_turn, run_turn

    try:
        paths = resolve_app_paths()
        progress = partial(show_progress, session_id)
        if question is not None:
            result = asyncio.run(run_turn(
                paths, session_id, question, model=model, reasoning_effort=reasoning_effort, on_event=progress,
            ))
        else:
            call_id = approve if approve is not None else reject
            result = asyncio.run(resume_turn(
                paths, session_id, call_id, approved=approve is not None, on_event=progress,
            ))
        if result.pending_call is not None:
            workspace = SessionStore(paths).get_session(session_id).workspace_root
            _show_approval(session_id, workspace, result.pending_call)
            raise typer.Exit(code=3)
        if result.status != SessionStatus.COMPLETED:
            typer.echo(result.message, err=True)
            raise typer.Exit(code=1)
        typer.echo(result.message)
    except KeyboardInterrupt:
        typer.echo("任务已中断。", err=True)
        raise typer.Exit(code=130) from None
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)


@app.command()
def chat(
    session_id: Annotated[str, typer.Option("--session", help="已有会话的 ID。")],
) -> None:
    """在指定会话中连续对话，运行期间可以补充要求、审批或停止任务。"""
    from swe_agent.chat import run_chat

    try:
        asyncio.run(run_chat(resolve_app_paths(), session_id))
    except KeyboardInterrupt:
        raise typer.Exit(code=130) from None
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)


def _exit_session_error(exc: Exception) -> NoReturn:
    """统一展示会话操作错误；配置校验失败时只输出字段和原因。"""
    if isinstance(exc, ValidationError):
        message = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
    else:
        message = str(exc)
    typer.echo(f"会话操作失败：{message}", err=True)
    raise typer.Exit(code=1) from exc


@session_app.command("create")
def session_create(
    session_id: Annotated[str, typer.Argument(help="新会话的唯一 ID。")],
    path: Annotated[Path | None, typer.Option("--path", "-p", help="工作目录，默认当前目录。")] = None,
) -> None:
    """使用全局默认配置创建空会话，不请求模型。"""
    try:
        paths = resolve_app_paths()
        store = SessionStore(paths)
        defaults = load_app_config(paths).session_defaults
        session = store.create_session(session_id, path if path is not None else Path.cwd(), defaults)
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)
    typer.echo(f"已创建会话：{session.session_id}")
    typer.echo(f"工作目录：{session.workspace_root}")


@session_app.command("delete")
def session_delete(
    session_id: Annotated[str, typer.Argument(help="要删除的会话 ID。")],
) -> None:
    """删除会话、子会话及全部对话历史。工作目录中的文件不受影响。"""
    try:
        store = SessionStore(resolve_app_paths())
        targets = store.deletion_targets(session_id)
        children = f"及其 {len(targets) - 1} 个子会话" if len(targets) > 1 else ""
        typer.echo(f"将删除会话 {session_id}{children}，包括全部对话历史和待批进度。")
        if not typer.confirm("此操作不可撤销。是否继续？", default=False):
            typer.echo("已取消删除。")
            return
        store.delete_session(session_id, confirmed=targets)
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)
    typer.echo(f"已删除会话 {session_id}{children}。")


@session_app.command("config")
def session_config(
    session_id: Annotated[str, typer.Argument(help="已有会话的 ID。")],
    model: Annotated[str | None, typer.Option(help="主模型标识。")] = None,
    base_url: Annotated[str | None, typer.Option(help="模型服务的 HTTP(S) 地址。")] = None,
    api_key_env: Annotated[str | None, typer.Option(help="密钥环境变量的名称，不是密钥值。")] = None,
    compress_model: Annotated[str | None, typer.Option(help="上下文压缩模型标识。")] = None,
    context_token_limit: Annotated[int | None, typer.Option(min=1, help="上下文压缩阈值。")] = None,
    keep_recent_messages: Annotated[int | None, typer.Option(min=1, help="压缩时保留的近期消息数。")] = None,
    max_steps: Annotated[int | None, typer.Option(min=1, help="单次运行最大步数。")] = None,
    max_subagents: Annotated[int | None, typer.Option(min=0, help="每轮最多创建的子 Agent 数量，0 表示关闭。")] = None,
    auto_approve_level: Annotated[str | None, typer.Option(
        help="自动执行的最高风险等级（none、low、medium、high）。high 允许命令免审批执行。",
    )] = None,
    reasoning_effort: Annotated[str | None, typer.Option(help="主模型推理强度，default 恢复模型默认值。")] = None,
    system_prompt_file: Annotated[str | None, typer.Option(help="系统提示词文件路径。")] = None,
    builtin_prompt: Annotated[bool, typer.Option("--builtin-prompt", help="恢复内置系统提示词。")] = False,
    skill_dir: Annotated[str | None, typer.Option(help="技能目录，相对路径从 config.toml 所在目录算起。")] = None,
    no_skills: Annotated[bool, typer.Option("--no-skills", help="关闭技能。")] = False,
    sandbox_image: Annotated[str | None, typer.Option(help="使用指定的本地 Linux 镜像启用命令沙箱。")] = None,
    sandbox_read_only: Annotated[bool | None, typer.Option(
        "--sandbox-read-only/--sandbox-writable", help="容器内的工作目录是否只读。",
    )] = None,
    sandbox_network: Annotated[bool | None, typer.Option(
        "--sandbox-network/--no-sandbox-network", help="是否允许容器联网。",
    )] = None,
    no_sandbox: Annotated[bool, typer.Option("--no-sandbox", help="改在宿主机执行命令，重置挂载和网络权限。")] = False,
    load_project_instructions: Annotated[bool | None, typer.Option(
        "--project-instructions/--no-project-instructions", help="是否读取工作目录中的 AGENTS.md。",
    )] = None,
    builtin_tools: Annotated[str | None, typer.Option(help="逗号分隔的内置工具名，none 清空列表。")] = None,
    mcp: Annotated[str | None, typer.Option(help="启用或重新设置一个 MCP 服务，替换该服务的工具和审批设置。")] = None,
    mcp_tools: Annotated[str | None, typer.Option(help="与 --mcp 同用，逗号分隔的原始工具名。省略时启用全部工具。")] = None,
    mcp_auto_approve: Annotated[str | None, typer.Option(help="与 --mcp 同用，逗号分隔的免审批工具名。省略时全部需要审批。")] = None,
    disable_mcp: Annotated[str | None, typer.Option(help="关闭指定的 MCP 服务。")] = None,
) -> None:
    """修改明确指定的配置项；全部校验通过后才保存。"""
    options = {
        "model": model,
        "base_url": base_url,
        "api_key_env": api_key_env,
        "compress_model": compress_model,
        "context_token_limit": context_token_limit,
        "keep_recent_messages": keep_recent_messages,
        "max_steps": max_steps,
        "max_subagents": max_subagents,
        "auto_approve_level": auto_approve_level,
        "system_prompt_file": system_prompt_file,
        "skill_dir": skill_dir,
        "sandbox_image": sandbox_image,
        "sandbox_read_only": sandbox_read_only,
        "sandbox_network": sandbox_network,
        "reasoning_effort": reasoning_effort,
        "load_project_instructions": load_project_instructions,
    }
    # 只排除未传入的参数，让空字符串等无效输入正常进入配置校验。
    overrides = {name: value for name, value in options.items() if value is not None}
    if builtin_prompt:
        if system_prompt_file is not None:
            raise typer.BadParameter("--builtin-prompt 与 --system-prompt-file 只能选一个")
        overrides["system_prompt_file"] = None
    if no_skills:
        if skill_dir is not None:
            raise typer.BadParameter("--no-skills 与 --skill-dir 只能选一个")
        overrides["skill_dir"] = None
    if no_sandbox:
        if any(value is not None for value in (sandbox_image, sandbox_read_only, sandbox_network)):
            raise typer.BadParameter("--no-sandbox 不能与其他沙箱选项同时使用")
        overrides.update(sandbox_image=None, sandbox_read_only=True, sandbox_network=False)
    if reasoning_effort == "default":
        overrides["reasoning_effort"] = None
    if builtin_tools is not None:
        overrides["enabled_builtin_tools"] = [] if builtin_tools == "none" else builtin_tools.split(",")
    if mcp is not None and disable_mcp is not None:
        raise typer.BadParameter("--mcp 与 --disable-mcp 只能选一个")
    if mcp is None and (mcp_tools is not None or mcp_auto_approve is not None):
        raise typer.BadParameter("--mcp-tools 和 --mcp-auto-approve 需要指定 --mcp")
    if mcp is not None:
        overrides["mcp"] = {mcp: {
            "tools": mcp_tools.split(",") if mcp_tools is not None else None,
            "auto_approve": mcp_auto_approve.split(",") if mcp_auto_approve is not None else [],
        }}
    if disable_mcp is not None:
        overrides["mcp"] = {disable_mcp: None}
    if not overrides:
        raise typer.BadParameter("请至少指定一个配置项；查看配置请使用 session show。")
    try:
        paths = resolve_app_paths()
        if mcp is not None:
            load_app_config(paths).mcp_server(mcp)
        store = SessionStore(paths)
        store.update_config(session_id, overrides)
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)
    typer.echo(f"已更新会话配置：{session_id}")
    typer.echo("修改项：" + ", ".join(overrides))


@session_app.command("show")
def session_show(
    session_id: Annotated[str, typer.Argument(help="已有会话的 ID。")],
) -> None:
    """展示会话属性、配置和子会话，不加载对话历史。"""
    try:
        store = SessionStore(resolve_app_paths())
        session = store.get_session(session_id)
        children = store.list_child_sessions(session_id)
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)
    data = {
        "session_id": session.session_id,
        "parent_session_id": session.parent_session_id,
        "child_session_count": len(children),
        "child_sessions": children,
        "workspace_root": str(session.workspace_root),
        "status": session.status.value,
        "created_at": session.created_at.astimezone().isoformat(),
        "updated_at": session.updated_at.astimezone().isoformat(),
        "token_usage": session.token_usage,
        "config": session.config.model_dump(),
    }
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


def _history_text(record: StoredItem) -> str:
    item = record.item
    kind = item.get("type", "message")
    if kind == "reasoning":
        return "推理记录（内容省略）"
    if kind == "function_call":
        args = json.dumps(parse_json(item["arguments"]), ensure_ascii=False, indent=2)
        return f"调用 {item['name']}（{item['call_id']}）\n{args}"
    if kind == "function_call_output":
        body = item["output"]
        if record.output_is_preview:
            body += "\n（仅显示开头，原文保存在会话历史中）"
        else:
            body = json.dumps(parse_json(body), ensure_ascii=False, indent=2)
        return f"工具结果（{item['call_id']}）\n{body}"
    role = "用户" if item["role"] == "user" else "助手"
    content = item["content"]
    if isinstance(content, list):
        content = "\n".join(part.get("text") or part.get("refusal", "") for part in content)
    return f"{role}\n{content}"


@session_app.command("history")
def session_history(
    session_id: Annotated[str, typer.Argument(help="已有会话的 ID。")],
) -> None:
    """按记录顺序展示会话历史。较长的工具结果只显示开头。"""
    try:
        store = SessionStore(resolve_app_paths())
        after_id = 0
        while page := store.load_items(session_id, after_id=after_id, preview=True):
            for record in page:
                typer.echo(f"[{record.item_id}] {_history_text(record)}\n")
            after_id = page[-1].item_id
        if not after_id:
            typer.echo("当前会话没有历史记录。")
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)


@session_app.command("list")
def session_list(
    limit: Annotated[int, typer.Option(min=1, help="最多显示的会话数量。")] = 20,
    offset: Annotated[int, typer.Option(min=0, help="跳过排序后的前多少条记录。")] = 0,
) -> None:
    """按最近更新时间倒序列出主会话。使用 session show 查看子会话。"""
    try:
        sessions = SessionStore(resolve_app_paths()).list_sessions(limit=limit, offset=offset)
    except (SessionStoreError, OSError, ValueError) as exc:
        _exit_session_error(exc)
    if not sessions:
        typer.echo("当前范围内没有会话。")
        return
    typer.echo("session_id\t状态\t工作目录\t最近更新时间")
    for session in sessions:
        updated_at = session.updated_at.astimezone().isoformat(timespec="seconds")
        typer.echo(f"{session.session_id}\t{session.status.value}\t{session.workspace_root}\t{updated_at}")


def main() -> None:
    """供安装后的 swe-agent 命令调用。"""
    app()


if __name__ == "__main__":
    main()

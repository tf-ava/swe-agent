"""连接本地 stdio 服务，将本轮启用的 MCP 工具加入工具目录。"""

import hashlib
import json
import re
from collections.abc import AsyncIterator, Iterable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

from swe_agent.config import AppPaths, MCPTools, load_app_config
from swe_agent.tools_new.execution import format_tool_output
from swe_agent.tools_new.spec import ToolEnvironment, ToolSpec


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pending_tools_hash(tools: dict[str, ToolSpec], names: Iterable[str]) -> str:
    """只核对尚未执行的 MCP 调用。模型看到的名称相同，原始工具名也可能不同。"""
    definitions = {}
    for name in names:
        spec = tools.get(name)
        if spec is not None and spec.mcp_server is not None:
            definitions[name] = (spec.mcp_server, spec.mcp_tool, spec.schema)
    return _digest(definitions) if definitions else ""


def _tool_spec(server: str, session: ClientSession, tool: types.Tool) -> ToolSpec:
    # 模型使用带服务名前缀的名称，调用 MCP 时仍使用原名。
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"mcp__{server}__{tool.name}")
    if len(name) > 64:
        raise ValueError(f"MCP 工具名超过 64 个字符：{name}")

    async def execute(_environment: ToolEnvironment, call_id: str, arguments: str) -> dict[str, str]:
        params = json.loads(arguments)
        if not isinstance(params, dict):
            raise ValueError("MCP 工具参数必须是 JSON 对象")
        reply = await session.call_tool(tool.name, params)
        return format_tool_output(call_id, _tool_result(reply))

    return ToolSpec(
        schema={
            "type": "function",
            "name": name,
            "description": tool.description or "",
            "parameters": tool.inputSchema,
            "strict": False,
        },
        execute=execute,
        effect=None,
        risk_level=None,
        mcp_server=server,
        mcp_tool=tool.name,
    )


def _tool_result(reply: types.CallToolResult) -> dict[str, Any]:
    parts = []
    for item in reply.content:
        if isinstance(item, types.TextContent):
            parts.append(item.text)
        else:
            parts.append(f"[暂不支持显示 MCP 返回的 {item.type} 内容]")
    text = "\n".join(parts)
    result: dict[str, Any] = {"success": not reply.isError}
    if reply.isError:
        result["error"] = text or "MCP 工具执行失败"
    elif parts:
        result["content"] = text
    # Filesystem 等服务会在两个字段里返回同一份文件全文。
    duplicate = "content" in result and reply.structuredContent == {"content": text}
    if reply.structuredContent is not None and not duplicate:
        result["data"] = reply.structuredContent
    return result


async def _list_tools(session: ClientSession) -> AsyncIterator[types.Tool]:
    page = await session.list_tools()
    while True:
        for tool in page.tools:
            yield tool
        if not page.nextCursor:
            return
        page = await session.list_tools(params=types.PaginatedRequestParams(cursor=page.nextCursor))


@asynccontextmanager
async def open_mcp_tools(
    paths: AppPaths, enabled: dict[str, MCPTools], *, expected_servers_hash: str | None = None,
) -> AsyncIterator[tuple[dict[str, ToolSpec], str]]:
    """返回工具和启动配置的摘要。恢复时先核对配置，再启动任何服务。"""
    if not enabled:
        yield {}, ""
        return

    app = load_app_config(paths)
    servers = {name: app.mcp_server(name) for name in enabled}
    servers_hash = _digest({name: server.model_dump() for name, server in servers.items()})
    if expected_servers_hash is not None and servers_hash != expected_servers_hash:
        raise ValueError("等待审批期间 MCP 服务启动配置发生变化")

    tools = {}
    connections = AsyncExitStack()
    try:
        for name, settings in enabled.items():
            server = servers[name]
            params = StdioServerParameters(command=server.command, args=list(server.args), cwd=paths.data_dir)
            streams = await connections.enter_async_context(stdio_client(params))
            session = await connections.enter_async_context(ClientSession(*streams))
            await session.initialize()

            missing = set(settings.tools or ()) | set(settings.auto_approve)
            async for tool in _list_tools(session):
                missing.discard(tool.name)
                if settings.tools is not None and tool.name not in settings.tools:
                    continue
                spec = _tool_spec(name, session, tool)
                key = spec.schema["name"]
                if key in tools:
                    raise ValueError(f"MCP 工具名重复：{key}")
                tools[key] = spec
            if missing:
                raise ValueError(f"MCP 服务 {name} 没有这些工具：{', '.join(sorted(missing))}")
        yield tools, servers_hash
    finally:
        await connections.aclose()

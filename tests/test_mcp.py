"""用本地 stdio 服务验证工具发现和调用，无需安装 Node.js。"""

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swe_agent.bootstrap import initialize_app
from swe_agent.config import AppPaths, MCPTools, load_app_config
from swe_agent.mcp_client import open_mcp_tools
from swe_agent.model_client import ModelReply
from swe_agent.orchestrator import resume_turn, run_turn
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore
from swe_agent.tools_new.process import run_process
from swe_agent.tools_new.spec import ToolEnvironment


SERVER = """
from pathlib import Path
from mcp.server.fastmcp import FastMCP

server = FastMCP("test", log_level="WARNING")

@server.tool()
def echo(text: str) -> str:
    return text

@server.tool()
def add(a: int, b: int) -> dict[str, int]:
    return {"sum": a + b}

server.run()
Path("closed").touch()
"""


class MCPTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.paths = AppPaths(root)
        self.environment = ToolEnvironment(root, run_process)
        (root / "server.py").write_text(SERVER, encoding="utf-8")
        template = Path(__file__).parents[1] / "src/swe_agent/config.example.toml"
        self.paths.config_file.write_text(
            template.read_text(encoding="utf-8")
            + f'\n[mcp_servers.demo]\ncommand = {json.dumps(sys.executable)}\nargs = ["server.py"]\n',
            encoding="utf-8",
        )

    async def test_discover_call_and_close(self):
        async with open_mcp_tools(self.paths, {"demo": MCPTools()}) as (tools, _):
            add = tools["mcp__demo__add"]
            self.assertEqual((add.mcp_server, add.mcp_tool), ("demo", "add"))
            self.assertIn("a", add.schema["parameters"]["properties"])
            self.assertFalse(add.schema["strict"])
            reply = await add.execute(self.environment, "call_1", '{"a": 2, "b": 3}')
            self.assertEqual(reply["call_id"], "call_1")
            self.assertEqual(json.loads(reply["output"])["data"], {"sum": 5})

            reply = await add.execute(self.environment, "call_2", "{}")
            error = json.loads(reply["output"])
            self.assertFalse(error["success"])
            self.assertTrue(error["error"])
        self.assertTrue((self.paths.data_dir / "closed").exists())

    async def test_filter_tools(self):
        async with open_mcp_tools(self.paths, {"demo": MCPTools(tools=("echo",))}) as (tools, _):
            self.assertEqual(list(tools), ["mcp__demo__echo"])

    async def test_missing_tool_closes_server(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            async with open_mcp_tools(self.paths, {"demo": MCPTools(tools=("missing",))}):
                self.fail("配置了不存在的工具")
        self.assertTrue((self.paths.data_dir / "closed").exists())

    async def test_disabled_does_not_read_config(self):
        self.paths.config_file.unlink()
        async with open_mcp_tools(self.paths, {}) as (tools, _):
            self.assertEqual(tools, {})

    def prepare_turn(self, *calls, level="high"):
        initialize_app(self.paths)
        self.store = SessionStore(self.paths)
        defaults = load_app_config(self.paths).session_defaults
        self.store.create_session("demo", self.paths.data_dir, defaults)
        self.store.update_config("demo", {
            "auto_approve_level": level, "mcp": {"demo": {"auto_approve": ["echo"]}},
        })
        batch = [
            {"type": "function_call", "call_id": name, "name": name, "arguments": json.dumps(args)}
            for name, args in calls
        ]
        answer = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "完成"}]}
        self.model = self.enterContext(patch("swe_agent.orchestrator.request_model"))
        self.model.side_effect = [
            ModelReply(batch, "completed", None, None, None),
            ModelReply([answer], "completed", None, None, None),
        ]

    async def test_turn_uses_same_tools_after_approval(self):
        self.prepare_turn(("mcp__demo__echo", {"text": "hello"}), ("mcp__demo__add", {"a": 1, "b": 2}))
        waiting = await run_turn(self.paths, "demo", "调用工具")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        self.assertEqual(waiting.pending_call["name"], "mcp__demo__add")
        self.assertTrue((self.paths.data_dir / "closed").exists())
        names = {tool["name"] for tool in self.model.await_args.kwargs["tools"]}
        self.assertTrue({"read_file", "mcp__demo__echo", "mcp__demo__add"} <= names)

        self.store.update_config("demo", {"mcp": {"demo": None}})
        result = await resume_turn(self.paths, "demo", "mcp__demo__add", approved=True)
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        outputs = self.model.await_args.args[2][-2:]
        self.assertEqual([item["call_id"] for item in outputs], ["mcp__demo__echo", "mcp__demo__add"])
        self.assertTrue(json.loads(outputs[0]["output"])["success"])
        self.assertEqual(json.loads(outputs[1]["output"])["data"], {"sum": 3})

    async def test_changed_command_is_rejected_before_start(self):
        self.prepare_turn(("mcp__demo__echo", {"text": "hello"}), level="none")
        waiting = await run_turn(self.paths, "demo", "调用工具")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        marker = self.paths.data_dir / "closed"
        marker.unlink()
        config = self.paths.config_file.read_text(encoding="utf-8")
        self.paths.config_file.write_text(config.replace('["server.py"]', '["-B", "server.py"]'), encoding="utf-8")
        result = await resume_turn(self.paths, "demo", "mcp__demo__echo", approved=True)
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("启动配置发生变化", result.message)
        self.assertFalse(marker.exists())
        self.model.assert_awaited_once()

    async def test_changed_later_tool_skips_whole_remaining_batch(self):
        self.prepare_turn(
            ("list_dir", {"path": None, "recursive": None}),
            ("write_file", {"path": "note.txt", "content": "内容"}),
            ("mcp__demo__echo", {"text": "hello"}), level="low",
        )
        waiting = await run_turn(self.paths, "demo", "修改文件")
        self.assertEqual(waiting.pending_call["name"], "write_file")
        server = self.paths.data_dir / "server.py"
        server.write_text(SERVER.replace("echo(text: str)", "echo(text: int)"), encoding="utf-8")
        result = await resume_turn(self.paths, "demo", "write_file", approved=True)
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("MCP 工具发生变化", result.message)
        self.assertFalse((self.paths.data_dir / "note.txt").exists())
        session = self.store.get_session("demo")
        self.assertEqual(session.status, SessionStatus.FAILED)
        self.assertIsNone(session.pending_turn)
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["list_dir", "write_file", "mcp__demo__echo"])
        self.assertTrue(json.loads(outputs[0]["output"])["success"])
        for item in outputs[1:]:
            self.assertIn(result.message + "，已跳过", json.loads(item["output"])["error"])
        self.model.assert_awaited_once()

    async def test_cancel_turn_closes_server(self):
        self.prepare_turn()
        started = asyncio.Event()

        async def wait_for_model(*args, **kwargs):
            started.set()
            await asyncio.Future()

        self.model.side_effect = wait_for_model
        task = asyncio.create_task(run_turn(self.paths, "demo", "等待取消"))
        await asyncio.wait_for(started.wait(), timeout=15)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.CANCELLED)
        self.assertTrue((self.paths.data_dir / "closed").exists())

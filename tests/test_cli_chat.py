"""模拟终端输入和模型回复，通过 chat 命令验证交互。"""

import asyncio
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import AsyncMock, patch

from typer.testing import CliRunner

from swe_agent.bootstrap import initialize_app
from swe_agent.cli_new import app
from swe_agent.config import AppPaths, load_app_config
from swe_agent.model_client import ModelReply
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore


def answer(text):
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}
    return ModelReply([item], "completed", None, None, None)


class ChatCommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = AppPaths(self.root / "data")
        initialize_app(self.paths)
        self.store = SessionStore(self.paths)
        self.store.create_session("demo", self.root, load_app_config(self.paths).session_defaults)
        self.model = self.enterContext(patch("swe_agent.orchestrator.request_model"))
        self.prompt = self.enterContext(patch("swe_agent.chat.PromptSession"))
        self.enterContext(patch("swe_agent.chat.patch_stdout", nullcontext))

    def chat(self, inputs):
        self.prompt.return_value.prompt_async = AsyncMock(side_effect=inputs)
        result = CliRunner().invoke(
            app, ["chat", "--session", "demo"], env={"SWE_AGENT_HOME": str(self.paths.data_dir)},
        )
        self.assertEqual(result.exit_code, 0, result.exception)
        return result.output

    def test_followup_and_next_turn(self):
        # 收到补充后再让第一次请求返回，等模型读到补充后开始下一轮。
        release = asyncio.Event()
        answered = asyncio.Event()

        async def respond(*args, **kwargs):
            if self.model.await_count == 1:
                await release.wait()
                return answer("Hello")
            if self.model.await_count == 2:
                answered.set()
                return answer("你好")
            return answer("再见")

        lines = iter(["问好", "请用中文", "道别", "/exit"])

        async def read(_):
            line = next(lines)
            if line == "道别":
                release.set()
                await asyncio.wait_for(answered.wait(), 3)
            return line

        self.model.side_effect = respond
        output = self.chat(read)
        self.assertIn({"role": "user", "content": "请用中文"}, self.model.await_args_list[1].args[2])
        self.assertIn("正在请求模型", output)
        self.assertIn("你好", output)
        self.assertIn("再见", output)

    def test_exit_preserves_approval_for_next_chat(self):
        call = {
            "type": "function_call", "call_id": "edit", "name": "write_file",
            "arguments": json.dumps({"path": "note.txt", "content": "新内容"}),
        }
        self.model.side_effect = [ModelReply([call], "completed", None, None, None), answer("已拒绝写入")]
        self.chat(["写文件", "/exit"])
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.WAITING_APPROVAL)

        output = self.chat(["/reject", "/exit"])
        self.assertIn("note.txt", output)
        self.assertIn("新内容", output)
        self.assertIn("已拒绝写入", output)
        self.assertFalse((self.root / "note.txt").exists())

    def test_approval_arriving_during_sandbox_cleanup(self):
        self.store.update_config("demo", {"sandbox_image": "dev:local"})
        call = {
            "type": "function_call", "call_id": "cmd", "name": "run_command",
            "arguments": json.dumps({"command": "pwd", "cwd": None, "timeout": None}),
        }
        self.model.side_effect = [ModelReply([call], "completed", None, None, None), answer("已拒绝")]
        closing = asyncio.Event()
        finished = asyncio.Event()

        async def close():
            if not closing.is_set():
                closing.set()
                await asyncio.sleep(0.05)
                raise RuntimeError("测试容器清理失败")
            finished.set()

        lines = iter(["运行命令", "/reject", "/exit"])

        async def read(_):
            line = next(lines)
            if line == "/reject":
                await asyncio.wait_for(closing.wait(), 3)
            elif line == "/exit":
                await asyncio.wait_for(finished.wait(), 3)
            return line

        with patch("swe_agent.orchestrator.DockerSandbox.close", side_effect=close), self.assertLogs() as logs:
            output = self.chat(read)
        self.assertIn("测试容器清理失败", logs.output[0])
        self.assertIn("dev:local", output)
        self.assertIn("已拒绝", output)
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.COMPLETED)

    def test_stop_then_start_another_turn(self):
        async def respond(*args, **kwargs):
            if self.model.await_count == 1:
                await asyncio.Future()
            return answer("新任务完成")

        self.model.side_effect = respond
        output = self.chat(["长任务", "/stop", "新任务", "/exit"])
        self.assertIn("任务已取消", output)
        self.assertIn("新任务完成", output)

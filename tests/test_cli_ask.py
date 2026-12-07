"""通过命令入口验证提问、审批和终端输出。模型回复使用模拟数据。"""

import asyncio
import json
import signal
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from swe_agent.bootstrap import initialize_app
from swe_agent.cli_new import app
from swe_agent.config import AppPaths, load_app_config
from swe_agent.model_client import ModelReply
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore


def reply(*items):
    return ModelReply(list(items), "completed", None, None, None)


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id, name, **args):
    return {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)}


class AskCommandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = AppPaths(self.root / "data")
        initialize_app(self.paths)
        self.store = SessionStore(self.paths)
        self.config = load_app_config(self.paths).session_defaults
        self.store.create_session("demo", self.root, self.config)
        self.model = self.enterContext(patch("swe_agent.orchestrator.request_model"))
        self.runner = CliRunner()

    def invoke(self, *args):
        return self.runner.invoke(
            app, ["ask", *args], env={"SWE_AGENT_HOME": str(self.paths.data_dir)}, terminal_width=200,
        )

    def test_answer_is_separate_from_progress_and_options_are_temporary(self):
        (self.root / "note.txt").write_text("文件原文", encoding="utf-8")
        self.model.side_effect = [
            reply(message("我先看看文件。"), call("r", "read_file", path="note.txt", start_line=None, end_line=None)),
            reply(message("最终回答")),
        ]
        result = self.invoke("读取文件", "--session", "demo", "--model", "temporary", "--reasoning-effort", "high")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(result.stdout, "最终回答\n")
        for text in ("temporary", "我先看看文件。", "read_file", "note.txt", "执行成功"):
            self.assertIn(text, result.stderr)
        self.assertNotIn("文件原文", result.stderr)
        self.assertNotIn("最终回答", result.stderr)
        self.assertEqual(self.model.await_args.args[0].reasoning_effort, "high")
        self.assertEqual(self.store.get_session("demo").config, self.config)

    def test_approve_then_reject_and_redisplay_pending_call(self):
        content = "第一行\n" + "内容" * 1200 + "\n最后一行"
        self.model.side_effect = [
            reply(call("c1", "write_file", path="a.txt", content=content),
                  call("c2", "write_file", path="b.txt", content="乙")),
            reply(message("只写入了第一个文件")),
        ]
        waiting = self.invoke("--session", "demo", "写两个文件")
        self.assertEqual(waiting.exit_code, 3, waiting.output)
        self.assertEqual(waiting.stdout, "")
        for text in ("write_file", str(self.root), "a.txt", "第一行", "最后一行",
                     "swe-agent ask --session demo --approve c1", "swe-agent ask --session demo --reject c1"):
            self.assertIn(text, waiting.stderr)
        again = self.invoke("--session", "demo", "新问题")
        self.assertEqual(again.exit_code, 3)
        self.assertIn("--approve c1", again.stderr)
        self.assertEqual(len(self.store.load_items("demo")), 3)
        self.assertEqual(self.invoke("--session", "demo", "--approve", "wrong").exit_code, 1)
        self.assertFalse((self.root / "a.txt").exists())

        second = self.invoke("--session", "demo", "--approve", "c1")
        self.assertEqual(second.exit_code, 3, second.output)
        self.assertIn("--reject c2", second.stderr)
        self.assertEqual((self.root / "a.txt").read_text(encoding="utf-8"), content)
        self.model.assert_awaited_once()

        done = self.invoke("--session", "demo", "--reject", "c2")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertEqual(done.stdout, "只写入了第一个文件\n")
        self.assertFalse((self.root / "b.txt").exists())
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.COMPLETED)

    def test_pending_command_shows_all_arguments_and_quotes_ids(self):
        self.store.create_session("my demo", self.root, self.config)
        self.model.return_value = reply(call("call 1", "run_command", command="echo hello", cwd="src", timeout=42))
        result = self.invoke("--session", "my demo", "运行命令")
        self.assertEqual(result.exit_code, 3, result.output)
        for text in ("echo hello", "src", "42", "swe-agent ask --session 'my demo' --approve 'call 1'"):
            self.assertIn(text, result.stderr)

    def test_invalid_arguments_do_not_start_a_turn(self):
        for args in (
            ("问题",), ("--session", "demo"),
            ("--session", "demo", " "), ("--session", "demo", "--approve", ""),
            ("--session", "demo", "问题", "--approve", "c1"),
            ("--session", "demo", "--approve", "c1", "--reject", "c1"),
            ("--session", "demo", "--reject", "c1", "--model", "other"),
            ("--session", "demo", "--approve", "c1", "--reasoning-effort", "low"),
        ):
            with self.subTest(args=args):
                result = self.invoke(*args)
                self.assertEqual(result.exit_code, 2, result.output)
        self.assertEqual(self.invoke("--session", "missing", "问题").exit_code, 1)
        self.assertEqual(self.invoke("--session", "demo", "问题", "--reasoning-effort", "bad").exit_code, 1)
        self.assertEqual(self.store.load_items("demo"), [])
        self.model.assert_not_awaited()

    def test_failed_turn_reports_reason_on_stderr(self):
        self.model.side_effect = RuntimeError("模型服务不可用")
        result = self.invoke("--session", "demo", "问题")
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.stdout, "")
        self.assertIn("模型服务不可用", result.stderr)

    def test_keyboard_interrupt_cancels_turn(self):
        async def interrupt(*args, **kwargs):
            signal.raise_signal(signal.SIGINT)
            await asyncio.sleep(0)

        self.model.side_effect = interrupt
        result = self.invoke("--session", "demo", "问题")
        self.assertEqual(result.exit_code, 130, result.output)
        self.assertIn("中断", result.stderr)
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.CANCELLED)

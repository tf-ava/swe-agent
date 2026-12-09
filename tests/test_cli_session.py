"""验证会话命令的用户可见行为；只使用临时目录和真实的临时数据库。"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from swe_agent.bootstrap import initialize_app
from swe_agent.cli_new import app
from swe_agent.config import AppPaths, load_app_config
from swe_agent.session_store import SessionStore


class SessionCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name).resolve()
        self.paths = AppPaths(self.root / "agent-data")
        self.workspace = self.root / "项目目录"
        self.workspace.mkdir()
        initialize_app(self.paths)
        self.store = SessionStore(self.paths)
        self.runner = CliRunner()

    def invoke(self, *arguments, paths=None, input_text=None):
        target = self.paths if paths is None else paths
        return self.runner.invoke(
            app, ["session", *arguments], input=input_text,
            env={"SWE_AGENT_HOME": str(target.data_dir)}, terminal_width=200,
        )

    def create(self, session_id="demo"):
        result = self.invoke("create", session_id, "--path", str(self.workspace))
        self.assertEqual(result.exit_code, 0, result.output)
        return self.store.get_session(session_id)

    def test_create_copies_defaults_and_leaves_history_empty(self):
        defaults = load_app_config(self.paths).session_defaults
        session = self.create()
        self.assertEqual(session.config, defaults)
        self.assertEqual(session.workspace_root, self.workspace)
        self.assertEqual(self.store.load_items("demo"), [])
        content = self.paths.config_file.read_text(encoding="utf-8").replace(
            "max_steps = 15", "max_steps = 30"
        )
        self.paths.config_file.write_text(content, encoding="utf-8")
        self.assertEqual(self.create("later").config.max_steps, 30)
        self.assertEqual(self.store.get_session("demo").config.max_steps, 15)

    def test_create_defaults_to_actual_current_directory(self):
        result = subprocess.run(
            [sys.executable, "-m", "swe_agent.cli_new", "session", "create", "demo"],
            cwd=self.workspace, env=dict(os.environ, SWE_AGENT_HOME=str(self.paths.data_dir)),
            capture_output=True, encoding="utf-8", errors="replace", timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.store.get_session("demo").workspace_root, self.workspace)

    def test_duplicate_id_and_invalid_workspace_do_not_create_or_replace(self):
        original = self.create()
        result = self.invoke("create", "demo", "--path", str(self.root))
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("already exists", result.output)
        result = self.invoke("create", "other", "--path", str(self.root / "missing"))
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.store.list_sessions(), [original])

    def test_delete_requires_confirmation_and_preserves_workspace(self):
        parent = self.create()
        self.store.create_session("child", self.workspace, parent.config, parent_session_id="demo")
        note = self.workspace / "note.txt"
        note.write_text("保留", encoding="utf-8")

        cancelled = self.invoke("delete", "demo", input_text="\n")
        self.assertIn("1 个子会话", cancelled.output)
        self.assertIn("已取消删除", cancelled.output)
        self.assertEqual(self.store.get_session("child").parent_session_id, "demo")

        deleted = self.invoke("delete", "demo", input_text="y\n")
        self.assertEqual(deleted.exit_code, 0, deleted.output)
        self.assertEqual(self.store.list_sessions(), [])
        self.assertEqual(note.read_text(encoding="utf-8"), "保留")

        original = self.create()
        self.store.append_item("demo", {"role": "user", "content": "保留消息"})
        history = self.store.load_items("demo")
        global_config = self.paths.config_file.read_bytes()
        result = self.invoke(
            "config", "demo", "--model", "provider/other", "--base-url", "https://new.example/v1",
            "--api-key-env", "CUSTOM_API_KEY", "--compress-model", "provider/summary",
            "--context-token-limit", "10000", "--keep-recent-messages", "6", "--max-steps", "3",
            "--max-subagents", "3", "--auto-approve-level", "medium",
            "--reasoning-effort", "high", "--system-prompt-file", "prompts/system.md",
            "--skill-dir", "skills",
            "--sandbox-image", "dev:local", "--sandbox-writable", "--sandbox-network",
            "--no-project-instructions", "--builtin-tools", "read_file,list_dir",
        )
        self.assertEqual(result.exit_code, 0, result.output)
        updated = self.store.get_session("demo")
        self.assertEqual(updated.config.model_dump(), {
            "model": "provider/other", "base_url": "https://new.example/v1",
            "api_key_env": "CUSTOM_API_KEY", "compress_model": "provider/summary",
            "context_token_limit": 10000, "keep_recent_messages": 6, "max_steps": 3,
            "max_subagents": 3, "auto_approve_level": "medium",
            "reasoning_effort": "high", "system_prompt_file": "prompts/system.md",
            "skill_dir": "skills",
            "mcp": {},
            "sandbox_image": "dev:local", "sandbox_read_only": False, "sandbox_network": True,
            "load_project_instructions": False, "enabled_builtin_tools": ("read_file", "list_dir"),
        })
        self.assertEqual(updated.workspace_root, original.workspace_root)
        self.assertEqual(updated.created_at, original.created_at)
        self.assertEqual(self.store.load_items("demo"), history)
        self.assertEqual(self.paths.config_file.read_bytes(), global_config)

        result = self.invoke("config", "demo", "--builtin-prompt", "--reasoning-effort", "default",
                             "--project-instructions", "--builtin-tools", "none", "--no-skills", "--no-sandbox")
        self.assertEqual(result.exit_code, 0, result.output)
        restored = self.store.get_session("demo").config
        self.assertIsNone(restored.reasoning_effort)
        self.assertIsNone(restored.system_prompt_file)
        self.assertIsNone(restored.skill_dir)
        self.assertIsNone(restored.sandbox_image)
        self.assertTrue(restored.sandbox_read_only)
        self.assertFalse(restored.sandbox_network)
        self.assertTrue(restored.load_project_instructions)
        self.assertEqual(restored.enabled_builtin_tools, ())

    def test_config_changes_one_mcp_server_at_a_time(self):
        self.create()
        with self.paths.config_file.open("a", encoding="utf-8") as file:
            file.write('\n[mcp_servers.files]\ncommand = "files"\n[mcp_servers.docs]\ncommand = "docs"\n')
        result = self.invoke("config", "demo", "--mcp", "files", "--mcp-tools", "read,write",
                             "--mcp-auto-approve", "read")
        self.assertEqual(result.exit_code, 0, result.output)
        result = self.invoke("config", "demo", "--mcp", "docs")
        self.assertEqual(result.exit_code, 0, result.output)
        settings = self.store.get_session("demo").config.mcp
        self.assertEqual(settings["files"].auto_approve, ("read",))
        self.assertIsNone(settings["docs"].tools)
        self.assertEqual(settings["docs"].auto_approve, ())

        result = self.invoke("config", "demo", "--mcp", "files", "--mcp-tools", "read",
                             "--mcp-auto-approve", "write")
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.store.get_session("demo").config.mcp, settings)
        result = self.invoke("config", "demo", "--disable-mcp", "files")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.store.get_session("demo").config.mcp, {"docs": settings["docs"]})

    def test_partial_config_patch_keeps_unspecified_fields(self):
        original = self.create()
        result = self.invoke("config", "demo", "--max-steps", "2")
        self.assertEqual(result.exit_code, 0, result.output)
        expected = original.config.model_dump() | {"max_steps": 2}
        self.assertEqual(self.store.get_session("demo").config.model_dump(), expected)

    def test_invalid_config_patch_is_rejected_atomically(self):
        original = self.create()
        for arguments in (
            ("--max-steps", "0"),
            ("--auto-approve-level", "invalid"),
            ("--model", ""),
            ("--model", "provider/unsaved", "--base-url", "invalid"),
            ("--api-key-env", "invalid variable"),
            ("--unknown-option", "value"),
            ("--builtin-prompt", "--system-prompt-file", "a.md"),
            ("--no-skills", "--skill-dir", "skills"),
            ("--no-sandbox", "--sandbox-image", "dev:local"),
            ("--reasoning-effort", "invalid"),
        ):
            with self.subTest(arguments=arguments):
                result = self.invoke("config", "demo", *arguments)
                self.assertNotEqual(result.exit_code, 0)
                self.assertEqual(self.store.get_session("demo"), original)
        result = self.invoke("config", "demo", "--model", "unsaved", "--builtin-tools", "read_flie")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("read_flie", result.output)
        self.assertEqual(self.store.get_session("demo"), original)

    def test_config_without_options_does_not_write(self):
        original = self.create()
        result = self.invoke("config", "demo")
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("session show", result.output)
        self.assertEqual(self.store.get_session("demo"), original)

    def test_show_displays_saved_attributes_without_history_or_secrets(self):
        original = self.create()
        self.store.append_item("demo", {"role": "user", "content": "history-not-for-show"})
        self.paths.env_file.write_text("SWE_AGENT_API_KEY=not-for-display\n", encoding="utf-8")
        with patch.object(SessionStore, "load_items", side_effect=AssertionError("不应读取历史")):
            result = self.invoke("show", "demo")
        self.assertEqual(result.exit_code, 0, result.output)
        data = json.loads(result.output)
        self.assertEqual(data["session_id"], "demo")
        self.assertEqual(data["workspace_root"], str(self.workspace))
        self.assertEqual(data["config"], original.config.model_dump(mode="json"))
        self.assertEqual(data["status"], "idle")
        self.assertEqual(data["token_usage"], 0)
        self.assertNotIn("history-not-for-show", result.output)
        self.assertNotIn("not-for-display", result.output)

    def test_list_shows_parents_and_show_identifies_related_sessions(self):
        parent = self.create()
        self.store.create_session("child", self.workspace, parent.config, parent_session_id="demo")
        self.store.start_turn("child", "阅读项目")

        listing = self.invoke("list", "--limit", "1")
        self.assertIn("demo", listing.output)
        self.assertNotIn("child", listing.output)
        data = json.loads(self.invoke("show", "demo").output)
        self.assertIsNone(data["parent_session_id"])
        self.assertEqual(data["child_session_count"], 1)
        self.assertEqual(data["child_sessions"], [{"session_id": "child", "status": "running"}])
        self.assertEqual(json.loads(self.invoke("show", "child").output)["parent_session_id"], "demo")
        self.assertIn("阅读项目", self.invoke("history", "child").output)

    def test_history_shows_messages_calls_and_results_without_encrypted_reasoning(self):
        self.create()
        self.assertIn("没有历史记录", self.invoke("history", "demo").stdout)
        first = self.store.append_item("demo", {"role": "user", "content": "检查文件"})
        self.store.append_response("demo", [
            {"type": "reasoning", "encrypted_content": "private-reasoning"},
            {"type": "function_call", "name": "read_file", "call_id": "c1", "arguments": '{"path":"a.txt"}'},
        ])
        self.store.append_item("demo", {
            "type": "function_call_output", "call_id": "c1", "output": '{"success":false,"error":"已跳过"}',
        })
        self.store.append_response("demo", [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "检查结束"}]},
        ])
        self.paths.config_file.unlink()
        result = self.invoke("history", "demo")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(f"[{first}] 用户", result.stdout)
        self.assertNotIn("private-reasoning", result.stdout)
        self.assertEqual(result.stdout.count("c1"), 2)
        markers = ["检查文件", "read_file", "a.txt", "已跳过", "检查结束"]
        positions = [result.stdout.index(text) for text in markers]
        self.assertEqual(positions, sorted(positions))

    def test_history_reads_all_pages_and_marks_long_output_preview(self):
        self.create()
        self.store.append_response("demo", [{"type": "reasoning"} for _ in range(100)])
        self.store.append_item("demo", {
            "type": "function_call_output", "call_id": "long", "output": "开头" + "中" * 3000 + "末尾",
        })
        result = self.invoke("history", "demo")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("开头", result.stdout)
        self.assertIn("仅显示开头", result.stdout)
        self.assertNotIn("末尾", result.stdout)

    def test_existing_session_commands_work_without_global_config_and_env(self):
        self.create()
        self.paths.config_file.unlink()
        self.paths.env_file.unlink()
        for arguments in (("show", "demo"), ("list",), ("config", "demo", "--max-steps", "2")):
            with self.subTest(arguments=arguments):
                result = self.invoke(*arguments)
                self.assertEqual(result.exit_code, 0, result.output)
        result = self.invoke("create", "new", "--path", str(self.workspace))
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual([session.session_id for session in self.store.list_sessions()], ["demo"])
        self.assertFalse(self.paths.config_file.exists())
        self.assertFalse(self.paths.env_file.exists())

    def test_bad_global_config_prevents_creation_but_not_query(self):
        self.create()
        self.paths.config_file.write_text("[broken", encoding="utf-8")
        result = self.invoke("create", "new", "--path", str(self.workspace))
        self.assertNotEqual(result.exit_code, 0)
        self.assertEqual(self.invoke("show", "demo").exit_code, 0)
        self.assertEqual(len(self.store.list_sessions()), 1)

    def test_unknown_session_is_never_created(self):
        for arguments in (("show", "missing"), ("history", "missing"), ("config", "missing", "--max-steps", "2")):
            with self.subTest(arguments=arguments):
                result = self.invoke(*arguments)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("does not exist", result.output)
        self.assertEqual(self.store.list_sessions(), [])

    def test_uninitialized_directory_is_not_created(self):
        paths = AppPaths(self.root / "uninitialized")
        for arguments in (
            ("create", "demo"), ("show", "demo"), ("list",),
            ("config", "demo", "--max-steps", "2"),
        ):
            with self.subTest(arguments=arguments):
                result = self.invoke(*arguments, paths=paths)
                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("swe-agent init", result.output)
                self.assertFalse(paths.data_dir.exists())

    def test_list_uses_update_order_pagination_and_basic_fields(self):
        for day, session_id in enumerate(("a", "b", "c"), start=1):
            with patch("swe_agent.session_store._now", return_value=f"2026-01-0{day}T00:00:00+00:00"):
                self.create(session_id)
        with patch("swe_agent.session_store._now", return_value="2026-01-04T00:00:00+00:00"):
            self.store.update_config("a", {"max_steps": 2})
        with patch.object(SessionStore, "load_items", side_effect=AssertionError("不应读取历史")):
            first = self.invoke("list", "--limit", "2")
            second = self.invoke("list", "--limit", "2", "--offset", "2")
        self.assertEqual(first.exit_code, 0, first.output)
        self.assertEqual(second.exit_code, 0, second.output)
        self.assertEqual([line.split("\t")[0] for line in first.output.splitlines()[1:]], ["a", "c"])
        self.assertEqual([line.split("\t")[0] for line in second.output.splitlines()[1:]], ["b"])
        self.assertIn(str(self.workspace), first.output)
        self.assertIn("idle", first.output)
        self.assertIn("最近更新时间", first.output)

    def test_empty_list_and_invalid_pagination(self):
        result = self.invoke("list")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("没有会话", result.output)
        for arguments in (("--limit", "0"), ("--offset", "-1")):
            with self.subTest(arguments=arguments):
                self.assertNotEqual(self.invoke("list", *arguments).exit_code, 0)
        self.assertEqual(self.store.list_sessions(), [])


if __name__ == "__main__":
    unittest.main()

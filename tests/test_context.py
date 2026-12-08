"""验证本轮提示词、工具目录以及摘要之后的历史如何组成请求。"""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from swe_agent.bootstrap import initialize_app
from swe_agent.config import AppPaths, apply_config_overrides, load_app_config
from swe_agent.context import ContextLimitError, PROJECT_INSTRUCTION_LIMIT, TurnContext
from swe_agent.model_client import ModelReply
from swe_agent.prompt_new import SYSTEM_PROMPT
from swe_agent.session_store import SessionStore
from swe_agent.tools_new.catalog import select_builtin_tools
from swe_agent.tools_new.file_tools import READ_FILE


class ContextTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.paths = AppPaths(self.root / "data")
        initialize_app(self.paths)
        self.store = SessionStore(self.paths)
        self.config = load_app_config(self.paths).session_defaults
        self.session = self.store.create_session("demo", self.root, self.config)

    async def test_custom_prompt_disabled_project_rules_and_empty_tools(self):
        prompt = self.paths.data_dir / "system.md"
        prompt.write_text("逐条回答。", encoding="utf-8-sig")
        (self.root / "AGENTS.md").write_bytes(b"\xff")
        config = apply_config_overrides(self.config, {
            "system_prompt_file": "system.md", "load_project_instructions": False, "enabled_builtin_tools": [],
        })
        tools = select_builtin_tools(config.enabled_builtin_tools)
        user = {"role": "user", "content": "开始"}
        start = self.store.append_item("demo", user)
        context = TurnContext(self.session, config, self.paths, tools, self.store, start)
        prompt.unlink()
        items, schemas = await context.build_request()
        self.assertEqual(items, [
            {"role": "system", "content": "逐条回答。"},
            {"role": "developer", "content": f"工作目录：{self.root}\n命令执行环境：宿主机"},
            user,
        ])
        self.assertEqual(schemas, [])
        with self.assertRaises(ValueError) as caught:
            TurnContext(self.session, config, self.paths, tools, self.store, start)
        self.assertIn(str(prompt), str(caught.exception))

    async def test_sandbox_description_uses_turn_permissions(self):
        config = apply_config_overrides(self.config, {
            "sandbox_image": "dev:local", "sandbox_read_only": False, "sandbox_network": True,
        })
        start = self.store.append_item("demo", {"role": "user", "content": "开始"})
        context = TurnContext(self.session, config, self.paths, {}, self.store, start)
        items, _ = await context.build_request()
        for text in (str(self.root), "dev:local", "/workspace", "可读写", "允许联网", "/bin/sh", "相对"):
            self.assertIn(text, items[1]["content"])

    async def test_project_file_is_optional_and_read_to_character_limit(self):
        rules = self.root / "AGENTS.md"
        start = self.store.append_item("demo", {"role": "user", "content": "开始"})

        async def request_items():
            context = TurnContext(self.session, self.config, self.paths, {}, self.store, start)
            items, _ = await context.build_request()
            return items

        missing = await request_items()
        self.assertEqual(missing[0]["content"], SYSTEM_PROMPT)
        self.assertEqual(len(missing), 3)
        content = "规" * PROJECT_INSTRUCTION_LIMIT
        rules.write_text(content, encoding="utf-8-sig")
        prefix = f"项目指令（{rules}）\n"
        self.assertEqual((await request_items())[2]["content"], prefix + content)
        rules.write_text(content + "额外内容", encoding="utf-8")
        truncated = (await request_items())[2]["content"]
        self.assertTrue(truncated.startswith(prefix + content))
        self.assertIn("截断", truncated)
        self.assertNotIn("额外内容", truncated)

    async def test_caller_can_supply_a_tool_outside_builtin_catalog(self):
        external = replace(READ_FILE, schema={**READ_FILE.schema, "name": "example_lookup"})
        catalog = {"read_file": READ_FILE, "example_lookup": external}
        start = self.store.append_item("demo", {"role": "user", "content": "开始"})
        context = TurnContext(self.session, self.config, self.paths, catalog, self.store, start)
        catalog.clear()
        _, schemas = await context.build_request()
        self.assertEqual(schemas, [external.schema, READ_FILE.schema])
        schemas[0]["name"] = "changed"
        _, schemas = await context.build_request()
        self.assertEqual(schemas, [external.schema, READ_FILE.schema])

    async def test_turn_loads_summary_once_and_reads_only_new_items(self):
        old = {"role": "user", "content": "已经完成的问题"}
        old_id = self.store.append_item("demo", old)
        self.store.save_summary("demo", "上一个问题已解决。", old_id, old_id)
        recent = [{"role": "user", "content": f"补充 {number}"} for number in range(101)]
        ids = [self.store.append_item("demo", item) for item in recent]
        context = TurnContext(self.session, self.config, self.paths, {}, self.store, ids[0])
        first, _ = await context.build_request()
        self.assertEqual(first[2:], [
            {"role": "assistant", "content": "之前的对话摘要：\n上一个问题已解决。"}, *recent,
        ])
        extra = {"role": "user", "content": "新补充"}
        self.store.append_item("demo", extra)
        with patch.object(self.store, "load_items", wraps=self.store.load_items) as load:
            second, _ = await context.build_request()
        self.assertEqual(load.call_args_list[0].kwargs["after_id"], ids[-1])
        self.assertEqual(second, [*first, extra])

    def make_history(self):
        first = self.store.append_item("demo", {"role": "user", "content": "早期任务"})
        self.store.save_summary("demo", "早期结论", first, first)
        self.store.append_item("demo", {"role": "user", "content": "检查 " + "a" * 1400})
        self.store.append_response("demo", [
            {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
            *[{"type": "function_call", "call_id": name, "name": "read_file", "arguments": "{}"}
              for name in ("c1", "c2")],
        ])
        ids = [self.store.append_item("demo", {
            "type": "function_call_output", "call_id": name, "output": name * 6000,
        }) for name in ("c1", "c2")]
        user = {"role": "user", "content": "当前任务 " + "b" * 3000}
        start = self.store.append_item("demo", user)
        extra = {"role": "user", "content": "补充要求"}
        self.store.append_item("demo", extra)
        return first, ids, start, [user, extra]

    def context_for(self, start, limit, keep=2, *, on_event=None):
        config = apply_config_overrides(self.config, {"context_token_limit": limit, "keep_recent_messages": keep})
        return TurnContext(
            self.session, config, self.paths, {"read_file": READ_FILE}, self.store, start, on_event=on_event,
        )

    def summary_reply(self, text):
        return ModelReply(
            output=[{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            status="completed", usage={"total_tokens": 12}, incomplete_reason=None, error=None,
        )

    async def test_turn_reuses_previews_and_reopening_can_read_full_output(self):
        _, ids, start, _ = self.make_history()
        context = self.context_for(start, 4200)
        first, _ = await context.build_request()
        self.assertIn(f"原文见记录 {ids[0]}", first[-4]["output"])

        extra = {"role": "user", "content": "继续"}
        self.store.append_item("demo", extra)
        with patch.object(context, "_shorten_tool_outputs", wraps=context._shorten_tool_outputs) as shorten:
            second, _ = await context.build_request()
        shorten.assert_not_called()
        self.assertEqual(second, [*first, extra])

        reopened, _ = await self.context_for(start, 20000).build_request()
        self.assertEqual(reopened[-5]["output"], "c1" * 6000)

    async def test_same_history_at_three_budgets_and_next_summary(self):
        first, ids, start, required = self.make_history()
        with patch("swe_agent.context.request_model") as model:
            full, tools = await self.context_for(start, 20000).build_request()
            short, short_tools = await self.context_for(start, 4200).build_request()
            model.assert_not_awaited()
            self.assertEqual(tools, short_tools)
            self.assertEqual(full[-2:], required)
            self.assertEqual(short[-2:], required)
            for i, record_id in enumerate(ids):
                original = full[-4 + i]
                preview = short[-4 + i]
                self.assertEqual(original["call_id"], preview["call_id"])
                self.assertEqual(original["output"], original["call_id"] * 6000)
                self.assertIn(f"原文见记录 {record_id}", preview["output"])
                self.assertEqual(self.store.read_tool_output("demo", record_id, offset=11998), original["call_id"])

            extra = {"role": "user", "content": "摘要期间的补充"}

            def summarize(*args, **kwargs):
                self.store.append_item("demo", extra)
                return self.summary_reply("已经读过两个文件")

            model.side_effect = summarize
            context = self.context_for(start, 2800)
            compact, _ = await context.build_request()
            repeated, _ = await context.build_request()
            self.assertEqual(repeated, compact)
            model.assert_awaited_once()
            args, kwargs = model.await_args
            self.assertTrue(kwargs["summary"])
            material = args[2][-1]["content"]
            self.assertIn("早期结论", material)
            self.assertIn("c2", material)
            self.assertNotIn("当前任务", material)
            self.assertEqual(compact[-3:], [*required, extra])
            session = self.store.get_session("demo")
            self.assertEqual((session.summary_start_id, session.summary_end_id), (first, ids[-1]))
            self.assertEqual(session.token_usage, 12)
            self.assertEqual(compact[-4]["content"], "之前的对话摘要：\n已经读过两个文件")

            second_start = self.store.append_item("demo", {"role": "user", "content": "下一轮" + "d" * 2700})
            model.side_effect = None
            model.return_value = self.summary_reply("合并后的结论")
            await self.context_for(second_start, 1800, keep=1).build_request()
            self.assertEqual(model.await_count, 2)
            self.assertIn("已经读过两个文件", model.await_args.args[2][-1]["content"])
            self.assertNotIn("c1c1", model.await_args.args[2][-1]["content"])
            self.assertEqual(self.store.get_session("demo").summary_start_id, first)

    async def test_summary_event_only_precedes_an_actual_summary_request(self):
        _, _, start, _ = self.make_history()
        events = []

        async def report(event):
            model.assert_not_awaited()
            events.append(event)

        with patch("swe_agent.context.request_model", return_value=self.summary_reply("摘要")) as model:
            await self.context_for(start, 20000, on_event=report).build_request()
            self.assertEqual(events, [])
            context = self.context_for(start, 2800, on_event=report)
            await context.build_request()
            await context.build_request()
            model.assert_awaited_once()
        self.assertEqual(events, [
            {"type": "summary_started", "session_id": "demo", "model": self.config.compress_model},
        ])

    async def test_too_large_or_protected_tool_group_never_calls_model(self):
        first, _, start, _ = self.make_history()
        with patch("swe_agent.context.request_model") as model:
            for limit, keep, reason in ((1900, 2, "一次摘要"), (4200, 3, "占满预算"), (8, 2, "占满预算")):
                with self.subTest(limit=limit), self.assertRaisesRegex(ContextLimitError, reason):
                    await self.context_for(start, limit, keep).build_request()
            model.assert_not_awaited()
        self.assertEqual(self.store.get_session("demo").summary_end_id, first)

    async def test_failed_summary_leaves_cursor_and_history_for_retry(self):
        first, _, start, _ = self.make_history()
        before = self.store.load_items("demo")
        context = self.context_for(start, 2800)
        for result in ("", "long" * 5000, RuntimeError("服务失败"), asyncio.CancelledError()):
            with self.subTest(result=type(result)), patch("swe_agent.context.request_model") as model:
                if isinstance(result, str):
                    model.return_value = self.summary_reply(result)
                    error = ContextLimitError
                else:
                    model.side_effect = result
                    error = type(result)
                with self.assertRaises(error):
                    await context.build_request()
                model.assert_awaited_once()
                self.assertEqual(self.store.get_session("demo").summary_end_id, first)
                self.assertEqual(self.store.get_session("demo").summary, "早期结论")
                self.assertEqual(self.store.load_items("demo"), before)
        with patch("swe_agent.context.request_model", return_value=self.summary_reply("重试成功")) as model:
            items, _ = await context.build_request()
            model.assert_awaited_once()
            self.assertEqual(items[-3]["content"], "之前的对话摘要：\n重试成功")

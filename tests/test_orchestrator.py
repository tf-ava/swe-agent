"""模拟模型回复，使用临时工作目录和真实会话数据库验证编排。"""

import asyncio
import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from swe_agent.bootstrap import initialize_app
from swe_agent.config import AppPaths, load_app_config
from swe_agent.model_client import ModelReply
from swe_agent.orchestrator import (
    append_followup, cancel_pending_turn, get_pending_approval, resume_turn, run_turn,
)
from swe_agent.session import SessionStatus
from swe_agent.session_store import SessionStore, SessionStoreError


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def call(call_id, tool_name, **arguments):
    return {"type": "function_call", "call_id": call_id, "name": tool_name, "arguments": json.dumps(arguments)}


def read(call_id, path):
    return call(call_id, "read_file", path=path, start_line=None, end_line=None)


def reply(*items, tokens=0):
    usage = {"total_tokens": tokens} if tokens else None
    return ModelReply(list(items), "completed", usage, None, None)


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_direct_answer_and_temporary_config(self):
        self.model.side_effect = [reply(message("你好")), reply(message("再见"))]
        first = await run_turn(self.paths, "demo", "问好", model="temporary", reasoning_effort="high")
        self.assertEqual(first.status, SessionStatus.COMPLETED)
        self.assertEqual(first.message, "你好")
        self.assertFalse(append_followup(self.paths, "demo", "本轮已结束"))
        await run_turn(self.paths, "demo", "道别")
        first_request, second_request = self.model.await_args_list
        self.assertEqual(first_request.args[0].model, "temporary")
        self.assertEqual(first_request.args[0].reasoning_effort, "high")
        self.assertEqual(second_request.args[0], self.config)
        self.assertEqual(second_request.args[2][-2:], [message("你好"), {"role": "user", "content": "道别"}])
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.COMPLETED)

    async def test_followup_during_request_keeps_turn_running(self):
        def respond(*args, **kwargs):
            if self.model.await_count == 1:
                append_followup(self.paths, "demo", "请用中文回答")
                return reply(message("Hello"))
            return reply(message("你好"))

        self.model.side_effect = respond
        result = await run_turn(self.paths, "demo", "问好")

        self.assertEqual(result.status, SessionStatus.COMPLETED)
        self.assertEqual(result.message, "你好")
        self.assertEqual(self.model.await_count, 2)
        self.assertIn({"role": "user", "content": "请用中文回答"}, self.model.await_args.args[2])

    async def test_read_files_in_order_and_send_results_back(self):
        (self.root / "a.txt").write_text("甲", encoding="utf-8")
        (self.root / "b.txt").write_text("乙", encoding="utf-8")
        reasoning = {"type": "reasoning", "summary": [], "encrypted_content": "opaque"}
        batch = [reasoning, message("我先读两个文件。"), read("b", "b.txt"), read("a", "a.txt")]
        final = message("依次是乙、甲。")
        self.model.side_effect = [reply(*batch, tokens=10), reply(final, tokens=15)]

        result = await run_turn(self.paths, "demo", "先读 b，再读 a")
        self.assertEqual(result.message, "依次是乙、甲。")
        history = [record.item for record in self.store.load_items("demo")]
        self.assertEqual(history[0], {"role": "user", "content": "先读 b，再读 a"})
        self.assertEqual(history[1:5], batch)
        self.assertEqual([item["call_id"] for item in history[5:7]], ["b", "a"])
        self.assertEqual([json.loads(item["output"])["content"] for item in history[5:7]], ["乙", "甲"])
        self.assertEqual(history[7], final)
        self.assertEqual(self.model.await_args_list[1].args[2][-7:], history[:-1])
        self.assertEqual(self.store.get_session("demo").token_usage, 25)

    async def test_delegate_runs_independent_children_and_returns_results_in_order(self):
        self.store.update_config("demo", {"max_subagents": 2, "enabled_builtin_tools": ["read_file", "write_file"]})
        (self.root / "a.txt").write_text("文件内容", encoding="utf-8")
        second_started = asyncio.Event()
        events = []

        async def report(event):
            events.append(event)

        async def respond(config, paths, items, *, tools):
            last = items[-1]
            if last.get("content") == "分工":
                return reply(call("d", "delegate_task", tasks=["读文件", "另一项"]))
            if last.get("call_id") == "d":
                return reply(message("已收到两个结果"))
            if last.get("content") == "另一项":
                second_started.set()
                raise ValueError("模型请求失败")
            if last.get("content") == "读文件":
                await asyncio.wait_for(second_started.wait(), 5)
                return reply(read("r", "a.txt"))
            return reply(message(json.loads(last["output"])["content"]))

        self.model.side_effect = respond
        result = await run_turn(self.paths, "demo", "分工", model="temporary", on_event=report)
        self.assertEqual(result.message, "已收到两个结果")
        output = json.loads(self.model.await_args.args[2][-1]["output"])
        first, second = output["results"]
        self.assertEqual((first["status"], first["message"]), ("completed", "文件内容"))
        self.assertEqual((second["status"], second["message"]), ("failed", "模型请求失败"))
        child = self.store.get_session(first["session_id"])
        self.assertEqual(child.parent_session_id, "demo")
        self.assertEqual(child.config.model, "temporary")
        self.assertEqual(self.store.load_items(child.session_id)[0].item["content"], "读文件")
        self.assertEqual(self.store.load_items(second["session_id"])[0].item["content"], "另一项")
        self.assertIn(child.session_id, {event["session_id"] for event in events})
        for request in self.model.await_args_list[1:-1]:
            self.assertEqual([tool["name"] for tool in request.kwargs["tools"]], ["read_file"])

    async def test_delegate_limit_survives_approval_and_rejects_whole_batch(self):
        self.store.update_config("demo", {"max_subagents": 2})
        self.model.side_effect = [
            reply(call("first", "delegate_task", tasks=["甲"]),
                  call("edit", "write_file", path="note.txt", content="记录")),
            reply(message("甲完成")),
            reply(call("too_many", "delegate_task", tasks=["乙", "丙"])),
            reply(call("last", "delegate_task", tasks=["丁"])),
            reply(message("丁完成")),
            reply(message("结束")),
        ]
        waiting = await run_turn(self.paths, "demo", "开始")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        self.assertEqual(self.store.get_session("demo").pending_turn.subagents_created, 1)
        result = await resume_turn(self.paths, "demo", "edit", approved=True)
        self.assertEqual(result.message, "结束")
        outputs = {
            r.item["call_id"]: json.loads(r.item["output"]) for r in self.store.load_items("demo")
            if r.item.get("type") == "function_call_output"
        }
        self.assertIn("还可创建 1 个", outputs["too_many"]["error"])
        self.assertEqual(outputs["last"]["results"][0]["message"], "丁完成")
        self.assertEqual(len(self.store.list_child_sessions("demo")), 2)

    async def test_delegate_hidden_when_disabled_or_all_calls_need_approval_or_session_is_child(self):
        self.model.return_value = reply(message("完成"))
        await run_turn(self.paths, "demo", "默认关闭")
        enabled = self.store.update_config("demo", {"max_subagents": 2})
        self.store.create_session("child", self.root, enabled.config, parent_session_id="demo")
        await run_turn(self.paths, "child", "子会话")
        self.store.update_config("demo", {"auto_approve_level": "none"})
        await run_turn(self.paths, "demo", "逐次审批")
        for request in self.model.await_args_list:
            self.assertNotIn("delegate_task", [tool["name"] for tool in request.kwargs["tools"]])

    async def test_cancel_parent_waits_for_running_children(self):
        self.store.update_config("demo", {"max_subagents": 2})
        both_started = asyncio.Event()

        async def respond(*args, **kwargs):
            if self.model.await_count == 1:
                return reply(call("d", "delegate_task", tasks=["甲", "乙"]))
            if self.model.await_count == 3:
                both_started.set()
            await asyncio.Future()

        self.model.side_effect = respond
        task = asyncio.create_task(run_turn(self.paths, "demo", "分工"))
        try:
            await asyncio.wait_for(both_started.wait(), 5)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.CANCELLED)
        children = self.store.list_child_sessions("demo")
        self.assertEqual([child["status"] for child in children], ["cancelled", "cancelled"])
        self.assertEqual(self.store.load_items("demo")[-1].item["call_id"], "d")

    async def test_skill_description_then_body_after_approval(self):
        path = self.paths.data_dir / "skills" / "review" / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text("---\nname: review\ndescription: 审阅代码\n---\n按严重程度排序", encoding="utf-8")
        self.store.update_config("demo", {"skill_dir": "skills", "auto_approve_level": "none"})
        self.model.side_effect = [
            reply(call("s", "load_skill", name="review")), reply(message("审阅完成")),
        ]

        waiting = await run_turn(self.paths, "demo", "检查改动")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        request = self.model.await_args
        tools = {tool["name"]: tool for tool in request.kwargs["tools"]}
        self.assertIn("read_file", tools)
        self.assertIn("review", tools["load_skill"]["description"])
        self.assertIn("审阅代码", tools["load_skill"]["description"])
        self.assertNotIn("按严重程度排序", str((request.args[2], tools)))

        self.store.update_config("demo", {"skill_dir": None})
        result = await resume_turn(self.paths, "demo", "s", approved=True)
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        output = self.model.await_args.args[2][-1]
        self.assertEqual(output, self.store.load_items("demo")[-2].item)
        self.assertEqual(output["call_id"], "s")
        self.assertEqual(json.loads(output["output"]), {
            "success": True, "path": str(path), "content": "按严重程度排序",
        })

    async def test_skill_discovery_failure_on_resume_closes_pending_calls(self):
        root = self.paths.data_dir / "skills"
        root.mkdir()
        self.store.update_config("demo", {"skill_dir": "skills", "auto_approve_level": "none"})
        self.model.return_value = reply(read("a", "a.txt"), read("b", "b.txt"))
        waiting = await run_turn(self.paths, "demo", "读取文件")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)

        root.rmdir()
        result = await resume_turn(self.paths, "demo", "a", approved=True)
        self.assertEqual(result.status, SessionStatus.FAILED)
        outputs = [record.item for record in self.store.load_items("demo")[-2:]]
        self.assertEqual([item["call_id"] for item in outputs], ["a", "b"])
        for item in outputs:
            self.assertFalse(json.loads(item["output"])["success"])

    async def test_only_advertised_tools_can_run(self):
        self.store.update_config("demo", {"enabled_builtin_tools": ["read_file"], "auto_approve_level": "high"})
        self.model.side_effect = [
            reply(call("write", "write_file", path="new.txt", content="内容"),
                  call("list", "list_dir", path=None, recursive=None)),
            reply(message("这些工具不可用。")),
        ]
        result = await run_turn(self.paths, "demo", "检查工具")
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        for request in self.model.await_args_list:
            self.assertEqual([tool["name"] for tool in request.kwargs["tools"]], ["read_file"])
        self.assertFalse((self.root / "new.txt").exists())
        outputs = self.model.await_args.args[2][-2:]
        self.assertEqual([item["call_id"] for item in outputs], ["write", "list"])
        for item in outputs:
            self.assertFalse(json.loads(item["output"])["success"])

    async def test_approve_continues_from_middle_of_batch(self):
        path = self.root / "note.txt"
        path.write_text("原文", encoding="utf-8")
        write = call("edit", "write_file", path="note.txt", content="修改后")
        self.model.side_effect = [
            reply(read("before", "note.txt"), write, read("after", "note.txt")),
            reply(message("已修改")),
        ]
        waiting = await run_turn(self.paths, "demo", "修改文件", model="temporary")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        self.assertEqual(waiting.pending_call, {k: write[k] for k in ("call_id", "name", "arguments")})
        self.assertEqual(path.read_text(encoding="utf-8"), "原文")
        self.assertIn("write_file", [t["name"] for t in self.model.await_args.kwargs["tools"]])

        history = self.store.load_items("demo")
        self.assertEqual(await run_turn(self.paths, "demo", "暂不接收这个问题"), waiting)
        self.assertEqual(self.store.load_items("demo"), history)
        self.model.assert_awaited_once()
        with self.assertRaises(SessionStoreError):
            await resume_turn(self.paths, "demo", "wrong", approved=True)
        self.assertEqual(path.read_text(encoding="utf-8"), "原文")

        self.store.update_config("demo", {"model": "next", "enabled_builtin_tools": []})
        result = await resume_turn(self.paths, "demo", "edit", approved=True)
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        self.assertEqual(path.read_text(encoding="utf-8"), "修改后")
        self.assertEqual(self.model.await_args.args[0].model, "temporary")
        self.assertEqual(self.store.get_session("demo").config.model, "next")
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["before", "edit", "after"])
        self.assertEqual(json.loads(outputs[0]["output"])["content"], "原文")
        self.assertEqual(json.loads(outputs[2]["output"])["content"], "修改后")
        self.assertEqual(self.model.await_args.args[2][-3:], outputs)

        path.write_text("后续修改", encoding="utf-8")
        with self.assertRaises(SessionStoreError):
            await resume_turn(self.paths, "demo", "edit", approved=True)
        self.assertEqual(path.read_text(encoding="utf-8"), "后续修改")

    async def test_reject_skips_rest_of_batch_and_asks_model_again(self):
        self.model.side_effect = [
            reply(call("edit", "write_file", path="a.txt", content="甲"), read("check", "a.txt"),
                  call("other", "write_file", path="b.txt", content="乙")),
            reply(message("未修改文件")),
        ]
        await run_turn(self.paths, "demo", "写文件")
        pending = self.store.get_session("demo").pending_turn
        self.assertTrue(append_followup(self.paths, "demo", "说明哪些文件没有修改"))
        self.assertEqual(self.store.get_session("demo").pending_turn, pending)
        result = await resume_turn(self.paths, "demo", "edit", approved=False)
        self.assertEqual(result.message, "未修改文件")
        self.assertIn({"role": "user", "content": "说明哪些文件没有修改"}, self.model.await_args.args[2])
        self.assertFalse((self.root / "a.txt").exists())
        self.assertFalse((self.root / "b.txt").exists())
        outputs = self.model.await_args.args[2][-3:]
        self.assertEqual([item["call_id"] for item in outputs], ["edit", "check", "other"])
        errors = [json.loads(item["output"])["error"] for item in outputs]
        self.assertIn("已拒绝", errors[0])
        self.assertTrue(all("已跳过" in error for error in errors[1:]))
        self.assertIsNone(self.store.get_session("demo").pending_turn)

    async def test_cancel_pending_turn_skips_only_remaining_calls(self):
        path = self.root / "note.txt"
        path.write_text("原文", encoding="utf-8")
        self.model.side_effect = [
            reply(read("before", "note.txt"), call("edit", "write_file", path="note.txt", content="修改后"),
                  read("after", "note.txt")),
            reply(message("新任务完成")),
        ]
        waiting = await run_turn(self.paths, "demo", "修改文件")
        self.assertEqual(get_pending_approval(self.store, self.store.get_session("demo")), waiting)

        cancel_pending_turn(self.paths, "demo", "edit")

        session = self.store.get_session("demo")
        self.assertEqual(session.status, SessionStatus.CANCELLED)
        self.assertIsNone(session.pending_turn)
        self.assertIsNone(get_pending_approval(self.store, session))
        self.model.assert_awaited_once()
        self.assertEqual(path.read_text(encoding="utf-8"), "原文")
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["before", "edit", "after"])
        self.assertEqual(json.loads(outputs[0]["output"])["content"], "原文")
        for item in outputs[1:]:
            self.assertIn("已跳过", json.loads(item["output"])["error"])

        result = await run_turn(self.paths, "demo", "新任务")
        self.assertEqual(result.status, SessionStatus.COMPLETED)

    async def test_each_approval_only_applies_to_one_call(self):
        self.store.update_config("demo", {"max_steps": 2})
        self.model.side_effect = [
            reply(call("a", "write_file", path="a.txt", content="甲"),
                  call("b", "write_file", path="b.txt", content="乙")),
            reply(call("c", "write_file", path="c.txt", content="丙")),
        ]
        await run_turn(self.paths, "demo", "写三个文件")
        self.store.update_config("demo", {"auto_approve_level": "high", "max_steps": 10})
        second = await resume_turn(self.paths, "demo", "a", approved=True)
        self.assertEqual(second.pending_call["call_id"], "b")
        self.assertTrue((self.root / "a.txt").exists())
        self.assertFalse((self.root / "b.txt").exists())
        self.model.assert_awaited_once()

        third = await resume_turn(self.paths, "demo", "b", approved=True)
        self.assertEqual(third.pending_call["call_id"], "c")
        self.assertFalse((self.root / "c.txt").exists())
        self.assertEqual(self.store.get_session("demo").pending_turn.steps, 2)
        result = await resume_turn(self.paths, "demo", "c", approved=True)
        self.assertTrue((self.root / "c.txt").exists())
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("步数上限", result.message)
        self.assertEqual(self.model.await_count, 2)

    async def test_none_requires_approval_even_for_read(self):
        self.store.update_config("demo", {"auto_approve_level": "none"})
        self.model.side_effect = [reply(read("r", "note.txt")), reply(message("读完了"))]
        waiting = await run_turn(self.paths, "demo", "读文件")
        self.assertEqual(waiting.pending_call["call_id"], "r")
        (self.root / "note.txt").write_text("审批前新增", encoding="utf-8")
        await resume_turn(self.paths, "demo", "r", approved=True)
        output = self.model.await_args.args[2][-1]
        self.assertEqual(json.loads(output["output"])["content"], "审批前新增")

    async def test_medium_allows_write_but_only_high_allows_automatic_delete(self):
        self.store.update_config("demo", {"auto_approve_level": "medium"})
        delete = call("delete", "delete_file", path="note.txt")
        self.model.side_effect = [
            reply(call("write", "write_file", path="note.txt", content="内容"), delete),
            reply(message("保留文件")),
            reply({**delete, "call_id": "delete-again"}),
            reply(message("已删除")),
        ]
        waiting = await run_turn(self.paths, "demo", "创建再删除")
        self.assertEqual(waiting.pending_call["call_id"], "delete")
        self.assertTrue((self.root / "note.txt").exists())
        await resume_turn(self.paths, "demo", "delete", approved=False)
        self.store.update_config("demo", {"auto_approve_level": "high"})
        result = await run_turn(self.paths, "demo", "删除文件")
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        self.assertFalse((self.root / "note.txt").exists())

    async def test_tool_failure_reaches_model(self):
        self.model.side_effect = [reply(read("missing", "missing.txt")), reply(message("没有这个文件。"))]
        result = await run_turn(self.paths, "demo", "读取 missing.txt")
        self.assertEqual(result.status, SessionStatus.COMPLETED)
        output = self.model.await_args.args[2][-1]
        self.assertEqual(output["call_id"], "missing")
        self.assertEqual(json.loads(output["output"])["error"], "file not found")

    async def test_step_limit_counts_model_requests_and_keeps_last_batch(self):
        self.store.update_config("demo", {"max_steps": 1})
        self.model.return_value = reply(read("a", "a.txt"), read("b", "b.txt"))
        result = await run_turn(self.paths, "demo", "读两个文件")
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("步数上限", result.message)
        self.model.assert_awaited_once()
        outputs = self.store.load_items("demo")[-2:]
        self.assertEqual([r.item["call_id"] for r in outputs], ["a", "b"])
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.FAILED)

    async def test_incomplete_reply_skips_calls_and_preserves_usage(self):
        self.model.return_value = ModelReply(
            [message("还没说完"), read("a", "a.txt")], "incomplete", {"total_tokens": 7}, "max_output_tokens", None,
        )
        result = await run_turn(self.paths, "demo", "读文件")
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("max_output_tokens", result.message)
        self.assertEqual(self.store.get_session("demo").token_usage, 7)
        output = self.store.load_items("demo")[-1].item
        self.assertEqual(output["call_id"], "a")
        self.assertIn("跳过", json.loads(output["output"])["error"])

    async def test_failed_request_and_empty_reply_allow_next_turn(self):
        self.model.side_effect = [RuntimeError("服务不可用"), reply(), reply(message("已恢复"))]
        for reason in ("服务不可用", "没有返回回答"):
            result = await run_turn(self.paths, "demo", "尝试请求")
            self.assertEqual(result.status, SessionStatus.FAILED)
            self.assertIn(reason, result.message)
            self.assertEqual(self.store.get_session("demo").status, SessionStatus.FAILED)
        result = await run_turn(self.paths, "demo", "再试一次")
        self.assertEqual(result.status, SessionStatus.COMPLETED)

    async def test_context_failure_ends_turn_before_model_request(self):
        self.store.update_config("demo", {"context_token_limit": 1})
        result = await run_turn(self.paths, "demo", "问题")
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertIn("预算", result.message)
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.FAILED)
        self.model.assert_not_awaited()

    async def test_progress_across_approval(self):
        events = []

        async def report(event):
            events.append(json.loads(json.dumps(event)))
            if event["type"] == "tool_finished":
                saved = self.store.load_items("demo")[-1].item
                self.assertEqual(saved["call_id"], event["call_id"])
                self.assertEqual(json.loads(saved["output"]), event["result"])

        write = call("w", "write_file", path="note.txt", content="内容")
        self.model.side_effect = [
            reply(message("先检查文件"), read("r", "missing.txt"), write),
            reply(message("已写入")),
        ]
        waiting = await run_turn(self.paths, "demo", "写文件", model="main", on_event=report)
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        self.assertEqual([e["type"] for e in events], [
            "model_started", "assistant_message", "tool_started", "tool_finished",
        ])
        self.assertEqual(events[0]["model"], "main")
        self.assertEqual(events[1]["text"], "先检查文件")
        self.assertEqual(events[3]["result"]["error"], "file not found")

        result = await resume_turn(self.paths, "demo", "w", approved=True, on_event=report)
        self.assertEqual(result.message, "已写入")
        self.assertEqual([e["type"] for e in events[4:]], ["tool_started", "tool_finished", "model_started"])
        self.assertTrue(all(e["session_id"] == "demo" for e in events))
        self.assertEqual(events[4]["name"], "write_file")
        self.assertEqual(events[4]["arguments"], write["arguments"])
        self.assertEqual(events[4]["call_id"], "w")
        self.assertTrue(events[5]["result"]["success"])
        self.assertEqual(events[6]["model"], "main")

    async def test_cancel_during_model_request(self):
        started = asyncio.Event()

        async def wait_for_reply(*args, **kwargs):
            started.set()
            await asyncio.Future()

        self.model.side_effect = wait_for_reply
        task = asyncio.create_task(run_turn(self.paths, "demo", "问题"))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.CANCELLED)
        self.assertEqual([r.item for r in self.store.load_items("demo")], [{"role": "user", "content": "问题"}])

    async def test_cancel_between_synchronous_tools_preserves_first_result(self):
        self.store.update_config("demo", {"auto_approve_level": "medium"})
        self.model.return_value = reply(
            call("a", "write_file", path="a.txt", content="甲"),
            call("b", "write_file", path="b.txt", content="乙"),
        )
        first_finished = asyncio.Event()

        async def report(event):
            if event["type"] == "tool_finished":
                first_finished.set()

        task = asyncio.create_task(run_turn(self.paths, "demo", "写文件", on_event=report))
        async with asyncio.timeout(5):
            await first_finished.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue((self.root / "a.txt").exists())
        self.assertFalse((self.root / "b.txt").exists())
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["a", "b"])
        self.assertTrue(json.loads(outputs[0]["output"])["success"])
        self.assertIn("已跳过", json.loads(outputs[1]["output"])["error"])
        self.model.assert_awaited_once()

    async def test_cancel_during_progress_callback(self):
        self.store.update_config("demo", {"auto_approve_level": "medium"})
        self.model.return_value = reply(message("准备写入"), call("w", "write_file", path="a.txt", content="甲"))

        async def report(event):
            if event["type"] == "assistant_message":
                raise asyncio.CancelledError

        with self.assertRaises(asyncio.CancelledError):
            await run_turn(self.paths, "demo", "写文件", on_event=report)
        self.assertFalse((self.root / "a.txt").exists())
        output = self.store.load_items("demo")[-1].item
        self.assertEqual(output["call_id"], "w")
        self.assertIn("已跳过", json.loads(output["output"])["error"])

    async def test_failed_callback_keeps_saved_result_and_skips_remaining_calls(self):
        self.model.return_value = reply(read("a", "a.txt"), read("b", "b.txt"))

        async def report(event):
            if event["type"] == "tool_finished":
                raise RuntimeError("展示失败")

        result = await run_turn(self.paths, "demo", "读文件", on_event=report)
        self.assertEqual(result.status, SessionStatus.FAILED)
        self.assertEqual(result.message, "展示失败")
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["a", "b"])
        self.assertEqual(json.loads(outputs[0]["output"])["error"], "file not found")
        self.assertIn("已跳过", json.loads(outputs[1]["output"])["error"])

    async def test_cancel_running_command_after_approval(self):
        (self.root / "wait.py").write_text(
            "import time\nfrom pathlib import Path\n"
            "Path('started').touch()\ntime.sleep(2)\nPath('finished').touch()\n",
            encoding="utf-8",
        )
        args = [sys.executable, "wait.py"]
        command = subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)
        self.model.return_value = reply(
            read("before", "wait.py"), call("cmd", "run_command", command=command, cwd=None, timeout=15),
            read("after", "wait.py"),
        )
        await run_turn(self.paths, "demo", "执行命令")
        task = asyncio.create_task(resume_turn(self.paths, "demo", "cmd", approved=True))
        try:
            async with asyncio.timeout(10):
                while not (self.root / "started").exists():
                    await asyncio.sleep(0.02)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(self.store.get_session("demo").status, SessionStatus.CANCELLED)
        outputs = [r.item for r in self.store.load_items("demo") if r.item.get("type") == "function_call_output"]
        self.assertEqual([item["call_id"] for item in outputs], ["before", "cmd", "after"])
        self.assertTrue(json.loads(outputs[0]["output"])["success"])
        self.assertIn("执行被取消", json.loads(outputs[1]["output"])["error"])
        self.assertIn("已跳过", json.loads(outputs[2]["output"])["error"])
        self.model.assert_awaited_once()
        await asyncio.sleep(2.1)
        self.assertFalse((self.root / "finished").exists())

    async def test_failed_start_does_not_end_existing_turn(self):
        self.store.start_turn("demo", "正在执行")
        with self.assertRaises(SessionStoreError):
            await run_turn(self.paths, "demo", "重复启动")
        self.assertEqual(self.store.get_session("demo").status, SessionStatus.RUNNING)
        self.assertEqual(len(self.store.load_items("demo")), 1)
        self.model.assert_not_awaited()

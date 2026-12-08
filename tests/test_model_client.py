"""使用官方 SDK 和模拟 HTTP 服务验证请求内容、工具往返和取消。"""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import AsyncOpenAI, AuthenticationError

from swe_agent.bootstrap import initialize_app
from swe_agent.config import AppPaths, ConfigError, apply_config_overrides, build_turn_config, load_app_config
from swe_agent.context import TurnContext
from swe_agent.model_client import request_model
from swe_agent.prompt_new import SYSTEM_PROMPT
from swe_agent.session_store import SessionStore
from swe_agent.tools_new.catalog import select_builtin_tools
from swe_agent.tools_new.file_tools import READ_FILE
from swe_agent.tools_new.process import run_process
from swe_agent.tools_new.spec import ToolEnvironment


def response(output, *, status="completed", **fields):
    return httpx.Response(200, json={
        "id": "resp_test", "object": "response", "created_at": 1, "model": "test",
        "parallel_tool_calls": False, "status": status, "output": output, **fields,
    })


class ModelClientTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.paths = AppPaths(self.workspace / "data")
        initialize_app(self.paths)
        defaults = load_app_config(self.paths).session_defaults
        self.key_name = "SWE_AGENT_TEST_CREDENTIAL"
        self.config = apply_config_overrides(defaults, {
            "base_url": "https://example.invalid/custom/v1", "model": "main",
            "compress_model": "summary", "api_key_env": self.key_name,
            "enabled_builtin_tools": ["read_file"],
        })
        self.enterContext(patch.dict(os.environ, {self.key_name: "test-process-key"}))

    def mock_http(self, handler):
        def client(**options):
            http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            return AsyncOpenAI(http_client=http, **options)

        self.enterContext(patch("swe_agent.model_client.AsyncOpenAI", side_effect=client))

    async def test_read_file_round_trip_through_store_and_sdk(self):
        rules = self.workspace / "AGENTS.md"
        rules.write_text("用中文回答。", encoding="utf-8")
        (self.workspace / "note.txt").write_text("今天晴。", encoding="utf-8")
        user = {"role": "user", "content": "读 note.txt，告诉我天气。"}
        reasoning = {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "opaque"}
        call = {
            "type": "function_call", "id": "fc_test", "call_id": "call_weather", "name": "read_file",
            "arguments": json.dumps({"path": "note.txt", "start_line": None, "end_line": None}),
        }
        final = {
            "type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "今天晴。", "annotations": []}],
        }
        requests = []

        def endpoint(request):
            self.assertEqual(str(request.url), "https://example.invalid/custom/v1/responses")
            self.assertEqual(request.headers["Authorization"], "Bearer test-process-key")
            body = json.loads(request.content)
            requests.append(body)
            if len(requests) == 1:
                return response([reasoning, call])
            return response([final], usage={"input_tokens": 12, "output_tokens": 4, "total_tokens": 16})

        self.mock_http(endpoint)
        store = SessionStore(self.paths)
        session = store.create_session("weather", self.workspace, self.config)
        config = build_turn_config(session.config, model="turn-model", reasoning_effort="high")
        catalog = select_builtin_tools(config.enabled_builtin_tools)
        turn_start_id = store.append_item("weather", user)
        context = TurnContext(session, config, self.paths, catalog, store, turn_start_id)

        async def ask():
            items, schemas = await context.build_request()
            return await request_model(config, self.paths, items, tools=schemas)

        first = await ask()
        self.assertEqual(first.output, [reasoning, call])
        store.append_response("weather", first.output)
        requested = first.output[1]
        environment = ToolEnvironment(self.workspace, run_process)
        tool_result = await catalog[requested["name"]].execute(environment, requested["call_id"], requested["arguments"])
        self.assertEqual(tool_result["call_id"], "call_weather")
        self.assertEqual(json.loads(tool_result["output"])["content"], "今天晴。")
        store.append_item("weather", tool_result)
        rules.write_text("下轮生效。", encoding="utf-8")
        followup = {"role": "user", "content": "请只用一句话。"}
        store.append_item("weather", followup)
        second = await ask()
        prefix = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "developer", "content": f"工作目录：{session.workspace_root}\n命令执行环境：宿主机"},
            {"role": "user", "content": f"项目指令（{rules.resolve()}）\n用中文回答。"},
        ]
        self.assertEqual(requests[0], {
            "input": [*prefix, user], "model": "turn-model", "store": False, "tools": [READ_FILE.schema],
            "tool_choice": "auto", "include": ["reasoning.encrypted_content"], "reasoning": {"effort": "high"},
        })
        self.assertEqual(requests[1]["tools"], requests[0]["tools"])
        self.assertEqual(requests[1]["input"], [*prefix, user, reasoning, call, tool_result, followup])
        self.assertEqual((second.status, second.output, second.usage["total_tokens"]), ("completed", [final], 16))

    async def test_summary_uses_separate_model_and_key_from_app_env(self):
        del os.environ[self.key_name]
        self.paths.env_file.write_text(f"{self.key_name}=test-file-key\n", encoding="utf-8-sig")
        config = build_turn_config(self.config, reasoning_effort="high")
        history = [{"role": "user", "content": "总结"}]

        def endpoint(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-file-key")
            self.assertEqual(json.loads(request.content), {"input": history, "model": "summary", "store": False})
            return response([], status="incomplete", incomplete_details={"reason": "max_output_tokens"})

        self.mock_http(endpoint)
        reply = await request_model(config, self.paths, history, tools=[READ_FILE.schema], summary=True)
        self.assertEqual((reply.status, reply.incomplete_reason), ("incomplete", "max_output_tokens"))
        self.assertIsNone(reply.usage)
        self.assertNotIn(self.key_name, os.environ)

    async def test_main_model_defaults_and_failed_response(self):
        error = {"code": "server_error", "message": "test failure"}

        def endpoint(request):
            body = json.loads(request.content)
            for field in ("reasoning", "tools", "tool_choice"):
                self.assertNotIn(field, body)
            return response([], status="failed", error=error)

        self.mock_http(endpoint)
        reply = await request_model(self.config, self.paths, [{"role": "user", "content": "你好"}])
        self.assertEqual((reply.status, reply.error), ("failed", error))

    async def test_missing_key_prevents_request_and_http_error_reaches_caller(self):
        with patch.dict(os.environ, {self.key_name: ""}), patch("swe_agent.model_client.AsyncOpenAI") as client:
            with self.assertRaisesRegex(ConfigError, self.key_name):
                await request_model(self.config, self.paths, [])
            client.assert_not_called()
        self.mock_http(lambda _: httpx.Response(401, json={"error": {"message": "invalid credential"}}))
        with self.assertRaises(AuthenticationError):
            await request_model(self.config, self.paths, [{"role": "user", "content": "你好"}])

    async def test_cancellation_reaches_in_flight_request(self):
        stopped = asyncio.Event()

        async def endpoint(request):
            # 请求到达 HTTP 层后再取消，避免把 SDK 首次加载的耗时算进测试。
            asyncio.get_running_loop().call_soon(task.cancel)
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        self.mock_http(endpoint)
        task = asyncio.create_task(request_model(self.config, self.paths, [{"role": "user", "content": "你好"}]))
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())

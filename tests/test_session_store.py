"""在临时数据库中验证持久化边界、事务和消息隔离，不接入旧执行流程。"""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

from pydantic import ValidationError

import swe_agent.config as config_module
from swe_agent.config import AppPaths, build_turn_config, load_app_config
from swe_agent.session import PendingTurn, SessionStatus
from swe_agent.session_store import (
    TOOL_PREVIEW_CHARS,
    SessionAlreadyExistsError,
    SessionNotFoundError,
    SessionStore,
    SessionStoreError,
    initialize_database,
)


class SessionStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name).resolve()
        # 路径包含 URI 特殊字符，用于验证数据库连接不会误解析文件名。
        self.paths = AppPaths(self.root / "数据 #%目录")
        self.paths.data_dir.mkdir()
        self.workspace = self.root / "project"
        self.workspace.mkdir()
        template = Path(config_module.__file__).with_name("config.example.toml")
        self.paths.config_file.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
        self.config = load_app_config(self.paths).session_defaults
        initialize_database(self.paths)
        self.store = SessionStore(self.paths)

    def create(self, session_id="demo"):
        return self.store.create_session(session_id, self.workspace, self.config)

    def execute_sql(self, sql, parameters=()):
        with closing(sqlite3.connect(self.paths.database_file)) as conn, conn:
            return conn.execute(sql, parameters).fetchall()

    def test_empty_session_round_trip_without_global_config_or_credentials(self):
        self.paths.config_file.unlink()
        session = self.create()
        restored = SessionStore(self.paths).get_session("demo")
        self.assertEqual(restored, session)
        self.assertEqual(restored.workspace_root, self.workspace)
        self.assertEqual(restored.config, self.config)
        self.assertEqual(restored.status, SessionStatus.IDLE)
        self.assertEqual(restored.token_usage, 0)
        self.assertIsNone(restored.pending_turn)
        self.assertIsNone(restored.summary)
        self.assertIsNone(restored.summary_start_id)
        self.assertIsNone(restored.summary_end_id)
        self.assertIsNotNone(restored.created_at.utcoffset())
        self.assertEqual(restored.created_at, restored.updated_at)
        self.assertEqual(self.store.load_items("demo"), [])

    def test_duplicate_and_invalid_creation_leave_original_unchanged(self):
        original = self.create()
        with self.assertRaises(SessionAlreadyExistsError):
            self.create()
        for session_id in ("", " ", " demo"):
            with self.subTest(session_id=session_id), self.assertRaises(ValueError):
                self.create(session_id)
        with self.assertRaises(ValueError):
            self.store.create_session("other", self.root / "missing", self.config)
        self.assertEqual(self.store.list_sessions(), [original])

    def test_unknown_session_operations_do_not_create_it(self):
        operations = (
            lambda: self.store.get_session("missing"),
            lambda: self.store.delete_session("missing"),
            lambda: self.store.load_items("missing"),
            lambda: self.store.update_config("missing", {"max_steps": 2}),
            lambda: self.store.append_item("missing", {"role": "user", "content": "你好"}),
            lambda: self.store.start_turn("missing", "你好"),
            lambda: self.store.add_token_usage("missing", 1),
            lambda: self.store.save_summary("missing", "总结", 1, 1),
        )
        for operation in operations:
            with self.subTest(operation=operation), self.assertRaises(SessionNotFoundError):
                operation()
        self.assertEqual(self.store.list_sessions(), [])

    def test_config_patch_is_persistent_and_atomic(self):
        original = self.create()
        updated = self.store.update_config("demo", {"model": "provider/other", "max_steps": 2})
        self.assertEqual(updated.config.model, "provider/other")
        self.assertEqual(updated.config.max_steps, 2)
        self.assertEqual(updated.config.compress_model, original.config.compress_model)
        self.assertEqual(updated.workspace_root, original.workspace_root)
        self.assertEqual(updated.created_at, original.created_at)
        self.assertGreaterEqual(updated.updated_at, original.updated_at)
        self.assertEqual(original.config, self.config)
        with self.assertRaises(ValidationError):
            self.store.update_config("demo", {"model": "should-not-save", "max_steps": 0})
        with self.assertRaises(ValidationError):
            self.store.update_config("demo", {"unknown_option": 1})
        self.assertEqual(self.store.get_session("demo"), updated)

    def test_list_sessions_paginates_without_history(self):
        self.create("first")
        self.create("second")
        self.store.append_item("first", {"role": "user", "content": "历史"})
        all_sessions = self.store.list_sessions()
        self.assertEqual([session.session_id for session in all_sessions], ["first", "second"])
        self.assertEqual(self.store.list_sessions(limit=1, offset=1), [all_sessions[1]])
        self.assertFalse(hasattr(all_sessions[0], "messages"))

    def test_deleting_parent_removes_its_children_and_their_history(self):
        self.create("other")
        self.create("parent")
        self.store.create_session("child", self.workspace, self.config, parent_session_id="parent")
        for session_id in ("parent", "child", "other"):
            self.store.append_item(session_id, {"role": "user", "content": "保留范围测试"})

        self.store.delete_session("parent")
        self.assertEqual(self.execute_sql("SELECT id FROM sessions"), [("other",)])
        self.assertEqual(self.execute_sql("SELECT session_id FROM messages"), [("other",)])

    def test_delete_checks_running_sessions_again_after_confirmation(self):
        self.create()
        self.store.create_session("child", self.workspace, self.config, parent_session_id="demo")
        targets = self.store.deletion_targets("demo")
        self.store.start_turn("child", "检查文件")
        with self.assertRaisesRegex(SessionStoreError, "正在运行"):
            self.store.delete_session("demo", confirmed=targets)
        with self.assertRaisesRegex(SessionStoreError, "正在运行"):
            self.store.delete_session("child")
        self.assertEqual(len(self.store.load_items("child")), 1)
        self.store.finish_turn("child", SessionStatus.COMPLETED)
        self.store.delete_session("child")
        self.assertEqual(self.store.list_child_sessions("demo"), [])
        self.assertEqual(self.store.get_session("demo").session_id, "demo")

    def test_delete_does_not_include_children_created_during_confirmation(self):
        self.create()
        targets = self.store.deletion_targets("demo")
        self.store.create_session("child", self.workspace, self.config, parent_session_id="demo")
        with self.assertRaisesRegex(SessionStoreError, "重新确认"):
            self.store.delete_session("demo", confirmed=targets)
        self.assertEqual(self.store.get_session("child").parent_session_id, "demo")

    def test_delete_waiting_session_removes_pending_call_and_history(self):
        self.create()
        first = self.store.start_turn("demo", "修改文件")
        call = {"type": "function_call", "name": "write_file", "arguments": "{}", "call_id": "c1"}
        item_id = self.store.append_response("demo", [call])[0]
        self.store.pause_turn("demo", PendingTurn(self.config, first, 1, item_id))
        self.store.delete_session("demo")
        self.assertEqual(self.store.list_sessions(), [])
        self.assertEqual(self.execute_sql("SELECT id FROM messages"), [])

    def test_history_preserves_protocol_fields_and_session_isolation(self):
        self.create("a")
        self.create("b")
        user = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "检查代码"}]}
        response = [
            {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "开始"}]},
            {"type": "function_call", "name": "read_file", "arguments": '{"path":"a"}', "call_id": "c1"},
            {"type": "function_call", "name": "read_file", "arguments": '{"path":"b"}', "call_id": "c2"},
        ]
        results = [
            {"type": "function_call_output", "call_id": "c1", "output": "文件 A"},
            {"type": "function_call_output", "call_id": "c2", "output": "文件 B"},
        ]
        ids = [self.store.append_item("a", user)]
        ids.extend(self.store.append_response("a", response))
        self.store.append_item("b", user)
        ids.extend(self.store.append_item("a", item) for item in results)
        final = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "完成"}]}
        ids.extend(self.store.append_response("a", [final]))

        store = SessionStore(self.paths)
        stored = store.load_items("a")
        self.assertEqual([r.item for r in stored], [user, *response, *results, final])
        self.assertEqual([r.item_id for r in stored], ids)
        self.assertTrue(all(r.session_id == "a" and r.created_at.utcoffset() is not None for r in stored))
        reply = stored[1].response_id
        self.assertIsNotNone(reply)
        self.assertEqual([r.response_id for r in stored[:-1]], [None, reply, reply, reply, reply, None, None])
        self.assertIsNotNone(stored[-1].response_id)
        self.assertNotEqual(stored[-1].response_id, reply)
        self.assertEqual(store.load_items("a", after_id=ids[0], through_id=ids[1]), [stored[1]])
        self.assertEqual(store.load_items("a", limit=1), stored[:1])
        self.assertEqual(store.load_items("a", after_id=ids[-1]), [])

    def test_failed_response_rolls_back_previous_items(self):
        original = self.create()
        response = [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [object()]},
        ]
        with self.assertRaises(TypeError):
            self.store.append_response("demo", response)
        self.assertEqual(self.store.load_items("demo"), [])
        self.assertEqual(self.store.get_session("demo"), original)

    def test_tool_output_preview_and_scoped_range_read(self):
        self.create("a")
        self.create("b")
        short = {"type": "function_call_output", "call_id": "c1", "output": "甲" * TOOL_PREVIEW_CHARS}
        long = {**short, "call_id": "c2", "output": short["output"] + "中🙂文"}
        short_id = self.store.append_item("a", short)
        long_id = self.store.append_item("a", long)
        store = SessionStore(self.paths)
        small, large = store.load_items("a", preview=True)
        self.assertFalse(small.output_is_preview)
        self.assertEqual(small.item, short)
        self.assertTrue(large.output_is_preview)
        self.assertEqual(large.item, {**long, "output": short["output"]})
        self.assertEqual(store.load_items("a", after_id=short_id)[0].item, long)
        self.assertEqual(store.read_tool_output("a", short_id, limit=1), "甲")
        self.assertEqual(store.read_tool_output("a", long_id, offset=TOOL_PREVIEW_CHARS, limit=2), "中🙂")
        self.assertEqual(store.read_tool_output("a", long_id, offset=len(long["output"])), "")
        with self.assertRaises(ValueError):
            store.read_tool_output("b", long_id)
        with_nul = {**long, "output": short["output"] + "\0末尾"}
        nul_id = store.append_item("a", with_nul)
        self.assertEqual(store.read_tool_output("a", nul_id, offset=TOOL_PREVIEW_CHARS), "\0末尾")

    def test_invalid_messages_do_not_change_history_or_session(self):
        original = self.create()
        for message in (
            {"role": "system", "content": "动态系统提示词不属于历史"},
            {"role": "user"},
            {"role": "tool", "content": "缺少调用 ID"},
            {"role": "user", "content": object()},
            {"role": "user", "content": float("nan")},
        ):
            with self.subTest(message=message), self.assertRaises((TypeError, ValueError)):
                self.store.append_item("demo", message)
        self.assertEqual(self.store.load_items("demo"), [])
        self.assertEqual(self.store.get_session("demo"), original)

    def test_message_and_session_timestamp_roll_back_together(self):
        original = self.create()
        # 在第二条写操作故意触发错误，确认前面的消息插入也被回滚。
        self.execute_sql("""CREATE TRIGGER fail_update BEFORE UPDATE ON sessions
            BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
        with self.assertRaises(SessionStoreError):
            self.store.append_item("demo", {"role": "user", "content": "不应写入"})
        self.assertEqual(self.store.load_items("demo"), [])
        self.assertEqual(self.store.get_session("demo"), original)

    def test_start_and_finish_turn(self):
        self.create()
        for status in (SessionStatus.COMPLETED, SessionStatus.FAILED, SessionStatus.CANCELLED):
            first = self.store.start_turn("demo", "检查文件")
            self.assertEqual(self.store.get_session("demo").status, SessionStatus.RUNNING)
            question = self.store.load_items("demo")[-1]
            self.assertEqual(question.item_id, first)
            self.assertEqual(question.item, {"role": "user", "content": "检查文件"})
            self.store.finish_turn("demo", status)
            self.assertEqual(self.store.get_session("demo").status, status)

    def test_start_rolls_back_status_when_question_cannot_be_saved(self):
        original = self.create()
        self.execute_sql("""CREATE TRIGGER fail_insert BEFORE INSERT ON messages
            BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
        with self.assertRaises(SessionStoreError):
            self.store.start_turn("demo", "不会写入")
        self.assertEqual(self.store.get_session("demo"), original)

    def test_reopen_and_resume_from_middle_of_reply(self):
        self.create()
        first = self.store.start_turn("demo", "读文件，修改，再读一次")
        read = {"type": "function_call", "name": "read_file", "arguments": "{}", "call_id": "c1"}
        write = {"type": "function_call", "name": "write_file", "arguments": '{"path":"a"}', "call_id": "c2"}
        last = {**read, "call_id": "c3"}
        ids = self.store.append_response("demo", [read, write, {"type": "reasoning", "summary": []}, last])
        self.store.append_item("demo", {"type": "function_call_output", "call_id": "c1", "output": "原文"})
        config = build_turn_config(self.config, model="temporary", reasoning_effort="high")
        pending = PendingTurn(config, first, steps=2, pending_call_item_id=ids[1])
        self.store.pause_turn("demo", pending)
        self.store.update_config("demo", {"model": "next-turn"})

        store = SessionStore(self.paths)
        waiting = store.get_session("demo")
        self.assertEqual(waiting.status, SessionStatus.WAITING_APPROVAL)
        self.assertEqual(waiting.pending_turn, pending)
        with self.assertRaises(SessionStoreError):
            store.start_turn("demo", "不能插入新问题")
        with self.assertRaises(SessionStoreError):
            store.resume_turn("demo", "c3")
        self.assertEqual(store.get_session("demo"), waiting)
        self.assertEqual(len(store.load_items("demo")), 6)

        restored = store.resume_turn("demo", "c2")
        self.assertEqual(restored, pending)
        running = store.get_session("demo")
        self.assertEqual(running.status, SessionStatus.RUNNING)
        self.assertIsNone(running.pending_turn)
        self.assertEqual(running.config.model, "next-turn")
        store.append_response("demo", [{**read, "call_id": "later"}])
        calls = store.load_remaining_calls("demo", restored.pending_call_item_id)
        self.assertEqual([r.item_id for r in calls], [ids[1], ids[3]])
        self.assertEqual([r.item for r in calls], [write, last])

    def test_pause_requires_a_call_in_this_session_and_cancel_clears_it(self):
        self.create("a")
        self.create("b")
        first = self.store.start_turn("a", "修改文件")
        call = {"type": "function_call", "name": "write_file", "arguments": "{}", "call_id": "c1"}
        other = self.store.append_response("b", [call])[0]
        for invalid in (first, other):
            with self.assertRaises(SessionStoreError):
                self.store.pause_turn("a", PendingTurn(self.config, first, 1, invalid))
            self.assertEqual(self.store.get_session("a").status, SessionStatus.RUNNING)
        current = self.store.append_response("a", [call])[0]
        self.store.pause_turn("a", PendingTurn(self.config, first, 1, current))
        self.store.finish_turn("a", SessionStatus.CANCELLED)
        session = self.store.get_session("a")
        self.assertEqual(session.status, SessionStatus.CANCELLED)
        self.assertIsNone(session.pending_turn)

    def test_concurrent_start_and_resume_only_succeed_once(self):
        self.create()

        def race(operation, expected_error):
            ready = Barrier(2)

            def attempt():
                store = SessionStore(self.paths)
                ready.wait(timeout=5)
                try:
                    return operation(store)
                except SessionStoreError as exc:
                    self.assertIn(expected_error, str(exc))
                    return None

            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks = [pool.submit(attempt) for _ in range(2)]
                results = [task.result() for task in tasks]
            successes = [result for result in results if result is not None]
            self.assertEqual(len(successes), 1)
            return successes[0]

        first = race(lambda store: store.start_turn("demo", "修改文件"), "已有未结束的任务")
        self.assertEqual(len(self.store.load_items("demo")), 1)
        call = {"type": "function_call", "name": "write_file", "arguments": "{}", "call_id": "c1"}
        item_id = self.store.append_response("demo", [call])[0]
        pending = PendingTurn(self.config, first, 1, item_id)
        self.store.pause_turn("demo", pending)
        restored = race(lambda store: store.resume_turn("demo", "c1"), "没有待批调用")
        self.assertEqual(restored, pending)

    def test_token_usage_accumulates_without_changing_status(self):
        self.create()
        self.store.add_token_usage("demo", 10)
        self.store.add_token_usage("demo", 5)
        for invalid in (-1, True):
            with self.assertRaises(ValueError):
                self.store.add_token_usage("demo", invalid)
        session = self.store.get_session("demo")
        self.assertEqual(session.token_usage, 15)
        self.assertEqual(session.status, SessionStatus.IDLE)

    def test_summary_range_is_saved_atomically_without_modifying_history(self):
        self.create("a")
        self.create("b")
        first = self.store.append_item("a", {"role": "user", "content": "问题"})
        other = self.store.append_item("b", {"role": "user", "content": "其他问题"})
        last, = self.store.append_response("a", [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "回答"}]}
        ])
        original_history = self.store.load_items("a")
        session = self.store.save_summary("a", "已有结论", first, last)
        self.assertEqual((session.summary_start_id, session.summary_end_id), (first, last))
        self.assertEqual(session.summary, "已有结论")
        for start, end in ((last, first), (first, other), (first, last + 100)):
            with self.subTest(start=start, end=end), self.assertRaises(ValueError):
                self.store.save_summary("a", "不能写入", start, end)
        self.assertEqual(self.store.get_session("a"), session)
        self.assertEqual(self.store.load_items("a"), original_history)

    def test_invalid_pagination_is_rejected(self):
        self.create()
        for arguments in ({"limit": 0}, {"offset": -1}, {"limit": True}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.store.list_sessions(**arguments)
        for arguments in ({"limit": 0}, {"after_id": -1}, {"through_id": -1}):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                self.store.load_items("demo", **arguments)

    def test_initialization_is_repeatable_and_keeps_saved_data(self):
        self.create()
        self.store.append_item("demo", {"role": "user", "content": "保留"})
        before = self.store.get_session("demo")
        history = self.store.load_items("demo")
        initialize_database(self.paths)
        self.assertEqual(self.store.get_session("demo"), before)
        self.assertEqual(self.store.load_items("demo"), history)

    def test_missing_database_is_not_created_by_ordinary_connections(self):
        paths = AppPaths(self.root / "uninitialized")
        with self.assertRaises(SessionStoreError):
            SessionStore(paths)
        self.assertFalse(paths.data_dir.exists())
        paths.data_dir.mkdir()
        with self.assertRaises(SessionStoreError):
            SessionStore(paths)
        self.assertFalse(paths.database_file.exists())
        # 构造后文件丢失也不能让下一次连接自动建库。
        self.paths.database_file.unlink()
        with self.assertRaises(SessionStoreError):
            self.store.list_sessions()
        self.assertFalse(self.paths.database_file.exists())

    def test_initialization_does_not_create_parent_directory(self):
        paths = AppPaths(self.root / "missing")
        with self.assertRaises(SessionStoreError):
            initialize_database(paths)
        self.assertFalse(paths.data_dir.exists())

    def test_old_schema_is_rejected_and_unchanged(self):
        paths = AppPaths(self.root / "legacy")
        paths.data_dir.mkdir()
        with closing(sqlite3.connect(paths.database_file)) as conn, conn:
            conn.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
            conn.execute("INSERT INTO sessions VALUES ('legacy')")
        for operation in (lambda: SessionStore(paths), lambda: initialize_database(paths)):
            with self.assertRaises(SessionStoreError):
                operation()
        with closing(sqlite3.connect(paths.database_file)) as conn:
            self.assertEqual(conn.execute("SELECT * FROM sessions").fetchall(), [("legacy",)])

    def test_missing_table_and_invalid_file_are_rejected(self):
        self.execute_sql("DROP TABLE messages")
        with self.assertRaises(SessionStoreError):
            SessionStore(self.paths)
        paths = AppPaths(self.root / "invalid")
        paths.data_dir.mkdir()
        paths.database_file.write_text("not a database", encoding="utf-8")
        with self.assertRaises(SessionStoreError):
            SessionStore(paths)

    def test_invalid_saved_config_is_reported_without_fallback(self):
        self.create()
        self.execute_sql("UPDATE sessions SET config_json = '{}' WHERE id = 'demo'")
        with self.assertRaisesRegex(SessionStoreError, "Invalid stored session"):
            self.store.get_session("demo")

    def test_foreign_key_relationship_prevents_orphan_messages(self):
        self.create()
        self.store.append_item("demo", {"role": "user", "content": "历史"})
        with closing(sqlite3.connect(self.paths.database_file)) as conn, conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("DELETE FROM sessions WHERE id = 'demo'")
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()

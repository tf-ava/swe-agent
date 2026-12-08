"""用本地 Linux 镜像验证沙箱。运行前设置 SWE_AGENT_TEST_IMAGE 为已准备好的镜像名。"""

import asyncio
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from swe_agent.sandbox import DockerSandbox


IMAGE = os.environ.get("SWE_AGENT_TEST_IMAGE")


@unittest.skipUnless(IMAGE, "需要指定本地测试镜像 SWE_AGENT_TEST_IMAGE")
class DockerSandboxTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def sandbox(self, **options):
        sandbox = DockerSandbox(self.root, IMAGE, **options)
        self.addAsyncCleanup(sandbox.close)
        return sandbox

    def assert_removed(self, name):
        containers = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"name={name}"], text=True, timeout=10,
        )
        self.assertEqual(containers.strip(), "")

    async def test_read_only_workdir_and_reuse(self):
        sandbox = self.sandbox()
        folder = self.root / "项目 目录"
        folder.mkdir()
        (folder / "note.txt").write_text("hello", encoding="utf-8")
        with self.assertRaises(ValueError):
            await sandbox.run_process("pwd", cwd=self.root.parent, timeout=10)
        self.assertIsNone(sandbox._container)
        first = await sandbox.run_process(
            "pwd && cat note.txt > /tmp/note && ls /sys/class/net", cwd=folder, timeout=10,
        )
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(first.stdout.splitlines(), ["/workspace/项目 目录", "lo"])
        name = sandbox._container

        second = await sandbox.run_process(["cat", "/tmp/note"], cwd=self.root, timeout=10)
        self.assertEqual(second.stdout, "hello")
        denied = await sandbox.run_process("touch blocked", cwd=self.root, timeout=10)
        self.assertNotEqual(denied.returncode, 0)
        self.assertFalse((self.root / "blocked").exists())
        await sandbox.close()
        self.assert_removed(name)

    async def test_cancel_during_startup_removes_container(self):
        sandbox = self.sandbox()
        task = asyncio.create_task(sandbox.run_process("pwd", cwd=self.root, timeout=10))
        await asyncio.sleep(0)
        name = sandbox._container
        self.assertIsNotNone(name)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assert_removed(name)

    async def test_timeout_removes_container_and_next_command_starts_another(self):
        sandbox = self.sandbox(read_only=False)
        result = await sandbox.run_process("echo ok > note", cwd=self.root, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root / "note").read_text().strip(), "ok")
        name = sandbox._container
        with self.assertRaises(TimeoutError):
            await sandbox.run_process("sleep 30", cwd=self.root, timeout=1)
        self.assert_removed(name)
        result = await sandbox.run_process(["cat", "note"], cwd=self.root, timeout=10)
        self.assertEqual(result.stdout.strip(), "ok")

    async def test_cancel_stops_running_container(self):
        sandbox = self.sandbox(read_only=False)
        task = asyncio.create_task(sandbox.run_process("touch started && sleep 30", cwd=self.root, timeout=40))
        try:
            async with asyncio.timeout(15):
                while not (self.root / "started").exists():
                    await asyncio.sleep(0.05)
            name = sandbox._container
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assert_removed(name)

    async def test_missing_image_does_not_run_command_on_host(self):
        sandbox = DockerSandbox(self.root, "swe-agent-missing-image:invalid")
        self.addAsyncCleanup(sandbox.close)
        with self.assertRaisesRegex(RuntimeError, "无法启动沙箱"):
            await sandbox.run_process("echo error > unexpected", cwd=self.root, timeout=10)
        self.assertFalse((self.root / "unexpected").exists())

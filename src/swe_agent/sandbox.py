"""在本地 Docker 的 Linux 容器中按顺序执行本轮命令。"""

import asyncio
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from subprocess import CompletedProcess
from uuid import uuid4

from swe_agent.tools_new.process import run_process as run_local


CONTAINER_WORKSPACE = PurePosixPath("/workspace")


async def _manage_container(command: list[str], action: str) -> None:
    # 创建和删除都要等 Docker 返回，避免取消时容器还没创建就开始清理。
    task = asyncio.create_task(run_local(command, cwd=Path.cwd(), timeout=30))
    try:
        result = await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise
    except TimeoutError as exc:
        raise RuntimeError(f"{action}超时") from exc
    except OSError as exc:
        raise RuntimeError(f"无法{action}，请检查 Docker：{exc}") from exc
    if result.returncode:
        raise RuntimeError(f"无法{action}：{result.stderr.strip()}")


class DockerSandbox:
    def __init__(
        self, workspace_root: Path, image: str, *, read_only: bool = True, network: bool = False,
    ):
        self.workspace_root = workspace_root.resolve(strict=True)
        self.image = image
        self.read_only = read_only
        self.network = network
        self._container: str | None = None

    async def _start(self) -> str:
        name = f"swe-agent-{uuid4().hex}"
        # --mount 按 CSV 解析，目录名可能含逗号或引号。
        source = str(self.workspace_root).replace('"', '""')
        mount = f'type=bind,"source={source}",target={CONTAINER_WORKSPACE}'
        if self.read_only:
            mount += ",readonly"

        # 保持 shell 的标准输入打开，让容器等待后续的 docker exec。
        command = [
            "docker", "run", "-di", "--init", "--rm", "--pull=never", "--name", name,
            "--mount", mount, "--workdir", str(CONTAINER_WORKSPACE), "--entrypoint", "/bin/sh",
        ]
        if not self.network:
            command.extend(["--network", "none"])
        command.extend(["--", self.image, "-s"])

        self._container = name
        await _manage_container(command, "启动沙箱")
        return name

    async def run_process(
        self, command: str | Sequence[str], *, cwd: Path, timeout: int,
    ) -> CompletedProcess[str]:
        directory = (self.workspace_root / cwd).resolve()
        relative = directory.relative_to(self.workspace_root)
        workdir = str(CONTAINER_WORKSPACE.joinpath(*relative.parts))
        args = ["/bin/sh", "-c", command] if isinstance(command, str) else list(command)
        try:
            name = self._container or await self._start()
            result = await run_local(
                ["docker", "exec", "--workdir", workdir, name, *args],
                cwd=Path.cwd(), timeout=timeout,
            )
        except (asyncio.CancelledError, OSError, RuntimeError) as exc:
            # 停掉本机的 docker exec 后，容器内的进程可能仍在运行。
            try:
                await self.close()
            except RuntimeError as cleanup_error:
                if isinstance(exc, asyncio.CancelledError):
                    raise exc from cleanup_error
                raise RuntimeError(f"{exc or type(exc).__name__}。{cleanup_error}") from exc
            raise
        return CompletedProcess(command, result.returncode, result.stdout, result.stderr)

    async def close(self) -> None:
        if self._container is None:
            return
        # 删除失败时报告容器名，后续命令也不能复用这个可能仍有进程运行的容器。
        name = self._container
        self._container = None
        await _manage_container(["docker", "rm", "-f", name], f"删除沙箱 {name}")

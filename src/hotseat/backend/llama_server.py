"""One llama-server process serving one model."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import subprocess
import time
from pathlib import Path

import httpx

from ..downloader import ModelFiles
from ..registry import ModelSpec
from .procutil import bind_to_hotseat, popen_kwargs

log = logging.getLogger(__name__)


class BackendStartError(RuntimeError):
    pass


def free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class LlamaServer:
    def __init__(
        self,
        spec: ModelSpec,
        files: ModelFiles,
        command: list[str],
        host: str,
        port: int,
        log_dir: Path,
        slot_save_dir: Path | None = None,
        *,
        runner=None,
        model_args: list[str] | None = None,
        dropped: list[str] = (),
        runner_info=None,
    ):
        self.spec = spec
        self.files = files
        self.command = command
        self.runner = runner                  # hotseat.runners.Runner (None: a bare command)
        self.runner_info = runner_info        # its version and backend, if known
        self.model_args = list(spec.args) if model_args is None else list(model_args)
        self.dropped = list(dropped)          # model flags this runner doesn't know, left out
        self.host = host
        self.port = port
        self.log_file = log_dir / f"{spec.id}.log"
        self.slot_save_dir = slot_save_dir
        self.proc: subprocess.Popen | None = None
        self.started_at: float | None = None
        self._log = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def args(self) -> list[str]:
        a = [
            *self.command,
            "-m", str(self.files.model),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(self.spec.ctx),
            "--alias", self.spec.id,
            "--jinja",
        ]
        if self.files.mmproj is not None:
            a += ["--mmproj", str(self.files.mmproj)]
        if self.slot_save_dir is not None:
            self.slot_save_dir.mkdir(parents=True, exist_ok=True)
            a += ["--slot-save-path", str(self.slot_save_dir)]
        return a + self.model_args

    async def start(self, timeout: float) -> None:
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_file, "ab")
        args = self.args()
        head = f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {subprocess.list2cmdline(args)}\n"
        if self.runner is not None:
            info = self.runner_info
            head += f"=== runner {self.runner.name} ({self.runner.kind}" + (
                f", {info.version}, {info.backend}" if info is not None and info.version else "") + ")\n"
        if self.dropped:
            head += f"=== left out (this runner doesn't know them): {' '.join(self.dropped)}\n"
        self._log.write(head.encode())
        self._log.flush()
        log.info("starting %s on port %d", self.spec.id, self.port)
        env = None
        if self.runner is not None and self.runner.env:
            env = {**os.environ, **self.runner.env}
            self._log.write(f"=== environment: {' '.join(f'{k}={v}' for k, v in self.runner.env.items())}\n".encode())
            self._log.flush()
        self.proc = subprocess.Popen(
            args, stdout=self._log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **popen_kwargs()
        )
        bind_to_hotseat(self.proc)
        t0 = time.monotonic()
        try:
            await self._wait_healthy(timeout)
        except BaseException:
            self._kill()
            raise
        self.started_at = time.monotonic()
        log.info("%s ready in %.1fs", self.spec.id, self.started_at - t0)

    async def _wait_healthy(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=5) as client:
            while True:
                rc = self.proc.poll()
                if rc is not None:
                    raise BackendStartError(
                        f"llama-server for {self.spec.id} exited with code {rc}:\n{self.log_tail()}"
                    )
                try:
                    r = await client.get(self.base_url + "/health")
                    if r.status_code == 200:
                        return
                except httpx.TransportError:
                    pass
                if time.monotonic() > deadline:
                    raise BackendStartError(f"{self.spec.id} did not become healthy within {timeout:.0f}s")
                await asyncio.sleep(0.25)

    def log_tail(self, lines: int = 20) -> str:
        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    async def stop(self, grace: float = 10) -> None:
        if self.alive:
            log.info("stopping %s", self.spec.id)
            self.proc.terminate()
            try:
                await asyncio.to_thread(self.proc.wait, grace)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                await asyncio.to_thread(self.proc.wait)
        self._close_log()

    def _kill(self) -> None:
        if self.alive:
            self.proc.kill()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        self._close_log()

    def _close_log(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

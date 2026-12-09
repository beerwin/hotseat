"""Owns the llama-server processes: a pinned router slot and one swappable main (GPU) slot."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from .backend.llama_server import LlamaServer, free_port
from .config import HarnessConfig
from .downloader import ModelFiles, ensure_downloaded
from .registry import ModelSpec, Registry

log = logging.getLogger(__name__)

ServerFactory = Callable[[ModelSpec, ModelFiles, int], LlamaServer]


@dataclass
class Lease:
    model_id: str
    base_url: str
    main: bool
    released: bool = False


class ModelManager:
    """Requests take a lease on a model. The main slot only swaps when no lease on it is held;
    a request for another model makes new requests for the loaded one queue behind it."""

    def __init__(
        self,
        cfg: HarnessConfig,
        registry: Registry,
        *,
        server_factory: ServerFactory | None = None,
        reap_interval_s: float = 15,
    ):
        self.cfg = cfg
        self.registry = registry
        self._factory = server_factory or self._default_factory
        self._reap_interval = reap_interval_s
        self._router: LlamaServer | None = None
        self._router_lock = asyncio.Lock()
        self._main: LlamaServer | None = None
        self._cond = asyncio.Condition()
        self._inflight = 0
        self._swapping: str | None = None
        self._waiting: Counter[str] = Counter()
        self._last_used = time.monotonic()
        self._reaper: asyncio.Task | None = None
        self.loads = 0

    # ---- lifecycle -------------------------------------------------------

    def _default_factory(self, spec: ModelSpec, files: ModelFiles, port: int) -> LlamaServer:
        return LlamaServer(
            spec, files, self.cfg.llama_server_command(), self.cfg.backend_host, port, self.cfg.log_path
        )

    def _files(self, spec: ModelSpec) -> ModelFiles:
        return ensure_downloaded(spec, self.cfg.models_path, allow_download=self.cfg.auto_download)

    async def _spawn(self, spec: ModelSpec) -> LlamaServer:
        files = await asyncio.to_thread(self._files, spec)
        srv = self._factory(spec, files, free_port(self.cfg.backend_host))
        await srv.start(self.cfg.startup_timeout_s)
        return srv

    async def start(self) -> None:
        if self.cfg.preload_router:
            try:
                await self.ensure_router()
            except Exception:
                log.exception("router model failed to start; classification falls back to rules")
        self._reaper = asyncio.create_task(self._reap_loop())

    async def shutdown(self) -> None:
        if self._reaper:
            self._reaper.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reaper
        for srv in (self._main, self._router):
            if srv is not None:
                await srv.stop()
        self._main = self._router = None

    # ---- router slot -----------------------------------------------------

    async def ensure_router(self) -> LlamaServer:
        async with self._router_lock:
            if self._router is None or not self._router.alive:
                self._router = await self._spawn(self.registry.router)
            return self._router

    # ---- main slot -------------------------------------------------------

    @property
    def main_id(self) -> str | None:
        return self._main.spec.id if self._main is not None and self._main.alive else None

    async def acquire(self, model_id: str) -> Lease:
        spec = self.registry.get(model_id)
        if spec.role == "router":
            srv = await self.ensure_router()
            return Lease(spec.id, srv.base_url, main=False)

        async with self._cond:
            self._waiting[model_id] += 1
            try:
                while True:
                    if self._swapping is None:
                        matches = self.main_id == model_id
                        others = any(m != model_id for m in self._waiting)
                        if matches and not others:
                            self._inflight += 1
                            return Lease(model_id, self._main.base_url, main=True)
                        if self._inflight == 0 and not matches:
                            self._swapping = model_id
                            break
                    await self._cond.wait()
            finally:
                self._waiting[model_id] -= 1
                if not self._waiting[model_id]:
                    del self._waiting[model_id]

        # We own the slot: swap outside the lock so other leases can still be released.
        try:
            old, self._main = self._main, None
            if old is not None:
                await old.stop()
            srv = await self._spawn(spec)
        except BaseException:
            async with self._cond:
                self._swapping = None
                self._cond.notify_all()
            raise
        async with self._cond:
            self._main = srv
            self._swapping = None
            self._inflight += 1
            self._last_used = time.monotonic()
            self.loads += 1
            self._cond.notify_all()
        return Lease(model_id, srv.base_url, main=True)

    async def release(self, lease: Lease) -> None:
        if lease.released:
            return
        lease.released = True
        if not lease.main:
            return
        async with self._cond:
            self._inflight -= 1
            self._last_used = time.monotonic()
            self._cond.notify_all()

    @contextlib.asynccontextmanager
    async def use(self, model_id: str):
        lease = await self.acquire(model_id)
        try:
            yield lease
        finally:
            await self.release(lease)

    def crash_report(self, model_id: str) -> str | None:
        """If the process serving model_id has died, say so with the end of its log."""
        for srv in (self._main, self._router):
            if srv is not None and srv.spec.id == model_id and srv.proc is not None and not srv.alive:
                return f"llama-server for {model_id} exited with code {srv.proc.returncode}:\n{srv.log_tail(12)}"
        return None

    # ---- idle unload -----------------------------------------------------

    async def reap_idle(self) -> bool:
        async with self._cond:
            if self._main is None or self._swapping or self._inflight or self._waiting:
                return False
            if time.monotonic() - self._last_used < self.cfg.idle_ttl_s:
                return False
            srv, self._main = self._main, None
            self._swapping = "(unload)"
        try:
            log.info("unloading idle %s", srv.spec.id)
            await srv.stop()
        finally:
            async with self._cond:
                self._swapping = None
                self._cond.notify_all()
        return True

    async def _reap_loop(self) -> None:
        while True:
            await asyncio.sleep(self._reap_interval)
            try:
                await self.reap_idle()
            except Exception:
                log.exception("idle reaper failed")

    def status(self) -> dict:
        def info(srv: LlamaServer | None) -> dict | None:
            if srv is None:
                return None
            return {
                "model": srv.spec.id,
                "alive": srv.alive,
                "url": srv.base_url,
                "uptime_s": round(time.monotonic() - srv.started_at, 1) if srv.started_at else None,
            }

        return {
            "router": info(self._router),
            "main": info(self._main),
            "swapping_to": self._swapping,
            "inflight": self._inflight,
            "waiting": dict(self._waiting),
            "idle_s": round(time.monotonic() - self._last_used, 1),
            "loads": self.loads,
        }

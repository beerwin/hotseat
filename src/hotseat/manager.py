"""Owns the llama-server processes: a pinned router slot and one swappable main (GPU) slot."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from .backend.kvcache import KVCache
from .backend.llama_server import BackendStartError, LlamaServer, free_port
from .config import HotseatConfig
from .downloader import ModelFiles, ModelNotDownloaded, ensure_downloaded
from .registry import ModelSpec, Registry
from .runners import RunnerProbe, filter_args

log = logging.getLogger(__name__)

ServerFactory = Callable[[ModelSpec, ModelFiles, int], LlamaServer]


@dataclass
class Lease:
    model_id: str
    base_url: str
    main: bool
    released: bool = False


def _plain_program(cfg: HotseatConfig) -> str | None:
    """The llama_server program (models on a runner that is just it keep their caches' signatures)."""
    try:
        return cfg.llama_server_command()[-1]
    except FileNotFoundError:
        return None


class ModelManager:
    """Requests take a lease on a model. The main slot only swaps when no lease on it is held;
    a request for another model makes new requests for the loaded one queue behind it."""

    def __init__(
        self,
        cfg: HotseatConfig,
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
        self._busy: str | None = None            # exclusive work holding the main slot (a picture)
        self._last_used = time.monotonic()
        self._reaper: asyncio.Task | None = None
        self.loads = 0
        self.kv = KVCache(cfg.kv_cache_path, _plain_program(cfg)) if cfg.save_kv_cache else None
        self.probe = RunnerProbe(cfg.runner_info_file)   # versions and flags of runner builds

    # ---- lifecycle -------------------------------------------------------

    def _default_factory(self, spec: ModelSpec, files: ModelFiles, port: int, runner=None) -> LlamaServer:
        """A server for the model on `runner` (default: the first it may use), with the flags that runner
        knows."""
        runner = runner or self.cfg.runners_for(spec)[0]
        info = self.probe.info(runner)
        args, dropped = filter_args(spec.args_for(runner), info.flags)
        if dropped:
            log.info("%s on %s: leaving out flags it doesn't know: %s", spec.id, runner.name, " ".join(dropped))
        return LlamaServer(
            spec, files, runner.command, self.cfg.backend_host, port, self.cfg.log_path,
            slot_save_dir=self.kv.dir_for(spec.id) if self.kv else None,
            runner=runner, model_args=args, dropped=dropped, runner_info=info,
        )

    def _files(self, spec: ModelSpec) -> ModelFiles:
        return ensure_downloaded(spec, self.cfg.models_path, allow_download=self.cfg.auto_download)

    async def _spawn(self, spec: ModelSpec, vision: bool = True) -> LlamaServer:
        files = await asyncio.to_thread(self._files, spec)
        if not vision and files.mmproj is not None:
            files = ModelFiles(files.model, None)  # text only: less VRAM, and the KV cache can be saved
        if self._factory != self._default_factory:      # tests: their own server factory
            srv = self._factory(spec, files, free_port(self.cfg.backend_host))
            await srv.start(self.cfg.startup_timeout_s)
        else:
            runners = await asyncio.to_thread(self.cfg.runners_for, spec, files.mmproj is not None)
            for i, runner in enumerate(runners):
                srv = await asyncio.to_thread(self._default_factory, spec, files, free_port(self.cfg.backend_host), runner)
                try:
                    await srv.start(self.cfg.startup_timeout_s)
                    break
                except BackendStartError as e:
                    if i == len(runners) - 1:
                        raise
                    log.warning("%s failed to start on %s; trying %s next: %s", spec.id, runner.name,
                                runners[i + 1].name, str(e).splitlines()[0])
        if self.kv:
            try:
                await self.kv.restore(srv)
            except Exception:
                log.exception("%s: restoring its KV cache failed", spec.id)
        return srv

    async def _retire(self, srv: LlamaServer) -> None:
        """Stop a model, saving its KV cache first."""
        if self.kv and srv.alive:
            try:
                await self.kv.save(srv)
            except Exception:
                log.exception("%s: saving its KV cache failed", srv.spec.id)
        await srv.stop()

    async def start(self) -> None:
        if self.cfg.preload_router:
            try:
                await self.ensure_router()
            except ModelNotDownloaded as e:     # a new workspace: nothing downloaded yet
                log.warning("%s; until then, classification falls back to rules", e)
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
                await self._retire(srv)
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

    def _wants_vision(self, spec: ModelSpec, vision: bool) -> bool:
        has_vision = bool(spec.mmproj or spec.mmproj_path)
        return has_vision and (vision or not self.cfg.load_vision_on_demand)

    async def acquire(self, model_id: str, vision: bool = False) -> Lease:
        """Lease the model. `vision`: the request has images, so the model's vision file must be
        loaded (with load_vision_on_demand it is otherwise left out)."""
        spec = self.registry.get(model_id)
        if spec.role == "router":
            srv = await self.ensure_router()
            return Lease(spec.id, srv.base_url, main=False)

        vision = self._wants_vision(spec, vision)
        key = f"{model_id}+vision" if vision else model_id
        async with self._cond:
            self._waiting[key] += 1
            try:
                while True:
                    if self._swapping is None:
                        loaded = self._main if self.main_id == model_id else None
                        matches = loaded is not None and (not vision or loaded.files.mmproj is not None)
                        others = any(k != key for k in self._waiting)
                        if matches and not others:
                            self._inflight += 1
                            return Lease(model_id, self._main.base_url, main=True)
                        if self._inflight == 0 and not matches:
                            self._swapping = key
                            break
                    await self._cond.wait()
            finally:
                self._waiting[key] -= 1
                if not self._waiting[key]:
                    del self._waiting[key]

        # We own the slot: swap outside the lock so other leases can still be released.
        try:
            old, self._main = self._main, None
            if old is not None:
                await self._retire(old)
            srv = await self._spawn(spec, vision)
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

    @contextlib.asynccontextmanager
    async def exclusive(self, label: str):
        """Take the main slot for other heavy work (making a picture): wait for requests on the loaded
        model to finish, unload it, and keep models from loading until the work is done. Requests that
        arrive meanwhile wait, as they would for a model swap."""
        async with self._cond:
            self._waiting[label] += 1
            try:
                while self._swapping is not None or self._inflight:
                    await self._cond.wait()
                self._swapping = label
            finally:
                self._waiting[label] -= 1
                if not self._waiting[label]:
                    del self._waiting[label]
        self._busy = label
        try:
            old, self._main = self._main, None
            if old is not None:
                log.info("unloading %s for %s", old.spec.id, label)
                await self._retire(old)
            yield
        finally:
            self._busy = None
            async with self._cond:
                self._swapping = None
                self._last_used = time.monotonic()
                self._cond.notify_all()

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
    async def use(self, model_id: str, vision: bool = False):
        lease = await self.acquire(model_id, vision)
        try:
            yield lease
        finally:
            await self.release(lease)

    async def failure_detail(self, model_id: str, exc: Exception, wait_s: float = 10) -> str:
        """Why the connection to model_id's llama-server broke. A crashing process can take seconds
        to exit (on Windows, error reporting holds it while it writes a dump), so wait for it first;
        then say how it died, or that it is still running."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait_s
        while True:
            report = self.crash_report(model_id)
            srv = next((s for s in (self._main, self._router) if s is not None and s.spec.id == model_id), None)
            if report or srv is None or not srv.alive or loop.time() >= deadline:
                break
            await asyncio.sleep(0.25)
        if report:
            return report
        what = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        if srv is None:
            return f"lost the connection to llama-server for {model_id} ({what})."
        return (f"lost the connection to llama-server for {model_id} ({what}); it is still running.\n"
                f"{srv.log_tail(12)}")

    def crash_report(self, model_id: str) -> str | None:
        """If the process serving model_id has died, say so with the end of its log."""
        for srv in (self._main, self._router):
            if srv is not None and srv.spec.id == model_id and srv.proc is not None and not srv.alive:
                code = srv.proc.returncode
                hint = ""
                tail = srv.log_tail(40)
                on_cpu = srv.runner_info is not None and srv.runner_info.backend == "cpu"
                if any(s in tail for s in ("Fatal error", "GGML_ASSERT", "GGML_ABORT", "Failed to sample")):
                    hint = (f" It stopped on an internal error (see the end of its log below); this build "
                            f"({srv.runner.name if srv.runner else 'llama-server'}) may not support this request.")
                elif code in (3221226505, -1073740791) and not on_cpu:  # 0xC0000409: what a GPU reset does on Windows
                    hint = (" This is how llama-server dies when Windows resets the GPU (a step took longer than"
                            " the 2-second display watchdog); see README, 'GPU watchdog'.")
                elif code is not None and code < 0:  # Linux/macOS: killed by a signal
                    import signal
                    try:
                        name = signal.Signals(-code).name
                    except ValueError:
                        name = f"signal {-code}"
                    hint = f" It was killed by {name}."
                    if -code == signal.SIGKILL:
                        hint += " Usually the system ran out of memory (the OOM killer); try a smaller model or context."
                    elif -code in (signal.SIGSEGV, signal.SIGABRT, getattr(signal, "SIGBUS", 0)):
                        hint += " It crashed; the log below may say where (a GPU driver error, out of GPU memory…)."
                return f"llama-server for {model_id} exited with code {code}.{hint}\n{srv.log_tail(12)}"
        return None

    # ---- idle unload -----------------------------------------------------

    async def reap_idle(self) -> bool:
        async with self._cond:
            if not self.cfg.idle_ttl_s:  # 0: never; a model goes only when a request needs another
                return False
            if self._main is None or self._swapping or self._inflight or self._waiting:
                return False
            if time.monotonic() - self._last_used < self.cfg.idle_ttl_s:
                return False
            srv, self._main = self._main, None
            self._swapping = "(unload)"
        try:
            log.info("unloading idle %s", srv.spec.id)
            await self._retire(srv)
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
                "vision": srv.files.mmproj is not None,
                "alive": srv.alive,
                "url": srv.base_url,
                "uptime_s": round(time.monotonic() - srv.started_at, 1) if srv.started_at else None,
                **({"runner": srv.runner.name, "runner_kind": srv.runner.kind,
                    "runner_version": getattr(srv.runner_info, "version", ""),
                    "runner_backend": getattr(srv.runner_info, "backend", ""),
                    "flags_left_out": srv.dropped} if getattr(srv, "runner", None) is not None else {}),
            }

        return {
            "router": info(self._router),
            "main": info(self._main),
            "swapping_to": None if self._busy else self._swapping,
            "busy": self._busy,
            "inflight": self._inflight,
            "waiting": dict(self._waiting),
            "idle_s": round(time.monotonic() - self._last_used, 1),
            "loads": self.loads,
        }

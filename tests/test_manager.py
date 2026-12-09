"""ModelManager against real (fake) llama-server processes."""

import asyncio

import httpx
import pytest

from harness.backend.llama_server import BackendStartError
from harness.manager import ModelManager
from harness.registry import ModelSpec

from conftest import make_config, make_registry


async def model_of(lease) -> str:
    async with httpx.AsyncClient() as c:
        r = await c.post(lease.base_url + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
        return r.json()["model"]


async def test_load_and_swap(cfg, registry):
    mgr = ModelManager(cfg, registry)
    try:
        async with mgr.use("general") as lease:
            assert await model_of(lease) == "general"
        async with mgr.use("general"):
            pass
        assert mgr.loads == 1
        async with mgr.use("coder") as lease:
            assert await model_of(lease) == "coder"
        assert mgr.loads == 2 and mgr.main_id == "coder"
    finally:
        await mgr.shutdown()


async def test_router_slot_is_independent(cfg, registry):
    mgr = ModelManager(cfg, registry)
    try:
        async with mgr.use("general"):
            async with mgr.use("router") as r:
                assert await model_of(r) == "router"
        assert mgr.main_id == "general" and mgr.status()["router"]["alive"]
    finally:
        await mgr.shutdown()


async def test_swap_waits_for_inflight_and_new_requests_queue(cfg, registry):
    mgr = ModelManager(cfg, registry)
    order = []
    try:
        lease = await mgr.acquire("general")

        async def want(model_id):
            async with mgr.use(model_id):
                order.append(model_id)

        coder = asyncio.create_task(want("coder"))
        await asyncio.sleep(0.2)
        late_general = asyncio.create_task(want("general"))  # must queue behind the coder request
        await asyncio.sleep(0.2)
        assert not coder.done() and not late_general.done()
        assert mgr.main_id == "general"
        await mgr.release(lease)
        await asyncio.wait_for(asyncio.gather(coder, late_general), 60)
        assert order == ["coder", "general"]
        assert mgr.loads == 3
    finally:
        await mgr.shutdown()


async def test_idle_unload(tmp_path, registry):
    mgr = ModelManager(make_config(tmp_path, idle_ttl_s=0), registry)
    try:
        lease = await mgr.acquire("general")
        assert not await mgr.reap_idle()  # busy
        await mgr.release(lease)
        assert await mgr.reap_idle()
        assert mgr.main_id is None
        async with mgr.use("general"):
            assert mgr.main_id == "general"
    finally:
        await mgr.shutdown()


async def test_start_failure_reports_log_and_recovers(tmp_path):
    gguf = tmp_path / "dummy.gguf"
    reg = make_registry(tmp_path, [ModelSpec(id="broken", path=gguf, capabilities={"chat": 1},
                                             args=["--fake-fail"])])
    mgr = ModelManager(make_config(tmp_path), reg)
    try:
        with pytest.raises(BackendStartError, match="model file is broken"):
            await mgr.acquire("broken")
        async with mgr.use("general") as lease:
            assert await model_of(lease) == "general"
    finally:
        await mgr.shutdown()


async def test_waits_for_health(tmp_path):
    gguf = tmp_path / "dummy.gguf"
    reg = make_registry(tmp_path, [ModelSpec(id="slow", path=gguf, capabilities={"chat": 1},
                                             args=["--fake-startup-delay", "1.5"])])
    mgr = ModelManager(make_config(tmp_path), reg)
    try:
        async with mgr.use("slow") as lease:
            assert await model_of(lease) == "slow"
    finally:
        await mgr.shutdown()

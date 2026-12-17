"""ModelManager against real (fake) llama-server processes."""

import asyncio

import httpx
import pytest

from hotseat.backend.llama_server import BackendStartError
from hotseat.manager import ModelManager
from hotseat.registry import ModelSpec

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
    never = ModelManager(make_config(tmp_path, idle_ttl_s=0), registry)  # 0: never unloads for idleness
    try:
        async with never.use("general"):
            pass
        assert not await never.reap_idle() and never.main_id == "general"
    finally:
        await never.shutdown()
    mgr = ModelManager(make_config(tmp_path, idle_ttl_s=0.001), registry)
    try:
        lease = await mgr.acquire("general")
        assert not await mgr.reap_idle()  # busy
        await mgr.release(lease)
        await asyncio.sleep(0.05)          # past the TTL (Windows' clock ticks every ~16 ms)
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


# ---- KV cache kept across unloads ----------------------------------------------

async def say(lease, text: str) -> None:
    async with httpx.AsyncClient() as c:
        await c.post(lease.base_url + "/v1/chat/completions", json={"messages": [{"role": "user", "content": text}]})


async def slot0(lease) -> str:
    async with httpx.AsyncClient() as c:
        return (await c.get(lease.base_url + "/slots")).json()[0]["fake_text"]


async def test_kv_cache_survives_a_swap(tmp_path, registry):
    import json

    cfg = make_config(tmp_path)
    mgr = ModelManager(cfg, registry)
    try:
        async with mgr.use("general") as lease:
            await say(lease, "a long conversation")
        async with mgr.use("coder"):  # swaps general out: its cache is saved
            pass
        d = tmp_path / "kv" / "general"
        manifest = json.loads((d / "manifest.json").read_text())
        assert manifest["slots"] == {"0": len("a long conversation")}
        assert (d / "slot0.bin").exists() and not (d / "slot1.bin").exists()  # empty slot not kept
        async with mgr.use("general") as lease:  # loaded again: restored
            assert await slot0(lease) == "a long conversation"
    finally:
        await mgr.shutdown()
    # shutdown saved the router-less main slot too
    assert json.loads((tmp_path / "kv" / "general" / "manifest.json").read_text())["slots"]


async def test_kv_cache_from_other_settings_is_discarded(tmp_path):
    cfg = make_config(tmp_path)
    reg = make_registry(tmp_path)
    mgr = ModelManager(cfg, reg)
    try:
        async with mgr.use("general") as lease:
            await say(lease, "old")
    finally:
        await mgr.shutdown()
    reg2 = make_registry(tmp_path)
    reg2.models["general"] = reg2.models["general"].model_copy(update={"ctx": 4096})
    mgr = ModelManager(cfg, reg2)
    try:
        async with mgr.use("general") as lease:
            assert await slot0(lease) == ""
        assert not (tmp_path / "kv" / "general" / "slot0.bin").exists()
    finally:
        await mgr.shutdown()


async def test_models_that_refuse_slot_saving_still_swap(tmp_path, caplog):
    reg = make_registry(tmp_path, [ModelSpec(id="vision", path=tmp_path / "dummy.gguf",
                                             capabilities={"chat": 1}, args=["--fake-no-slot-save"])])
    mgr = ModelManager(make_config(tmp_path), reg)
    try:
        async with mgr.use("vision") as lease:
            await say(lease, "hi")
        async with mgr.use("general"):
            pass
        assert mgr.main_id == "general"
        assert "can't save its KV cache: This feature is not supported by multimodal" in caplog.text
    finally:
        await mgr.shutdown()


async def test_kv_cache_can_be_turned_off(tmp_path, registry):
    mgr = ModelManager(make_config(tmp_path, save_kv_cache=False), registry)
    try:
        async with mgr.use("general") as lease:
            await say(lease, "x")
        async with mgr.use("coder"):
            pass
        assert not (tmp_path / "kv").exists()
    finally:
        await mgr.shutdown()


async def test_vision_file_loaded_only_for_images(tmp_path):
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    reg = make_registry(tmp_path, [ModelSpec(id="seer", path=tmp_path / "dummy.gguf",
                                             mmproj_path=tmp_path / "mmproj.gguf",
                                             capabilities={"chat": 1, "vision": 5})])
    mgr = ModelManager(make_config(tmp_path), reg)
    try:
        async with mgr.use("seer") as lease:
            assert mgr.status()["main"]["vision"] is False
            await say(lease, "text first")
        async with mgr.use("seer", vision=True) as lease:  # reload with the vision file
            assert mgr.status()["main"]["vision"] is True and mgr.loads == 2
        async with mgr.use("seer"):  # text works on the vision variant: no reload
            assert mgr.loads == 2
        async with mgr.use("general"):  # swap out: vision variant can't save, the text save stays
            pass
        async with mgr.use("seer") as lease:
            assert await slot0(lease) == "text first"
    finally:
        await mgr.shutdown()

    mgr = ModelManager(make_config(tmp_path, load_vision_on_demand=False), reg)
    try:
        async with mgr.use("seer"):
            assert mgr.status()["main"]["vision"] is True
    finally:
        await mgr.shutdown()

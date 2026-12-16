import sys
from pathlib import Path

import pytest

from harness.config import HarnessConfig
from harness.registry import ModelSpec, Registry

FAKE = Path(__file__).parent / "fake_llama_server.py"


def make_registry(tmp_path: Path, extra: list[ModelSpec] | None = None) -> Registry:
    gguf = tmp_path / "dummy.gguf"
    gguf.write_bytes(b"GGUF")
    specs = [
        ModelSpec(id="router", role="router", path=gguf, ctx=8192, capabilities={"chat": 3, "tools": 2}),
        ModelSpec(id="general", path=gguf, ctx=32768, vram_mb=6000,
                  capabilities={"chat": 8, "reasoning": 6, "code": 5, "vision": 6, "tools": 6}),
        ModelSpec(id="coder", path=gguf, ctx=65536, vram_mb=4000,
                  capabilities={"code": 9, "tools": 8, "chat": 4}),
        ModelSpec(id="thinker", path=gguf, ctx=16384, vram_mb=5000,
                  capabilities={"reasoning": 9, "chat": 6}),
    ]
    return Registry(specs + (extra or []))


def make_config(tmp_path: Path, **overrides) -> HarnessConfig:
    settings = dict(
        llama_server=[sys.executable, str(FAKE)],
        models_dir=tmp_path / "models",
        log_dir=tmp_path / "logs",
        kv_cache_dir=tmp_path / "kv",
        build_dir=tmp_path / "build",
        temp_dir=tmp_path / "temp",
        cache_dir=tmp_path / "cache",
        startup_timeout_s=30,
        preload_router=False,
        classifier=False,
    )
    cfg = HarnessConfig(**(settings | overrides))
    cfg.config_dir = tmp_path
    return cfg


@pytest.fixture
def registry(tmp_path):
    return make_registry(tmp_path)


@pytest.fixture
def cfg(tmp_path):
    return make_config(tmp_path)


@pytest.fixture(autouse=True)
def no_real_harness(request, monkeypatch):
    """A client window must never start a real harness from a test: it would load the user's real
    config and router model on the real GPU, next to the harness they may be using. Tests that check
    starting replace start_harness themselves."""
    tried = []
    try:
        from harness.client.gui import MainWindow
    except ImportError:  # no GUI dependencies
        yield
        return
    monkeypatch.setattr(MainWindow, "start_harness", lambda self: tried.append(self.base_url))
    yield
    assert not tried, f"{request.node.name} would have started a real harness for {tried}"

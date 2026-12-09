from pathlib import Path

import pytest
from pydantic import ValidationError

from harness.config import PROJECT_ROOT, load_config
from harness.registry import ModelSpec, Registry, load_registry


def test_shipped_config_and_registry_load():
    cfg = load_config(PROJECT_ROOT / "config" / "harness.yaml")
    reg = load_registry(cfg.registry_path)
    assert reg.router.role == "router"
    assert len(reg.main_models()) >= 2
    for m in reg.main_models():
        assert m.vram_mb <= cfg.vram_budget_mb, f"{m.id} can never be picked"


def test_unknown_capability_rejected():
    with pytest.raises(ValidationError):
        ModelSpec(id="x", repo="a/b", file="f.gguf", capabilities={"telepathy": 3})


def test_needs_a_source():
    with pytest.raises(ValidationError):
        ModelSpec(id="x", capabilities={"chat": 3})


def test_exactly_one_router():
    main = ModelSpec(id="m", repo="a/b", file="f.gguf", capabilities={"chat": 3})
    with pytest.raises(ValueError, match="router"):
        Registry([main])


def test_reserved_ids():
    r = ModelSpec(id="r", role="router", repo="a/b", file="f.gguf")
    with pytest.raises(ValueError, match="reserved"):
        Registry([r, ModelSpec(id="auto", repo="a/b", file="f.gguf")])


def test_args_are_strings():
    m = ModelSpec(id="x", repo="a/b", file="f.gguf", args=["-ngl", 99])
    assert m.args == ["-ngl", "99"]


def test_relative_paths_resolve_against_config_dir(tmp_path: Path):
    (tmp_path / "harness.yaml").write_text("models_dir: sub/models\n")
    cfg = load_config(tmp_path / "harness.yaml")
    assert cfg.models_path == (tmp_path / "sub" / "models").resolve()

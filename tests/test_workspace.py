"""A new workspace: run from a folder with no settings, the harness sets one up there."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from harness import cli, config
from harness.config import DEFAULTS_DIR, HarnessConfig, load_config
from harness.registry import load_registry

FOLDERS = ["build", "cache", "config", "logs", "models", "runners", "temp"]


def _no_checkout(tmp_path, monkeypatch):
    """Run as an installed package would: no source checkout's config, no $HARNESS_CONFIG."""
    monkeypatch.delenv("HARNESS_CONFIG", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path / "site-packages")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    return empty


def test_an_empty_folder_becomes_a_workspace(tmp_path, monkeypatch):
    empty = _no_checkout(tmp_path, monkeypatch)
    res = CliRunner().invoke(cli.app, ["models"])
    assert res.exit_code == 0, res.output
    assert "router" in res.output and "missing" in res.output        # the model list, nothing downloaded yet
    assert sorted(p.name for p in empty.iterdir()) == FOLDERS
    assert sorted(p.name for p in (empty / "config").iterdir()) == ["harness.yaml", "models.yaml"]
    cfg = load_config()                                                # found again: the same workspace
    assert cfg.config_dir == empty / "config" and cfg.runners_path == empty / "runners"
    assert cfg.models_path == empty / "models" and cfg.kv_cache_path == empty / "cache" / "kv"


def test_an_existing_workspace_is_left_alone(tmp_path, monkeypatch):
    empty = _no_checkout(tmp_path, monkeypatch)
    (empty / "config").mkdir()
    own = "port: 9999\nregistry: mine.yaml\n"
    (empty / "config" / "harness.yaml").write_text(own)
    (empty / "config" / "mine.yaml").write_text("models: []\n")
    cfg = cli._config(None)
    assert cfg.port == 9999 and (empty / "config" / "harness.yaml").read_text() == own
    assert sorted(p.name for p in (empty / "config").iterdir()) == ["harness.yaml", "mine.yaml"]


def test_a_missing_model_list_is_written(tmp_path):
    (tmp_path / "harness.yaml").write_text("models_dir: m\n")
    cfg = load_config(tmp_path / "harness.yaml")
    assert cfg.ensure_workspace() == []
    assert load_registry(cfg.registry_path).router.id == "router"


def test_the_starting_settings_are_the_defaults():
    data = yaml.safe_load((DEFAULTS_DIR / "harness.yaml").read_text(encoding="utf-8"))
    assert HarnessConfig(**data).model_dump() == HarnessConfig().model_dump()
    reg = load_registry(DEFAULTS_DIR / "models.yaml")
    assert reg.router.id == "router" and len(reg.models) >= 3
    assert data["runners"] == {} and "default_runner" not in data      # nothing from one machine
    for m in reg.models.values():
        assert not (m.runner or m.vision_runner or m.runner_args or m.llama_server or m.path), m.id


def test_a_missing_llama_server_says_how_to_get_one(tmp_path):
    cfg = load_config(tmp_path / "harness.yaml")
    cfg.llama_server = "no-such-llama-server"
    try:
        cfg.default_runner_obj()
    except FileNotFoundError as e:
        assert "harness runners install llama.cpp" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError")

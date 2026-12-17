"""A new workspace: run from a folder with no settings, Hotseat sets one up there."""

from pathlib import Path

import yaml
from typer.testing import CliRunner

from hotseat import cli, config
from hotseat.config import DEFAULTS_DIR, HotseatConfig, load_config
from hotseat.registry import load_registry

FOLDERS = ["build", "cache", "config", "logs", "models", "runners", "temp"]


def _no_checkout(tmp_path, monkeypatch):
    """Run as an installed package would: no source checkout's config, no $HOTSEAT_CONFIG."""
    monkeypatch.delenv("HOTSEAT_CONFIG", raising=False)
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
    assert sorted(p.name for p in (empty / "config").iterdir()) == ["hotseat.yaml", "models.yaml"]
    cfg = load_config()                                                # found again: the same workspace
    assert cfg.config_dir == empty / "config" and cfg.runners_path == empty / "runners"
    assert cfg.models_path == empty / "models" and cfg.kv_cache_path == empty / "cache" / "kv"


def test_an_existing_workspace_is_left_alone(tmp_path, monkeypatch):
    empty = _no_checkout(tmp_path, monkeypatch)
    (empty / "config").mkdir()
    own = "port: 9999\nregistry: mine.yaml\n"
    (empty / "config" / "hotseat.yaml").write_text(own)
    (empty / "config" / "mine.yaml").write_text("models: []\n")
    cfg = cli._config(None)
    assert cfg.port == 9999 and (empty / "config" / "hotseat.yaml").read_text() == own
    assert sorted(p.name for p in (empty / "config").iterdir()) == ["hotseat.yaml", "mine.yaml"]


def test_a_missing_model_list_is_written(tmp_path):
    (tmp_path / "hotseat.yaml").write_text("models_dir: m\n")
    cfg = load_config(tmp_path / "hotseat.yaml")
    assert cfg.ensure_workspace() == []
    assert load_registry(cfg.registry_path).router.id == "router"


def test_the_starting_settings_are_the_defaults():
    data = yaml.safe_load((DEFAULTS_DIR / "hotseat.yaml").read_text(encoding="utf-8"))
    assert HotseatConfig(**data).model_dump() == HotseatConfig().model_dump()
    reg = load_registry(DEFAULTS_DIR / "models.yaml")
    assert reg.router.id == "router" and len(reg.models) >= 3
    assert data["runners"] == {} and "default_runner" not in data      # nothing from one machine
    for m in reg.models.values():
        assert not (m.runner or m.vision_runner or m.runner_args or m.llama_server or m.path), m.id


def test_a_missing_llama_server_says_how_to_get_one(tmp_path):
    cfg = load_config(tmp_path / "hotseat.yaml")
    cfg.llama_server = "no-such-llama-server"
    try:
        cfg.default_runner_obj()
    except FileNotFoundError as e:
        assert "hotseat runners install llama.cpp" in str(e)
    else:
        raise AssertionError("expected FileNotFoundError")


def test_a_model_file_on_disk_can_be_added(tmp_path, monkeypatch):
    """README › Adding models: a GGUF you already have, by `path:` relative to config/."""
    empty = _no_checkout(tmp_path, monkeypatch)
    assert CliRunner().invoke(cli.app, ["models"]).exit_code == 0       # writes the default config/
    (empty / "mine").mkdir()
    (empty / "mine" / "my-model.gguf").write_bytes(b"GGUF")
    models = empty / "config" / "models.yaml"
    models.write_text(models.read_text(encoding="utf-8") + (
        "  - id: my-model\n"
        "    path: ../mine/my-model.gguf\n"
        "    capabilities: {chat: 3}\n"), encoding="utf-8")
    res = CliRunner().invoke(cli.app, ["pull", "my-model"])
    assert res.exit_code == 0, res.output
    assert "a file on disk, nothing to download" in res.output and "None" not in res.output
    listed = CliRunner().invoke(cli.app, ["models"]).output
    line = next(l for l in listed.splitlines() if l.startswith("my-model"))
    assert "missing" not in line

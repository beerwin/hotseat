"""scripts/sd.py: image models from config/images.yaml become sd-cli command lines."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from harness.config import PLATFORM

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sd_script", ROOT / "scripts" / "sd.py")
sd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sd)


def test_the_shipped_config_reads():
    cfg = yaml.safe_load((ROOT / "config" / "images.yaml").read_text(encoding="utf-8"))
    for name, m in cfg["models"].items():
        assert m["model"] and m["runner"] and all(r in cfg["runners"] for r in m["runner"]), name


def test_command_uses_the_first_runner_present(tmp_path, monkeypatch):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "sd-cli").write_text("")
    monkeypatch.setattr(sd, "CONFIG", tmp_path / "images.yaml")
    cfg = {"runners": {"gpu": {"path": {PLATFORM: "missing/sd-cli"}},
                       "cpu": {"path": {PLATFORM: "bin/sd-cli"}, "args": ["-t", 24]}},
           "models": {"m": {"model": "m.safetensors", "vae": "v.safetensors", "tae": "t.safetensors",
                            "runner": ["gpu", "cpu"], "args": ["--steps", 1]}}}
    name, cmd = sd.command(cfg, "m", "a fox", None, tmp_path / "o.png", fast=True, extra=["--seed", "7"])
    assert name == "cpu"
    assert cmd == [str(tmp_path / "bin" / "sd-cli"), "-t", "24", "-m", str(tmp_path / "m.safetensors"),
                   "--vae", str(tmp_path / "v.safetensors"), "--tae", str(tmp_path / "t.safetensors"),
                   "--steps", "1", "-p", "a fox", "-o", str(tmp_path / "o.png"), "--seed", "7"]
    _, cmd = sd.command(cfg, "m", "a fox", "cpu", tmp_path / "o.png", fast=False, extra=[])
    assert "--tae" not in cmd
    with pytest.raises(SystemExit):
        sd.command(cfg, "m", "a fox", "gpu", tmp_path / "o.png", fast=False, extra=[])   # not on this system

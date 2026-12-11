"""The options dialog's settings layer: comment-preserving edits of harness.yaml / models.yaml."""

import shutil
from pathlib import Path

import pytest

from harness.client.settings import Settings, field_kind
from harness.config import PROJECT_ROOT, load_config
from harness.registry import load_registry


@pytest.fixture
def cfg_dir(tmp_path):
    for name in ("harness.yaml", "models.yaml"):
        shutil.copy(PROJECT_ROOT / "config" / name, tmp_path / name)
    return tmp_path


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_saving_unchanged_values_changes_nothing(cfg_dir):
    before = read(cfg_dir / "harness.yaml"), read(cfg_dir / "models.yaml")
    s = Settings.load(cfg_dir / "harness.yaml")
    s.save(s.harness_values(), s.models())
    assert (read(cfg_dir / "harness.yaml"), read(cfg_dir / "models.yaml")) == before


def test_harness_values_include_defaults_and_save_minimal_diff(cfg_dir):
    s = Settings.load(cfg_dir / "harness.yaml")
    h = s.harness_values()
    assert h["port"] == 8642 and h["backend_host"] == "127.0.0.1"  # the latter only a default
    assert h["background_model_patterns"] == ["haiku"]
    before = read(cfg_dir / "harness.yaml").splitlines()
    h["port"] = 9000
    h["classifier_timeout_s"] = 12.5  # not in the file yet
    s.save(h, s.models())
    after = read(cfg_dir / "harness.yaml").splitlines()
    changed = [b for a, b in zip(before, after) if a != b]
    assert changed == ["port: 9000"]
    assert after[-1] == "classifier_timeout_s: 12.5"
    assert "# Routing" in after  # comments survive
    cfg = load_config(cfg_dir / "harness.yaml")
    assert cfg.port == 9000 and cfg.classifier_timeout_s == 12.5


def test_edit_add_remove_models(cfg_dir):
    s = Settings.load(cfg_dir / "harness.yaml")
    models = s.models()
    coder = next(m for m in models if m["id"] == "qwen3-coder-30b-a3b")
    coder["capabilities"]["code"] = 10
    coder["args"] = ["-ngl", "99", "-fa", "on", "--temp", "0.7"]
    models = [m for m in models if m["id"] != "qwen3.5-9b"]
    models.append({"_index": None, "id": "my-model", "role": "main", "path": "D:/m/my.gguf", "ctx": 8192,
                   "vram_mb": 3000, "capabilities": {"chat": 5, "code": 0, "tools": 4}, "args": ["-ngl", "99"]})
    s.save(s.harness_values(), models)

    text = read(cfg_dir / "models.yaml")
    assert "# Model registry." in text and "qwen3.5-9b" not in text
    assert "args: [-ngl, 99, -fa, \"on\", --temp, 0.7]" in text
    assert "  - id: my-model\n    path: D:/m/my.gguf\n    ctx: 8192\n    vram_mb: 3000\n" \
           "    capabilities: {chat: 5, tools: 4}\n    args: [-ngl, 99]\n" in text
    reg = load_registry(cfg_dir / "models.yaml")
    assert reg.get("qwen3-coder-30b-a3b").capabilities["code"] == 10
    assert reg.get("qwen3-coder-30b-a3b").args == ["-ngl", "99", "-fa", "on", "--temp", "0.7"]
    assert reg.get("my-model").role == "main" and reg.get("my-model").path == Path("D:/m/my.gguf")


def test_validation_messages(cfg_dir):
    s = Settings.load(cfg_dir / "harness.yaml")
    h, models = s.harness_values(), s.models()
    h["port"] = "eighty"
    h["default_capability"] = "magic"
    models[1]["id"] = models[2]["id"]
    errors = s.validate(h, models)
    assert any(e.startswith("Harness › port:") for e in errors)
    h["port"] = 8642
    errors = s.validate(h, models)
    assert any("duplicate" in e.lower() for e in errors)
    models[1]["id"] = "fixed"
    assert s.validate(h, models) == ["Harness › default_capability: must be one of chat, code, reasoning, vision, audio, tools"]
    with pytest.raises(ValueError):
        s.save(h, models)


def test_field_kinds():
    assert field_kind("auto_download") == "bool" and field_kind("port") == "int"
    assert field_kind("idle_ttl_s") == "float" and field_kind("models_dir") == "path"
    assert field_kind("dump_dir") == "optional_path" and field_kind("background_model_patterns") == "list"
    assert field_kind("llama_server") == "command" and field_kind("host") == "str"


def test_per_platform_values(tmp_path):
    from harness.config import PLATFORM, load_config
    other = "linux" if PLATFORM != "linux" else "windows"
    shutil.copy(PROJECT_ROOT / "config" / "models.yaml", tmp_path / "models.yaml")
    (tmp_path / "harness.yaml").write_text(
        "# top\nmodels_dir:\n  %s: /elsewhere/gguf\n  default: ./gguf   # the rest\nport:\n  %s: 9000\n"
        % (other, other), encoding="utf-8")
    cfg = load_config(tmp_path / "harness.yaml")
    assert cfg.models_path == (tmp_path / "gguf").resolve() and cfg.port == 8642   # default, then the field default
    s = Settings.load(tmp_path / "harness.yaml")
    values = s.harness_values()
    assert values["models_dir"] == "./gguf" and values["port"] == 8642
    s.save(dict(values), s.models())                                             # unchanged: file unchanged
    text = (tmp_path / "harness.yaml").read_text(encoding="utf-8")
    assert PLATFORM + ":" not in text and "# the rest" in text
    s.save(dict(values, models_dir="./mine", port=8650), s.models())
    text = (tmp_path / "harness.yaml").read_text(encoding="utf-8")
    assert f"{other}: /elsewhere/gguf" in text and f"{PLATFORM}: ./mine" in text and f"{other}: 9000" in text
    cfg = load_config(tmp_path / "harness.yaml")
    assert cfg.models_path == (tmp_path / "mine").resolve() and cfg.port == 8650

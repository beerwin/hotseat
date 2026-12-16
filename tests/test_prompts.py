"""System prompts from prompts.yaml: a default, one per model, added after the caller's own."""

import json
import os

from fastapi.testclient import TestClient

from harness.api.app import create_app
from harness.prompts import PromptFile, SystemPrompts, add_system_anthropic, add_system_openai, parse_prompts

from conftest import make_config


def test_a_models_own_prompt_replaces_the_default():
    p = SystemPrompts(default="Be brief.", models={"coder": "Small diffs.", "general": "  "})
    assert p.for_model("coder") == ("Small diffs.", "model")
    assert p.for_model("general") == ("Be brief.", "default")        # blank: the default
    assert p.for_model("other") == ("Be brief.", "default")
    assert SystemPrompts().for_model("coder") == ("", "")
    assert parse_prompts("default: |\n  one\n  two\nmodels:\n  coder: x\n").default == "one\ntwo\n"


def test_added_after_the_callers_own_system_prompt():
    body = {"messages": [{"role": "user", "content": "hi"}]}
    assert add_system_openai(body, "P")["messages"][0] == {"role": "system", "content": "P"}
    body = {"messages": [{"role": "system", "content": "Tools."}, {"role": "user", "content": "hi"}]}
    out = add_system_openai(body, "P")
    assert out["messages"][0]["content"] == "Tools.\n\nP" and body["messages"][0]["content"] == "Tools."  # a copy
    parts = {"messages": [{"role": "system", "content": [{"type": "text", "text": "A"}]}]}
    assert add_system_openai(parts, "P")["messages"][0]["content"][-1] == {"type": "text", "text": "P"}
    assert add_system_anthropic({"messages": []}, "P")["system"] == "P"
    assert add_system_anthropic({"system": "S"}, "P")["system"] == "S\n\nP"
    blocks = {"system": [{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]}
    assert add_system_anthropic(blocks, "P")["system"] == [blocks["system"][0], {"type": "text", "text": "P"}]
    assert add_system_openai(body, "") is body


def test_the_file_is_read_again_when_it_changes(tmp_path, caplog):
    f = tmp_path / "prompts.yaml"
    pf = PromptFile(f)
    assert pf.get().for_model("coder") == ("", "")                      # no file: none
    f.write_text("default: Be brief.\n", encoding="utf-8")
    assert pf.get().for_model("coder") == ("Be brief.", "default")
    f.write_text("default: Be brief.\nmodels:\n  coder: Small diffs.\n", encoding="utf-8")
    os.utime(f, ns=(1, 2_000_000_000))                                  # a new stamp even within one tick
    assert pf.get().for_model("coder") == ("Small diffs.", "model")
    f.write_text("default: [unclosed\n", encoding="utf-8")              # broken: keep the last good ones
    assert pf.get().for_model("coder") == ("Small diffs.", "model") and "can't read" in caplog.text
    f.unlink()
    assert pf.get().for_model("coder") == ("", "")


def _ask(c, path, model, system=None):
    if path == "/v1/messages":
        body = {"model": model, "max_tokens": 50, "messages": [{"role": "user", "content": "[echo-system]"}],
                **({"system": system} if system else {})}
        r = c.post(path, json=body)
        return r, json.loads(r.json()["content"][0]["text"])
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "[echo-system]"}]
    r = c.post(path, json={"model": model, "messages": msgs})
    return r, json.loads(r.json()["choices"][0]["message"]["content"])


def test_the_harness_adds_the_prompt_for_the_model_it_picked(tmp_path, registry):
    (tmp_path / "prompts.yaml").write_text("default: Be brief.\nmodels:\n  coder: Small diffs.\n", encoding="utf-8")
    with TestClient(create_app(make_config(tmp_path), registry)) as c:
        r, seen = _ask(c, "/v1/chat/completions", "general", system="Tools.")
        assert seen == "Tools.\n\nBe brief." and r.headers["x-harness-system-prompt"] == "default"
        r, seen = _ask(c, "/v1/chat/completions", "coder")
        assert seen == "Small diffs." and r.headers["x-harness-system-prompt"] == "model"
        r, seen = _ask(c, "/v1/messages", "coder", system="Claude Code's own.")
        assert seen == "Claude Code's own.\n\nSmall diffs."
        r = c.post("/v1/messages", json={"model": "claude-haiku-4-5", "max_tokens": 50,     # the router: none
                                         "messages": [{"role": "user", "content": "[echo-system]"}]})
        assert r.headers["x-harness-model"] == "router" and r.headers["x-harness-system-prompt"] == "none"
        (tmp_path / "prompts.yaml").write_text("models:\n  coder: Changed.\n", encoding="utf-8")
        os.utime(tmp_path / "prompts.yaml", ns=(1, 3_000_000_000))
        assert _ask(c, "/v1/chat/completions", "coder")[1] == "Changed."      # no restart
        r, seen = _ask(c, "/v1/chat/completions", "general")
        assert seen is None and r.headers["x-harness-system-prompt"] == "none"


def test_system_prompts_tab_in_options(tmp_path):
    import pytest
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication

    from harness.client.options import OptionsDialog
    from harness.client.settings import Settings
    QApplication.instance() or QApplication([])
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "harness.yaml").write_text("registry: models.yaml\n", encoding="utf-8")
    (cfg / "models.yaml").write_text("models:\n  - {id: router, role: router, path: r.gguf}\n"
                                     "  - {id: coder, path: c.gguf}\n  - {id: general, path: g.gguf}\n",
                                     encoding="utf-8")
    harness_before = (cfg / "harness.yaml").read_bytes()
    dlg = OptionsDialog(Settings.load(cfg / "harness.yaml"))
    titles = [dlg.tabs.tabText(i) for i in range(dlg.tabs.count())]
    assert titles[:5] == ["Harness", "Models", "Runners", "Image generators", "System prompts"]
    tab = dlg.prompts
    ids = [tab.list.item(i).data(0x0100) for i in range(tab.list.count())]
    assert ids == ["coder", "general"]                               # main models only, not the router
    dlg._save()                                                      # nothing changed: no file written
    assert not dlg.prompts_changed and not (cfg / "prompts.yaml").exists()

    dlg = OptionsDialog(Settings.load(cfg / "harness.yaml"))
    tab = dlg.prompts
    tab.default_edit.setPlainText("Answer in English.\nKeep it short.")
    tab.list.setCurrentRow(0)
    tab.model_edit.setPlainText("Small, focused diffs.")
    assert tab.list.item(0).data(0x0102) == "own: Small, focused diffs."
    assert tab.list.item(1).data(0x0102) == "uses the default"
    dlg._save()
    assert dlg.prompts_changed and not dlg.harness_changed           # no harness restart for prompts
    assert (cfg / "harness.yaml").read_bytes() == harness_before
    text = (cfg / "prompts.yaml").read_text(encoding="utf-8")
    assert text.startswith("# System prompts") and "default: |" in text
    p = parse_prompts(text)
    assert p.for_model("coder") == ("Small, focused diffs.", "model")
    assert p.for_model("general") == ("Answer in English.\nKeep it short.", "default")

    (cfg / "prompts.yaml").write_text(text.replace("models:", "# mine\nmodels:"), encoding="utf-8")
    dlg = OptionsDialog(Settings.load(cfg / "harness.yaml"))         # reopened: the saved values
    tab = dlg.prompts
    assert tab.default_edit.toPlainText() == "Answer in English.\nKeep it short."
    tab.list.setCurrentRow(0)
    assert tab.model_edit.toPlainText() == "Small, focused diffs."
    tab.model_edit.setPlainText("")                                  # cleared: back to the default
    dlg._save()
    text = (cfg / "prompts.yaml").read_text(encoding="utf-8")
    assert "# mine" in text and parse_prompts(text).for_model("coder")[1] == "default"

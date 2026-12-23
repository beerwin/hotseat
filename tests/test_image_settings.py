"""images.yaml in the options dialog: read, checked and written back with its comments."""

import shutil
from pathlib import Path

import pytest

from hotseat.client.image_settings import ImageDoc
from hotseat.config import PLATFORM
from hotseat.images import load_images

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def shipped(tmp_path):
    p = tmp_path / "config" / "images.yaml"
    p.parent.mkdir()
    shutil.copy(ROOT / "examples" / "m4000-workstation" / "images.yaml", p)
    return p


def test_saving_unchanged_values_leaves_the_file_as_it_was(shipped):
    before = shipped.read_bytes()
    doc = ImageDoc.load(shipped)
    doc.save(doc.runners(), doc.models())
    assert shipped.read_bytes() == before


def test_values_are_this_systems(shipped):
    doc = ImageDoc.load(shipped)
    runners, models = doc.runners(), {m["id"]: m for m in doc.models()}
    if PLATFORM == "windows":
        assert runners["stable-diffusion.cpp-b1248-cpu"]["path"].endswith("sd-cli.exe")
    else:
        assert runners["stable-diffusion.cpp-b1248-cpu"]["path"] == ""     # set for Windows only
    assert runners["stable-diffusion.cpp-b1248-cpu"]["args"] == ["-t", "24"]
    assert models["sdxl-1.0"]["steps"] == 20 and models["sdxl-1.0"]["args"] == ["--vae-tiling"]
    assert models["sd-turbo"]["runner"][0] == "stable-diffusion.cpp-b1248-vulkan"


def test_edits_keep_comments_and_other_systems(shipped):
    doc = ImageDoc.load(shipped)
    runners, models = doc.runners(), doc.models()
    runners["stable-diffusion.cpp-b1248-cpu"]["path"] = "/opt/sd/sd-cli"
    runners["stable-diffusion.cpp-b1248-cpu"]["args"] = ["-t", "12"]
    runners["sd-new"] = {"path": "/opt/new/sd-cli", "args": [], "env": {"GGML_X": "1"}, "description": "new"}
    turbo = next(m for m in models if m["id"] == "sd-turbo")
    turbo.update(id="turbo", steps=4, scheduler="karras")
    models = [m for m in models if m["id"] != "sdxl-1.0"]
    models.append({"id": "tiny", "_key": None, "model": "../models/tiny.safetensors", "runner": ["sd-new"],
                   "width": 512, "height": 512, "steps": 1, "cfg_scale": 1.0})
    doc.save(runners, models)
    text = shipped.read_text(encoding="utf-8")
    assert "# Turbo models are trained for very few steps" in text            # comments stay
    assert "tiny decoder, for fast pictures" in text
    assert "sdxl-1.0" not in text and "\n  turbo:\n" in text
    s = load_images(shipped)
    assert list(s.models) == ["turbo", "tiny"] and s.models["turbo"].steps == 4
    assert s.models["turbo"].scheduler == "karras" and s.models["tiny"].runner == ["sd-new"]
    cpu = ImageDoc.load(shipped).doc["runners"]["stable-diffusion.cpp-b1248-cpu"]
    assert cpu["path"][PLATFORM] == "/opt/sd/sd-cli"
    if PLATFORM != "windows":                                                 # Windows' path untouched
        assert cpu["path"]["windows"].endswith("sd-cli.exe")
    assert [str(a) for a in cpu["args"]] == ["-t", "12"]
    assert dict(ImageDoc.load(shipped).doc["runners"]["sd-new"]["path"]) == {PLATFORM: "/opt/new/sd-cli"}
    assert s.runners["sd-new"].env == {"GGML_X": "1"}


def test_checks(shipped):
    doc = ImageDoc.load(shipped)
    runners, models = doc.runners(), doc.models()
    assert doc.validate(runners, models) == []
    bad = [dict(models[0], id="has space"), dict(models[1], id=models[1]["id"], width=500, steps=0, runner=["nope"]),
           dict(models[1], _key=None), {"id": "x", "_key": None}]
    errors = "\n".join(doc.validate({**runners, "bad name": {}}, bad))
    for part in ("Image runner 'bad name'", "has space", "width: a multiple of 8", "steps: between",
                 "no image runner called nope", "two image models have this id", "Image model x › model"):
        assert part in errors, part


def test_state(shipped, tmp_path):
    doc = ImageDoc.load(shipped)
    (tmp_path / "sd-cli").write_text("")
    (tmp_path / "m.safetensors").write_text("")
    runners = {"r": {"path": str(tmp_path / "sd-cli")}}
    assert doc.state(runners, {"id": "a", "model": str(tmp_path / "m.safetensors"), "runner": ["r"]}) == "ready, on r"
    assert doc.state(runners, {"id": "a", "model": str(tmp_path / "gone.safetensors")}) == "missing gone.safetensors"
    assert "not here" in doc.state({"r": {"path": str(tmp_path / "nope")}},
                                   {"id": "a", "model": str(tmp_path / "m.safetensors"), "runner": ["r"]})


def test_a_missing_file_is_created(tmp_path):
    p = tmp_path / "images.yaml"
    doc = ImageDoc.load(p)
    assert doc.runners() == {} and doc.models() == []
    doc.save({"r": {"path": "sd-cli"}}, [{"id": "m", "_key": None, "model": "m.safetensors", "runner": ["r"]}])
    assert list(load_images(p).models) == ["m"]


def test_images_tab_in_options(tmp_path, monkeypatch):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    QApplication.instance() or QApplication([])
    cfg = tmp_path / "config"
    cfg.mkdir()
    shutil.copy(ROOT / "examples" / "m4000-workstation" / "images.yaml", cfg / "images.yaml")
    (cfg / "hotseat.yaml").write_text("registry: models.yaml\n", encoding="utf-8")
    (cfg / "models.yaml").write_text("models:\n  - {id: router, role: router, path: r.gguf}\n"
                                     "  - {id: main, path: m.gguf}\n", encoding="utf-8")
    before = (cfg / "images.yaml").read_bytes()
    dlg = OptionsDialog(Settings.load(cfg / "hotseat.yaml"))
    tab = dlg.images
    titles = dlg.page_titles()
    assert {"Models › Image models", "Runners › Image runners"} <= set(titles)
    assert tab.table.rowCount() == 2 and tab.table.item(0, 0).text() == "stable-diffusion.cpp-b1248-vulkan"
    steps = load_images(cfg / "images.yaml").models["sd-turbo"].steps       # whatever the file has now
    assert tab.list.count() == 2 and tab.list.item(0).text().startswith(f"sd-turbo  —  512×512, {steps} steps")
    assert tab.f_id.text() == "sd-turbo" and tab.f_steps.value() == steps and tab.f_sampler.currentText() == "euler_a"
    assert tab.f_runner.currentText().startswith("stable-diffusion.cpp-b1248-vulkan, ")
    assert not tab.changed()
    dlg._save()                                            # nothing changed: the file stays as it was
    assert dlg.saved and not dlg.images_changed and (cfg / "images.yaml").read_bytes() == before

    dlg = OptionsDialog(Settings.load(cfg / "hotseat.yaml"))
    tab = dlg.images
    cfg_now = tab.f_cfg.value()                                          # sd-turbo, as the file has it
    tab.f_cfg.setValue(1.0)
    assert "Not used at guidance 1" in tab.f_negative_hint.text()
    tab.f_cfg.setValue(1.5)
    assert "unless the request gives its own" in tab.f_negative_hint.text()
    tab.f_cfg.setValue(cfg_now)
    tab.list.setCurrentRow(1)
    assert "unless the request gives its own" in tab.f_negative_hint.text()   # sdxl, guidance 6
    tab.f_negative.setText("blurry, watermark")
    tab.f_template.setText("photo of {prompt}, 35 mm: sharp")
    tab.list.setCurrentRow(0)
    assert tab.f_template.text() == ""                    # each model has its own
    tab.list.setCurrentRow(1)
    assert tab.f_template.text().startswith("photo of")
    tab.f_steps.setValue(30)
    tab.f_scheduler.setCurrentText("exponential")
    tab._add_model()
    tab.f_id.setText("tiny")
    tab.f_model.setText("../models/tiny.gguf")
    tab.f_runner.setCurrentText("stable-diffusion.cpp-b1248-cpu")
    assert "missing tiny.gguf" in tab.f_state.text()
    tab._new_runner()
    tab.table.item(2, 1).setText("/opt/sd/sd-cli")
    assert tab.changed()
    dlg._save()
    assert dlg.saved and dlg.images_changed and not dlg.hotseat_changed
    s = load_images(cfg / "images.yaml")
    assert s.models["sdxl-1.0"].steps == 30 and s.models["sdxl-1.0"].scheduler == "exponential"
    assert s.models["sdxl-1.0"].negative_prompt == "blurry, watermark"
    assert s.models["sdxl-1.0"].prompt_template == "photo of {prompt}, 35 mm: sharp"
    assert s.models["sd-turbo"].prompt_template == ""
    assert s.models["tiny"].runner == ["stable-diffusion.cpp-b1248-cpu"] and "sd-runner1" in s.runners
    assert "# Turbo models are trained for very few steps" in (cfg / "images.yaml").read_text(encoding="utf-8")

    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[2]))
    dlg = OptionsDialog(Settings.load(cfg / "hotseat.yaml"))
    dlg.images.list.setCurrentRow(0)
    dlg.images.f_id.setText("tiny")                       # two models with one id
    dlg._save()
    assert not dlg.saved and "two image models have this id" in warned[0]

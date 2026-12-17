"""The project was called local-model-harness: an existing setup keeps working under the name Hotseat."""

import os

from fastapi.testclient import TestClient

from hotseat.api.app import create_app
from hotseat.config import default_config_path, env

from conftest import make_config


def test_old_config_name_and_env_vars(tmp_path, monkeypatch):
    monkeypatch.delenv("HOTSEAT_CONFIG", raising=False)
    monkeypatch.delenv("HARNESS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "harness.yaml").write_text("port: 8642\n", encoding="utf-8")
    assert default_config_path() == tmp_path / "config" / "harness.yaml"      # only the old one: used
    (tmp_path / "config" / "hotseat.yaml").write_text("port: 8642\n", encoding="utf-8")
    assert default_config_path() == tmp_path / "config" / "hotseat.yaml"      # the new one wins
    monkeypatch.setenv("HARNESS_CONFIG", "old.yaml")
    assert default_config_path().name == "old.yaml" and env("CONFIG") == "old.yaml"
    monkeypatch.setenv("HOTSEAT_CONFIG", "new.yaml")
    assert env("CONFIG") == "new.yaml"


def test_old_api_paths_still_answer(tmp_path, registry):
    with TestClient(create_app(make_config(tmp_path), registry)) as c:
        assert c.get("/hotseat/status").status_code == 200
        old = c.get("/harness/status")
        assert old.status_code == 200 and old.json() == c.get("/hotseat/status").json()


def test_the_client_folder_moves_to_the_new_name(tmp_path, monkeypatch):
    import sys

    from hotseat.client import history
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    old = tmp_path / "local-model-harness"
    (old / "chats").mkdir(parents=True)
    (old / "chats" / "c.json").write_text("{}", encoding="utf-8")
    assert history.app_dir() == tmp_path / "hotseat"
    assert (tmp_path / "hotseat" / "chats" / "c.json").is_file() and not old.exists()
    assert history.app_dir() == tmp_path / "hotseat"                         # again: nothing to move


def test_a_projects_working_folder_moves_too(tmp_path):
    from hotseat.client.workspace import Workspace
    (tmp_path / ".git").mkdir()
    (tmp_path / ".harness" / "scripts").mkdir(parents=True)
    (tmp_path / ".harness" / "scripts" / "check.py").write_text("print(1)\n", encoding="utf-8")
    Workspace(tmp_path).prepare_scratch()
    assert (tmp_path / ".hotseat" / "scripts" / "check.py").is_file() and not (tmp_path / ".harness").exists()
    assert "/.hotseat/" in (tmp_path / ".git" / "info" / "exclude").read_text(encoding="utf-8")


def test_client_settings_are_copied_from_the_old_name(tmp_path):
    import pytest
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6.QtCore import QSettings

    from hotseat.client.gui import client_settings

    def make(org, app):                  # files in tmp_path, never the user's real settings
        return QSettings(str(tmp_path / f"{org}-{app}.ini"), QSettings.IniFormat)
    old = make("local-model-harness", "client")
    old.setValue("workspace", "/some/folder")
    old.setValue("images/negative/sdxl-1.0", "blurry")
    old.sync()
    s = client_settings(make)
    assert s.value("workspace") == "/some/folder" and s.value("images/negative/sdxl-1.0") == "blurry"
    s.setValue("workspace", "/elsewhere")
    s.sync()
    assert client_settings(make).value("workspace") == "/elsewhere"         # copied once, not again
    assert sorted(p.name for p in tmp_path.iterdir()) == ["hotseat-client.ini", "local-model-harness-client.ini"]

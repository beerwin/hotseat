"""Editors for fields with several values (the "…" buttons in Options)."""

import os

import pytest

from PySide6 import QtCore
from PySide6.QtWidgets import QApplication

from hotseat.client.value_editors import (
    TableEditor, group_args, is_flag, join_command, join_list, split_command, split_list, ungroup_args,
)


@pytest.fixture(scope="module")
def qapp():
    QApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)  # before the app: QtWebEngine
    return QApplication.instance() or QApplication([])


def test_args_become_flag_rows_and_back():
    args = ["-ngl", "99", "--no-op-offload", "-ub", "512", "--temp", "-1.0", "--cpu-range", "0,2,4", "-fa", "on"]
    rows = group_args(args)
    assert rows == [("-ngl", "99"), ("--no-op-offload", ""), ("-ub", "512"), ("--temp", "-1.0"),
                    ("--cpu-range", "0,2,4"), ("-fa", "on")]
    assert ungroup_args(rows) == args


def test_plain_arguments_and_second_values_get_their_own_rows():
    rows = group_args(["llama-server.exe", "--port", "8080", "extra", "-m", "C:\\models\\a b.gguf"])
    assert rows == [("", "llama-server.exe"), ("--port", "8080"), ("", "extra"), ("-m", "C:\\models\\a b.gguf")]
    assert ungroup_args(rows) == ["llama-server.exe", "--port", "8080", "extra", "-m", "C:\\models\\a b.gguf"]


def test_a_flag_typed_with_its_value_is_split():
    assert ungroup_args([("--temp 0.7", ""), ("-t", "12")]) == ["--temp", "0.7", "-t", "12"]


def test_negative_numbers_are_values():
    assert not is_flag("-1") and not is_flag("-0.5") and not is_flag("-") and is_flag("-t") and is_flag("--x")


def test_lists_and_commands():
    assert split_list(" a, b ,, c ") == ["a", "b", "c"] and join_list(["a", " ", "b"]) == "a, b"
    args = ["C:\\Program Files\\llama\\llama-server.exe" if os.name == "nt" else "/opt/llama dir/llama-server",
            "--port", "80"]
    assert split_command(join_command(args)) == args


def test_the_table_editor_adds_moves_and_removes_rows(qapp):
    dlg = TableEditor("t", ["Name", "Value"], [("A", "1"), ("B", "2")], choices={0: ["A", "B", "C"]})
    dlg.add_row()
    dlg.table.cellWidget(2, 0).setCurrentText("C")
    dlg.table.item(2, 1).setText("3")
    dlg.table.selectRow(2)
    dlg.move_row(-1)
    assert dlg.rows() == [["A", "1"], ["C", "3"], ["B", "2"]]
    dlg.table.selectRow(0)
    dlg.remove_row()
    dlg.add_row()                                   # an empty row is left out
    assert dlg.rows() == [["C", "3"], ["B", "2"]]
    dlg.close()


@pytest.fixture
def options_dialog(tmp_path, qapp):
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    (tmp_path / "hotseat.yaml").write_text(
        "registry: models.yaml\nbackground_model_patterns: [haiku]\n"
        "runners:\n  a: {path: a, args: [-t, '12'], env: {X: '1'}}\n  b: {path: b}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, path: r.gguf, runner: [a], args: [-ngl, '0'],"
        " runner_args: {ik_llama.cpp: [-rtr]}}\n", encoding="utf-8")
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), mcp_path=tmp_path / "mcp.json")
    yield dlg
    dlg.close()


def test_the_buttons_open_editors_and_write_back(options_dialog, monkeypatch):
    from hotseat.client import options
    dlg = options_dialog
    seen = {}

    def fake_list(parent, title, values, choices=(), hint="", label="Value"):
        seen["list"] = (values, list(choices))
        return [*values, "b"]
    monkeypatch.setattr(options, "edit_list", fake_list)
    dlg._edit_runner_list(dlg.m_runner, "Runner")
    assert seen["list"] == (["a"], ["a", "b"]) and dlg.m_runner.currentText() == "a, b"

    monkeypatch.setattr(options, "edit_args", lambda parent, title, args, hint="": seen.setdefault("args", args) and
                        [*args, "--no-op-offload"])
    dlg._edit_model_args()
    assert seen["args"] == ["-ngl", "0"] and dlg.m_args.text() == "-ngl 0 --no-op-offload"

    def fake_pairs(parent, title, pairs, key_label="Name", value_label="Value", key_choices=(), hint=""):
        seen.setdefault("pairs", []).append((pairs, list(key_choices)))
        return [*pairs, ("b", "-t 8")] if "Args per runner" in title else [*pairs, ("Y", "2")]
    monkeypatch.setattr(options, "edit_pairs", fake_pairs)
    dlg._edit_runner_args()
    assert seen["pairs"][0] == ([("ik_llama.cpp", "-rtr")], ["a", "b", "llama.cpp", "ik_llama.cpp", "llamafile"])
    assert dlg.m_runner_args.toPlainText() == "ik_llama.cpp: -rtr\nb: -t 8"
    assert dlg._edit_runner_cell_env("X=1") == "X=1 Y=2"
    assert dlg._edit_runner_cell_args("-t 12") == "-t 12 --no-op-offload"

    m = dlg.models[0]                                    # the field edits reached the model being edited
    assert m["runner"] == ["a", "b"] and m["args"] == ["-ngl", "0", "--no-op-offload"]
    assert m["runner_args"] == {"ik_llama.cpp": ["-rtr"], "b": ["-t", "8"]}


def test_every_multi_value_field_has_a_button(options_dialog):
    from hotseat.client.options import _EditorRow, _ListEdit, _PathEdit
    dlg = options_dialog
    rows = {r.field for r in dlg.findChildren(_EditorRow)}
    for field in (dlg.m_args, dlg.m_runner, dlg.m_vision_runner, dlg.m_runner_args, dlg.s_args, dlg.s_env,
                  dlg.s_headers):
        assert field in rows
    assert isinstance(dlg.widgets["background_model_patterns"], _ListEdit)
    server = dlg.widgets["llama_server"]
    assert isinstance(server, _PathEdit) and server.layout().count() == 3      # field, Browse…, …
    for col in (dlg.R_ARGS, dlg.R_ENV):
        assert dlg.r_table.itemDelegateForColumn(col) is not None


def test_the_runners_table_cell_button_writes_back(options_dialog, qapp, monkeypatch):
    from PySide6.QtWidgets import QToolButton
    from hotseat.client import options
    dlg = options_dialog
    monkeypatch.setattr(options, "edit_pairs", lambda parent, title, pairs, *a, **k: [*pairs, ("GGML_PIN_SOFT", "1")])
    t = dlg.r_table
    row = next(i for i in range(t.rowCount()) if t.item(i, dlg.R_NAME).text() == "a")
    t.setCurrentCell(row, dlg.R_ENV)
    t.editItem(t.item(row, dlg.R_ENV))
    qapp.processEvents()
    button = next(b for b in t.viewport().findChildren(QToolButton) if b.text() == "…")
    button.click()
    qapp.processEvents()
    assert t.item(row, dlg.R_ENV).text() == "X=1 GGML_PIN_SOFT=1"
    assert dlg.runner_values()["a"]["env"] == {"X": "1", "GGML_PIN_SOFT": "1"}

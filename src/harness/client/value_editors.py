"""Editors for settings that hold several values (runner lists, command-line arguments, environment
variables, headers...), opened in their own window from a field's "…" button.

Each editor edits a list of rows and gives it back; the field keeps its one-line (or few-line) text form,
so typing in the field directly still works. The conversions between the two forms are here too, kept
free of Qt so they can be tested on their own."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from typing import Callable, Iterable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QHeaderView, QPushButton,
    QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from .widgets import Hint

# --- text forms <-> rows -------------------------------------------------------------------------------

_NUMBER = re.compile(r"^-\d|^-\.\d")


def is_flag(token: str) -> bool:
    """-x / --name, but not a negative number (a value such as --temp -1)."""
    return token.startswith("-") and len(token) > 1 and not _NUMBER.match(token)


def group_args(args: Iterable[str]) -> list[tuple[str, str]]:
    """Arguments as (flag, value) rows: a flag takes the next argument as its value when that isn't a flag;
    anything else (a program, a positional argument, a flag's second value) is a row without a flag."""
    rows: list[list[str]] = []
    for a in args:
        a = str(a)
        if is_flag(a):
            rows.append([a, ""])
        elif rows and rows[-1][0] and rows[-1][1] == "":
            rows[-1][1] = a
        else:
            rows.append(["", a])
    return [(f, v) for f, v in rows]


def ungroup_args(rows: Iterable[Sequence[str]]) -> list[str]:
    """(flag, value) rows back to arguments. A flag cell may hold several words ("--temp 0.7"); a value is
    one argument as typed (spaces and backslashes kept: paths)."""
    out: list[str] = []
    for flag, value in rows:
        flag = flag.strip()
        if flag:
            out += shlex.split(flag) if any(c.isspace() for c in flag) else [flag]
        if value != "":
            out.append(value)
    return out


def split_list(text: str) -> list[str]:
    """'a, b, c' -> ['a', 'b', 'c']."""
    return [x.strip() for x in text.split(",") if x.strip()]


def join_list(values: Iterable[str]) -> str:
    return ", ".join(v.strip() for v in values if v.strip())


def split_command(text: str) -> list[str]:
    """A command line as typed in a field: shell quoting; on Windows backslashes are kept (paths) and
    "double quotes" removed."""
    if os.name == "nt":
        return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] == '"' else p for p in shlex.split(text, posix=False)]
    return shlex.split(text)


def join_command(args: Iterable[str]) -> str:
    args = [str(a) for a in args]
    return subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)


# --- the editor window ---------------------------------------------------------------------------------


class TableEditor(QDialog):
    """Rows of one or more columns: add, remove, reorder, edit in place. A column with `choices` offers them
    in a drop-down (and still takes any text)."""

    def __init__(self, title: str, columns: Sequence[str], rows: Iterable[Sequence[str]], hint: str = "",
                 choices: dict[int, Sequence[str]] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.columns = list(columns)
        self.choices = {i: list(c) for i, c in (choices or {}).items()}
        lay = QVBoxLayout(self)
        if hint:
            lay.addWidget(Hint(hint))
        self.table = QTableWidget(0, len(self.columns))
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        hdr = self.table.horizontalHeader()
        for i in range(len(self.columns)):
            hdr.setSectionResizeMode(i, QHeaderView.Stretch if i == len(self.columns) - 1 else QHeaderView.Interactive)
        if len(self.columns) > 1:
            self.table.setColumnWidth(0, 220)
        lay.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.add_btn = QPushButton("Add", clicked=self.add_row)
        self.remove_btn = QPushButton("Remove", clicked=self.remove_row)
        self.up_btn = QPushButton("Move up", clicked=lambda: self.move_row(-1))
        self.down_btn = QPushButton("Move down", clicked=lambda: self.move_row(1))
        for b in (self.add_btn, self.remove_btn, self.up_btn, self.down_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        lay.addLayout(buttons)
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        self._fill([list(r) for r in rows])
        self.resize(640 if len(self.columns) > 1 else 460, 380)

    # rows in and out
    def _fill(self, rows: list[list[str]], select: int | None = None) -> None:
        self.table.setRowCount(0)
        for r in rows:
            self._append(r)
        if select is not None and 0 <= select < self.table.rowCount():
            self.table.selectRow(select)

    def _append(self, values: Sequence[str]) -> int:
        i = self.table.rowCount()
        self.table.insertRow(i)
        for c in range(len(self.columns)):
            text = str(values[c]) if c < len(values) else ""
            if c in self.choices:
                combo = QComboBox(editable=True)
                combo.addItems(["", *[x for x in self.choices[c] if x]])
                combo.setCurrentText(text)
                self.table.setCellWidget(i, c, combo)
            else:
                self.table.setItem(i, c, QTableWidgetItem(text))
        return i

    def _cell(self, row: int, col: int) -> str:
        w = self.table.cellWidget(row, col)
        if isinstance(w, QComboBox):
            return w.currentText()
        item = self.table.item(row, col)
        return item.text() if item else ""

    def rows(self) -> list[list[str]]:
        """Every row, empty ones left out."""
        self.table.setCurrentItem(None)            # commits an edit in progress
        out = [[self._cell(r, c) for c in range(len(self.columns))] for r in range(self.table.rowCount())]
        return [r for r in out if any(x.strip() for x in r)]

    def _all_rows(self) -> list[list[str]]:
        return [[self._cell(r, c) for c in range(len(self.columns))] for r in range(self.table.rowCount())]

    # buttons
    def add_row(self) -> None:
        i = self._append([""] * len(self.columns))
        self.table.selectRow(i)
        w = self.table.cellWidget(i, 0)
        if isinstance(w, QComboBox):
            w.setFocus()
        else:
            self.table.editItem(self.table.item(i, 0))

    def remove_row(self) -> None:
        i = self.table.currentRow()
        if i >= 0:
            rows = self._all_rows()
            del rows[i]
            self._fill(rows, min(i, len(rows) - 1))

    def move_row(self, step: int) -> None:
        i = self.table.currentRow()
        j = i + step
        rows = self._all_rows()
        if i < 0 or not 0 <= j < len(rows):
            return
        rows[i], rows[j] = rows[j], rows[i]
        self._fill(rows, j)


# --- the editors per kind of value ---------------------------------------------------------------------


def edit_list(parent, title: str, values: list[str], choices: Sequence[str] = (), hint: str = "",
              label: str = "Value") -> list[str] | None:
    """An ordered list (runner names, model-name patterns). None if cancelled."""
    dlg = TableEditor(title, [label], [[v] for v in values], hint, {0: choices} if choices else None, parent)
    return [r[0].strip() for r in dlg.rows() if r[0].strip()] if dlg.exec() == QDialog.Accepted else None


def edit_pairs(parent, title: str, pairs: list[tuple[str, str]], key_label: str = "Name",
               value_label: str = "Value", key_choices: Sequence[str] = (), hint: str = "") -> list[tuple[str, str]] | None:
    """Name / value pairs (environment variables, headers, flags per runner). None if cancelled."""
    dlg = TableEditor(title, [key_label, value_label], pairs, hint, {0: key_choices} if key_choices else None, parent)
    if dlg.exec() != QDialog.Accepted:
        return None
    return [(k.strip(), v) for k, v in dlg.rows() if k.strip()]


def edit_args(parent, title: str, args: list[str], hint: str = "") -> list[str] | None:
    """Command-line arguments, one flag (with its value) per row. None if cancelled."""
    hint = hint or ("One flag per row, with its value if it takes one (e.g. -ngl  99). A row without a flag is "
                    "a plain argument (a program, a file). Values are used exactly as typed.")
    dlg = TableEditor(title, ["Flag", "Value"], group_args(args), hint, None, parent)
    return ungroup_args(dlg.rows()) if dlg.exec() == QDialog.Accepted else None


def editor_button(on_click: Callable[[], None], tooltip: str = "Edit in a window") -> QToolButton:
    """The "…" button beside a field."""
    b = QToolButton(text="…")
    b.setToolTip(tooltip)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(on_click)
    return b

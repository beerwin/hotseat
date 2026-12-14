"""Options › Runners › Download or build…: get a runner from its project's official release, or build it
from the project's source when there is none for this system (harness.runner_tools.plan decides)."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

from ..runner_tools import SOURCES, default_name, get_runner, plan


class _Bridge(QObject):
    planned = Signal(object, str)      # Plan or None, error
    line = Signal(str)
    finished = Signal(object, str)     # (name, exe, description) or None, error


class GetRunnerDialog(QDialog):
    def __init__(self, cfg, parent=None, *, client=None):
        """cfg: a HarnessConfig (its runners_dir is where runners go). client: an httpx.Client (tests)."""
        super().__init__(parent)
        self.setWindowTitle("Download or build a runner")
        self.setMinimumWidth(640)
        self.cfg, self._client = cfg, client
        self.result_runner: tuple[str, object, str, str] | None = None   # name, exe, kind, description
        self._plan = None
        self._cancel = threading.Event()
        self._busy = False
        self._name_edited = False
        self.bridge = _Bridge()
        self.bridge.planned.connect(self._planned)
        self.bridge.line.connect(self._log_line)
        self.bridge.finished.connect(self._finished)

        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItems(list(SOURCES))
        self.version = QLineEdit("latest")
        self.version.setToolTip("A release tag (e.g. b13171) for projects that publish builds; a branch, tag or "
                                "commit for projects built from source.")
        look = QPushButton("Look up", clicked=self._lookup)
        vrow = QHBoxLayout()
        vrow.addWidget(self.version, 1)
        vrow.addWidget(look)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.variant = QComboBox()
        self.name = QLineEdit()
        self.name.textEdited.connect(lambda _: setattr(self, "_name_edited", True))
        form.addRow("Project", self.kind)
        form.addRow("Version", vrow)
        form.addRow("", self.note)
        form.addRow("Build", self.variant)
        form.addRow("Runner name", self.name)
        lay.addLayout(form)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMinimumHeight(160)
        lay.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.go = QPushButton("Download", clicked=self._start)
        self.go.setEnabled(False)
        self.close_btn = QPushButton("Close", clicked=self._close_or_cancel)
        buttons.addWidget(self.go)
        buttons.addWidget(self.close_btn)
        lay.addLayout(buttons)
        self.kind.currentTextChanged.connect(lambda _: self._lookup())
        self.variant.currentTextChanged.connect(self._suggest_name)
        self._lookup()

    # ---- look up ------------------------------------------------------------------------------

    def _http(self):
        import httpx
        return self._client or httpx.Client(timeout=httpx.Timeout(30, read=300))

    def _lookup(self) -> None:
        if self._busy:
            return
        self.go.setEnabled(False)
        self.variant.clear()
        self.note.setText("Looking up…")
        kind, tag = self.kind.currentText(), self.version.text().strip() or "latest"

        def work():
            try:
                self.bridge.planned.emit(plan(self.cfg, kind, tag, self._http()), "")
            except Exception as e:
                self.bridge.planned.emit(None, str(e) or type(e).__name__)
        threading.Thread(target=work, daemon=True).start()

    def _planned(self, p, error: str) -> None:
        self._plan = p
        if p is None:
            self.note.setText(f"Can't look it up: {error}")
            return
        self.note.setText(p.note)
        self.variant.blockSignals(True)
        self.variant.addItems(p.variants)
        self.variant.blockSignals(False)
        if p.method == "download":
            # The usual pick for an NVIDIA card is CUDA 12 (CUDA 13 builds dropped older cards), else Vulkan.
            for want in ("cuda-12", "vulkan", "cpu"):
                hit = next((v for v in p.variants if want in v), None)
                if hit:
                    self.variant.setCurrentText(hit)
                    break
        self.go.setText("Download" if p.method == "download" else "Build")
        self.go.setEnabled(bool(p.variants))
        self._name_edited = False
        self._suggest_name()

    def _suggest_name(self, *_) -> None:
        if self._plan is not None and not self._name_edited and self.variant.currentText():
            self.name.setText(default_name(self._plan.kind, self._plan.version, self.variant.currentText()))

    # ---- get it -------------------------------------------------------------------------------

    def _log_line(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _start(self) -> None:
        p = self._plan
        if p is None or not self.variant.currentText():
            return
        self._busy = True
        self._cancel.clear()
        for w in (self.go, self.kind, self.version, self.variant, self.name):
            w.setEnabled(False)
        self.close_btn.setText("Cancel")
        kind, variant, name = p.kind, self.variant.currentText(), self.name.text().strip() or None
        tag = p.version if p.method == "download" else p.ref

        def work():
            try:
                got = get_runner(self.cfg, kind, tag, variant, name, echo=self.bridge.line.emit,
                                 client=self._http(), cancel=self._cancel)
                self.bridge.finished.emit(got, "")
            except Exception as e:
                self.bridge.finished.emit(None, str(e) or type(e).__name__)
        threading.Thread(target=work, daemon=True).start()

    def _finished(self, got, error: str) -> None:
        self._busy = False
        self.close_btn.setText("Close")
        for w in (self.go, self.kind, self.version, self.variant, self.name):
            w.setEnabled(True)
        if got is None:
            self.log.appendPlainText(f"Stopped: {error}" if self._cancel.is_set() else f"Failed: {error}")
            return
        name, exe, desc = got
        self.result_runner = (name, exe, self._plan.kind, desc)
        self.log.appendPlainText(f"Added runner {name}. Save Options to keep it.")
        self.accept()

    def _close_or_cancel(self) -> None:
        if self._busy:
            self._cancel.set()
            self.close_btn.setEnabled(False)
            self.log.appendPlainText("Stopping…")
            self.bridge.finished.connect(lambda *_: self.close_btn.setEnabled(True))
            return
        self.reject()

    def reject(self) -> None:
        if self._busy:              # Esc while working: cancel first
            self._close_or_cancel()
            return
        super().reject()

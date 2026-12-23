"""The windows opened from Options › Runners › Language model runners.

Download or build…: get a runner from its project's official release, or build it from the project's
source when there is none for this system (hotseat.runner_tools.plan decides), with local patches if
wanted. Rebuild…: build a source-built runner again from its recipe, the same commit in place or the
newest source as a new runner."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPlainTextEdit, QPushButton, QRadioButton, QVBoxLayout)

from ..runner_build import recipe, rebuild, rebuilt_name, resolve_source
from ..runner_tools import SOURCES, default_name, get_runner, plan


class _Bridge(QObject):
    planned = Signal(object, str)      # Plan or None, error
    line = Signal(str)
    finished = Signal(object, str)     # (name, exe, description) or None, error


class GetRunnerDialog(QDialog):
    def __init__(self, cfg, parent=None, *, client=None):
        """cfg: a HotseatConfig (its runners_dir is where runners go). client: an httpx.Client (tests)."""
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
        self.patches = QLineEdit()
        self.patches.setPlaceholderText("none")
        self.patches.setToolTip("Local patches (unified diffs, as git diff or diff -u write them) applied to the "
                                "source before building, separated by ';'. They are kept with the runner, so "
                                "Rebuild… applies them again. Builds from source only.")
        self.add_patch = QPushButton("Add…", clicked=self._choose_patches)
        prow = QHBoxLayout()
        prow.addWidget(self.patches, 1)
        prow.addWidget(self.add_patch)
        form.addRow("Project", self.kind)
        form.addRow("Version", vrow)
        form.addRow("", self.note)
        form.addRow("Build", self.variant)
        form.addRow("Patches", prow)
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
        for w in (self.patches, self.add_patch):
            w.setEnabled(p.method == "build")
        self.go.setEnabled(bool(p.variants))
        self._name_edited = False
        self._suggest_name()

    def _choose_patches(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Patches", "", "Patches (*.patch *.diff);;All files (*)")
        if files:
            have = self.patch_files()
            self.patches.setText(";".join(str(p) for p in [*have, *(Path(f) for f in files if Path(f) not in have)]))

    def patch_files(self) -> list[Path]:
        return [Path(x.strip()) for x in self.patches.text().split(";") if x.strip()]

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
        for w in (self.go, self.kind, self.version, self.variant, self.name, self.patches, self.add_patch):
            w.setEnabled(False)
        self.close_btn.setText("Cancel")
        kind, variant, name = p.kind, self.variant.currentText(), self.name.text().strip() or None
        tag = p.version if p.method == "download" else p.ref
        patches = self.patch_files() if p.method == "build" else []

        def work():
            try:
                got = get_runner(self.cfg, kind, tag, variant, name, echo=self.bridge.line.emit,
                                 client=self._http(), cancel=self._cancel, patches=patches)
                self.bridge.finished.emit(got, "")
            except Exception as e:
                self.bridge.finished.emit(None, str(e) or type(e).__name__)
        threading.Thread(target=work, daemon=True).start()

    def _finished(self, got, error: str) -> None:
        self._busy = False
        self.close_btn.setText("Close")
        for w in (self.go, self.kind, self.version, self.variant, self.name):
            w.setEnabled(True)
        for w in (self.patches, self.add_patch):
            w.setEnabled(self._plan is not None and self._plan.method == "build")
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


class _RebuildBridge(QObject):
    newest = Signal(object, str)       # SourceRef or None, error
    line = Signal(str)
    finished = Signal(object, str)     # (name, exe, description) or None, error


class RebuildRunnerDialog(QDialog):
    """Build a source-built runner again: the same commit in place (today's build tools, its patches), or
    the newest source as a new runner with the same args, environment and patches."""

    def __init__(self, cfg, name: str, folder: Path, models: list[str] = (), parent=None, *, client=None):
        """models: the ids of the models that use the runner (offered to move to a new build)."""
        super().__init__(parent)
        self.setWindowTitle(f"Rebuild {name}")
        self.setMinimumWidth(640)
        self.cfg, self.runner_name, self.folder, self._client = cfg, name, Path(folder), client
        self.result_runner: tuple[str, object, str] | None = None     # name, exe, description
        self._newest = None
        self._cancel = threading.Event()
        self._busy = False
        self.bridge = _RebuildBridge()
        self.bridge.newest.connect(self._got_newest)
        self.bridge.line.connect(lambda t: self.log.appendPlainText(t))
        self.bridge.finished.connect(self._finished)

        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.about = QLabel("")
        self.about.setWordWrap(True)
        form.addRow("Built from", self.about)
        self.same = QRadioButton("The same version again, in place (today's build tools, its patches)")
        self.newest = QRadioButton("The newest source, as a new runner (same args, environment and patches)")
        self.same.setChecked(True)
        form.addRow("Build", self.same)
        form.addRow("", self.newest)
        self.newest_note = QLabel("")
        self.newest_note.setWordWrap(True)
        form.addRow("", self.newest_note)
        self.name = QLineEdit()
        form.addRow("New runner's name", self.name)
        self.switch = QCheckBox(f"Start {', '.join(models)} on the new runner" if models else
                                "Start the models that use this runner on the new one")
        self.switch.setChecked(bool(models))
        self.switch.setEnabled(bool(models))
        form.addRow("", self.switch)
        lay.addLayout(form)
        self.log = QPlainTextEdit(readOnly=True)
        self.log.setMinimumHeight(160)
        lay.addWidget(self.log, 1)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.go = QPushButton("Rebuild", clicked=self._start)
        self.close_btn = QPushButton("Close", clicked=self._close_or_cancel)
        buttons.addWidget(self.go)
        buttons.addWidget(self.close_btn)
        lay.addLayout(buttons)
        self.same.toggled.connect(self._mode_changed)
        try:
            self.recipe = recipe(self.folder)
        except ValueError as e:
            self.recipe = None
            self.about.setText(str(e))
            for w in (self.go, self.same, self.newest, self.name, self.switch):
                w.setEnabled(False)
            return
        self.about.setText(self.recipe.describe())
        self._mode_changed()
        self._look_up_newest()

    def _http(self):
        import httpx
        return self._client or httpx.Client(timeout=httpx.Timeout(30, read=300))

    def _look_up_newest(self) -> None:
        self.newest_note.setText("Looking up the newest source…")
        repo = self.recipe.repo

        def work():
            try:
                self.bridge.newest.emit(resolve_source(repo, "latest", self._http()), "")
            except Exception as e:
                self.bridge.newest.emit(None, str(e) or type(e).__name__)
        threading.Thread(target=work, daemon=True).start()

    def _got_newest(self, src, error: str) -> None:
        self._newest = src
        if src is None:
            self.newest_note.setText(f"Can't look up the newest source: {error}")
            self.newest.setEnabled(False)
            self.same.setChecked(True)
        elif src.sha == self.recipe.commit:
            self.newest_note.setText(f"This runner is already at the newest commit (b{src.number}).")
            self.newest.setEnabled(False)
            self.same.setChecked(True)
        else:
            self.newest_note.setText(f"Newest: b{src.number} ({src.sha[:9]}), {src.number - self.recipe.build} "
                                     f"commits after this one.")
            self.name.setText(rebuilt_name(self.runner_name, self.recipe.kind, src.number, self.recipe.variant))
        self._mode_changed()

    def _mode_changed(self, *_) -> None:
        new = self.newest.isChecked()
        self.name.setEnabled(new and not self._busy)
        self.switch.setVisible(new)
        self.go.setText("Build" if new else "Rebuild")

    def _start(self) -> None:
        if self.recipe is None:
            return
        new = self.newest.isChecked()
        if new and self._newest is None:
            return
        name = self.name.text().strip() if new else None
        if new and (not name or name == self.runner_name):
            self.log.appendPlainText("Give the new runner a name of its own.")
            return
        self._busy = True
        self._cancel.clear()
        for w in (self.go, self.same, self.newest, self.name, self.switch):
            w.setEnabled(False)
        self.close_btn.setText("Cancel")
        ref = self._newest.sha if new else ""

        def work():
            try:
                got = rebuild(self.cfg, self.runner_name, self.folder, ref, name, echo=self.bridge.line.emit,
                              client=self._http(), cancel=self._cancel)
                self.bridge.finished.emit(got, "")
            except Exception as e:
                self.bridge.finished.emit(None, str(e) or type(e).__name__)
        threading.Thread(target=work, daemon=True).start()

    def _finished(self, got, error: str) -> None:
        self._busy = False
        self.close_btn.setText("Close")
        for w in (self.go, self.same, self.switch):
            w.setEnabled(True)
        self.newest.setEnabled(self._newest is not None and self._newest.sha != self.recipe.commit)
        self._mode_changed()
        if got is None:
            self.log.appendPlainText(f"Stopped: {error}" if self._cancel.is_set() else f"Failed: {error}")
            return
        self.result_runner = got
        if got[0] == self.runner_name:
            self.log.appendPlainText(f"Rebuilt {got[0]}.")
        else:
            self.log.appendPlainText(f"Added runner {got[0]}. Save Options to keep it.")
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
        if self._busy:
            self._close_or_cancel()
            return
        super().reject()

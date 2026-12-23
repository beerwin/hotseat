"""The options dialog's two image pages: image models, and the stable-diffusion.cpp builds (image
runners) that run them, both from images.yaml."""

from __future__ import annotations

import copy
import shlex
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSpinBox, QSplitter, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..images import MAX_SIDE, MAX_STEPS
from .image_settings import SAMPLERS, SCHEDULERS, ImageDoc
from .options import _CellEditorDelegate, _EditorRow, _hint, _parse_env, _PathEdit, _with_hint
from .value_editors import edit_args, edit_list, edit_pairs, join_list, split_list
from .widgets import Hint, TwoLineDelegate


NAME, PROGRAM, ARGS, ENV, DESC = range(5)


class ImagesTab(QWidget):
    """Holds images.yaml while it is edited. Not shown itself: the dialog shows models_page and runners_page."""

    def __init__(self, doc: ImageDoc, parent=None):
        super().__init__(parent)
        self.doc = doc
        self.models = doc.models()
        self.current: dict | None = None
        self._loading = False
        self._runners_initial = doc.runners()
        self._initial = (copy.deepcopy(self._runners_initial), copy.deepcopy(self.models))
        base = doc.path.parent

        # ---- image runners ----
        self.table = t = QTableWidget(0, 5)
        t.setHorizontalHeaderLabels(["Name", "Program (sd-cli)", "Extra args", "Environment", "Description"])
        t.horizontalHeaderItem(ARGS).setToolTip("Flags this runner always gets, e.g. -t 24 (threads). This system's. "
                                                "Double-click, then … to edit them in a window.")
        t.horizontalHeaderItem(ENV).setToolTip("Environment variables for this runner's sd-cli, as NAME=value "
                                               "separated by spaces. This system's.")
        hdr = t.horizontalHeader()
        hdr.setSectionResizeMode(PROGRAM, QHeaderView.Stretch)
        for c in (NAME, ARGS, ENV, DESC):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        t.verticalHeader().hide()
        t.setMinimumHeight(t.horizontalHeader().sizeHint().height() + 3 * t.verticalHeader().defaultSectionSize() + 6)
        t.setItemDelegateForColumn(ARGS, _CellEditorDelegate(t, self._edit_cell_args))
        t.setItemDelegateForColumn(ENV, _CellEditorDelegate(t, self._edit_cell_env))
        for name, r in self._runners_initial.items():
            self._add_runner_row(name, r)
        t.itemChanged.connect(self._runners_changed)
        rrow = QHBoxLayout()
        rrow.addWidget(QPushButton("Add", clicked=self._new_runner))
        rrow.addWidget(QPushButton("Remove", clicked=self._remove_runner))
        rrow.addWidget(QPushButton("Choose program…", clicked=self._choose_program))
        rrow.addStretch(1)
        self.runners_page = QWidget()
        rl = QVBoxLayout(self.runners_page)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(_hint("stable-diffusion.cpp builds; the program paths are this system's. Saved changes apply to "
                           f"the next picture, without a restart. File: {doc.path}"))
        rl.addWidget(t, 1)
        rl.addLayout(rrow)

        # ---- image models ----
        self.list = QListWidget()
        self.list.setItemDelegate(TwoLineDelegate(self.list))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._select)
        mrow = QHBoxLayout()
        for label, fn in (("Add", self._add_model), ("Duplicate", self._duplicate_model), ("Remove", self._remove_model)):
            mrow.addWidget(QPushButton(label, clicked=fn))
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.list, 1)
        ll.addLayout(mrow)

        self.f_id = QLineEdit()
        self.f_desc = QLineEdit()
        self.f_model = _PathEdit(False, base)
        self.f_vae = _PathEdit(False, base)
        self.f_vae.edit.setPlaceholderText("optional: a separate VAE")
        self.f_tae = _PathEdit(False, base)
        self.f_tae.edit.setPlaceholderText("optional: a tiny decoder (TAESD), for fast pictures")
        self.f_runner = QComboBox(editable=True)
        self.f_runner.lineEdit().setPlaceholderText("every image runner, in order")
        self.f_runner.currentTextChanged.connect(self.f_runner.setToolTip)
        self.f_width = QSpinBox(minimum=64, maximum=MAX_SIDE, singleStep=64, suffix=" px")
        self.f_height = QSpinBox(minimum=64, maximum=MAX_SIDE, singleStep=64, suffix=" px")
        size = QHBoxLayout()
        size.setContentsMargins(0, 0, 0, 0)
        size.addWidget(self.f_width)
        size.addWidget(QLabel("×"))
        size.addWidget(self.f_height)
        size.addStretch(1)
        size_w = QWidget()
        size_w.setLayout(size)
        self.f_steps = QSpinBox(minimum=1, maximum=MAX_STEPS)
        self.f_cfg = QDoubleSpinBox(minimum=0, maximum=30, singleStep=0.5, decimals=1)
        self.f_sampler = QComboBox(editable=True)
        self.f_sampler.addItems(["", *SAMPLERS])
        self.f_sampler.lineEdit().setPlaceholderText("sd-cli's default for the model")
        self.f_scheduler = QComboBox(editable=True)
        self.f_scheduler.addItems(["", *SCHEDULERS])
        self.f_scheduler.lineEdit().setPlaceholderText("sd-cli's default for the model")
        self.f_template = QLineEdit(placeholderText="e.g. watercolour painting, soft light")
        self.f_negative = QLineEdit(placeholderText="e.g. blurry, low quality, watermark, text")
        self.f_args = QLineEdit(placeholderText="e.g. --vae-tiling")
        self.f_state = Hint(dim=False)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Id", self.f_id)
        form.addRow("Description", self.f_desc)
        form.addRow("Checkpoint", _with_hint(self.f_model, "The model file (sd-cli -m), e.g. a .safetensors or "
                                             ".gguf checkpoint. Relative paths start at the file's folder."))
        form.addRow("VAE", self.f_vae)
        form.addRow("Tiny decoder", self.f_tae)
        form.addRow("Runner", _with_hint(_EditorRow(self.f_runner, self._edit_runner_list),
                                         "Image runner(s), comma-separated: the first one set up on this system "
                                         "is used. Empty: every image runner, in the order of Runners › Image runners."))
        form.addRow("Size", _with_hint(size_w, "The picture's width and height (multiples of 8; a request may "
                                       "ask for another size)."))
        form.addRow("Steps", _with_hint(self.f_steps, "Sampling steps. Turbo models: 1-4; others: 20-30."))
        form.addRow("Guidance", _with_hint(self.f_cfg, "How closely to follow the prompt (cfg scale). Turbo "
                                           "models: 1 (also faster); others: 5-7."))
        form.addRow("Sampler", self.f_sampler)
        form.addRow("Scheduler", self.f_scheduler)
        form.addRow("Added to prompts", _with_hint(
            self.f_template, "Text every picture's prompt gets from this model, such as a style: added after the "
                             "prompt, or around it where you write {prompt}, e.g. 'photo of {prompt}, 35 mm'. "
                             "Describe what to see: image models don't follow instructions, so they have no "
                             "system prompt."))
        self.f_negative_hint = _hint("")
        neg = QWidget()
        nv = QVBoxLayout(neg)
        nv.setContentsMargins(0, 0, 0, 0)
        nv.setSpacing(2)
        nv.addWidget(self.f_negative)
        nv.addWidget(self.f_negative_hint)
        form.addRow("Negative prompt", neg)
        form.addRow("Extra args", _with_hint(_EditorRow(self.f_args, self._edit_model_args),
                                             "Other sd-cli flags, e.g. --vae-tiling (decode in pieces: less memory)."))
        form.addRow("Here", self.f_state)
        right = QWidget()
        right.setLayout(form)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(right)
        for w in (self.f_id, self.f_desc, self.f_args, self.f_template, self.f_negative, self.f_model.edit,
                  self.f_vae.edit, self.f_tae.edit):
            w.textChanged.connect(self._form_changed)
        for c in (self.f_runner, self.f_sampler, self.f_scheduler):
            c.currentTextChanged.connect(self._form_changed)
        for s in (self.f_width, self.f_height, self.f_steps, self.f_cfg):
            s.valueChanged.connect(self._form_changed)

        msplit = QSplitter(Qt.Horizontal)
        msplit.addWidget(left)
        msplit.addWidget(scroll)
        msplit.setSizes([260, 700])
        self.models_page = QWidget()
        ml = QVBoxLayout(self.models_page)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.addWidget(_hint(
            f"Image models make pictures with stable-diffusion.cpp's sd-cli: in the chat (pick one in the model "
            f"box), with `hotseat image`, or through POST /v1/images/generations. While a picture is made "
            f"the harness unloads its main model. Saved changes apply to the next picture, without a restart. "
            f"File: {doc.path}" + ("" if self.models else "\nNone yet: `uv run hotseat images install sd-turbo` in the harness's "
                                   "folder sets one up; then open Options again.")))
        ml.addWidget(msplit, 1)
        self._runners_changed()
        self._refresh_list()
        if self.models:
            self.list.setCurrentRow(0)
        else:
            self._select(-1)

    # ---- runners ---------------------------------------------------------------------

    def _add_runner_row(self, name: str, r: dict) -> None:
        t = self.table
        i = t.rowCount()
        t.blockSignals(True)
        t.insertRow(i)
        t.setItem(i, NAME, QTableWidgetItem(name))
        t.setItem(i, PROGRAM, QTableWidgetItem(str(r.get("path") or "")))
        t.setItem(i, ARGS, QTableWidgetItem(shlex.join(str(a) for a in r.get("args") or [])))
        t.setItem(i, ENV, QTableWidgetItem(shlex.join(f"{k}={v}" for k, v in (r.get("env") or {}).items())))
        t.setItem(i, DESC, QTableWidgetItem(r.get("description") or ""))
        t.blockSignals(False)

    def runner_values(self) -> dict[str, dict]:
        out = {}
        t = self.table
        for i in range(t.rowCount()):
            name = (t.item(i, NAME).text() if t.item(i, NAME) else "").strip()
            if not name:
                continue
            old = self._runners_initial.get(name, {})
            try:
                args = shlex.split(t.item(i, ARGS).text())
            except ValueError:
                args = old.get("args", [])
            env = _parse_env(t.item(i, ENV).text())
            out[name] = {"path": t.item(i, PROGRAM).text().strip(), "args": args,
                         "env": old.get("env", {}) if env is None else env,
                         "description": t.item(i, DESC).text().strip()}
        return out

    def _new_runner(self) -> None:
        n = 1
        while f"sd-runner{n}" in self.runner_values():
            n += 1
        self._add_runner_row(f"sd-runner{n}", {})
        self.table.setCurrentCell(self.table.rowCount() - 1, NAME)
        self._runners_changed()

    def _remove_runner(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)
            self._runners_changed()

    def _choose_program(self) -> None:
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self.window(), "Choose program", "Select an image runner first.")
            return
        start = self.table.item(row, PROGRAM).text() or str(self.doc.path.parent)
        if not Path(start).is_absolute():
            start = str((self.doc.path.parent / start).resolve())
        path, _ = QFileDialog.getOpenFileName(self.window(), "sd-cli program", start)
        if path:
            self.table.item(row, PROGRAM).setText(path)

    def _edit_cell_args(self, text: str) -> str | None:
        try:
            args = shlex.split(text)
        except ValueError as e:
            QMessageBox.warning(self.window(), "Extra args", f"Can't read the current value ({e}).")
            return None
        new = edit_args(self.window(), "Image runner's extra args", args)
        return None if new is None else shlex.join(new)

    def _edit_cell_env(self, text: str) -> str | None:
        env = _parse_env(text)
        if env is None:
            QMessageBox.warning(self.window(), "Environment", "Can't read the current value: it should be NAME=value words.")
            return None
        new = edit_pairs(self.window(), "Image runner's environment", list(env.items()), "Name", "Value",
                         hint="Environment variables for this runner's sd-cli (this system's).")
        return None if new is None else shlex.join(f"{k}={v}" for k, v in new)

    def _runners_changed(self, *_) -> None:
        names = list(self.runner_values())
        text = self.f_runner.currentText()
        self.f_runner.blockSignals(True)
        self.f_runner.clear()
        self.f_runner.addItems(["", *names])
        self.f_runner.setCurrentText(text)
        self.f_runner.blockSignals(False)
        self._update_states()

    # ---- models ----------------------------------------------------------------------

    def _detail(self, m: dict) -> str:
        return (f"{m.get('width', 512)}×{m.get('height', 512)}, {m.get('steps', 20)} steps · "
                + self.doc.state(self.runner_values(), m))

    def _set_item(self, item: QListWidgetItem, m: dict) -> None:
        item.setText(f"{m.get('id') or '(new image model)'}  —  {self._detail(m)}")   # tests, accessibility
        item.setData(TwoLineDelegate.TITLE, m.get("id") or "(new image model)")
        item.setData(TwoLineDelegate.DETAIL, self._detail(m))
        item.setToolTip(m.get("description") or "")

    def _refresh_list(self) -> None:
        row = self.list.currentRow()
        self.list.blockSignals(True)
        self.list.clear()
        for m in self.models:
            item = QListWidgetItem()
            self._set_item(item, m)
            self.list.addItem(item)
        self.list.blockSignals(False)
        if 0 <= row < len(self.models):
            self.list.setCurrentRow(row)

    def _update_states(self) -> None:
        for i, m in enumerate(self.models):
            if self.list.item(i):
                self._set_item(self.list.item(i), m)
        if self.current is not None:
            self.f_state.setText(self.doc.state(self.runner_values(), self.current))

    def _select(self, row: int) -> None:
        self.current = self.models[row] if 0 <= row < len(self.models) else None
        m = self.current or {}
        self._loading = True
        for w in (self.f_id, self.f_desc, self.f_model, self.f_vae, self.f_tae, self.f_runner, self.f_width,
                  self.f_height, self.f_steps, self.f_cfg, self.f_sampler, self.f_scheduler, self.f_template, self.f_negative,
                  self.f_args):
            w.setEnabled(self.current is not None)
        self.f_id.setText(m.get("id", ""))
        self.f_desc.setText(m.get("description", ""))
        self.f_model.setText(str(m.get("model") or ""))
        self.f_vae.setText(str(m.get("vae") or ""))
        self.f_tae.setText(str(m.get("tae") or ""))
        self.f_runner.setCurrentText(join_list(m.get("runner") or []))
        self.f_runner.lineEdit().setCursorPosition(0)
        self.f_width.setValue(int(m.get("width") or 512))
        self.f_height.setValue(int(m.get("height") or 512))
        self.f_steps.setValue(int(m.get("steps") or 20))
        self.f_cfg.setValue(float(m.get("cfg_scale") if m.get("cfg_scale") is not None else 7.0))
        self.f_sampler.setCurrentText(m.get("sampler") or "")
        self.f_scheduler.setCurrentText(m.get("scheduler") or "")
        self.f_args.setText(shlex.join(m.get("args") or []))
        self.f_template.setText(m.get("prompt_template") or "")
        self.f_negative.setText(m.get("negative_prompt") or "")
        self._negative_hint()
        for e in (self.f_id, self.f_desc, self.f_args, self.f_template, self.f_negative, self.f_model.edit,
                  self.f_vae.edit, self.f_tae.edit):
            e.setCursorPosition(0)
        self.f_state.setText(self.doc.state(self.runner_values(), m) if self.current is not None else "")
        self._loading = False

    def _form_changed(self, *_) -> None:
        if self._loading or self.current is None:
            return
        m = self.current
        m["id"] = self.f_id.text().strip()
        for key, w in (("description", self.f_desc), ("model", self.f_model), ("vae", self.f_vae), ("tae", self.f_tae)):
            m[key] = w.text().strip() or None
        m["runner"] = split_list(self.f_runner.currentText())
        m["width"], m["height"] = self.f_width.value(), self.f_height.value()
        m["steps"], m["cfg_scale"] = self.f_steps.value(), round(self.f_cfg.value(), 2)
        m["sampler"] = self.f_sampler.currentText().strip() or None
        m["scheduler"] = self.f_scheduler.currentText().strip() or None
        m["prompt_template"] = self.f_template.text().strip() or None
        m["negative_prompt"] = self.f_negative.text().strip() or None
        self._negative_hint()
        try:
            m["args"] = shlex.split(self.f_args.text())
            self.f_args.setStyleSheet("")
        except ValueError:
            self.f_args.setStyleSheet("color: #d9480f")     # unbalanced quotes; keep the last good args
        self._update_states()

    def _negative_hint(self) -> None:
        """Whether this model can use a negative prompt: only with guidance above 1."""
        if self.f_cfg.value() > 1:
            self.f_negative_hint.setText("What pictures should not show, unless the request gives its own. "
                                         "In the chat: the Avoid field under the message.")
        else:
            self.f_negative_hint.setText("Not used at guidance 1 (sd-cli then skips the pass a negative prompt "
                                         "steers): raise Guidance above 1 to use one, which makes pictures "
                                         "about twice as slow.")

    def _add_model(self) -> None:
        self.models.append({"id": "new-image-model", "_key": None, "runner": [], "width": 512, "height": 512,
                            "steps": 20, "cfg_scale": 7.0, "args": []})
        self._refresh_list()
        self.list.setCurrentRow(len(self.models) - 1)
        self.f_id.setFocus()
        self.f_id.selectAll()

    def _duplicate_model(self) -> None:
        if not self.current:
            return
        dup = copy.deepcopy(self.current)
        dup.update(_key=None, id=f"{self.current.get('id', 'model')}-copy")
        self.models.append(dup)
        self._refresh_list()
        self.list.setCurrentRow(len(self.models) - 1)

    def _remove_model(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        del self.models[row]
        self._refresh_list()
        self.list.setCurrentRow(min(row, len(self.models) - 1))
        if not self.models:
            self._select(-1)

    def _edit_runner_list(self) -> None:
        new = edit_list(self.window(), f"Image runners: {self.f_id.text()}", split_list(self.f_runner.currentText()),
                        choices=list(self.runner_values()), label="Image runner",
                        hint="The first one set up on this system is used. Empty: every image runner, in order.")
        if new is not None:
            self.f_runner.setCurrentText(join_list(new))
            self.f_runner.lineEdit().setCursorPosition(0)

    def _edit_model_args(self) -> None:
        try:
            args = shlex.split(self.f_args.text())
        except ValueError as e:
            QMessageBox.warning(self.window(), "Extra args", f"Can't read the current value ({e}).")
            return
        new = edit_args(self.window(), f"sd-cli args: {self.f_id.text()}", args)
        if new is not None:
            self.f_args.setText(shlex.join(new))

    # ---- for the dialog ----------------------------------------------------------------

    def _clean_models(self) -> list[dict]:
        return [{k: v for k, v in m.items() if v not in (None, "", [])} for m in self.models]

    def changed(self) -> bool:
        return (self.runner_values(), self._clean_models()) != (
            self._initial[0], [{k: v for k, v in m.items() if v not in (None, "", [])} for m in self._initial[1]])

    def errors(self) -> list[str]:
        return self.doc.validate(self.runner_values(), self._clean_models())

    def save(self) -> None:
        self.doc.save(self.runner_values(), self._clean_models())
        self._runners_initial = self.runner_values()
        self.models = self.doc.models()
        self._initial = (copy.deepcopy(self._runners_initial), copy.deepcopy(self.models))

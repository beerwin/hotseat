"""Options dialog: every harness setting (harness.yaml) and the model list (models.yaml)."""

from __future__ import annotations

import copy
import os
import shlex
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTabWidget,
    QVBoxLayout, QWidget,
)

from ..config import HarnessConfig
from ..downloader import ensure_downloaded, expected_files, is_downloaded, local_dir
from ..registry import CAPABILITIES, ModelSpec
from .settings import HARNESS_KEYS, Settings, field_kind
from .widgets import Hint, TwoLineDelegate

# key: (section, label, help). Every HarnessConfig field must be listed.
FIELDS: dict[str, tuple[str, str, str]] = {
    "host": ("Server", "Listen address", "127.0.0.1 = this machine only. 0.0.0.0 exposes the harness to your network (it has no authentication)."),
    "port": ("Server", "Port", "Clients connect to http://<address>:<port>."),
    "backend_host": ("Server", "Backend address", "Where the llama-server processes listen. Leave at 127.0.0.1."),
    "llama_server": ("Files", "llama-server", "The llama-server program. A bare name is looked up on PATH, then in the winget package folder."),
    "registry": ("Files", "Model list file", "models.yaml, relative to the settings file's folder."),
    "models_dir": ("Files", "Models folder", "Where downloaded model files are stored."),
    "log_dir": ("Files", "Log folder", "llama-server output goes to <log folder>/<model>.log."),
    "vram_budget_mb": ("Models", "VRAM budget (MB)", "GPU memory a main model may use. Models that need more are never picked."),
    "idle_ttl_s": ("Models", "Unload after idle (s)", "The main model is unloaded after this many idle seconds; the router stays loaded."),
    "auto_download": ("Models", "Download missing models on demand", "Off: route only to downloaded models. On: a request that needs a missing model downloads it first (can take many minutes)."),
    "preload_router": ("Models", "Load the router model at start", "Keeps the small router model ready for classification and background calls."),
    "save_kv_cache": ("Models", "Keep the KV cache across unloads", "When a model is swapped out or unloaded, save what it has read to disk, and restore it when the model loads again, so a long conversation doesn't re-read its whole prompt. Needs disk space about the size of the context."),
    "load_vision_on_demand": ("Models", "Load vision files only for images", "A model's vision file is loaded only when a request contains an image (the model reloads, about 15 s). Text work then uses less VRAM, and its KV cache can be kept: llama-server can't save it with a vision file loaded."),
    "kv_cache_dir": ("Files", "KV cache folder", "Where saved KV caches go (one folder per model)."),
    "startup_timeout_s": ("Models", "Model start timeout (s)", "How long a model may take to load before it counts as failed."),
    "stream_keepalive_s": ("Models", "Keepalive interval (s)", "While a streamed request waits (model load, long prompt), clients get a ping this often so they don't time out."),
    "classifier": ("Routing", "Ask the router model", "When the rules can't tell what a task needs, ask the small router model."),
    "classifier_timeout_s": ("Routing", "Router model timeout (s)", "Give up on the router model's answer after this long and use the default."),
    "default_capability": ("Routing", "Default task kind", "Used when neither the rules nor the router model decide."),
    "background_model_patterns": ("Routing", "Background model names", "Comma-separated. Requested model names containing one of these go to the router model (Claude Code's 'haiku' calls)."),
    "swap_hysteresis": ("Routing", "Swap hysteresis", "Keep the loaded model if it scores within this many points of the best one, instead of swapping."),
    "session_ttl_s": ("Routing", "Conversation memory (s)", "How long a conversation stays pinned to the model it started on."),
    "max_output_reserve": ("Routing", "Output reserve (tokens)", "Tokens kept free for the answer when checking whether a prompt fits a model's context."),
    "dump_dir": ("Debugging", "Dump requests to", "If set, every incoming request body is written to this folder."),
}
SECTIONS = ("Server", "Files", "Models", "Routing", "Debugging")
DIR_FIELDS = {"models_dir", "log_dir", "dump_dir", "kv_cache_dir"}


def _section(title: str, layout) -> QGroupBox:
    """A heading in a larger font, then the bordered box for the section's fields."""
    head = QLabel(title, objectName="section")
    layout.addWidget(head)
    box = QGroupBox()
    layout.addWidget(box)
    return box


def _hint(text: str) -> Hint:
    return Hint(text)


def _with_hint(field, text: str) -> QWidget:
    """A form field with its help text right below it, in one cell (no extra row spacing).
    Small controls keep their size; the hint gets the full width."""
    cell = QWidget()
    cell.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    lay = QVBoxLayout(cell)
    lay.setContentsMargins(0, 0, 0, 4)
    lay.setSpacing(2)
    row = QHBoxLayout()
    if isinstance(field, QHBoxLayout):
        row.addLayout(field)
    else:
        row.addWidget(field, 1 if isinstance(field, QLineEdit) else 0)
        if not isinstance(field, QLineEdit):
            row.addStretch(1)
    lay.addLayout(row)
    lay.addWidget(Hint(text))
    return cell


class _PathEdit(QWidget):
    def __init__(self, directory: bool, base: Path):
        super().__init__()
        self.directory, self.base = directory, base
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit()
        btn = QPushButton("Browse…", clicked=self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self) -> None:
        start = self.edit.text() or str(self.base)
        if not Path(start).is_absolute():
            start = str((self.base / start).resolve())
        if self.directory:
            p = QFileDialog.getExistingDirectory(self, "Choose folder", start)
        else:
            p = QFileDialog.getOpenFileName(self, "Choose file", start)[0]
        if p:
            self.edit.setText(p)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, t: str) -> None:
        self.edit.setText(t)


class _Download(QObject):
    finished = Signal(str, str)  # model id, error ("" on success)


class OptionsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None, client=None):
        """client: the desktop client's QSettings, for the Client tab (None: no such tab)."""
        super().__init__(parent)
        self.settings = settings
        self.client = client
        self.harness_changed = False
        self.setWindowTitle("Options")
        self.resize(980, 700)
        self.saved = False
        self.widgets: dict[str, QWidget] = {}
        self.models = settings.models()
        self.current: dict | None = None
        self._loading_form = False
        self._downloads: dict[str, dict] = {}  # model id -> {dir, total_mb}
        self._dl = _Download()
        self._dl.finished.connect(self._download_done)

        tabs = self.tabs = QTabWidget()
        tabs.addTab(self._harness_tab(), "Harness")
        tabs.addTab(self._models_tab(), "Models")
        if client is not None:
            tabs.addTab(self._client_tab(), "Client")
        self._initial = (self.harness_values(), copy.deepcopy(self.models))

        where = _hint(f"Settings: {settings.harness_path}    Models: {settings.models_path}")
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setProperty("primary", True)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(tabs, 1)
        lay.addWidget(where)
        lay.addWidget(buttons)

        self._progress_timer = QTimer(self, interval=1000, timeout=self._update_progress)
        self._progress_timer.start()
        if self.models:
            self.model_list.setCurrentRow(0)

    # ---- harness tab -------------------------------------------------------------

    def _harness_tab(self) -> QWidget:
        missing = set(HARNESS_KEYS) - set(FIELDS)
        assert not missing, f"options dialog lacks fields: {missing}"
        values = self.settings.harness_values()
        base = self.settings.harness_path.parent
        inner = QWidget()
        outer = QVBoxLayout(inner)
        forms = []
        for section in SECTIONS:
            box = _section(section, outer)
            form = QFormLayout(box)
            forms.append(form)
            form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
            for key, (sec, label, help_text) in FIELDS.items():
                if sec != section:
                    continue
                w = self._field_widget(key, values[key], base)
                w.setToolTip(help_text)
                self.widgets[key] = w
                cell = QWidget(objectName="cell")
                cell.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
                cl = QVBoxLayout(cell)
                cl.setContentsMargins(0, 0, 0, 4)
                cl.setSpacing(2)
                if isinstance(w, (QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox)):
                    row = QHBoxLayout()  # small controls keep their size; the hint gets the width
                    row.addWidget(w)
                    row.addStretch(1)
                    cl.addLayout(row)
                else:
                    cl.addWidget(w)
                cl.addWidget(_hint(help_text))
                form.addRow(label, cell)
        outer.addStretch(1)
        # One label column for all sections, so the fields line up.
        labels = [form.labelForField(cell) for form in forms for cell in form.parentWidget().findChildren(QWidget, "cell")]
        width = max((lab.sizeHint().width() for lab in labels if lab), default=0)
        for lab in labels:
            if lab:
                lab.setMinimumWidth(width)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(inner)
        return scroll

    def _field_widget(self, key: str, value, base: Path) -> QWidget:
        kind = field_kind(key)
        if key == "default_capability":
            w = QComboBox()
            w.addItems(CAPABILITIES)
            w.setCurrentText(str(value))
            return w
        if kind == "bool":
            w = QCheckBox()
            w.setChecked(bool(value))
            return w
        if kind == "int":
            w = QSpinBox()
            w.setRange(1, 65535) if key == "port" else w.setRange(0, 100_000_000)
            w.setValue(int(value))
            return w
        if kind == "float":  # all seconds; whole numbers unless set otherwise
            w = QDoubleSpinBox(decimals=0 if float(value).is_integer() else 1)
            w.setRange(0, 10_000_000)
            w.setValue(float(value))
            return w
        if kind in ("path", "optional_path"):
            w = _PathEdit(key in DIR_FIELDS, base)
            w.setText("" if value is None else str(value))
            return w
        if kind == "command":
            w = _PathEdit(False, base)
            w.setText(value if isinstance(value, str) else shlex.join(value))
            return w
        if kind == "list":
            return QLineEdit(", ".join(value))
        return QLineEdit(str(value))

    def harness_values(self) -> dict:
        out = {}
        for key, w in self.widgets.items():
            kind = field_kind(key)
            if isinstance(w, QComboBox):
                out[key] = w.currentText()
            elif isinstance(w, QCheckBox):
                out[key] = w.isChecked()
            elif isinstance(w, QDoubleSpinBox):
                v = w.value()
                out[key] = int(v) if v.is_integer() else v  # keep "900" as 900 in the file
            elif isinstance(w, QSpinBox):
                out[key] = w.value()
            elif kind == "list":
                out[key] = [x.strip() for x in w.text().split(",") if x.strip()]
            elif kind == "command":
                parts = shlex.split(w.text(), posix=os.name != "nt") or ["llama-server"]
                out[key] = parts[0].strip('"') if len(parts) == 1 else [p.strip('"') for p in parts]
            elif kind == "optional_path":
                out[key] = w.text() or None
            else:
                out[key] = w.text()
        return out

    # ---- client tab ----------------------------------------------------------------

    def _client_tab(self) -> QWidget:
        from .gui import client_setting

        self.c_max_tokens = QSpinBox(minimum=256, maximum=65536, singleStep=512)
        self.c_max_tokens.setValue(client_setting(self.client, "client/max_tokens"))
        self.c_compact = QSpinBox(minimum=0, maximum=95, singleStep=5, suffix=" %")
        self.c_compact.setSpecialValueText("off")
        self.c_compact.setValue(client_setting(self.client, "client/compact_percent"))
        self.c_appearance = QComboBox()
        for label, key in (("Follow Windows", "system"), ("Light", "light"), ("Dark", "dark")):
            self.c_appearance.addItem(label, key)
        self.c_appearance.setCurrentIndex(max(0, self.c_appearance.findData(client_setting(self.client, "client/appearance"))))
        from .theme import CODE_THEMES
        self.c_code_theme = QComboBox()
        for name in CODE_THEMES:
            self.c_code_theme.addItem("Auto (GitHub, light or dark to match)" if name == "auto" else name, name)
        self.c_code_theme.setCurrentIndex(max(0, self.c_code_theme.findData(client_setting(self.client, "client/code_theme"))))
        self.c_reopen = QCheckBox("Reopen the last chat when the client starts")
        self.c_reopen.setChecked(client_setting(self.client, "client/reopen_last_chat"))
        page = QWidget()
        lay = QVBoxLayout(page)
        box = _section("Desktop client", lay)
        form = QFormLayout(box)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Longest answer (tokens)", _with_hint(
            self.c_max_tokens, "Most tokens the model may write in one step. At about 8 tokens/s, 4,096 tokens "
                               "is about 9 minutes."))
        form.addRow("Compact at", _with_hint(
            self.c_compact, "When a chat fills this much of the model's context, its older part is summarised "
                            "before the next request. Off: only when you press Compact (or the context overflows)."))
        form.addRow("", self.c_reopen)
        form.addRow("Appearance", _with_hint(self.c_appearance, "Light or dark. Follow Windows switches with the "
                                             "system setting (Settings › Personalization › Colors)."))
        form.addRow("Code colours", _with_hint(self.c_code_theme, "Syntax highlighting in opened files."))
        lay.addStretch(1)
        return page

    # ---- models tab ----------------------------------------------------------------

    def _models_tab(self) -> QWidget:
        self.model_list = QListWidget()
        self.model_list.setItemDelegate(TwoLineDelegate(self.model_list))
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.model_list.currentRowChanged.connect(self._select_model)
        add = QPushButton("Add", clicked=self._add_model)
        dup = QPushButton("Duplicate", clicked=self._duplicate_model)
        rem = QPushButton("Remove", clicked=self._remove_model)
        row = QHBoxLayout()
        for b in (add, dup, rem):
            row.addWidget(b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.model_list, 1)
        ll.addLayout(row)

        self.m_id = QLineEdit()
        self.m_role = QComboBox()
        self.m_role.addItems(["main", "router"])
        self.m_desc = QLineEdit()
        self.src_hf = QRadioButton("Hugging Face")
        self.src_local = QRadioButton("File on disk")
        src_row = QHBoxLayout()
        src_row.addWidget(self.src_hf)
        src_row.addWidget(self.src_local)
        src_row.addStretch(1)
        self.m_repo = QLineEdit(placeholderText="e.g. unsloth/Qwen3.5-9B-GGUF")
        self.m_file = QLineEdit(placeholderText="e.g. Qwen3.5-9B-Q4_K_M.gguf")
        self.m_mmproj = QLineEdit(placeholderText="optional: mmproj-F16.gguf, for image input")
        base = self.settings.harness_path.parent
        self.m_path = _PathEdit(False, base)
        self.m_mmproj_path = _PathEdit(False, base)
        self.m_ctx = QSpinBox(maximum=10_000_000, singleStep=1024)
        self.m_vram = QSpinBox(maximum=1_000_000, singleStep=100, suffix=" MB")
        self.m_size = QSpinBox(maximum=10_000_000, singleStep=100, suffix=" MB")
        self.m_caps = {c: QSpinBox(maximum=10) for c in CAPABILITIES}
        caps_row = QHBoxLayout()
        for c, sb in self.m_caps.items():
            caps_row.addWidget(QLabel(c))
            caps_row.addWidget(sb)
        caps_row.addStretch(1)
        self.m_args = QLineEdit(placeholderText="-ngl 99 -ub 128")
        self.dl_state = Hint(dim=False)
        self.dl_btn = QPushButton("Download", clicked=self._download)
        self.dl_bar = QProgressBar()
        self.dl_bar.hide()
        dl_row = QHBoxLayout()
        dl_row.addWidget(self.dl_state, 1)
        dl_row.addWidget(self.dl_bar)
        dl_row.addWidget(self.dl_btn)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Id", self.m_id)
        form.addRow("Role", _with_hint(self.m_role, "main: loaded on demand for tasks. router: the one small model "
                                       "that stays loaded, classifies tasks and answers background calls."))
        form.addRow("Description", self.m_desc)
        form.addRow("Source", src_row)
        self.hf_rows = [("Repository", self.m_repo), ("Model file", self.m_file), ("Vision file", self.m_mmproj)]
        self.local_rows = [("Model file", self.m_path), ("Vision file", self.m_mmproj_path)]
        for label, w in self.hf_rows + self.local_rows:
            form.addRow(label, w)
        form.addRow("Context", _with_hint(self.m_ctx, "Tokens the model may hold (prompt + answer). "
                                          "More context needs more memory."))
        form.addRow("VRAM needed", self.m_vram)
        form.addRow("Download size", self.m_size)
        form.addRow("Scores", _with_hint(caps_row, "0-10 per kind of task; 0 = can't. The best-scoring model for a "
                                         "task wins. tools: can call tools. vision: can read images (needs a vision file)."))
        form.addRow("llama-server args", _with_hint(self.m_args, "Extra flags, e.g. -ngl 99 (layers on the GPU), "
                                                    "--n-cpu-moe 99 (MoE experts in RAM), -t 24 (threads)."))
        form.addRow("Files", dl_row)
        self._form = form

        right = QWidget()
        right.setLayout(form)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(right)

        for w in (self.m_id, self.m_desc, self.m_repo, self.m_file, self.m_mmproj, self.m_args,
                  self.m_path.edit, self.m_mmproj_path.edit):
            w.textChanged.connect(self._form_changed)
        for w in (self.m_ctx, self.m_vram, self.m_size, *self.m_caps.values()):
            w.valueChanged.connect(self._form_changed)
        self.m_role.currentTextChanged.connect(self._form_changed)
        self.src_hf.toggled.connect(self._source_toggled)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(scroll)
        split.setSizes([260, 700])
        self._refresh_list()
        return split

    def _label(self, m: dict) -> str:
        return f"{m.get('id') or '(new model)'}  —  {self._detail(m)}"

    def _detail(self, m: dict) -> str:
        state = "downloaded" if self._is_downloaded(m) else "not downloaded"
        if m.get("id") in self._downloads:
            state = "downloading…"
        best = sorted(((v, k) for k, v in (m.get("capabilities") or {}).items() if v), reverse=True)[:3]
        parts = ["router" if m.get("role") == "router" else "", state, ", ".join(f"{k} {v}" for v, k in best)]
        return " · ".join(p for p in parts if p)

    def _set_item(self, item: QListWidgetItem, m: dict) -> None:
        item.setText(self._label(m))  # plain text for tests and accessibility
        item.setData(TwoLineDelegate.TITLE, m.get("id") or "(new model)")
        item.setData(TwoLineDelegate.DETAIL, self._detail(m))

    def _refresh_list(self) -> None:
        row = self.model_list.currentRow()
        self.model_list.blockSignals(True)
        self.model_list.clear()
        for m in self.models:
            item = QListWidgetItem()
            self._set_item(item, m)
            self.model_list.addItem(item)
        self.model_list.blockSignals(False)
        if self.models:
            self.model_list.setCurrentRow(min(max(row, 0), len(self.models) - 1))

    def _select_model(self, row: int) -> None:
        self.current = self.models[row] if 0 <= row < len(self.models) else None
        m = self.current or {}
        self._loading_form = True
        self.m_id.setText(m.get("id", ""))
        self.m_role.setCurrentText(m.get("role", "main"))
        self.m_desc.setText(m.get("description", ""))
        self.m_repo.setText(m.get("repo") or "")
        self.m_file.setText(m.get("file") or "")
        self.m_mmproj.setText(m.get("mmproj") or "")
        self.m_path.setText(str(m.get("path") or ""))
        self.m_mmproj_path.setText(str(m.get("mmproj_path") or ""))
        self.m_ctx.setValue(int(m.get("ctx") or 8192))
        self.m_vram.setValue(int(m.get("vram_mb") or 0))
        self.m_size.setValue(int(m.get("size_mb") or 0))
        caps = m.get("capabilities") or {}
        for c, sb in self.m_caps.items():
            sb.setValue(int(caps.get(c, 0)))
        self.m_args.setText(shlex.join(str(a) for a in m.get("args") or []))
        for edit in (self.m_id, self.m_desc, self.m_repo, self.m_file, self.m_mmproj, self.m_args,
                     self.m_path.edit, self.m_mmproj_path.edit):
            edit.setCursorPosition(0)  # show the start of long values
        local = bool(m.get("path")) and not m.get("repo")
        (self.src_local if local else self.src_hf).setChecked(True)
        self._loading_form = False
        self._show_source(not local)
        self._update_download_state()

    def _source_toggled(self, hf: bool) -> None:
        self._show_source(hf)
        self._form_changed()

    def _show_source(self, hf: bool) -> None:
        for label, w in self.hf_rows:
            self._form.setRowVisible(w, hf)
        for label, w in self.local_rows:
            self._form.setRowVisible(w, not hf)

    def _form_changed(self, *_):
        if self._loading_form or self.current is None:
            return
        m = self.current
        m["id"] = self.m_id.text().strip()
        m["role"] = self.m_role.currentText()
        m["description"] = self.m_desc.text().strip()
        hf = self.src_hf.isChecked()
        m["repo"] = self.m_repo.text().strip() if hf else None
        m["file"] = self.m_file.text().strip() if hf else None
        m["mmproj"] = self.m_mmproj.text().strip() if hf else None
        m["path"] = None if hf else self.m_path.text()
        m["mmproj_path"] = None if hf else self.m_mmproj_path.text()
        m["ctx"] = self.m_ctx.value()
        m["vram_mb"] = self.m_vram.value()
        m["size_mb"] = self.m_size.value() or None
        m["capabilities"] = {c: sb.value() for c, sb in self.m_caps.items() if sb.value()}
        try:
            m["args"] = shlex.split(self.m_args.text())
            self.m_args.setStyleSheet("")
        except ValueError:
            self.m_args.setStyleSheet("color: #d9480f")  # unbalanced quotes; keep the last good args
        item = self.model_list.currentItem()
        if item:
            self._set_item(item, m)
        self._update_download_state()

    def _add_model(self) -> None:
        self.models.append({"_index": None, "id": "new-model", "role": "main", "ctx": 8192,
                            "capabilities": {"chat": 5}, "args": ["-ngl", "99"]})
        self._refresh_list()
        self.model_list.setCurrentRow(len(self.models) - 1)
        self.m_id.setFocus()
        self.m_id.selectAll()

    def _duplicate_model(self) -> None:
        if not self.current:
            return
        copy = {k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v)
                for k, v in self.current.items()}
        copy.update(_index=None, id=f"{self.current.get('id', 'model')}-copy", role="main")
        self.models.append(copy)
        self._refresh_list()
        self.model_list.setCurrentRow(len(self.models) - 1)

    def _remove_model(self) -> None:
        row = self.model_list.currentRow()
        if row < 0:
            return
        m = self.models[row]
        if QMessageBox.question(self, "Remove model", f"Remove {m.get('id')} from the list? "
                                "Its downloaded files stay on disk.") != QMessageBox.Yes:
            return
        del self.models[row]
        self._refresh_list()

    # ---- downloads -------------------------------------------------------------------

    def _models_dir(self) -> Path:
        """The models folder as set on the Harness tab (or in the file, while the tab is invalid)."""
        for values in (self.harness_values(), self.settings.harness_values()):
            try:
                cfg = HarnessConfig(**{k: v for k, v in values.items() if v is not None})
            except Exception:
                continue
            cfg.config_dir = self.settings.harness_path.parent
            return cfg.models_path
        return self.settings.harness_path.parent

    def _spec(self, m: dict) -> ModelSpec | None:
        try:
            return ModelSpec(**Settings._clean_model(m))
        except Exception:
            return None

    def _is_downloaded(self, m: dict) -> bool:
        spec = self._spec(m)
        try:
            return bool(spec) and is_downloaded(spec, self._models_dir())
        except Exception:
            return False

    def _update_download_state(self) -> None:
        m = self.current
        if not m:
            self.dl_state.setText("")
            self.dl_btn.setEnabled(False)
            return
        spec = self._spec(m)
        downloading = m.get("id") in self._downloads
        self.dl_bar.setVisible(downloading)
        if spec is None:
            self.dl_state.setText("Fill in the id and a model file to check the files.")
            self.dl_btn.setEnabled(False)
            return
        try:
            files = expected_files(spec, self._models_dir())
        except Exception as e:
            self.dl_state.setText(str(e))
            self.dl_btn.setEnabled(False)
            return
        self.dl_state.setToolTip(str(files.model))  # the full path; the label shows the file name
        if downloading:
            self.dl_state.setText(f"Downloading {files.model.name}…")
            self.dl_state.setToolTip(str(local_dir(spec, self._models_dir())))
            self.dl_btn.setEnabled(False)
        elif is_downloaded(spec, self._models_dir()):
            self.dl_state.setText(f"Downloaded: {files.model.name}")
            self.dl_btn.setEnabled(False)
        elif spec.repo:
            size = f" (about {spec.size_mb / 1024:.1f} GB)" if spec.size_mb else ""
            self.dl_state.setText(f"Not downloaded{size}.")
            self.dl_btn.setEnabled(True)
        else:
            self.dl_state.setText(f"Missing: {files.model.name}")
            self.dl_btn.setEnabled(False)

    def _download(self) -> None:
        spec = self._spec(self.current or {})
        if spec is None or not spec.repo:
            return
        models_dir = self._models_dir()
        self._downloads[spec.id] = {"dir": local_dir(spec, models_dir), "total_mb": spec.size_mb or 0}
        self._update_download_state()
        self._set_item(self.model_list.currentItem(), self.current)

        def run():
            try:
                ensure_downloaded(spec, models_dir, allow_download=True)
                self._dl.finished.emit(spec.id, "")
            except Exception as e:
                self._dl.finished.emit(spec.id, f"{type(e).__name__}: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _update_progress(self) -> None:
        if not self.current or self.current.get("id") not in self._downloads:
            return
        d = self._downloads[self.current["id"]]
        done = sum(f.stat().st_size for f in Path(d["dir"]).rglob("*") if f.is_file()) / 2**20 \
            if Path(d["dir"]).is_dir() else 0
        if d["total_mb"]:
            self.dl_bar.setRange(0, 1000)
            self.dl_bar.setValue(min(1000, int(1000 * done / d["total_mb"])))
            self.dl_bar.setFormat(f"{done / 1024:.1f} of {d['total_mb'] / 1024:.1f} GB")
        else:
            self.dl_bar.setRange(0, 0)

    def _download_done(self, model_id: str, error: str) -> None:
        self._downloads.pop(model_id, None)
        if error:
            QMessageBox.warning(self, "Download failed", f"{model_id}: {error}")
        self._refresh_list()
        self._update_download_state()

    # ---- save ----------------------------------------------------------------------------

    def _save(self) -> None:
        harness = self.harness_values()
        errors = self.settings.validate(harness, self.models)
        if errors:
            QMessageBox.warning(self, "Can't save", "Fix these first:\n\n" + "\n".join(errors))
            return
        self.harness_changed = (harness, self.models) != self._initial
        if self.harness_changed:
            try:
                self.settings.save(harness, self.models)
            except Exception as e:  # disk errors
                QMessageBox.warning(self, "Can't save", str(e))
                return
        if self.client is not None:
            self.client.setValue("client/max_tokens", self.c_max_tokens.value())
            self.client.setValue("client/compact_percent", self.c_compact.value())
            self.client.setValue("client/reopen_last_chat", self.c_reopen.isChecked())
            self.client.setValue("client/appearance", self.c_appearance.currentData())
            self.client.setValue("client/code_theme", self.c_code_theme.currentData())
            self.client.sync()
        self.saved = True
        self.accept()

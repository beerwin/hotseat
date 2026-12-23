"""Options dialog: every hotseat setting (hotseat.yaml), the model list (models.yaml) and the image
models (images.yaml), as a tree of pages with one topic each."""

from __future__ import annotations

import copy
import os
import sys
import shlex
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QPersistentModelIndex, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QTextBrowser,
    QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter, QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem, QStackedWidget, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..config import HotseatConfig
from ..downloader import ensure_downloaded, expected_files, is_downloaded, local_dir
from ..registry import CAPABILITIES, ModelSpec, resolve_paths
from . import theme
from .settings import HOTSEAT_KEYS, Settings, field_kind
from .mcp_client import ServerConfig, load_servers, parse_import, probe, save_servers
from .skills import SkillError, create_skill, discover, import_skill
from .value_editors import (
    edit_args, edit_list, edit_pairs, editor_button, join_command, join_list, split_command, split_list,
)
from .widgets import ElidedLabel, Hint, TwoLineDelegate

RUNNER_KINDS = ("llama.cpp", "ik_llama.cpp", "llamafile")

# key: (section, label, help). Every HotseatConfig field must be listed.
FIELDS: dict[str, tuple[str, str, str]] = {
    "host": ("Server", "Listen address", "127.0.0.1 = this machine only. 0.0.0.0 exposes the harness to your network (it has no authentication)."),
    "port": ("Server", "Port", "Clients connect to http://<address>:<port>."),
    "backend_host": ("Server", "Backend address", "Where the llama-server processes listen. Leave at 127.0.0.1."),
    "llama_server": ("Files", "llama-server", "The llama-server program. A bare name is looked up on PATH, then where installers put it "
                                     "(winget, Homebrew, ~/.local/bin, ~/llama.cpp/build/bin). Settings can differ per "
                                     "system in hotseat.yaml ({windows: …, macos: …, linux: …, default: …}); this edits "
                                     "this system's value."),
    "registry": ("Files", "Model list file", "models.yaml, relative to the settings file's folder."),
    "images": ("Files", "Image model list file", "images.yaml (stable-diffusion.cpp builds and image models), relative "
                                                  "to the settings file's folder. Read for every picture: edits apply at once."),
    "speech": ("Files", "Speech model list file", "speech.yaml (whisper.cpp builds and speech recognition models), "
               "relative to hotseat.yaml's folder. Read for every recording; a missing file means no speech models."),
    "images_dir": ("Folders", "Pictures folder", "Where the pictures the image models make are saved."),
    "prompts": ("Files", "System prompt file", "prompts.yaml (Models › System prompts), relative to the settings "
                                               "file's folder. Read again when it changes: edits apply at once."),
    "runners_dir": ("Folders", "Runners folder", "Every runner (llama-server build) in its own folder here: downloaded, built, or copied in."),
    "build_dir": ("Folders", "Build folder", "Where runners are built from source: the sources (src), the build tools (tools) and the build logs (logs)."),
    "temp_dir": ("Folders", "Temp folder", "Temporary files: downloads in progress, copies and builds before they are moved into place."),
    "cache_dir": ("Folders", "Cache folder", "Saved caches, such as what each runner supports (read from its --help once per build)."),
    "default_runner": ("Loading and memory", "Default runner", "The runner (see Runners › Language model runners) for models that don't name one. "
                                                    "Empty: the llama-server program under Harness › Files."),
    "models_dir": ("Folders", "Models folder", "Where downloaded model files are stored."),
    "log_dir": ("Folders", "Log folder", "llama-server output goes to <log folder>/<model>.log."),
    "vram_budget_mb": ("Loading and memory", "VRAM budget (MB)", "GPU memory a main model may use. Models that need more are never picked."),
    "idle_ttl_s": ("Loading and memory", "Unload after idle (s)", "0 (the default): never. The main model is then replaced only when a request needs a different one. Otherwise it is unloaded after this many idle seconds; the router stays loaded."),
    "auto_download": ("Loading and memory", "Download missing models on demand", "Off: route only to downloaded models. On: a request that needs a missing model downloads it first (can take many minutes)."),
    "preload_router": ("Loading and memory", "Load the router model at start", "Keeps the small router model ready for classification and background calls."),
    "save_kv_cache": ("Loading and memory", "Keep the KV cache across unloads", "When a model is swapped out or unloaded, save what it has read to disk, and restore it when the model loads again, so a long conversation doesn't re-read its whole prompt. Needs disk space about the size of the context."),
    "load_vision_on_demand": ("Loading and memory", "Load media files only when needed", "A model's media (vision/audio) file is loaded only when a request contains an image or audio (the model reloads, about 15 s). Text work then uses less VRAM, and its KV cache can be kept: llama-server can't save it with a vision file loaded."),
    "kv_cache_dir": ("Folders", "KV cache folder", "Where saved KV caches go (one folder per model)."),
    "startup_timeout_s": ("Loading and memory", "Model start timeout (s)", "How long a model may take to load before it counts as failed."),
    "stream_keepalive_s": ("Loading and memory", "Keepalive interval (s)", "While a streamed request waits (model load, long prompt), clients get a ping this often so they don't time out."),
    "classifier": ("Routing", "Ask the router model", "When the rules can't tell what a task needs, ask the small router model."),
    "classifier_timeout_s": ("Routing", "Router model timeout (s)", "Give up on the router model's answer after this long and use the default."),
    "default_capability": ("Routing", "Default task kind", "Used when neither the rules nor the router model decide."),
    "background_model_patterns": ("Routing", "Background model names", "Comma-separated. Requested model names containing one of these go to the router model (Claude Code's 'haiku' calls)."),
    "swap_hysteresis": ("Routing", "Swap hysteresis", "Keep the loaded model if it scores within this many points of the best one, instead of swapping."),
    "session_ttl_s": ("Routing", "Conversation memory (s)", "How long a conversation stays pinned to the model it started on."),
    "max_output_reserve": ("Routing", "Output reserve (tokens)", "Tokens kept free for the answer when checking whether a prompt fits a model's context."),
    "dump_dir": ("Debugging", "Dump requests to", "If set, every incoming request body is written to this folder."),
}
SECTIONS = ("Server", "Loading and memory", "Routing", "Files", "Folders", "Debugging")   # pages, in order
DIR_FIELDS = {"images_dir", "models_dir", "log_dir", "dump_dir", "kv_cache_dir", "runners_dir", "build_dir", "temp_dir", "cache_dir"}


def _form_page(intro: str = "") -> tuple[QWidget, QFormLayout]:
    """A page of fields: an optional line of help, then the bordered box with the form."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    if intro:
        lay.addWidget(Hint(intro))
    box = QGroupBox()
    form = QFormLayout(box)
    form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
    lay.addWidget(box)
    lay.addStretch(1)
    return page, form


def _message_page(text: str) -> QWidget:
    """A page that can't be shown (an unreadable file): only says why."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(Hint(text, dim=False))
    lay.addStretch(1)
    return page


def _pairs(text: str, sep: str) -> dict:
    """NAME=value (or Name: value) lines to a dict; blank lines and # comments ignored."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and sep in line:
            k, v = line.split(sep, 1)
            out[k.strip()] = v.strip()
    return out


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
        # text fields (and editable lists such as runner names) take the width; small controls don't
        wide = isinstance(field, (QLineEdit, _PathEdit, _EditorRow, _ListEdit)) or (
            isinstance(field, QComboBox) and field.isEditable())
        row.addWidget(field, 1 if wide else 0)
        if not wide:
            row.addStretch(1)
    lay.addLayout(row)
    lay.addWidget(Hint(text))
    return cell


def _parse_env(text: str) -> dict[str, str] | None:
    """NAME=value words (shell quoting) as a dict; None if a word isn't NAME=value."""
    try:
        words = shlex.split(text)
    except ValueError:
        return None
    out = {}
    for w in words:
        name, eq, value = w.partition("=")
        if not eq or not name or not name.replace("_", "a").isalnum():
            return None
        out[name] = value
    return out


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

    def add_button(self, button) -> None:
        self.layout().addWidget(button)


class _EditorRow(QWidget):
    """A field with a "…" button that opens a window to edit its values."""

    def __init__(self, field: QWidget, on_click, tooltip: str = "Edit in a window"):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.field = field
        self.button = editor_button(on_click, tooltip)
        lay.addWidget(field, 1)
        lay.addWidget(self.button, 0, Qt.AlignTop if isinstance(field, QPlainTextEdit) else Qt.AlignVCenter)
        if isinstance(field, QPlainTextEdit):          # as tall as the box it holds, not the form row
            self.setMaximumHeight(field.maximumHeight())


class _ListEdit(QWidget):
    """A comma-separated list in a line, with a "…" button for a list editor."""

    def __init__(self, text: str, title: str, hint: str = ""):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(text)
        self.title, self.hint = title, hint
        self.button = editor_button(self._open)
        lay.addWidget(self.edit, 1)
        lay.addWidget(self.button)

    def _open(self) -> None:
        values = edit_list(self, self.title, split_list(self.edit.text()), hint=self.hint)
        if values is not None:
            self.edit.setText(join_list(values))

    def text(self) -> str:
        return self.edit.text()

    def setText(self, t: str) -> None:
        self.edit.setText(t)


class _CellEditorDelegate(QStyledItemDelegate):
    """Table cells edited in place, with a "…" button that opens `open_fn(text) -> new text | None`."""

    def __init__(self, parent, open_fn):
        super().__init__(parent)
        self.open_fn = open_fn

    def createEditor(self, parent, option, index):
        w = QWidget(parent)
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        w.line = QLineEdit()
        lay.addWidget(w.line, 1)
        target = QPersistentModelIndex(index)

        def open_window():
            text = w.line.text()
            self.closeEditor.emit(w)                 # the window takes over; the cell shows the result
            new = self.open_fn(text)
            if new is not None and target.isValid():
                target.model().setData(target.model().index(target.row(), target.column()), new)
        lay.addWidget(editor_button(open_window))
        w.setFocusProxy(w.line)
        return w

    def setEditorData(self, w, index):
        w.line.setText(index.data() or "")

    def setModelData(self, w, model, index):
        model.setData(index, w.line.text())

    def updateEditorGeometry(self, w, option, index):
        w.setGeometry(option.rect)


class _ProbeBridge(QObject):
    done = Signal(dict)   # runner name -> what was found


class _Download(QObject):
    finished = Signal(str, str)  # model id, error ("" on success)


class _PageTree(QTreeWidget):
    """The dialog's pages under group headings. A heading can't become the current row: clicks on it do
    nothing, and the keyboard steps over it."""

    def _heading(self, index) -> bool:
        return index.isValid() and not index.parent().isValid()

    def mousePressEvent(self, ev):
        if not self._heading(self.indexAt(ev.position().toPoint())):
            super().mousePressEvent(ev)

    def showEvent(self, ev):
        super().showEvent(ev)
        self.doItemsLayout()        # the rows were measured before the stylesheet (their padding) applied

    def moveCursor(self, action, modifiers):
        index = super().moveCursor(action, modifiers)
        if self._heading(index):
            up = action in (self.CursorAction.MoveUp, self.CursorAction.MoveLeft, self.CursorAction.MovePrevious,
                            self.CursorAction.MovePageUp)
            above = self.indexAbove(index) if up else None
            index = above if above is not None and above.isValid() else self.indexBelow(index)
        return index


class OptionsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None, client=None, mcp_path=None, workspace: str = "",
                 skills_dir=None):
        """client: the desktop client's QSettings, for the Client and Tools pages (None: left out).
        mcp_path: the client's mcp.json, for the MCP servers page (None: left out)."""
        super().__init__(parent)
        self.settings = settings
        self.client = client
        self.mcp_path = Path(mcp_path) if mcp_path else None
        self.workspace = workspace
        self.skills_dir = Path(skills_dir) if skills_dir else None
        self.hotseat_changed = False
        self.mcp_changed = False
        self.skills_changed = False
        self.images_changed = False
        self.speech_changed = False
        self.prompts_changed = False
        self.prompts = self.images = None
        self.setWindowTitle("Options")
        # Pages scroll inside a window with its own minimum size, so switching pages never resizes it.
        self.setMinimumSize(760, 480)
        room = self.screen().availableSize()
        self.resize(min(1120, room.width() - 40), min(780, room.height() - 60))
        self.saved = False
        self.widgets: dict[str, QWidget] = {}
        self.models = settings.models()
        self.current: dict | None = None
        self._loading_form = False
        self._downloads: dict[str, dict] = {}  # model id -> {dir, total_mb}
        self._dl = _Download()
        self._dl.finished.connect(self._download_done)

        self.runners = settings.runners()          # name -> {path, kind, args, description}
        self.tree = _PageTree(objectName="optionsTree", headerHidden=True, rootIsDecorated=False,
                              itemsExpandable=False, indentation=12)
        self.tree.setFixedWidth(210)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.stack = QStackedWidget()
        self._page_items: list[QTreeWidgetItem] = []       # in the order of the stack
        if client is not None:
            self._add_page("Client", "Appearance", self._appearance_page())
            self._add_page("Client", "Chat", self._chat_page())
            self._add_page("Client", "Attachments", self._attachments_page())
        for section, page in self._hotseat_pages().items():
            self._add_page("Harness", section, page)
        image_models, image_runners = self._image_pages()
        self._add_page("Models", "Language models", self._models_page())
        self._add_page("Models", "System prompts", self._prompts_page())
        self._add_page("Models", "Image models", image_models)
        if client is not None:
            self._add_page("Models", "Speech recognition", self._speech_page())
        self._add_page("Runners", "Language model runners", self._runners_page())
        self._add_page("Runners", "Image runners", image_runners)
        if client is not None:
            self._add_page("Tools", "Built-in tools", self._tools_page())
            self._add_page("Tools", "Commands", self._commands_page())
            self._add_page("Tools", "Safety", self._safety_page())
            self._add_page("Tools", "Web", self._web_page())
        if self.mcp_path is not None:
            self._add_page("Tools", "MCP servers", self._mcp_page())
        if self.skills_dir is not None:
            self._add_page("Tools", "Skills", self._skills_page())
        self.tree.currentItemChanged.connect(self._page_selected)
        self.tree.setCurrentItem(self._page_items[0])
        self._initial = (self.hotseat_values(), copy.deepcopy(self.models), self.runner_values())

        where = ElidedLabel(f"Settings: {settings.hotseat_path}    Models: {settings.models_path}")
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setProperty("primary", True)
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        body = QHBoxLayout()
        body.setSpacing(12)
        body.addWidget(self.tree)
        body.addWidget(self.stack, 1)
        lay.addLayout(body, 1)
        lay.addWidget(where)
        lay.addWidget(buttons)

        self._progress_timer = QTimer(self, interval=1000, timeout=self._update_progress)
        self._progress_timer.start()
        if self.models:
            self.model_list.setCurrentRow(0)

    # ---- the tree and its pages ----------------------------------------------------

    def _add_page(self, group: str, title: str, content: QWidget) -> None:
        found = self.tree.findItems(group, Qt.MatchExactly)        # top-level rows only
        if found:
            head = found[0]
        else:
            head = QTreeWidgetItem(self.tree, [group])
            head.setFlags(Qt.ItemIsEnabled)                        # a heading: see _PageTree
            head.setForeground(0, QColor(theme.current().muted))
            font = head.font(0)
            font.setBold(True)
            head.setFont(0, font)
            head.setExpanded(True)
        self._page_items.append(QTreeWidgetItem(head, [title]))
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(title, objectName="pageTitle"))
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(content)
        lay.addWidget(scroll, 1)
        self.stack.addWidget(page)

    def _page_selected(self, item: QTreeWidgetItem | None, _before=None) -> None:
        if item in self._page_items:
            self.stack.setCurrentIndex(self._page_items.index(item))

    def page_titles(self) -> list[str]:
        return [f"{i.parent().text(0)} › {i.text(0)}" for i in self._page_items]

    def current_page(self) -> str:
        return self.page_titles()[self.stack.currentIndex()]

    def show_page(self, title: str) -> None:
        """title: as in page_titles(), e.g. "Tools › Skills"."""
        self.tree.setCurrentItem(self._page_items[self.page_titles().index(title)])

    # ---- hotseat pages -----------------------------------------------------------

    def _prompts_page(self) -> QWidget:
        from .prompt_options import PromptDoc, PromptsTab
        p = Path(str(self.settings.hotseat_values().get("prompts") or "prompts.yaml"))
        path = p if p.is_absolute() else (self.settings.hotseat_path.parent / p).resolve()
        try:
            doc = PromptDoc.load(path)
        except Exception as e:                      # unreadable YAML: say so, don't lose the other pages
            return _message_page(f"Can't read {path}: {e}")
        ids = [m.get("id") for m in self.models if m.get("id") and m.get("role", "main") != "router"]
        self.prompts = PromptsTab(doc, ids, self)
        return self.prompts

    def _speech_page(self) -> QWidget:
        """Which speech model the transcribe tool uses, and which language model corrects it (speech.yaml)."""
        from ..speech import load_speech
        page, form = _form_page()
        p = Path(str(self.settings.hotseat_values().get("speech") or "speech.yaml"))
        self.speech_path = p if p.is_absolute() else (self.settings.hotseat_path.parent / p).resolve()
        self.s_model = self.s_reader = None
        try:
            speech = load_speech(self.speech_path)
        except Exception as e:
            form.addRow(_hint(f"Can't read {self.speech_path}: {e}"))
            return page
        if not speech.models:
            form.addRow(_hint("No speech model yet. Run `uv run hotseat speech install` in the harness's folder, then open "
                              "Options again."))
            return page
        self._readers = {m.id: m.proofread_with for m in speech.models.values()}       # as edited here
        self.s_model, self.s_reader = QComboBox(), QComboBox()
        for m in speech.models.values():
            problem = speech.problem(m)
            self.s_model.addItem(m.id + (" (can't run here)" if problem else ""), m.id)
            self.s_model.setItemData(self.s_model.count() - 1, problem or m.description, Qt.ToolTipRole)
        self.s_model.setCurrentIndex(self.s_model.findData(speech.pick(None).id))
        self.s_reader.addItem("The harness's choice (the best chat model you have)", "auto:chat")
        self.s_reader.addItem("None: keep what the speech model heard", "")
        for spec in self.models:
            if spec.get("id") and spec.get("role", "main") != "router":
                self.s_reader.addItem(spec["id"], spec["id"])

        def show() -> None:
            reader = self._readers[self.s_model.currentData()]
            if self.s_reader.findData(reader) < 0:
                self.s_reader.addItem(reader, reader)
            self.s_reader.setCurrentIndex(self.s_reader.findData(reader))
        show()
        self.s_model.currentIndexChanged.connect(lambda _: show())
        self.s_reader.activated.connect(
            lambda _: self._readers.update({self.s_model.currentData(): self.s_reader.currentData()}))
        self._speech_initial = (self.s_model.currentData(), dict(self._readers))
        form.addRow("Speech model", _with_hint(self.s_model, "Used by Transcribe speech. Larger models hear better and "
                                                             "take longer. Add one with `uv run hotseat speech install "
                                                             "--model …`."))
        form.addRow("Corrected by", _with_hint(self.s_reader, "The language model that corrects misheard words for this "
                                                              "speech model. Pick one that writes your language well; "
                                                              "small models correct little."))
        return page

    def _save_speech(self) -> None:
        if self.s_model is None or (self.s_model.currentData(), self._readers) == self._speech_initial:
            return
        from ..speech_setup import choose
        model, before = self.s_model.currentData(), self._speech_initial
        choose(self.speech_path, model if model != before[0] else None,
               {k: v for k, v in self._readers.items() if v != before[1][k]})
        self.speech_changed = True       # read for every recording: no restart needed

    def _image_pages(self) -> tuple[QWidget, QWidget]:
        """The image models page and the image runners page (both edit images.yaml)."""
        from .image_options import ImagesTab
        from .image_settings import ImageDoc
        p = Path(str(self.settings.hotseat_values().get("images") or "images.yaml"))
        path = p if p.is_absolute() else (self.settings.hotseat_path.parent / p).resolve()
        try:
            doc = ImageDoc.load(path)
        except Exception as e:                      # unreadable YAML: say so, don't lose the other pages
            return _message_page(f"Can't read {path}: {e}"), _message_page(f"Can't read {path}: {e}")
        self.images = ImagesTab(doc, self)
        self.images.hide()                          # holds the data; its two pages are shown
        return self.images.models_page, self.images.runners_page

    def _hotseat_pages(self) -> dict[str, QWidget]:
        missing = set(HOTSEAT_KEYS) - set(FIELDS)
        assert not missing, f"options dialog lacks fields: {missing}"
        values = self.settings.hotseat_values()
        base = self.settings.hotseat_path.parent
        pages = {}
        for section in SECTIONS:
            pages[section], form = _form_page()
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
        return pages

    def _field_widget(self, key: str, value, base: Path) -> QWidget:
        kind = field_kind(key)
        if key == "default_runner":
            w = self.f_default_runner = QComboBox()
            w.addItems(["", *self.runners])
            w.setCurrentText(str(value or ""))
            return w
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
            w.setText(value if isinstance(value, str) else join_command(value))
            w.add_button(editor_button(lambda: self._edit_command(w, FIELDS[key][1]),
                                       "Edit the program and its arguments in a window"))
            return w
        if kind == "list":
            return _ListEdit(", ".join(value), FIELDS[key][1], FIELDS[key][2])
        return QLineEdit(str(value))

    def hotseat_values(self) -> dict:
        out = {}
        for key, w in self.widgets.items():
            kind = field_kind(key)
            if key == "default_runner":
                out[key] = w.currentText() or None
            elif isinstance(w, QComboBox):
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
                parts = split_command(w.text()) or ["llama-server"]
                out[key] = parts[0] if len(parts) == 1 else parts
            elif kind == "optional_path":
                out[key] = w.text() or None
            else:
                out[key] = w.text()
        return out

    # ---- client pages --------------------------------------------------------------

    def _appearance_page(self) -> QWidget:
        from .gui import client_setting

        self.c_appearance = QComboBox()
        for label, key in (("Follow the system", "system"), ("Light", "light"), ("Dark", "dark")):
            self.c_appearance.addItem(label, key)
        self.c_appearance.setCurrentIndex(max(0, self.c_appearance.findData(client_setting(self.client, "client/appearance"))))
        from .theme import CODE_THEMES
        self.c_code_theme = QComboBox()
        for name in CODE_THEMES:
            self.c_code_theme.addItem("Auto (GitHub, light or dark to match)" if name == "auto" else name, name)
        self.c_code_theme.setCurrentIndex(max(0, self.c_code_theme.findData(client_setting(self.client, "client/code_theme"))))
        page, form = _form_page()
        form.addRow("Appearance", _with_hint(self.c_appearance, "Light or dark. Follow the system switches with the "
                                             "system setting" + {"win32": " (Settings › Personalization › Colors).",
                                                                  "darwin": " (System Settings › Appearance)."}.get(sys.platform, ".")))
        form.addRow("Code colours", _with_hint(self.c_code_theme, "Syntax highlighting in opened files."))
        return page

    def _chat_page(self) -> QWidget:
        from .gui import client_setting

        self.c_max_tokens = QSpinBox(minimum=256, maximum=65536, singleStep=512)
        self.c_max_tokens.setValue(client_setting(self.client, "client/max_tokens"))
        self.c_compact = QSpinBox(minimum=0, maximum=95, singleStep=5, suffix=" %")
        self.c_compact.setSpecialValueText("off")
        self.c_compact.setValue(client_setting(self.client, "client/compact_percent"))
        self.c_reopen = QCheckBox("Reopen the last chat when the client starts")
        self.c_reopen.setChecked(client_setting(self.client, "client/reopen_last_chat"))
        page, form = _form_page()
        form.addRow("Longest answer (tokens)", _with_hint(
            self.c_max_tokens, "Most tokens the model may write in one step. At about 8 tokens/s, 4,096 tokens "
                               "is about 9 minutes."))
        form.addRow("Compact at", _with_hint(
            self.c_compact, "When a chat fills this much of the model's context, its older part is summarised "
                            "before the next request. Off: only when you press Compact (or the context overflows)."))
        form.addRow("", self.c_reopen)
        return page

    def _attachments_page(self) -> QWidget:
        from .gui import client_setting

        self.c_audio = QSpinBox(minimum=10, maximum=7200, singleStep=60, suffix=" s")
        self.c_audio.setValue(client_setting(self.client, "media/max_audio_s"))
        self.c_interval = QDoubleSpinBox(minimum=0.2, maximum=60, singleStep=0.5, decimals=1, suffix=" s")
        self.c_interval.setValue(client_setting(self.client, "media/frame_interval_s"))
        self.c_frames = QSpinBox(minimum=1, maximum=256)
        self.c_frames.setValue(client_setting(self.client, "media/max_frames"))
        self.c_side = QSpinBox(minimum=128, maximum=1568, singleStep=32, suffix=" px")
        self.c_side.setValue(client_setting(self.client, "media/frame_side"))
        page, form = _form_page("Audio and video you attach to a message, or that the model opens.")
        form.addRow("Longest sound", _with_hint(self.c_audio, "Longer audio, and a longer video's sound, is cut. "
                                                  "A model spends roughly 25 tokens per second of sound."))
        form.addRow("Video frame every", _with_hint(self.c_interval, "How often a video is sampled. Each frame is "
                                                     "an image the model reads (on this kind of PC, seconds each)."))
        form.addRow("Most frames", _with_hint(self.c_frames, "A longer video is sampled less often to stay within this."))
        form.addRow("Frame size", _with_hint(self.c_side, "Frames are scaled to fit this square; smaller is faster, "
                                              "larger shows more detail."))
        return page

    # ---- tools pages ---------------------------------------------------------------

    def _tools_page(self) -> QWidget:
        from .gui import disabled_tools

        off = disabled_tools(self.client)
        page, form = _form_page("What the model may use in a chat.")
        self.t_boxes: dict[str, QCheckBox] = {}
        for key, label, help_text in (
            ("list_files", "List files", "See which files and folders the open folder has."),
            ("read_file", "Read files", "Read text files in the open folder."),
            ("search_files", "Search files", "Search the folder's files for text."),
            ("open_media", "Open audio, video and pictures", "Hear or see media files in the open folder (audio and video "
                                                               "need ffmpeg). Limits are in Client › Attachments."),
            ("transcribe", "Transcribe speech", "Get the words spoken in a recording with the harness's speech model "
                                                 "(speech.yaml; offered only when one is set up)."),
            ("write_file", "Create and replace files", "You review each change unless 'apply file changes without asking' is on "
                                                       "(changes the safety check flags always ask)."),
            ("edit_file", "Edit files", "Change parts of files; reviewed like the above."),
            ("run_command", "Run commands", "Run shell commands (builds, tests, git, skill scripts) in the open folder."),
            ("skills", "Use skills", "Load the instructions and files of the skills in Tools › Skills."),
            ("web", "Search the web", "Search with the engines chosen in Tools › Web and open pages they find; "
                                    "pages are marked untrusted."),
        ):
            cb = QCheckBox(label)
            cb.setChecked(key not in off)
            self.t_boxes[key] = cb
            form.addRow("", _with_hint(cb, help_text))
        return page

    def _commands_page(self) -> QWidget:
        from .commands import APPROVAL_MODES, SHELLS
        from .gui import command_settings

        cmd = command_settings(self.client)
        self.t_shell = QComboBox()
        for key, label in SHELLS.items():
            self.t_shell.addItem(label, key)
        self.t_shell.setCurrentIndex(max(0, self.t_shell.findData(cmd.shell)))
        self.t_approval = QComboBox()
        for key, label in APPROVAL_MODES.items():
            self.t_approval.addItem(label, key)
        self.t_approval.setCurrentIndex(max(0, self.t_approval.findData(cmd.approval)))
        self.t_allow = QPlainTextEdit("\n".join(cmd.allowlist), placeholderText="one per line, e.g.\ngit status\nuv run pytest")
        self.t_allow.setMinimumHeight(130)
        self.t_allow.setMaximumHeight(160)
        from .guard import COMMON_PREFIXES

        def add_common():
            have = [ln.strip() for ln in self.t_allow.toPlainText().splitlines() if ln.strip()]
            self.t_allow.setPlainText("\n".join(have + [p for p in COMMON_PREFIXES if p not in have]))

        self.t_common = common_btn = QPushButton("Add common prefixes", clicked=add_common)
        common_btn.setToolTip("Read-only commands (git status, dir, Get-Content, rg…), version checks, "
                              "and the usual test and build commands")
        allow_box = QWidget()
        al = QVBoxLayout(allow_box)
        al.setContentsMargins(0, 0, 0, 0)
        al.addWidget(self.t_allow)
        al.addWidget(common_btn, 0, Qt.AlignLeft)
        self.t_timeout = QSpinBox(minimum=5, maximum=86400, singleStep=30, suffix=" s")
        self.t_timeout.setValue(cmd.timeout_s)
        self.t_output = QSpinBox(minimum=4, maximum=4096, singleStep=16, suffix=" KB")
        self.t_output.setValue(cmd.max_output_kb)
        page, form = _form_page()
        form.addRow("Shell", _with_hint(self.t_shell, "Commands run with your account's permissions, in the open folder."))
        form.addRow("Ask first", _with_hint(self.t_approval, "Commands can change or delete anything your account can. "
                                            "The toolbar's 'apply file changes without asking' doesn't cover commands; only this does."))
        form.addRow("Allowed prefixes", _with_hint(allow_box, "With 'ask unless…': commands that start with one of these "
                                                   "(as whole words, and not chained with ; | && or redirects) run without asking. "
                                                   "The review panel's 'don't ask again' adds to this list."))
        form.addRow("Timeout", _with_hint(self.t_timeout, "A command running longer is stopped, with everything it started."))
        form.addRow("Output kept", _with_hint(self.t_output, "Longer output is cut in the middle before the model sees it."))
        return page

    def _safety_page(self) -> QWidget:
        from .gui import command_settings

        cmd = command_settings(self.client)
        self.t_guard = QCheckBox("Refuse dangerous commands, file changes and MCP calls automatically")
        self.t_guard.setChecked(cmd.guard)
        self.t_check = QCheckBox("Check answers that claim work against what the tools actually did")
        self.t_check.setChecked(self.client is None or
                                str(self.client.value("tools/check_answers", True)).lower() not in ("false", "0"))
        page, form = _form_page()
        form.addRow("Safety check", _with_hint(self.t_guard, "Looks through every command, including chains, pipelines, "
                                               "nested shells, encoded PowerShell and escapes, for recursive or system-wide "
                                               "deletes, disk, registry, service, account and security changes, hidden or "
                                               "downloaded code, credential reads, uploads, force pushes and the like; the same "
                                               "for what file changes add to scripts, npm scripts, Makefiles and tasks, and for "
                                               "MCP call arguments. Those are refused and the model is told why. Unchecked, they "
                                               "ask you instead; they never run on their own. Deleting a folder inside the open "
                                               "folder, and changes to files other programs run (scripts, git hooks, CI, build "
                                               "and test configuration), always ask."))
        form.addRow("Answers", _with_hint(self.t_check, "When a final answer says something was changed or fixed, "
                                          "the model is shown the record of what its tools did. If the answer "
                                          "claimed more, it makes the missing changes or corrects the answer; "
                                          "if it matched, nothing is added. Costs one short extra request."))
        return page

    def _web_page(self) -> QWidget:
        from .gui import web_settings
        from .web import ENGINES, SITES, WebSettings
        ws = web_settings(self.client) if self.client is not None else WebSettings()
        page, form = _form_page()
        self.t_engines: dict[str, QCheckBox] = {}
        eng_box = QWidget()
        el = QHBoxLayout(eng_box)
        el.setContentsMargins(0, 0, 0, 0)
        for key in ("duckduckgo", "bing"):
            cb = QCheckBox(ENGINES[key].label, checked=key in ws.engines)
            self.t_engines[key] = cb
            el.addWidget(cb)
        el.addStretch(1)
        self.t_brave = QLineEdit(ws.brave_key, placeholderText="optional", echoMode=QLineEdit.Password)
        self.t_searx = QLineEdit(ws.searxng_url, placeholderText="optional, e.g. http://searx.home:8080")
        form.addRow("Search engines", _with_hint(eng_box, "Tried in order until one answers (your own SearXNG and Brave "
                                                 "first, when set). Only these see your queries; before anything is "
                                                 "sent, a query or address is checked for keys, tokens, passwords, "
                                                 "emails, paths, IP addresses, internal names and values from the "
                                                 "project's .env files, and if found nothing is sent."))
        form.addRow("Brave Search API key", self.t_brave)
        form.addRow("Your SearXNG", self.t_searx)
        self.t_sites: dict[str, QCheckBox] = {}
        site_box = QWidget()
        sl = QGridLayout(site_box)
        sl.setContentsMargins(0, 0, 0, 0)
        for i, (key, eng) in enumerate(SITES.items()):
            cb = QCheckBox(eng.label.split(" (")[0], checked=key in ws.sites)
            self.t_sites[key] = cb
            sl.addWidget(cb, i // 3, i % 3)
        form.addRow("Site searches", _with_hint(site_box, "Searched through the sites' own search when the model asks "
                                                "for them (source=sites or a site's name)."))
        self.t_blocked = QPlainTextEdit("\n".join(ws.blocked), placeholderText="one per line, e.g.\nexample.com")
        self.t_blocked.setMaximumHeight(80)
        form.addRow("Never open", _with_hint(self.t_blocked, "Pages on any other public site can be opened (results "
                                             "and the links on pages). Every page is marked as untrusted, hidden text "
                                             "and chat markup are removed, and instruction-like passages are flagged. "
                                             "After the model reads web content, commands not on your allowlist, MCP "
                                             "calls and file changes always ask you first, whatever the other settings "
                                             "say. Requests carry no cookies, credentials or personal details."))
        self.t_contact = QLineEdit(ws.contact, placeholderText="optional: a URL or email")
        form.addRow("Contact for Wikipedia", _with_hint(self.t_contact, "Wikipedia refuses programs that don't say how to "
                                                        "reach their operator. Sent only to Wikipedia (and other "
                                                        "Wikimedia sites), never elsewhere. Empty: Wikipedia's own "
                                                        "search is left out (its pages still open)."))
        return page

    # ---- Skills page ---------------------------------------------------------------

    def _skills_page(self) -> QWidget:
        v = self.client.value("skills/disabled", []) if self.client is not None else []
        self._skills_disabled = set([v] if isinstance(v, str) else (v or []))
        self._skills_disabled_initial = set(self._skills_disabled)
        self.skill_list = QListWidget()
        self.skill_list.setItemDelegate(TwoLineDelegate(self.skill_list))
        self.skill_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.skill_list.currentRowChanged.connect(self._skill_select)
        new = QPushButton("New skill…", clicked=self._skill_new)
        imp = QPushButton("Import folder…", clicked=self._skill_import)
        rem = QPushButton("Remove", clicked=self._skill_remove)
        row = QHBoxLayout()
        for b in (new, imp, rem):
            row.addWidget(b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.skill_list, 1)
        ll.addLayout(row)

        self.k_enabled = QCheckBox("Offer this skill to the model")
        self.k_enabled.toggled.connect(self._skill_toggled)
        self.k_where = Hint(dim=False)
        self.k_desc = Hint(dim=False)
        self.k_preview = QTextBrowser(openExternalLinks=True)
        open_btn = QPushButton("Open SKILL.md", clicked=self._skill_open)
        folder_btn = QPushButton("Open skills folder", clicked=self._skills_folder)
        btns = QHBoxLayout()
        btns.addWidget(open_btn)
        btns.addWidget(folder_btn)
        btns.addStretch(1)
        right = self._skill_right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        rl.addWidget(self.k_enabled)
        rl.addWidget(self.k_where)
        rl.addWidget(self.k_desc)
        rl.addWidget(self.k_preview, 1)
        rl.addLayout(btns)

        intro = _hint("Skills are folders with a SKILL.md: a name and description (which the model sees), then "
                      "instructions it loads when a task fits. Yours are in " + str(self.skills_dir) + "; a project's "
                      "are in its .claude/skills folder. Start a message with /skill-name to use one directly. "
                      "The model can run a skill's scripts with the Run commands tool, if it is on (Tools › "
                      "Built-in tools); the approval rules and the safety check apply as to any command.")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([300, 660])
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(intro)
        pl.addWidget(split, 1)
        self._skills_reload()
        return page

    def _skills_reload(self, select: str | None = None) -> None:
        ws = Path(self.workspace) if self.workspace else None
        self.skill_items = discover(self.skills_dir, ws)
        self.skill_list.blockSignals(True)
        self.skill_list.clear()
        for k in self.skill_items:
            item = QListWidgetItem(k.name)
            off = k.name in self._skills_disabled
            item.setData(TwoLineDelegate.TITLE, k.name)
            item.setData(TwoLineDelegate.DETAIL, ("off · " if off else "") + ("project" if k.source == "project" else "yours")
                         + " · " + k.description)
            item.setToolTip(k.description)
            self.skill_list.addItem(item)
        self.skill_list.blockSignals(False)
        names = [k.name for k in self.skill_items]
        self.skill_list.setCurrentRow(names.index(select) if select in names else (0 if names else -1))
        self._skill_right.setEnabled(bool(names))
        if not names:
            self.k_where.setText("")
            self.k_desc.setText("No skills yet: create one, or import a skill folder.")
            self.k_preview.clear()

    def _skill_select(self, row: int) -> None:
        if not 0 <= row < len(self.skill_items):
            return
        k = self.skill_items[row]
        self.k_enabled.blockSignals(True)
        self.k_enabled.setChecked(k.name not in self._skills_disabled)
        self.k_enabled.blockSignals(False)
        self.k_where.setText(("Project skill" if k.source == "project" else "Your skill") + f" · {k.path}")
        self.k_desc.setText(k.description or "(no description: the model can't tell when to use it)")
        try:
            self.k_preview.setMarkdown(k.file.read_text(encoding="utf-8", errors="replace"))
        except OSError as e:
            self.k_preview.setPlainText(str(e))

    def _skill_toggled(self, on: bool) -> None:
        row = self.skill_list.currentRow()
        if 0 <= row < len(self.skill_items):
            name = self.skill_items[row].name
            self._skills_disabled.discard(name) if on else self._skills_disabled.add(name)
            self._skills_reload(name)

    def _skill_new(self) -> None:
        name, ok = QInputDialog.getText(self, "New skill", "Name (lowercase letters, digits, hyphens):")
        if not ok or not name.strip():
            return
        desc, ok = QInputDialog.getText(self, "New skill", "What it does, and when the model should use it:")
        if not ok:
            return
        try:
            folder = create_skill(self.skills_dir, name.strip(), desc)
        except SkillError as e:
            QMessageBox.warning(self, "New skill", str(e))
            return
        self.skills_changed = True
        self._skills_reload(name.strip())
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder / "SKILL.md")))

    def _skill_import(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Import a skill folder (it contains SKILL.md)")
        if not folder:
            return
        try:
            skill = import_skill(Path(folder), self.skills_dir)
        except (SkillError, OSError) as e:
            QMessageBox.warning(self, "Import skill", str(e))
            return
        self.skills_changed = True
        self._skills_reload(skill.name)

    def _skill_remove(self) -> None:
        row = self.skill_list.currentRow()
        if not 0 <= row < len(self.skill_items):
            return
        k = self.skill_items[row]
        if k.source == "project":
            QMessageBox.information(self, "Remove skill", f"{k.name} belongs to the project: it is in {k.path}. "
                                    "Delete it there, or turn it off here.")
            return
        if QMessageBox.question(self, "Remove skill", f"Delete the skill {k.name} and its folder?\n{k.path}") \
                != QMessageBox.Yes:
            return
        import shutil
        shutil.rmtree(k.path, ignore_errors=True)
        self._skills_disabled.discard(k.name)
        self.skills_changed = True
        self._skills_reload()

    def _skill_open(self) -> None:
        row = self.skill_list.currentRow()
        if 0 <= row < len(self.skill_items):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.skill_items[row].file)))

    def _skills_folder(self) -> None:
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.skills_dir)))

    # ---- MCP page ------------------------------------------------------------------

    def _mcp_page(self) -> QWidget:
        self.mcp_servers: list[ServerConfig] = load_servers(self.mcp_path)
        self._mcp_initial = copy.deepcopy(self.mcp_servers)
        self.mcp_current: ServerConfig | None = None
        self._mcp_loading = False

        self.mcp_list = QListWidget()
        self.mcp_list.setItemDelegate(TwoLineDelegate(self.mcp_list))
        self.mcp_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.mcp_list.currentRowChanged.connect(self._mcp_select)
        add = QPushButton("Add", clicked=self._mcp_add)
        imp = QPushButton("Import JSON…", clicked=self._mcp_import)
        rem = QPushButton("Remove", clicked=self._mcp_remove)
        row = QHBoxLayout()
        for b in (add, imp, rem):
            row.addWidget(b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.mcp_list, 1)
        ll.addLayout(row)

        self.s_name = QLineEdit(placeholderText="e.g. time")
        self.s_enabled = QCheckBox("Connect to this server")
        self.s_type = QComboBox()
        self.s_type.addItem("Program on this computer (stdio)", "stdio")
        self.s_type.addItem("HTTP server (streamable HTTP)", "http")
        self.s_command = _PathEdit(False, Path.home())
        self.s_command.edit.setPlaceholderText("e.g. uvx, npx, python, or a full path")
        self.s_args = QLineEdit(placeholderText='e.g. mcp-server-time --local-timezone "Europe/Budapest"')
        self.s_cwd = _PathEdit(True, Path.home())
        self.s_cwd.edit.setPlaceholderText("default: the open folder")
        self.s_env = QPlainTextEdit(placeholderText="NAME=value, one per line")
        self.s_env.setMaximumHeight(70)
        self.s_url = QLineEdit(placeholderText="e.g. http://localhost:8000/mcp")
        self.s_headers = QPlainTextEdit(placeholderText="Header: value, one per line (e.g. Authorization: Bearer …)")
        self.s_headers.setMaximumHeight(70)
        self.s_ask = QCheckBox("Ask me before each call")
        self.s_timeout = QSpinBox(minimum=5, maximum=3600, singleStep=10, suffix=" s")
        self.s_test = QPushButton("Test", clicked=self._mcp_test)
        self.s_result = Hint(dim=False)
        test_row = QHBoxLayout()
        test_row.addWidget(self.s_test)
        test_row.addWidget(self.s_result, 1)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Name", _with_hint(self.s_name, "Tools appear to the model as mcp__<name>__<tool>."))
        form.addRow("", self.s_enabled)
        form.addRow("Type", self.s_type)
        self.stdio_rows = [
            ("Command", _with_hint(self.s_command, "The program that runs the server.")),
            ("Arguments", _with_hint(_EditorRow(self.s_args, self._edit_mcp_args), "Quoted like a command line. ${workspace} is replaced by the open folder.")),
            ("Working folder", self.s_cwd),
            ("Environment", _EditorRow(self.s_env, lambda: self._edit_text_pairs(
                self.s_env, "=", "Environment variables", "Name", "Value"))),
        ]
        self.http_rows = [("URL", self.s_url), ("Headers", _EditorRow(self.s_headers, lambda: self._edit_text_pairs(
            self.s_headers, ":", "Headers", "Header", "Value")))]
        for label, w in self.stdio_rows + self.http_rows:
            form.addRow(label, w)
        form.addRow("Calls", _with_hint(self.s_ask, "On: every call asks, even with 'apply file changes without asking'. "
                                                     "Off: the model calls this server's tools without asking, unless "
                                                     "the safety check flags a call."))
        form.addRow("Timeout", _with_hint(self.s_timeout, "Longest a single tool call may take."))
        form.addRow("", test_row)
        self._mcp_form = form
        right = QWidget()
        right.setLayout(form)
        self._mcp_right = right

        for w in (self.s_name, self.s_args, self.s_url, self.s_command.edit, self.s_cwd.edit):
            w.textChanged.connect(self._mcp_form_changed)
        for w in (self.s_env, self.s_headers):
            w.textChanged.connect(self._mcp_form_changed)
        self.s_enabled.toggled.connect(self._mcp_form_changed)
        self.s_ask.toggled.connect(self._mcp_form_changed)
        self.s_timeout.valueChanged.connect(self._mcp_form_changed)
        self.s_type.currentIndexChanged.connect(self._mcp_form_changed)

        intro = _hint("MCP servers give the model more tools (time, web fetch, GitHub, databases…). They're "
                      f"saved in {self.mcp_path}, in the same mcpServers format Claude Desktop and Claude Code use.")
        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(right)
        split.addWidget(scroll)
        split.setSizes([260, 700])
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.addWidget(intro)
        pl.addWidget(split, 1)
        self._mcp_test_done = _Download()  # (name, message) back from the test thread
        self._mcp_test_done.finished.connect(lambda _name, msg: (self.s_result.setText(msg), self.s_test.setEnabled(True)))
        self._mcp_refresh()
        if self.mcp_servers:
            self.mcp_list.setCurrentRow(0)
        else:
            right.setEnabled(False)
        return page

    def _mcp_refresh(self) -> None:
        row = self.mcp_list.currentRow()
        self.mcp_list.blockSignals(True)
        self.mcp_list.clear()
        for c in self.mcp_servers:
            item = QListWidgetItem(c.name)
            item.setData(TwoLineDelegate.TITLE, c.name or "(no name)")
            item.setData(TwoLineDelegate.DETAIL, ("" if c.enabled else "off · ") + c.summary())
            self.mcp_list.addItem(item)
        self.mcp_list.blockSignals(False)
        if self.mcp_servers:
            self.mcp_list.setCurrentRow(min(max(row, 0), len(self.mcp_servers) - 1))

    def _mcp_select(self, row: int) -> None:
        self.mcp_current = self.mcp_servers[row] if 0 <= row < len(self.mcp_servers) else None
        c = self.mcp_current
        self._mcp_right.setEnabled(c is not None)
        if c is None:
            return
        self._mcp_loading = True
        self.s_name.setText(c.name)
        self.s_enabled.setChecked(c.enabled)
        self.s_type.setCurrentIndex(max(0, self.s_type.findData(c.transport)))
        self.s_command.setText(c.command)
        self.s_args.setText(shlex.join(c.args))
        self.s_cwd.setText(c.cwd)
        self.s_env.setPlainText("\n".join(f"{k}={v}" for k, v in c.env.items()))
        self.s_url.setText(c.url)
        self.s_headers.setPlainText("\n".join(f"{k}: {v}" for k, v in c.headers.items()))
        self.s_ask.setChecked(c.ask)
        self.s_timeout.setValue(int(c.timeout_s))
        self.s_result.setText("")
        self._mcp_loading = False
        self._mcp_show_rows()

    def _mcp_show_rows(self) -> None:
        http = self.s_type.currentData() == "http"
        for _, w in self.stdio_rows:
            self._mcp_form.setRowVisible(w, not http)
        for _, w in self.http_rows:
            self._mcp_form.setRowVisible(w, http)

    def _mcp_form_changed(self, *_):
        if self._mcp_loading or self.mcp_current is None:
            return
        self._mcp_form_to_server()
        self._mcp_show_rows()
        item = self.mcp_list.currentItem()
        if item:
            c = self.mcp_current
            item.setData(TwoLineDelegate.TITLE, c.name or "(no name)")
            item.setData(TwoLineDelegate.DETAIL, ("" if c.enabled else "off · ") + c.summary())

    def _mcp_form_to_server(self) -> None:
        c = self.mcp_current
        if c is None:
            return
        c.name = self.s_name.text().strip()
        c.enabled = self.s_enabled.isChecked()
        c.transport = self.s_type.currentData()
        c.command = self.s_command.text()
        try:
            c.args = shlex.split(self.s_args.text(), posix=True)
            self.s_args.setStyleSheet("")
        except ValueError:
            self.s_args.setStyleSheet("color: #d9480f")  # unbalanced quotes; keep the last good args
        c.cwd = self.s_cwd.text()
        c.env = _pairs(self.s_env.toPlainText(), "=")
        c.url = self.s_url.text().strip()
        c.headers = _pairs(self.s_headers.toPlainText(), ":")
        c.ask = self.s_ask.isChecked()
        c.timeout_s = float(self.s_timeout.value())

    def _mcp_add(self) -> None:
        n = 1
        while any(c.name == f"server{n}" for c in self.mcp_servers):
            n += 1
        self.mcp_servers.append(ServerConfig(name=f"server{n}"))
        self._mcp_refresh()
        self.mcp_list.setCurrentRow(len(self.mcp_servers) - 1)
        self.s_name.setFocus()
        self.s_name.selectAll()

    def _mcp_remove(self) -> None:
        row = self.mcp_list.currentRow()
        if 0 <= row < len(self.mcp_servers):
            del self.mcp_servers[row]
            self.mcp_current = None
            self._mcp_refresh()
            if not self.mcp_servers:
                self._mcp_right.setEnabled(False)

    def _mcp_import(self) -> None:
        text, ok = QInputDialog.getMultiLineText(
            self, "Import MCP servers",
            'Paste a configuration, e.g. {"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time"]}}}')
        if not ok or not text.strip():
            return
        try:
            servers = parse_import(text)
        except (ValueError, AttributeError) as e:
            QMessageBox.warning(self, "Import MCP servers", f"Can't read that: {e}")
            return
        names = {c.name for c in self.mcp_servers}
        for c in servers:
            base, n = c.name, 2
            while c.name in names:  # keep both
                c.name = f"{base}-{n}"
                n += 1
            names.add(c.name)
            self.mcp_servers.append(c)
        self._mcp_refresh()
        self.mcp_list.setCurrentRow(len(self.mcp_servers) - 1)

    def _mcp_test(self) -> None:
        self._mcp_form_to_server()
        c = copy.deepcopy(self.mcp_current)
        if c is None:
            return
        self.s_test.setEnabled(False)
        self.s_result.setText("Connecting…")
        log_dir = self.mcp_path.parent / "logs"

        def run():
            tools, err = probe(c, self.workspace, log_dir)
            if err:
                msg = f"Failed: {err}"
            else:
                names = ", ".join(t.name for t in tools[:12]) + ("…" if len(tools) > 12 else "")
                msg = f"Connected: {len(tools)} tool{'s' if len(tools) != 1 else ''}" + (f": {names}" if tools else "")
            self._mcp_test_done.finished.emit(c.name, msg)

        threading.Thread(target=run, daemon=True).start()

    def _mcp_errors(self) -> list[str]:
        errors, seen = [], set()
        for c in self.mcp_servers:
            label = c.name or "(no name)"
            if not c.name:
                errors.append("MCP: a server has no name")
            elif c.name in seen:
                errors.append(f"MCP: two servers are called {c.name}")
            seen.add(c.name)
            if c.transport == "stdio" and not c.command:
                errors.append(f"MCP › {label}: no command")
            if c.transport == "http" and not c.url:
                errors.append(f"MCP › {label}: no URL")
        return errors

    # ---- models page ---------------------------------------------------------------

    def _models_page(self) -> QWidget:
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
        base = self.settings.hotseat_path.parent
        self.m_path = _PathEdit(False, base)
        self.m_mmproj_path = _PathEdit(False, base)
        self.m_ctx = QSpinBox(maximum=10_000_000, singleStep=1024)
        self.m_vram = QSpinBox(maximum=1_000_000, singleStep=100, suffix=" MB")
        self.m_size = QSpinBox(maximum=10_000_000, singleStep=100, suffix=" MB")
        self.m_caps = {c: QSpinBox(maximum=10) for c in CAPABILITIES}
        caps_grid = QGridLayout()           # 3 per line: more made the form wider than the page
        caps_grid.setContentsMargins(0, 0, 0, 0)
        for n, (c, sb) in enumerate(self.m_caps.items()):
            sb.setMaximumWidth(72)
            caps_grid.addWidget(QLabel(c), n // 3, (n % 3) * 2)
            caps_grid.addWidget(sb, n // 3, (n % 3) * 2 + 1)
        caps_grid.setColumnStretch(6, 1)
        caps_row = QHBoxLayout()
        caps_row.addLayout(caps_grid, 1)
        self.m_args = QLineEdit(placeholderText="-ngl 99 -ub 128")
        self.m_server = _PathEdit(False, base)
        self.m_server.edit.setPlaceholderText("optional: overrides the runner")
        self.m_runner = QComboBox(editable=True)
        self.m_runner.addItems(["", *self.runners])
        self.m_runner.lineEdit().setPlaceholderText("default runner")
        self.m_vision_runner = QComboBox(editable=True)
        self.m_vision_runner.addItems(["", *self.runners])
        self.m_vision_runner.lineEdit().setPlaceholderText("same as Runner")
        self.m_runner_args = QPlainTextEdit(placeholderText="ik_llama.cpp: -rtr\ncuda-b13171: -ub 1024")
        self.m_runner_args.setMaximumHeight(70)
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
                                         "task wins. tools: can call tools. vision: can read images, audio: can hear sound and speech (both need the model's media file)."))
        form.addRow("llama-server args", _with_hint(_EditorRow(self.m_args, self._edit_model_args), "Extra flags, e.g. -ngl 99 (layers on the GPU), "
                                                    "--n-cpu-moe 99 (MoE experts in RAM), -t 24 (threads)."))
        form.addRow("Runner", _with_hint(_EditorRow(self.m_runner, lambda: self._edit_runner_list(self.m_runner, "Runner")), "Which llama-server build runs this model (Runners › Language model runners). "
                                         "Several, comma-separated, are tried in order: the next when one is missing on "
                                         "this system or the model fails to start on it. Empty: the default runner. "
                                         "Flags a runner doesn't know are left out. This edits this system's value."))
        form.addRow("Runner for images", _with_hint(_EditorRow(self.m_vision_runner, lambda: self._edit_runner_list(
            self.m_vision_runner, "Runner for images")), "Runner(s) for requests with images, "
                                                    "if not the same: e.g. when the fast build's vision support "
                                                    "fails for this model. Only for models with a vision file."))
        form.addRow("Args per runner", _with_hint(_EditorRow(self.m_runner_args, self._edit_runner_args), "Extra flags on one runner or kind only, one "
                                                  "per line as 'name: flags', e.g. 'ik_llama.cpp: -rtr'. They replace "
                                                  "the same flags in the args above."))
        form.addRow("llama-server", _with_hint(self.m_server, "This model's own llama-server program, used instead of "
                                               "any runner (the older way to give a model its own build). This edits "
                                               "this system's value."))
        form.addRow("Files", dl_row)
        self._form = form

        right = QWidget()
        right.setLayout(form)
        scroll = QScrollArea(widgetResizable=True)
        scroll.setWidget(right)

        for w in (self.m_id, self.m_desc, self.m_repo, self.m_file, self.m_mmproj, self.m_args,
                  self.m_path.edit, self.m_mmproj_path.edit, self.m_server.edit, self.m_runner_args):
            w.textChanged.connect(self._form_changed)
        self.m_runner.currentTextChanged.connect(self._form_changed)
        self.m_vision_runner.currentTextChanged.connect(self._form_changed)
        for combo in (self.m_runner, self.m_vision_runner):   # the whole list on hover, however narrow the field
            combo.currentTextChanged.connect(combo.setToolTip)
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
        from ..config import for_platform
        self.m_server.setText(str(for_platform(m.get("llama_server")) or ""))
        runner = for_platform(m.get("runner")) or []
        vrunner = for_platform(m.get("vision_runner")) or []
        for combo, value in ((self.m_runner, runner), (self.m_vision_runner, vrunner)):
            combo.setCurrentText(", ".join(value) if isinstance(value, list) else str(value))
            combo.lineEdit().setCursorPosition(0)          # show the first runner (the one used), not the end
        self.m_runner_args.setPlainText("\n".join(
            f"{k}: {shlex.join(str(a) for a in (v if isinstance(v, list) else str(v).split()))}"
            for k, v in (m.get("runner_args") or {}).items()))
        for edit in (self.m_id, self.m_desc, self.m_repo, self.m_file, self.m_mmproj, self.m_args,
                     self.m_path.edit, self.m_mmproj_path.edit, self.m_server.edit):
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
        m["llama_server"] = self.m_server.text().strip() or None
        names = [x.strip() for x in self.m_runner.currentText().split(",") if x.strip()]
        m["runner"] = names or None
        names = [x.strip() for x in self.m_vision_runner.currentText().split(",") if x.strip()]
        m["vision_runner"] = names or None
        try:
            ra = {}
            for line in self.m_runner_args.toPlainText().splitlines():
                if line.strip():
                    key, sep, flags = line.partition(":")
                    if not sep or not key.strip():
                        raise ValueError(line)
                    ra[key.strip()] = shlex.split(flags)
            m["runner_args"] = ra or None
            self.m_runner_args.setStyleSheet("")
        except ValueError:
            self.m_runner_args.setStyleSheet("color: #d9480f")   # not 'name: flags'; keep the last good value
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
        """The models folder as set on the Folders page (or in the file, while a page is invalid). Checked
        without default_runner: the runners it names are on another page."""
        for values in (self.hotseat_values(), self.settings.hotseat_values()):
            try:
                cfg = HotseatConfig(**{k: v for k, v in values.items() if v is not None and k != "default_runner"})
            except Exception:
                continue
            cfg.config_dir = self.settings.hotseat_path.parent
            return cfg.models_path
        return self.settings.hotseat_path.parent

    def _spec(self, m: dict) -> ModelSpec | None:
        try:
            return resolve_paths(ModelSpec(**Settings._clean_model(m)), self.settings.models_path.parent)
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

    # ---- runners page ----------------------------------------------------------------------

    R_NAME, R_KIND, R_PROGRAM, R_ARGS, R_ENV, R_DESC, R_FOUND = range(7)

    def _runners_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(_hint(
            "Runners are llama-server builds: llama.cpp versions, its CUDA, Vulkan or CPU builds, or ik_llama.cpp "
            "(faster CPU and MoE kernels). A model picks one in its Runner field; models that don't use the default "
            "runner (Harness › Loading and memory). Flags a runner doesn't know are left out when a model starts on it. "
            "Program paths are this system's. Download or build… gets one: an official release build when the "
            "project publishes them for this system, otherwise built here from the project's source. "
            "To compare runners: hotseat runners bench <model> --runner a --runner b."))
        self.r_table = QTableWidget(0, 7)
        self.r_table.setHorizontalHeaderLabels(["Name", "Kind", "Program", "Extra args", "Environment", "Description",
                                                "Detected"])
        self.r_table.horizontalHeaderItem(self.R_ENV).setToolTip(
            "Environment variables for this runner's llama-server, as NAME=value separated by spaces "
            "(e.g. GGML_PIN_MAX_THREADS=24). This system's. Double-click, then … to edit them in a window.")
        self.r_table.horizontalHeaderItem(self.R_ARGS).setToolTip(
            "Flags this runner always gets, before the model's. This system's. Double-click, then … to edit them "
            "in a window.")
        hdr = self.r_table.horizontalHeader()
        hdr.setSectionResizeMode(self.R_PROGRAM, QHeaderView.Stretch)
        for c in (self.R_NAME, self.R_KIND, self.R_ARGS, self.R_ENV, self.R_DESC, self.R_FOUND):
            hdr.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.r_table.verticalHeader().hide()
        self.r_table.setItemDelegateForColumn(self.R_ARGS, _CellEditorDelegate(self.r_table, self._edit_runner_cell_args))
        self.r_table.setItemDelegateForColumn(self.R_ENV, _CellEditorDelegate(self.r_table, self._edit_runner_cell_env))
        for name, r in self.runners.items():
            self._add_runner_row(name, r)
        self.r_table.itemChanged.connect(self._runners_changed)
        lay.addWidget(self.r_table, 1)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Download or build…", clicked=self._get_runner))
        rebuild = QPushButton("Rebuild…", clicked=self._rebuild_runner)
        rebuild.setToolTip("Build the selected runner again from its source, build type and patches: the same "
                           "version, or the newest source as a new runner. For runners built here from source.")
        row.addWidget(rebuild)
        row.addWidget(QPushButton("Add", clicked=self._new_runner))
        row.addWidget(QPushButton("Remove", clicked=self._remove_runner))
        row.addWidget(QPushButton("Choose program…", clicked=self._choose_runner_program))
        self.r_detect = QPushButton("Detect versions", clicked=self._detect_runners)
        row.addWidget(self.r_detect)
        row.addStretch(1)
        lay.addLayout(row)
        self._probe_bridge = _ProbeBridge()
        self._probe_bridge.done.connect(self._runners_detected)
        return w

    def _add_runner_row(self, name: str, r: dict) -> None:
        t = self.r_table
        i = t.rowCount()
        t.blockSignals(True)
        t.insertRow(i)
        t.setItem(i, self.R_NAME, QTableWidgetItem(name))
        kind = QComboBox()
        from ..runners import KINDS
        kind.addItems(list(KINDS))
        kind.setCurrentText(r.get("kind") or "llama.cpp")
        kind.currentTextChanged.connect(self._runners_changed)
        t.setCellWidget(i, self.R_KIND, kind)
        t.setItem(i, self.R_PROGRAM, QTableWidgetItem(str(r.get("path") or "")))
        t.setItem(i, self.R_ARGS, QTableWidgetItem(shlex.join(str(a) for a in r.get("args") or [])))
        t.setItem(i, self.R_ENV, QTableWidgetItem(shlex.join(f"{k}={v}" for k, v in (r.get("env") or {}).items())))
        t.setItem(i, self.R_DESC, QTableWidgetItem(r.get("description") or ""))
        found = QTableWidgetItem("")
        found.setFlags(found.flags() & ~Qt.ItemIsEditable)
        t.setItem(i, self.R_FOUND, found)
        t.blockSignals(False)

    # --- "…" windows for fields with several values ---

    def _runner_names(self) -> list[str]:
        """The runners as on the runners page (with unsaved additions)."""
        return list(self.runner_values()) if hasattr(self, "r_table") else list(self.runners)

    def _warn_unreadable(self, what: str, e: Exception) -> None:
        QMessageBox.warning(self, what, f"Can't read the current value ({e}). Fix the quoting in the field first.")

    def _edit_command(self, w: "_PathEdit", title: str) -> None:
        try:
            args = split_command(w.text())
        except ValueError as e:
            return self._warn_unreadable(title, e)
        new = edit_args(self, title, args, "The program first (a row without a flag), then its arguments.")
        if new is not None:
            w.setText(join_command(new))

    def _edit_model_args(self) -> None:
        try:
            args = shlex.split(self.m_args.text())
        except ValueError as e:
            return self._warn_unreadable("llama-server args", e)
        new = edit_args(self, f"llama-server args: {self.m_id.text()}", args)
        if new is not None:
            self.m_args.setText(shlex.join(new))

    def _edit_runner_list(self, combo: QComboBox, title: str) -> None:
        new = edit_list(self, f"{title}: {self.m_id.text()}", split_list(combo.currentText()),
                        choices=self._runner_names(), label="Runner",
                        hint="Tried in order: the next when one isn't set up on this system or the model fails "
                             "to start on it. Empty: the default runner.")
        if new is not None:
            combo.setCurrentText(join_list(new))
            combo.lineEdit().setCursorPosition(0)

    def _edit_runner_args(self) -> None:
        pairs = []
        for line in self.m_runner_args.toPlainText().splitlines():
            if line.strip():
                key, _, flags = line.partition(":")
                pairs.append((key.strip(), flags.strip()))
        new = edit_pairs(self, f"Args per runner: {self.m_id.text()}", pairs, "Runner or kind", "Flags",
                         key_choices=[*self._runner_names(), *RUNNER_KINDS],
                         hint="Flags for one runner (by name) or every runner of a kind only. They replace the "
                              "same flags in the model's args.")
        if new is not None:
            self.m_runner_args.setPlainText("\n".join(f"{k}: {v.strip()}" for k, v in new))

    def _edit_mcp_args(self) -> None:
        try:
            args = shlex.split(self.s_args.text(), posix=True)
        except ValueError as e:
            return self._warn_unreadable("Arguments", e)
        new = edit_args(self, f"Arguments: {self.s_name.text()}", args,
                        "One flag per row, with its value; a row without a flag is a plain argument. "
                        "${workspace} is replaced by the open folder.")
        if new is not None:
            self.s_args.setText(shlex.join(new))

    def _edit_text_pairs(self, box: QPlainTextEdit, sep: str, title: str, key_label: str, value_label: str) -> None:
        new = edit_pairs(self, title, list(_pairs(box.toPlainText(), sep).items()), key_label, value_label)
        if new is not None:
            joiner = "=" if sep == "=" else ": "
            box.setPlainText("\n".join(f"{k}{joiner}{v}" for k, v in new))

    def _edit_runner_cell_args(self, text: str) -> str | None:
        try:
            args = shlex.split(text)
        except ValueError as e:
            self._warn_unreadable("Extra args", e)
            return None
        new = edit_args(self, "Runner's extra args", args)
        return None if new is None else shlex.join(new)

    def _edit_runner_cell_env(self, text: str) -> str | None:
        env = _parse_env(text)
        if env is None:
            QMessageBox.warning(self, "Environment", "Can't read the current value: it should be NAME=value words.")
            return None
        new = edit_pairs(self, "Runner's environment", list(env.items()), "Name", "Value",
                         hint="Environment variables for this runner's llama-server (this system's).")
        return None if new is None else shlex.join(f"{k}={v}" for k, v in new)

    def runner_values(self) -> dict[str, dict]:
        out = {}
        t = self.r_table
        for i in range(t.rowCount()):
            name = (t.item(i, self.R_NAME).text() if t.item(i, self.R_NAME) else "").strip()
            if not name:
                continue
            try:
                args = shlex.split(t.item(i, self.R_ARGS).text())
            except ValueError:
                args = self.runners.get(name, {}).get("args", [])
            env = _parse_env(t.item(i, self.R_ENV).text())
            if env is None:                          # not NAME=value words: keep the last good value
                env = self.runners.get(name, {}).get("env", {})
            out[name] = {"path": t.item(i, self.R_PROGRAM).text().strip() or None,
                         "kind": t.cellWidget(i, self.R_KIND).currentText(), "args": args, "env": env,
                         "description": t.item(i, self.R_DESC).text().strip()}
        return out

    def _new_runner(self) -> None:
        n = 1
        while f"runner{n}" in self.runner_values():
            n += 1
        self._add_runner_row(f"runner{n}", {"kind": "llama.cpp"})
        self.r_table.setCurrentCell(self.r_table.rowCount() - 1, self.R_NAME)
        self._runners_changed()

    def _runner_config(self):
        """A HotseatConfig from the dialog's current values (for runners_dir and finding programs)."""
        from ..config import HotseatConfig
        hotseat = self.hotseat_values()
        runners = {n: {k: v for k, v in r.items() if v not in (None, "", [])} for n, r in self.runner_values().items()}
        cfg = HotseatConfig(**{k: v for k, v in hotseat.items() if k != "default_runner"}, runners=runners)
        cfg.config_dir = self.settings.hotseat_path.parent
        return cfg

    def _get_runner(self, *, client=None) -> None:
        import os

        from .runner_dialog import GetRunnerDialog
        try:
            cfg = self._runner_config()
        except Exception as e:
            QMessageBox.warning(self, "Can't get a runner", str(e))
            return
        dlg = GetRunnerDialog(cfg, self, client=client)
        self._runner_dialog = dlg            # tests drive it
        if dlg.exec() != QDialog.Accepted or dlg.result_runner is None:
            return
        name, exe, kind, desc = dlg.result_runner
        from ..runner_tools import config_path
        path = config_path(exe, self.settings.hotseat_path.parent)
        self._add_runner_row(name, {"path": path, "kind": kind, "description": desc})
        self.r_table.setCurrentCell(self.r_table.rowCount() - 1, self.R_NAME)
        self._runners_changed()

    def _rebuild_runner(self, *, client=None) -> None:
        from ..config import for_platform
        from ..runner_tools import config_path, rename_runner_in, runner_elsewhere
        from .runner_dialog import RebuildRunnerDialog
        row = self.r_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Rebuild", "Select a runner first.")
            return
        values = self.runner_values()
        name = (self.r_table.item(row, self.R_NAME).text() or "").strip()
        try:
            r = self._runner_config().runner(name)
            if r is None:
                raise ValueError(f"{name} has no program on this system")
        except Exception as e:
            QMessageBox.warning(self, "Can't rebuild", str(e))
            return

        def names(v):
            v = for_platform(v)
            return [str(x) for x in (v if isinstance(v, list) else [v] if v else [])]
        users = [m.get("id", "?") for m in self.models
                 if name in names(m.get("runner")) or name in names(m.get("vision_runner"))]
        dlg = RebuildRunnerDialog(self._runner_config(), name, Path(r.program).parent, users, self, client=client)
        self._runner_dialog = dlg            # tests drive it
        if dlg.exec() != QDialog.Accepted or dlg.result_runner is None:
            return
        new, exe, desc = dlg.result_runner
        if new == name:
            self.r_table.item(row, self.R_FOUND).setText("rebuilt")
            return
        base = values.get(name, {})
        self._add_runner_row(new, {"path": config_path(exe, self.settings.hotseat_path.parent),
                                   "kind": base.get("kind"), "args": base.get("args"), "env": base.get("env"),
                                   "description": desc})
        if dlg.switch.isChecked():
            raw = (self.settings.hotseat_doc.get("runners") or {}).get(name) or {}
            keep_old = runner_elsewhere(raw.get("path"))
            for m in self.models:
                for key in ("runner", "vision_runner"):
                    have = names(m.get(key))
                    if name in have:
                        m[key] = rename_runner_in(have, name, new, keep_old)
            self._refresh_list()
            self._select_model(self.model_list.currentRow())
        self.r_table.setCurrentCell(self.r_table.rowCount() - 1, self.R_NAME)
        self._runners_changed()

    def _remove_runner(self) -> None:
        row = self.r_table.currentRow()
        if row >= 0:
            self.r_table.removeRow(row)
            self._runners_changed()

    def _choose_runner_program(self) -> None:
        row = self.r_table.currentRow()
        if row < 0:
            return
        try:
            cfg = self._runner_config()
        except Exception as e:
            QMessageBox.warning(self, "Can't choose a program", str(e))
            return
        cfg.ensure_dirs()
        path, _ = QFileDialog.getOpenFileName(self, "llama-server program", self.r_table.item(row, self.R_PROGRAM).text()
                                              or str(cfg.runners_path))
        if path:
            self._set_runner_program(row, path, cfg)

    def _set_runner_program(self, row: int, path: str, cfg) -> None:
        """A program in the runners folder is used where it is; one elsewhere is copied in (its folder, as
        <runners folder>/<runner name>), so every runner lives there. Paths are absolute."""
        from ..runner_tools import adopt, config_path, in_runners_dir
        if not in_runners_dir(cfg, path):
            name = (self.r_table.item(row, self.R_NAME).text() or "").strip()
            folder = Path(path).parent
            answer = QMessageBox.question(
                self, "Copy into the runners folder?",
                f"Runners live in the runners folder ({cfg.runners_path}), one folder each.\n\n"
                f"Copy {folder} (the program and the files beside it) there as {name}? The original stays.")
            if answer != QMessageBox.Yes:
                return
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    path = str(adopt(cfg, name, path, echo=lambda s: None))
                finally:
                    QApplication.restoreOverrideCursor()
            except (OSError, ValueError) as e:
                QMessageBox.warning(self, "Can't copy the runner", str(e))
                return
        self.r_table.item(row, self.R_PROGRAM).setText(config_path(path))

    def _runners_changed(self, *_) -> None:
        """Keep the runner choices elsewhere in the dialog in step with the table."""
        names = list(self.runner_values())
        for combo in (getattr(self, "f_default_runner", None), getattr(self, "m_runner", None),
                      getattr(self, "m_vision_runner", None)):
            if combo is None:
                continue
            text = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(["", *names])
            combo.setCurrentText(text)
            combo.blockSignals(False)

    def _detect_runners(self) -> None:
        """Ask each runner's program for its version and backend (in the background: a GPU build can take
        a few seconds to start)."""
        import threading

        from ..runners import RunnerProbe
        try:
            cfg = self._runner_config()
        except Exception as e:
            QMessageBox.warning(self, "Can't detect", str(e))
            return
        runners = self.runner_values()
        probe = RunnerProbe(cfg.runner_info_file)
        self.r_detect.setEnabled(False)

        def work():
            found = {}
            for name in runners:
                try:
                    r = cfg.runner(name)
                    if r is None:
                        found[name] = "not set for this system"
                        continue
                    info = probe.info(r, refresh=True)
                    found[name] = info.error or f"{info.version or 'version ?'} {info.backend}".strip()
                except Exception as e:
                    found[name] = str(e)
            self._probe_bridge.done.emit(found)
        threading.Thread(target=work, daemon=True).start()

    def _runners_detected(self, found: dict) -> None:
        self.r_detect.setEnabled(True)
        t = self.r_table
        for i in range(t.rowCount()):
            name = t.item(i, self.R_NAME).text().strip()
            if name in found:
                t.item(i, self.R_FOUND).setText(found[name])
        t.resizeColumnToContents(self.R_FOUND)

    # ---- save ----------------------------------------------------------------------------

    def _save(self) -> None:
        hotseat = self.hotseat_values()
        runners = self.runner_values()
        errors = self.settings.validate(hotseat, self.models, runners)
        if self.images is not None:
            errors += self.images.errors()
        if errors:
            QMessageBox.warning(self, "Can't save", "Fix these first:\n\n" + "\n".join(errors))
            return
        if self.mcp_path is not None:
            self._mcp_form_to_server()
            mcp_errors = self._mcp_errors()
            if mcp_errors:
                QMessageBox.warning(self, "Can't save", "Fix these first:\n\n" + "\n".join(mcp_errors))
                return
        self.hotseat_changed = (hotseat, self.models, runners) != self._initial
        if self.mcp_path is not None and self.mcp_servers != self._mcp_initial:
            try:
                save_servers(self.mcp_path, self.mcp_servers)
            except OSError as e:
                QMessageBox.warning(self, "Can't save", str(e))
                return
            self.mcp_changed = True
        if self.hotseat_changed:
            try:
                self.settings.save(hotseat, self.models, runners)
            except Exception as e:  # disk errors
                QMessageBox.warning(self, "Can't save", str(e))
                return
        if self.prompts is not None and self.prompts.changed():
            try:
                self.prompts.save()       # read again when it changes: no restart needed
            except Exception as e:
                QMessageBox.warning(self, "Can't save", str(e))
                return
            self.prompts_changed = True
        if self.images is not None and self.images.changed():
            try:
                self.images.save()        # read for every picture: no restart needed
            except Exception as e:
                QMessageBox.warning(self, "Can't save", str(e))
                return
            self.images_changed = True
        if self.client is not None:
            try:
                self._save_speech()
            except Exception as e:
                QMessageBox.warning(self, "Can't save", f"{self.speech_path}: {e}")
                return
        if self.skills_dir is not None and self.client is not None:
            disabled = sorted(self._skills_disabled)
            if set(disabled) != self._skills_disabled_initial:
                self.client.setValue("skills/disabled", disabled)
                self.skills_changed = True
        if self.client is not None:
            self.client.setValue("tools/disabled", sorted(k for k, box in self.t_boxes.items() if not box.isChecked()))
            from .web import clean_domains
            self.client.setValue("web/engines", [k for k, cb in self.t_engines.items() if cb.isChecked()])
            self.client.setValue("web/sites", [k for k, cb in self.t_sites.items() if cb.isChecked()])
            self.client.setValue("web/brave_key", self.t_brave.text().strip())
            self.client.setValue("web/searxng_url", self.t_searx.text().strip())
            self.client.setValue("web/blocked", clean_domains(self.t_blocked.toPlainText().splitlines()))
            self.client.setValue("web/contact", self.t_contact.text().strip())
            self.client.setValue("commands/shell", self.t_shell.currentData())
            self.client.setValue("commands/guard", self.t_guard.isChecked())
            self.client.setValue("tools/check_answers", self.t_check.isChecked())
            self.client.setValue("commands/approval", self.t_approval.currentData())
            self.client.setValue("commands/allowlist",
                                 [ln.strip() for ln in self.t_allow.toPlainText().splitlines() if ln.strip()])
            self.client.setValue("commands/timeout", self.t_timeout.value())
            self.client.setValue("commands/max_output_kb", self.t_output.value())
            self.client.setValue("client/max_tokens", self.c_max_tokens.value())
            self.client.setValue("client/compact_percent", self.c_compact.value())
            self.client.setValue("client/reopen_last_chat", self.c_reopen.isChecked())
            self.client.setValue("client/appearance", self.c_appearance.currentData())
            self.client.setValue("client/code_theme", self.c_code_theme.currentData())
            self.client.setValue("media/max_audio_s", self.c_audio.value())
            self.client.setValue("media/frame_interval_s", self.c_interval.value())
            self.client.setValue("media/max_frames", self.c_frames.value())
            self.client.setValue("media/frame_side", self.c_side.value())
            self.client.sync()
        self.saved = True
        self.accept()

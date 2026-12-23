"""Native desktop client (Qt / PySide6) for Hotseat.

    uv run hotseat gui [WORKSPACE] [--url http://127.0.0.1:8642] [--no-start]

Left: the workspace's files and its saved chats. Middle: the chat (every output line shows its
status, elapsed time and speed), with a review panel for each change the model wants to make.
Right: files you open, editable and saveable.
"""

from __future__ import annotations

import argparse
import base64
import functools
import json
import re
import shutil
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from PySide6.QtCore import QEvent, QObject, QRegularExpression, QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QAction, QActionGroup, QColor, QDesktopServices, QImage, QKeySequence, QPixmap, QRegularExpressionValidator,
    QSyntaxHighlighter,
    QTextCharFormat, QTextCursor, QTextFormat,
)
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
    QGridLayout, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton,
    QSizePolicy, QSplitter, QTabWidget, QTextEdit, QToolBar, QToolButton, QTreeView, QVBoxLayout, QWidget,
)

try:
    from PySide6.QtWidgets import QFileSystemModel
except ImportError:  # moved to QtGui in some builds
    from PySide6.QtGui import QFileSystemModel

from .agent import (
    WRITE_TOOLS, Agent, Checked, Checking, CompactProgress, Compacted, Compacting, ContentReplaced, Event, Finished,
    ReasoningDelta, RequestStarted, Routed, Stats, TextDelta, ToolCallDelta, ToolFinished, ToolOutput, ToolStarted,
)
from .attachments import AttachError, Attachment, build_content, human_size
from .attachments import from_file as attach_file
from .attachments import from_image as attach_image
from .commands import CommandRequest, CommandSettings
from .history import ChatStore, new_chat_id, title_for
from .mcp_client import McpCall, McpManager, load_servers
from .skills import SkillSet, discover
from .pictures import PictureJob, PictureMade
from .transcript import FAILED, SAVE_PICTURE, WORKING, Entry, Transcript, chat_markdown, render
from . import theme, viewers
from .viewers import FileView, kind_for
from .icons import icon
from .widgets import ContextMeter, TwoLineDelegate, context_summary, mono_font
from .workspace import Change, Workspace, WorkspaceError

from .media import AUDIO_SUFFIXES, VIDEO_SUFFIXES

MEDIA_SUFFIXES = AUDIO_SUFFIXES | VIDEO_SUFFIXES

# Client settings (QSettings keys) and their defaults.
CLIENT_DEFAULTS = {"client/max_tokens": 4096, "client/compact_percent": 75, "client/reopen_last_chat": True,
                   "client/appearance": "system", "client/code_theme": "auto",
                   "media/max_audio_s": 600, "media/frame_interval_s": 2.0, "media/max_frames": 24,
                   "media/frame_side": 448}


def media_limits(settings: QSettings):
    from .media import MediaLimits
    return MediaLimits(max_audio_s=client_setting(settings, "media/max_audio_s"),
                       frame_interval_s=client_setting(settings, "media/frame_interval_s"),
                       max_frames=client_setting(settings, "media/max_frames"),
                       frame_side=client_setting(settings, "media/frame_side"))


def _as_list(v) -> list:
    return [v] if isinstance(v, str) else list(v or [])


def command_settings(settings: QSettings) -> CommandSettings:
    d = CommandSettings()
    allow = d.allowlist if not settings.contains("commands/allowlist") else \
        [x for x in _as_list(settings.value("commands/allowlist", [])) if x]
    return CommandSettings(
        guard=str(settings.value("commands/guard", True)).lower() not in ("false", "0"),
        shell=str(settings.value("commands/shell", d.shell)),
        timeout_s=int(settings.value("commands/timeout", d.timeout_s)),
        max_output_kb=int(settings.value("commands/max_output_kb", d.max_output_kb)),
        approval=str(settings.value("commands/approval", d.approval)),
        allowlist=allow)


# Qt maps Ctrl to ⌘ on macOS (and Meta to the Control key); history search takes either there.
SEARCH_KEY = "⌘R" if sys.platform == "darwin" else "Ctrl+R"


def must_review(change) -> bool:
    """Asks even with "Apply file changes without asking": commands (they follow Options › Tools › Commands),
    calls to MCP servers set to ask, and anything the safety check flagged."""
    if isinstance(change, CommandRequest):
        return True
    if isinstance(change, McpCall):
        return change.ask or bool(change.warnings)
    return bool(getattr(change, "warnings", None))


def disabled_tools(settings: QSettings) -> set[str]:
    return set(_as_list(settings.value("tools/disabled", [])))


def web_settings(settings: QSettings):
    from .web import WebSettings, clean_domains
    d = WebSettings()

    def lst(key, default):
        return [str(x) for x in _as_list(settings.value(key)) if x] if settings.contains(key) else list(default)
    return WebSettings(engines=lst("web/engines", d.engines), sites=lst("web/sites", d.sites),
                       brave_key=str(settings.value("web/brave_key", "") or ""),
                       searxng_url=str(settings.value("web/searxng_url", "") or ""),
                       contact=str(settings.value("web/contact", "") or ""),
                       blocked=clean_domains(lst("web/blocked", d.blocked)))


def client_settings(make=QSettings) -> QSettings:
    """The client's settings. The first time, they're copied from the project's old name
    (local-model-harness), so a renamed install keeps its folders, history and choices.
    `make(organization, application)`: how settings are opened (tests: files of their own)."""
    s = make("hotseat", "client")
    if not s.allKeys():
        old = make("local-model-harness", "client")
        for key in old.allKeys():
            s.setValue(key, old.value(key))
        s.sync()
    return s


def default_url() -> str:
    """$HOTSEAT_URL (or the old $HARNESS_URL), else the host and port in hotseat.yaml."""
    from ..config import env
    if env("URL"):
        return env("URL")
    try:
        from ..config import load_config
        cfg = load_config()
        host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
        return f"http://{host}:{cfg.port}"
    except Exception:
        return "http://127.0.0.1:8642"


DEFAULT_URL = default_url()


def client_setting(settings: QSettings, key: str):
    default = CLIENT_DEFAULTS[key]
    v = settings.value(key, default)
    if isinstance(default, bool):
        return v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes")
    try:
        return type(default)(v)
    except (TypeError, ValueError):
        return default


class DiffHighlighter(QSyntaxHighlighter):
    def __init__(self, doc):
        super().__init__(doc)
        self.add, self.rem, self.meta = QTextCharFormat(), QTextCharFormat(), QTextCharFormat()
        self.add.setForeground(QColor("#3fb950"))
        self.rem.setForeground(QColor("#f85149"))
        self.meta.setForeground(QColor("#6e9cf7"))

    def highlightBlock(self, text: str) -> None:
        if text.startswith(("+++", "---")) or text.startswith("@@"):
            self.setFormat(0, len(text), self.meta)
        elif text.startswith("+"):
            self.setFormat(0, len(text), self.add)
        elif text.startswith("-"):
            self.setFormat(0, len(text), self.rem)


# ---- worker thread bridge ---------------------------------------------------------

@dataclass
class PendingApproval:
    change: Change
    done: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    reason: str = ""


class Bridge(QObject):
    """Carries agent events and approval requests from the worker thread to the UI thread."""
    event = Signal(object)
    approval = Signal(object)
    status = Signal(object)
    models = Signal(object)
    stopped = Signal(str)   # the old hotseat is gone (message: "" or an error); start the new one
    mcp_changed = Signal()  # an MCP server connected, failed or stopped


def _local_files(mime) -> list[str]:
    return [u.toLocalFile() for u in mime.urls() if u.isLocalFile()] if mime.hasUrls() else []


class MessageBox(QPlainTextEdit):
    """The message field. Dropped or pasted files and images become attachments."""
    submitted = Signal()
    files_dropped = Signal(list)
    image_pasted = Signal(object)
    search_requested = Signal()
    focus_changed = Signal(bool)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history: list[str] = []   # this chat's sent messages, oldest first
        self._hist: int | None = None   # position while browsing with Up/Down
        self._draft = ""
        self._programmatic = False
        self.textChanged.connect(self._edited)

    def _edited(self) -> None:
        if not self._programmatic:
            self._hist = None  # typing leaves history browsing

    def set_text(self, text: str) -> None:
        """Replace the text without leaving history browsing; cursor at the end."""
        self._programmatic = True
        self.setPlainText(text)
        self.moveCursor(QTextCursor.End)
        self._programmatic = False

    def set_history(self, items: list[str]) -> None:
        """Another chat's messages: Up/Down and the search go through these now."""
        self.history = items
        self._hist = None

    def history_step(self, direction: int) -> None:
        """-1: an older message, +1: a newer one (past the newest: back to the draft)."""
        if self._hist is None:
            if direction > 0 or not self.history:
                return
            self._draft, self._hist = self.toPlainText(), len(self.history)
        i = self._hist + direction
        if i < 0:
            return
        if i >= len(self.history):
            self._hist = None
            self.set_text(self._draft)
            return
        self._hist = i
        self.set_text(self.history[i])

    def keyPressEvent(self, ev):
        key, mods = ev.key(), ev.modifiers()
        if key in (Qt.Key_Return, Qt.Key_Enter) and not mods & Qt.ShiftModifier:
            self.submitted.emit()  # Enter sends, Shift+Enter adds a line
            return
        if key == Qt.Key_R and mods & (Qt.ControlModifier | Qt.MetaModifier):  # macOS: ⌘R or ⌃R
            self.search_requested.emit()
            return
        plain = not mods & (Qt.ShiftModifier | Qt.ControlModifier | Qt.AltModifier)
        if key == Qt.Key_Up and plain and self.history and self._on_edge_line(top=True):
            self.history_step(-1)
            return
        if key == Qt.Key_Down and plain and self._hist is not None and self._on_edge_line(top=False):
            self.history_step(+1)
            return
        super().keyPressEvent(ev)

    def _on_edge_line(self, top: bool) -> bool:
        """The cursor is on the first (or last) line as shown: a long paragraph wraps onto several lines,
        and Up/Down move between those before they reach the history."""
        c = self.textCursor()
        block = c.block()
        doc = self.document()
        if block != (doc.firstBlock() if top else doc.lastBlock()):
            return False
        layout = block.layout()
        if layout is None or layout.lineCount() <= 1:
            return True
        line = layout.lineForTextPosition(c.positionInBlock())
        if not line.isValid():
            return True
        return line.lineNumber() == (0 if top else layout.lineCount() - 1)

    def focusInEvent(self, ev):
        super().focusInEvent(ev)
        self.focus_changed.emit(True)

    def focusOutEvent(self, ev):
        super().focusOutEvent(ev)
        self.focus_changed.emit(False)

    def canInsertFromMimeData(self, source) -> bool:
        return bool(_local_files(source)) or source.hasImage() or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source) -> None:  # used for both paste and drop
        files = _local_files(source)
        if files:
            self.files_dropped.emit(files)
        elif source.hasImage():
            self.image_pasted.emit(source.imageData())
        else:
            super().insertFromMimeData(source)



# ---- main window ----------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, base_url: str | None = None, workspace: str | None = None, *,
                 http: httpx.Client | None = None, settings: QSettings | None = None,
                 poll_ms: int = 3000, auto_start: bool = True, config_path: str | Path | None = None,
                 chat_store: ChatStore | None = None, mcp_path: str | Path | None = None,
                 skills_dir: str | Path | None = None):
        super().__init__()
        self._url_given = base_url is not None
        self.base_url = (base_url or default_url()).rstrip("/")
        self.config_path = config_path
        self.auto_start = auto_start
        self.http = http or httpx.Client(timeout=httpx.Timeout(10, read=None))
        self.settings = settings or client_settings()
        self.store = chat_store or ChatStore()
        self.mcp_path = Path(mcp_path) if mcp_path else self.store.folder.parent / "mcp.json"
        self.skills_dir = Path(skills_dir) if skills_dir else self.store.folder.parent / "skills"
        self.skills = SkillSet([])
        self.mcp = McpManager(on_change=lambda: self.bridge.mcp_changed.emit(), log_dir=self.mcp_path.parent / "logs")
        self.chat_id: str | None = None
        self.model_ctx: dict[str, int] = {}
        self.model_caps: dict[str, set[str]] = {}
        self.speech_models: dict[str, str] = {}      # Hotseat's speech models that can run -> their proofreader
        self.image_models: dict[str, dict] = {}   # Hotseat's image models: the message is a picture prompt
        self._picture_job: PictureJob | None = None
        self.attachments: list[Attachment] = []  # waiting to be sent with the next message
        self._pasted = 0
        self.bridge = Bridge()
        self.bridge.event.connect(self._on_event)
        self.bridge.approval.connect(self._on_approval)
        self.bridge.status.connect(self._on_status)
        self.bridge.models.connect(self._on_models)
        self.bridge.stopped.connect(self._on_stopped)
        self.bridge.mcp_changed.connect(self._on_mcp_changed)

        self.workspace: Workspace | None = None
        self.agent: Agent | None = None
        self.entries: list[Entry] = []
        self.worker: threading.Thread | None = None
        self.pending: PendingApproval | None = None
        self.hotseat_proc: subprocess.Popen | None = None
        self._auto_approve = False
        self._dirty = False
        self._step: Entry | None = None        # the model output line receiving tokens
        self._compact_entry: Entry | None = None
        self._route = ("", "")                 # (model, route) of the current turn
        self._models_loaded = False
        self._polling = False
        self._auto_started = False
        self._restarting = False

        self.setWindowTitle("Hotseat")
        self.resize(1400, 860)
        self.apply_appearance()
        QApplication.instance().styleHints().colorSchemeChanged.connect(self._system_scheme_changed)
        self._build_ui()

        self._render_timer = QTimer(self, interval=80, timeout=self._render_if_dirty)
        self._render_timer.start()
        self._clock = QTimer(self, interval=1000, timeout=self._tick)
        self._clock.start()
        self._anim = QTimer(self, interval=60, timeout=self._animate)
        self._anim.start()
        self._poll_timer = QTimer(self, interval=poll_ms, timeout=self._poll)
        self._poll_timer.start()
        QTimer.singleShot(0, self._poll)

        folder = workspace or self.settings.value("workspace", "")
        if folder and Path(folder).is_dir():
            self.set_workspace(folder)
            last = self.settings.value("last_chat", "")
            if last and client_setting(self.settings, "client/reopen_last_chat"):
                if any(c.id == last for c in self.store.list(str(self.workspace.root))):
                    self.open_chat(last)
        else:
            self._info("Open a folder to start. The model can read and change files only inside it.")
            self._start_mcp()
        self._update_buttons()

    # ---- layout --------------------------------------------------------------

    def _build_ui(self) -> None:
        self._iconized: list[tuple[object, str, bool]] = []  # (action or button, icon, on accent)
        self._build_actions()
        self._build_menus()
        tb = QToolBar("Main", self, movable=False)
        tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
        tb.setIconSize(QSize(20, 20))
        self.addToolBar(tb)
        tb.addAction(self.act_open)
        tb.addAction(self.act_new)
        tb.addSeparator()
        self.model_box = QComboBox(minimumContentsLength=22)
        self.model_box.addItem("auto")
        self.model_box.currentTextChanged.connect(self._model_changed)
        self.model_box.setToolTip("Model for your messages. auto lets Hotseat choose one for each chat.")
        tb.addWidget(self.model_box)
        self.auto_box = self.act_auto_apply  # the toggle in the toolbar and the Conversation menu
        tb.addAction(self.act_auto_apply)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.hotseat_icon = QLabel()
        self.hotseat_icon.setContentsMargins(6, 0, 6, 0)
        tb.addWidget(self.hotseat_icon)
        self.start_btn = QAction("Start harness", self, triggered=self.start_hotseat)
        self._iconize(self.start_btn, "play")
        self.start_btn.setVisible(False)
        tb.addAction(self.start_btn)
        tb.addSeparator()
        tb.addAction(self.act_options)
        tips = {
            self.act_open: "Open a folder to work in",
            self.act_new: "Start a new chat",
            self.act_attach: "Attach files or images to your next message (or drop / paste them into the chat)",
            self.act_auto_apply: ("Apply file changes without asking (on by default; off: review each one first).\n"
                                  "Commands, MCP servers set to ask, and changes the safety check flags always ask."),
            self.start_btn: "Start harness (it stops when this window closes)",
            self.act_options: "Options: harness settings, models and this client",
        }
        for act, tip in tips.items():
            key = act.shortcut().toString(QKeySequence.NativeText)
            act.setToolTip(f"{tip} ({key})" if key else tip)
        self.hotseat_label = QLabel("Hotseat: checking…")  # shown in the status bar
        self._hotseat_status("Hotseat: checking…")

        # files and chats
        self.fs_model = QFileSystemModel(self)
        self.fs_model.setReadOnly(True)
        self.tree = QTreeView(headerHidden=True)
        self.tree.setModel(self.fs_model)
        for col in (1, 2, 3):
            self.tree.hideColumn(col)
        self.tree.doubleClicked.connect(self._open_index)
        self.tree.setDragEnabled(True)  # drag files into the chat to attach them
        self.tree.setDragDropMode(QAbstractItemView.DragOnly)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.chat_list = QListWidget()
        self.chat_list.setItemDelegate(TwoLineDelegate(self.chat_list))
        self.chat_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.chat_list.itemClicked.connect(lambda item: self.open_chat(item.data(Qt.UserRole)))
        self.chat_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.chat_list.customContextMenuRequested.connect(self._chat_menu)
        self.left_tabs = QTabWidget(documentMode=True)
        self.left_tabs.addTab(self.tree, "Files")
        self.left_tabs.addTab(self.chat_list, "Chats")

        # chat
        self.transcript = Transcript()
        self.transcript.setOpenLinks(False)
        self.transcript.setAcceptDrops(True)
        self.transcript.viewport().setAcceptDrops(True)
        self.transcript.viewport().installEventFilter(self)
        self.transcript.anchorClicked.connect(self._link_clicked)
        self.transcript.setContextMenuPolicy(Qt.CustomContextMenu)
        self.transcript.customContextMenuRequested.connect(self._transcript_menu)
        self.transcript.setFrameShape(QFrame.NoFrame)
        self.transcript.document().setDocumentMargin(14)

        self.review = QFrame(objectName="review")
        rv = QVBoxLayout(self.review)
        self.review_warn = QLabel(objectName="reviewWarn", wordWrap=True)
        self.review_warn.hide()
        self.review_title = QLabel()
        self.review_title.setWordWrap(True)
        f = self.review_title.font()
        f.setBold(True)
        self.review_title.setFont(f)
        self.diff_view = QPlainTextEdit(readOnly=True)
        self.diff_view.setFont(mono_font(10))
        self.diff_view.setFrameShape(QFrame.NoFrame)
        self.diff_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._diff_hl = DiffHighlighter(self.diff_view.document())
        self.reason_edit = QLineEdit(placeholderText="Reason, if you reject (sent to the model)")
        self.allow_prefix_box = QCheckBox()
        self.allow_prefix_box.hide()
        self.apply_btn = QPushButton("Apply", clicked=lambda: self._resolve(True))
        self.reject_btn = QPushButton("Reject", clicked=lambda: self._resolve(False))
        self.apply_btn.setDefault(True)
        self.apply_btn.setProperty("primary", True)
        row = QHBoxLayout()
        row.addWidget(self.reason_edit, 1)
        row.addWidget(self.reject_btn)
        row.addWidget(self.apply_btn)
        rv.addWidget(self.review_title)
        rv.addWidget(self.review_warn)
        rv.addWidget(self.diff_view, 1)
        rv.addWidget(self.allow_prefix_box)
        rv.addLayout(row)
        self.review.hide()

        self.input = MessageBox(placeholderText="Ask about your files, or tell the model what to change")
        self.input.setObjectName("message")
        self.input.files_dropped.connect(self.add_attachments)
        self.input.image_pasted.connect(self.add_pasted_image)
        self.input.search_requested.connect(self.open_history_search)
        self.input.focus_changed.connect(self._composer_focus)
        self.input.setMaximumHeight(160)
        self.input.submitted.connect(self.send)

        # the composer: a rounded box holding the message and, inside it, Send (Stop while busy)
        self.composer = QFrame(objectName="composer")
        grid = QGridLayout(self.composer)
        grid.setContentsMargins(8, 6, 6, 6)
        grid.setSpacing(6)
        self.send_btn = QPushButton(objectName="send", clicked=self._send_or_stop)
        self.send_btn.setFixedSize(34, 34)
        self.send_btn.setIconSize(QSize(17, 17))
        grid.addWidget(self.input, 0, 0, 2, 1)
        grid.addWidget(self.send_btn, 1, 1, Qt.AlignBottom)
        # image models' options under the message: the negative prompt (for models whose guidance uses
        # one; kept per model) and the seed (empty: a random one; filled in with the one each picture used)
        self.image_row = QWidget()
        irow = QHBoxLayout(self.image_row)
        irow.setContentsMargins(0, 0, 0, 0)
        self.negative_row = QWidget()
        nl = QHBoxLayout(self.negative_row)
        nl.setContentsMargins(0, 0, 0, 0)
        nlabel = QLabel("Avoid:")
        nlabel.setEnabled(False)
        self.negative_edit = QLineEdit(objectName="negative")
        self.negative_edit.setToolTip("Negative prompt: what the picture should not show, e.g. blurry, text, "
                                      "watermark. Kept for this model. Empty: the model's default (Options › Models › Image models).")
        self.negative_edit.textEdited.connect(self._negative_edited)
        nl.addWidget(nlabel)
        nl.addWidget(self.negative_edit, 1)
        slabel = QLabel("Seed:")
        slabel.setEnabled(False)
        self.seed_edit = QLineEdit(objectName="seed", placeholderText="random")
        self.seed_edit.setValidator(QRegularExpressionValidator(QRegularExpression(r"\d{0,18}"), self.seed_edit))
        self.seed_edit.setClearButtonEnabled(True)
        self.seed_edit.setFixedWidth(self.seed_edit.fontMetrics().horizontalAdvance("0" * 12) + 36)
        self.seed_edit.setToolTip("The picture's seed: the same seed and settings make the same picture. Empty: a "
                                  "random one. Filled in with the seed each picture used; clear it (×) for new ones.")
        irow.addWidget(self.negative_row, 1)
        irow.addWidget(slabel)
        irow.addWidget(self.seed_edit)
        grid.addWidget(self.image_row, 2, 0, 1, 2)
        self.image_row.hide()

        # the composer's toolbar, above it: attach, compact, and the keys
        def tool(action):
            b = QToolButton(objectName="composerTool", autoRaise=True)
            b.setDefaultAction(action)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
            b.setIconSize(QSize(16, 16))
            return b
        self.attach_btn = tool(self.act_attach)
        self.compact_btn = tool(self.act_compact)
        keys = QLabel(f"Enter send · Shift+Enter new line · ↑ history · {SEARCH_KEY} search")
        keys.setEnabled(False)
        tools = QHBoxLayout()
        tools.setContentsMargins(2, 0, 2, 0)
        tools.setSpacing(2)
        self.skills_btn = QToolButton(objectName="composerTool", autoRaise=True, text="Skills")
        self.skills_btn.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.skills_btn.setIconSize(QSize(16, 16))
        self.skills_btn.setPopupMode(QToolButton.InstantPopup)
        self.skills_btn.setToolTip("Use a skill: inserts /skill-name at the start of your message")
        self._iconize(self.skills_btn, "wand")
        self.skills_menu = QMenu(self.skills_btn)
        self.skills_menu.aboutToShow.connect(self._fill_skills_menu)
        self.skills_btn.setMenu(self.skills_menu)
        tools.addWidget(self.attach_btn)
        tools.addWidget(self.compact_btn)
        tools.addWidget(self.skills_btn)
        tools.addStretch(1)
        tools.addWidget(keys)

        # reverse history search (Ctrl+R), shown above the composer while in use
        self.search_row = QFrame(objectName="searchRow")
        sr = QHBoxLayout(self.search_row)
        sr.setContentsMargins(8, 2, 8, 2)
        self.search_icon = QLabel()
        self.search_edit = QLineEdit(placeholderText="Search your earlier messages")
        self.search_edit.textEdited.connect(self._search_history)
        self.search_edit.installEventFilter(self)
        self.search_info = QLabel()
        self.search_info.setEnabled(False)
        hint = QLabel(f"{SEARCH_KEY} older · Enter use · Esc cancel")
        hint.setEnabled(False)
        for w, stretch in ((self.search_icon, 0), (self.search_edit, 1), (self.search_info, 0), (hint, 0)):
            sr.addWidget(w, stretch)
        self.search_row.hide()

        self.attach_strip = QWidget()
        self.attach_row = QHBoxLayout(self.attach_strip)
        self.attach_row.setContentsMargins(4, 4, 4, 0)
        self.attach_row.setSpacing(6)
        self.attach_strip.hide()
        composer_box = QVBoxLayout()
        composer_box.setContentsMargins(8, 6, 8, 8)
        composer_box.setSpacing(4)
        composer_box.addLayout(tools)
        composer_box.addWidget(self.search_row)
        composer_box.addWidget(self.attach_strip)
        composer_box.addWidget(self.composer)

        chat = QWidget()
        cv = QVBoxLayout(chat)
        cv.setContentsMargins(0, 0, 0, 0)
        chat_split = QSplitter(Qt.Vertical)
        chat_split.addWidget(self.transcript)
        chat_split.addWidget(self.review)
        chat_split.setStretchFactor(0, 3)
        chat_split.setStretchFactor(1, 2)
        cv.addWidget(chat_split, 1)
        cv.addLayout(composer_box)

        # editors
        self.tabs = QTabWidget(tabsClosable=True, documentMode=True, movable=True)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self.tabs.hide()                       # there only while a file is open
        self._tabs_width, self._tabs_shown_at, self._side_width = 500, 0, 260

        split = self.split = QSplitter(Qt.Horizontal)
        split.addWidget(self.left_tabs)
        split.addWidget(chat)
        split.addWidget(self.tabs)
        split.setSizes([260, 1140, 0])
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self.status = self.statusBar()
        self.context_meter = ContextMeter()
        self.context_label = self.context_meter.label
        self.mcp_label = QLabel()
        self.mcp_label.hide()
        self.status.addPermanentWidget(self.mcp_label)
        self.status.addPermanentWidget(self.hotseat_label)
        self.status.addPermanentWidget(self.context_meter)
        self.status.showMessage("Ready")

    # ---- actions and menus ----------------------------------------------------------

    def _hotseat_status(self, text: str) -> None:
        """Hotseat line in the status bar, and the coloured Hotseat icon in the toolbar."""
        self.hotseat_label.setText(text)
        low = text.lower()
        if "loaded" in low or "running" in low and "not running" not in low:
            color = "#2f9e44" if not theme.current().dark else "#3fb950"
        elif any(w in low for w in ("starting", "loading", "restarting", "checking")):
            color = "#f59f00"
        elif "stopped" in low:
            color = "#e03131"
        else:
            color = theme.current().muted
        self.hotseat_icon.setPixmap(icon("cpu", color).pixmap(20, 20))
        self.hotseat_icon.setToolTip(text)

    def _iconize(self, obj, name: str, on_accent: bool = False) -> None:
        self._iconized.append((obj, name, on_accent))
        obj.setIcon(icon(name, theme.current().accent_text if on_accent else None))

    def _refresh_icons(self) -> None:
        for obj, name, on_accent in self._iconized:
            obj.setIcon(icon(name, theme.current().accent_text if on_accent else None))
        if hasattr(self, "hotseat_label"):
            self._hotseat_status(self.hotseat_label.text())

    def _action(self, text: str, slot, shortcut=None, icon_name: str | None = None, checkable=False) -> QAction:
        act = QAction(text, self, checkable=checkable)
        if slot is not None:
            act.triggered.connect(slot)
        if shortcut is not None:
            act.setShortcut(QKeySequence(shortcut))
        if icon_name:
            self._iconize(act, icon_name)
        self.addAction(act)  # shortcuts work while the menu bar is hidden too
        return act

    def _build_actions(self) -> None:
        A = self._action
        # File
        self.act_open = A("Open folder…", self.choose_workspace, QKeySequence.Open, "folder-open")
        self.act_open_file = A("Open file…", self.choose_file, "Ctrl+Shift+O", "file")
        self.act_save = A("Save", self.save_current, QKeySequence.Save, "save")
        self.act_close_tab = A("Close file", self.close_current_tab, "Ctrl+W", "x")
        self.act_options = A("Options…", self.open_options, "Ctrl+,", "settings")
        self.act_exit = A("Exit", self.close, "Ctrl+Q", "exit")
        # Edit (acts on whichever text field has the focus)
        self.act_undo = A("Undo", lambda: self._edit("undo"), None, "undo")
        self.act_redo = A("Redo", lambda: self._edit("redo"), None, "redo")
        self.act_cut = A("Cut", lambda: self._edit("cut"), None, "scissors")
        self.act_copy = A("Copy", lambda: self._edit("copy"), None, "copy")
        self.act_paste = A("Paste", lambda: self._edit("paste"), None, "clipboard")
        self.act_select_all = A("Select all", lambda: self._edit("selectAll"))
        for act, key in ((self.act_undo, QKeySequence.Undo), (self.act_redo, QKeySequence.Redo),
                         (self.act_cut, QKeySequence.Cut), (self.act_copy, QKeySequence.Copy),
                         (self.act_paste, QKeySequence.Paste), (self.act_select_all, QKeySequence.SelectAll)):
            act.setShortcut(key)
            act.setShortcutContext(Qt.WidgetShortcut)  # shown in the menu; the text fields handle the keys
        # View
        # toggles show a tick, so no icon (it would take the tick's place)
        self.act_sidebar = A("Sidebar", lambda on: self.left_tabs.setVisible(on), "Ctrl+B", None, True)
        self.act_filepane = A("File pane", lambda _on: self._update_file_pane(), "Ctrl+Alt+B", None, True)
        self.act_show_files = A("Files", lambda: self._show_side(0), "Ctrl+Shift+E")
        self.act_show_chats = A("Chats", lambda: self._show_side(1), "Ctrl+Shift+H")
        # Conversation
        self.act_new = A("New chat", self.new_chat, QKeySequence.New, "message-plus")
        self.act_attach = A("Attach files…", self.choose_attachments, "Ctrl+Shift+A", "paperclip")
        self.act_send = A("Send", self.send, "Ctrl+Return", "send")
        self.act_stop = A("Stop", self.stop, "Esc", "stop")
        self.act_compact = A("Compact", self.compact_now, "Ctrl+Shift+K", "compact")
        self.act_auto_apply = A("Apply file changes without asking", None, None, "check-check", True)
        self.act_auto_apply.toggled.connect(self._set_auto_approve)
        # On unless turned off (remembered): ordinary edits apply as they come; flagged ones still ask.
        self.act_auto_apply.setChecked(str(self.settings.value("review/auto_apply", True)).lower() != "false")
        self.act_rename = A("Rename…", lambda: self.rename_chat(self.chat_id), "F2", "pencil")
        self.act_export = A("Export as Markdown…", lambda: self.export_chat(self.chat_id), "Ctrl+E", "export")
        self.act_copy_answer = A("Copy last answer", self.copy_last_answer, "Ctrl+Shift+C", "copy")
        self.act_delete_chat = A("Delete chat…", lambda: self.delete_chat(self.chat_id), None, "trash")
        # Hotseat
        self.act_start = A("Start harness", self.start_hotseat, None, "play")
        self.act_restart = A("Restart harness", self.restart_hotseat, None, "restart")
        self.act_stop_hotseat = A("Stop harness", self.stop_hotseat, None, "power")
        self.act_open_logs = A("Open log folder", self.open_log_folder, None, "log")
        self.act_open_config = A("Open settings folder", self.open_config_folder, None, "folder")
        # Help
        self.act_guide = A("User guide", self.open_guide, QKeySequence.HelpContents, "book")
        self.act_about = A("About", self.show_about, None, "info")
        self.act_sidebar.setChecked(True)
        self.act_filepane.setChecked(True)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        f = mb.addMenu("&File")
        f.addAction(self.act_open)
        self.recent_menu = f.addMenu("Recent folders")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        f.addAction(self.act_open_file)
        f.addSeparator()
        f.addAction(self.act_save)
        f.addAction(self.act_close_tab)
        f.addSeparator()
        f.addAction(self.act_options)
        f.addSeparator()
        f.addAction(self.act_exit)

        e = mb.addMenu("&Edit")
        for act in (self.act_undo, self.act_redo, None, self.act_cut, self.act_copy, self.act_paste, None,
                    self.act_select_all):
            e.addSeparator() if act is None else e.addAction(act)

        v = mb.addMenu("&View")
        v.addAction(self.act_sidebar)
        v.addAction(self.act_filepane)
        v.addSeparator()
        v.addAction(self.act_show_files)
        v.addAction(self.act_show_chats)
        v.addSeparator()
        self.appearance_menu = v.addMenu("Appearance")
        self.appearance_group = QActionGroup(self)
        for label, key in (("Follow the system", "system"), ("Light", "light"), ("Dark", "dark")):
            act = self.appearance_menu.addAction(label, lambda k=key: self._set_client("client/appearance", k))
            act.setCheckable(True)
            act.setData(key)
            self.appearance_group.addAction(act)
        self.code_menu = v.addMenu("Code colours")
        self.code_group = QActionGroup(self)
        for name in theme.CODE_THEMES:
            act = self.code_menu.addAction("Auto (GitHub)" if name == "auto" else name,
                                           lambda n=name: self._set_client("client/code_theme", n))
            act.setCheckable(True)
            act.setData(name)
            self.code_group.addAction(act)
        self._sync_view_menus()

        c = mb.addMenu("&Conversation")
        c.addAction(self.act_new)
        c.addSeparator()
        c.addAction(self.act_attach)
        c.addAction(self.act_send)
        c.addAction(self.act_stop)
        c.addAction(self.act_compact)
        c.addSeparator()
        self.model_menu = c.addMenu("Model")
        self.model_group = QActionGroup(self)
        c.addAction(self.act_auto_apply)
        c.addSeparator()
        c.addAction(self.act_rename)
        c.addAction(self.act_export)
        c.addAction(self.act_copy_answer)
        c.addSeparator()
        c.addAction(self.act_delete_chat)

        h = mb.addMenu("&Harness")
        for act in (self.act_start, self.act_restart, self.act_stop_hotseat, None, self.act_open_logs,
                    self.act_open_config, None, self.act_options):
            h.addSeparator() if act is None else h.addAction(act)

        hp = mb.addMenu("&Help")
        hp.addAction(self.act_guide)
        hp.addAction(self.act_about)

    def _rebuild_model_menu(self) -> None:
        if not hasattr(self, "model_menu"):
            return
        self.model_menu.clear()
        for act in self.model_group.actions():
            self.model_group.removeAction(act)
        current = self.model_box.currentText()
        for i in range(self.model_box.count()):
            name = self.model_box.itemText(i)
            act = self.model_menu.addAction(name, lambda n=name: self.model_box.setCurrentText(n))
            act.setCheckable(True)
            act.setChecked(name == current)
            self.model_group.addAction(act)
            if name == "auto" and self.model_box.count() > 1:
                self.model_menu.addSeparator()
            nxt = self.model_box.itemText(i + 1) if i + 1 < self.model_box.count() else ""
            if nxt in self.image_models and name not in self.image_models:
                self.model_menu.addSeparator()     # image models last, apart

    def _sync_view_menus(self) -> None:
        if not hasattr(self, "appearance_group"):
            return
        for group, key in ((self.appearance_group, "client/appearance"), (self.code_group, "client/code_theme")):
            value = client_setting(self.settings, key)
            for act in group.actions():
                act.setChecked(act.data() == value)

    def _set_client(self, key: str, value) -> None:
        self.settings.setValue(key, value)
        self.apply_appearance()

    def _show_side(self, index: int) -> None:
        self.act_sidebar.setChecked(True)
        self.left_tabs.show()
        self.left_tabs.setCurrentIndex(index)

    def _edit(self, op: str) -> None:
        w = QApplication.focusWidget()
        fn = getattr(w, op, None)
        if callable(fn):
            fn()

    def _recent_folders(self) -> list[str]:
        v = self.settings.value("recent_folders", [])
        v = [v] if isinstance(v, str) else list(v or [])
        return [f for f in v if f]

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        folders = [f for f in self._recent_folders() if Path(f).is_dir()]
        for f in folders:
            self.recent_menu.addAction(icon("folder"), f, lambda f=f: self.set_workspace(f))
        if not folders:
            self.recent_menu.addAction("(none yet)").setEnabled(False)
        else:
            self.recent_menu.addSeparator()
            self.recent_menu.addAction("Clear list", lambda: self.settings.setValue("recent_folders", []))

    def _link_clicked(self, url: QUrl) -> None:
        """▸/▾ toggles open and close an entry's section; other links open in the browser."""
        if url.scheme() == "toggle":
            try:
                index, section = url.path().split(":", 1)
                e = self.entries[int(index)]
            except (ValueError, IndexError):
                return
            e.expanded.remove(section) if section in e.expanded else e.expanded.append(section)
            self._keep_scroll = True  # stay where the user clicked
            self._dirty = True
        elif url.scheme() == SAVE_PICTURE:
            from urllib.parse import unquote
            self.save_picture(Path(unquote(url.toString(QUrl.FullyEncoded).split(":", 1)[1])))
        elif url.scheme() in ("http", "https", "mailto", "file"):   # file: a picture an image model made
            QDesktopServices.openUrl(url)

    def _transcript_menu(self, pos) -> None:
        menu = self.transcript.createStandardContextMenu(pos)
        menu.addSeparator()
        for act in (self.act_copy_answer, self.act_export, self.act_compact, None, self.act_new):
            menu.addSeparator() if act is None else menu.addAction(act)
        menu.exec(self.transcript.viewport().mapToGlobal(pos))

    # ---- skills ------------------------------------------------------------------------

    def _disabled_skills(self) -> set[str]:
        v = self.settings.value("skills/disabled", [])
        return set([v] if isinstance(v, str) else (v or []))

    def _load_skills(self) -> None:
        root = self.workspace.root if self.workspace else None
        self.skills = SkillSet(discover(self.skills_dir, root), self._disabled_skills())
        if self.agent is not None:
            self.agent.skills = self.skills

    def _fill_skills_menu(self) -> None:
        self.skills_menu.clear()
        for skill in self.skills.enabled:
            act = self.skills_menu.addAction(f"/{skill.name}", lambda n=skill.name: self._insert_skill(n))
            act.setToolTip(skill.description)
        if not self.skills.enabled:
            self.skills_menu.addAction("(no skills yet)").setEnabled(False)
        self.skills_menu.setToolTipsVisible(True)
        self.skills_menu.addSeparator()
        self.skills_menu.addAction(icon("settings"), "Manage skills…", self._manage_skills)

    def _insert_skill(self, name: str) -> None:
        text = self.input.toPlainText()
        text = re.sub(r"^/[a-z0-9-]+\s*", "", text)
        self.input.set_text(f"/{name} {text}")
        self.input.setFocus()

    def _manage_skills(self) -> None:
        self._options_page = "Tools › Skills"
        self.open_options()

    # ---- MCP servers -------------------------------------------------------------------

    def _start_mcp(self) -> None:
        self.mcp.start(load_servers(self.mcp_path), str(self.workspace.root) if self.workspace else "")

    def _on_mcp_changed(self) -> None:
        text, tip, failed = self.mcp.status_text()
        self.mcp_label.setText(text)
        self.mcp_label.setToolTip(tip + "\n\nConfigure servers in Options › Tools › MCP servers." if text else "")
        self.mcp_label.setStyleSheet("color: #f59f00;" if failed else "")
        self.mcp_label.setVisible(bool(text))

    # ---- composer: send/stop, history and its search ------------------------------------

    HISTORY_SIZE = 200

    def _send_or_stop(self) -> None:
        self.stop() if self.busy else self.send()

    def _style_send_button(self, busy: bool) -> None:
        self.send_btn.setProperty("mode", "stop" if busy else "send")
        self.send_btn.setIcon(icon("stop" if busy else "send", theme.current().accent_text))
        self.send_btn.setToolTip("Stop the reply (Esc)" if busy else "Send (Enter)")
        self.send_btn.style().unpolish(self.send_btn)
        self.send_btn.style().polish(self.send_btn)

    def _composer_focus(self, focused: bool) -> None:
        self.composer.setProperty("focused", focused)
        self.composer.style().unpolish(self.composer)
        self.composer.style().polish(self.composer)

    def _chat_history(self) -> list[str]:
        """The messages typed in this chat (saved with it), oldest first; repeats in a row once."""
        out: list[str] = []
        for e in self.entries:
            if e.kind == "user" and e.text and (not out or out[-1] != e.text):
                out.append(e.text)
        return out[-self.HISTORY_SIZE:]

    def _load_chat_history(self) -> None:
        """Each chat has its own message history: Up/Down and Ctrl+R go through the open chat's."""
        self.input.set_history(self._chat_history())

    def _remember(self, text: str) -> None:
        h = self.input.history
        if text and (not h or h[-1] != text):
            h.append(text)
            del h[:-self.HISTORY_SIZE]

    def open_history_search(self) -> None:
        if not self.input.history:
            self.status.showMessage("No earlier messages in this chat yet", 4000)
            return
        self._search_original = self.input.toPlainText()
        self._search_matches: list[int] = []
        self._search_pos = 0
        self.search_icon.setPixmap(icon("search", theme.current().muted).pixmap(16, 16))
        self.search_edit.clear()
        self.search_info.setText("")
        self.search_row.show()
        self.search_edit.setFocus()

    def _search_history(self, query: str = None) -> None:
        q = (self.search_edit.text() if query is None else query).lower()
        h = self.input.history
        self._search_matches = [i for i in range(len(h) - 1, -1, -1) if q in h[i].lower()] if q else []
        self._search_pos = 0
        self._show_match()

    def _show_match(self) -> None:
        if not self._search_matches:
            self.search_info.setText("no match" if self.search_edit.text() else "")
            self.input.set_text(self._search_original)
            return
        self.input.set_text(self.input.history[self._search_matches[self._search_pos]])
        self.search_info.setText(f"{self._search_pos + 1} of {len(self._search_matches)}")

    def _search_step(self, direction: int) -> None:
        if self._search_matches:
            self._search_pos = min(max(self._search_pos + direction, 0), len(self._search_matches) - 1)
            self._show_match()

    def _close_search(self, accept: bool) -> None:
        if not accept:
            self.input.set_text(self._search_original)
        self.search_row.hide()
        self.input.setFocus()

    # ---- attachments -----------------------------------------------------------------

    MAX_ATTACHMENTS = 10

    def choose_attachments(self) -> None:
        start = str(self.workspace.root) if self.workspace else str(Path.home())
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach files", start)
        if paths:
            self.add_attachments(paths)

    def add_attachments(self, paths: list[str]) -> None:
        if self.busy or not self.agent:
            return
        problems = []
        for path in paths:
            if len(self.attachments) >= self.MAX_ATTACHMENTS:
                problems.append(f"at most {self.MAX_ATTACHMENTS} attachments per message")
                break
            try:
                if Path(path).suffix.lower() in MEDIA_SUFFIXES:
                    self.status.showMessage(f"Preparing {Path(path).name}…")
                    QApplication.processEvents()
                self.attachments.append(attach_file(path, self.workspace, media_limits(self.settings)))
            except (AttachError, OSError) as e:
                problems.append(str(e))
        if problems:
            self.status.showMessage("Not attached: " + "; ".join(problems), 10000)
        self._render_attachments()
        self.input.setFocus()

    def add_pasted_image(self, image) -> None:
        if self.busy or not self.agent:
            return
        if hasattr(image, "toImage"):  # a QPixmap
            image = image.toImage()
        self._pasted += 1
        try:
            self.attachments.append(attach_image(image, f"pasted-image-{self._pasted}.png"))
        except AttachError as e:
            self.status.showMessage(f"Not attached: {e}", 8000)
        self._render_attachments()

    def remove_attachment(self, index: int) -> None:
        if 0 <= index < len(self.attachments):
            del self.attachments[index]
            self._render_attachments()

    def _render_attachments(self) -> None:
        while self.attach_row.count():
            item = self.attach_row.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for i, a in enumerate(self.attachments):
            chip = QFrame(objectName="chip")
            row = QHBoxLayout(chip)
            row.setContentsMargins(6, 3, 3, 3)
            row.setSpacing(6)
            pic = QLabel()
            if a.kind in ("image", "video") and a.thumb:
                img = QImage.fromData(base64.b64decode(a.thumb))
                pic.setPixmap(QPixmap.fromImage(img).scaled(28, 28, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            else:
                pic.setPixmap(icon({"audio": "music", "video": "video"}.get(a.kind, "file")).pixmap(18, 18))
            from .media import clock
            extra = f"  ·  {clock(a.duration)}" if a.kind in ("audio", "video") else f"  ·  {human_size(a.size)}"
            name = QLabel(f"{a.rel or a.name}{extra}")
            name.setToolTip(f"{a.rel or a.name}: {a.note}" if a.note else (a.rel or a.name))
            close = QToolButton(autoRaise=True)
            close.setIcon(icon("x"))
            close.setToolTip("Remove this attachment")
            close.clicked.connect(lambda _=False, i=i: self.remove_attachment(i))
            for w in (pic, name, close):
                row.addWidget(w)
            self.attach_row.addWidget(chip)
        self.attach_row.addStretch(1)
        self.attach_strip.setVisible(bool(self.attachments))

    def eventFilter(self, obj, ev):
        """The chat view takes dropped files and images too; the history search has its own keys."""
        if obj is getattr(self, "search_edit", None) and ev.type() == QEvent.KeyPress:
            key, mods = ev.key(), ev.modifiers()
            if key == Qt.Key_R and mods & (Qt.ControlModifier | Qt.MetaModifier) or key == Qt.Key_Up:
                self._search_step(+1)  # older
                return True
            if key == Qt.Key_Down:
                self._search_step(-1)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                self._close_search(True)
                return True
            if key == Qt.Key_Escape:
                self._close_search(False)
                return True
        if obj is self.transcript.viewport() and ev.type() in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop):
            mime = ev.mimeData()
            if _local_files(mime) or mime.hasImage():
                if ev.type() == QEvent.Drop:
                    files = _local_files(mime)
                    if files:
                        self.add_attachments(files)
                    else:
                        self.add_pasted_image(mime.imageData())
                ev.acceptProposedAction()
                return True
        return super().eventFilter(obj, ev)

    # ---- conversation actions -------------------------------------------------------

    def rename_chat(self, chat_id: str | None) -> None:
        if not chat_id:
            return
        try:
            old = self.store.load(chat_id).get("title", "")
        except (OSError, ValueError):
            return
        title, ok = QInputDialog.getText(self, "Rename chat", "Name:", text=old)
        title = title.strip()
        if ok and title and title != old:
            self.store.rename(chat_id, title)
            if chat_id == self.chat_id:
                self._title = title
            self._refresh_chats()

    def export_chat(self, chat_id: str | None) -> None:
        if chat_id and chat_id != self.chat_id:
            try:
                data = self.store.load(chat_id)
            except (OSError, ValueError):
                return
            title, entries = data.get("title", "chat"), [Entry.from_dict(e) for e in data.get("entries", [])]
        else:
            title, entries = getattr(self, "_title", "") or "chat", self.entries
        name = "".join(c if c.isalnum() or c in " -_" else "" for c in title).strip()[:60] or "chat"
        start = str((self.workspace.root if self.workspace else Path.home()) / f"{name}.md")
        path, _ = QFileDialog.getSaveFileName(self, "Export chat", start, "Markdown (*.md)")
        if path:
            Path(path).write_text(chat_markdown(entries, title), encoding="utf-8")
            self.status.showMessage(f"Exported to {path}", 6000)

    def copy_last_answer(self) -> None:
        answer = next((e.text for e in reversed(self.entries) if e.kind == "assistant" and e.text), "")
        if answer:
            QApplication.clipboard().setText(answer)
            self.status.showMessage("Copied the last answer", 4000)

    def choose_file(self) -> None:
        if not self.workspace:
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open file", str(self.workspace.root))
        if not path:
            return
        try:
            self.workspace.resolve(path)
        except WorkspaceError:
            QMessageBox.information(self, "Open file", "Only files inside the open folder can be opened here.")
            return
        self.open_file(Path(path))

    def close_current_tab(self) -> None:
        if self.tabs.count():
            self._close_tab(self.tabs.currentIndex())

    # ---- hotseat actions -----------------------------------------------------------

    def stop_hotseat(self) -> None:
        if self.busy:
            return
        self._auto_started = True  # don't start it again on the next poll
        try:
            self.http.post(self.base_url + "/hotseat/shutdown", timeout=5)
            self.status.showMessage("Stopping Hotseat…", 5000)
        except httpx.HTTPError as e:
            self.status.showMessage(f"Couldn't stop Hotseat: {e}", 8000)

    def open_log_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._serve_log.parent)))

    def open_config_folder(self) -> None:
        from ..config import default_config_path
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.config_path or default_config_path()).resolve().parent)))

    def open_guide(self) -> None:
        from ..config import PROJECT_ROOT
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(PROJECT_ROOT / "README.md")))

    def show_about(self) -> None:
        import PySide6
        try:
            from importlib.metadata import version
            ver = version("hotseat")
        except Exception:
            ver = "development"
        QMessageBox.about(self, "About Hotseat", (
            f"<h3>Hotseat {ver}</h3>"
            "<p>A desktop client for Hotseat, the local model router: chat with local models about the files in a folder.</p>"
            f"<p>Hotseat: {self.base_url}<br>Qt {PySide6.QtCore.qVersion()} · PySide6 {PySide6.__version__}</p>"
            "<p>Icons: <a href='https://lucide.dev'>Lucide</a> (ISC License). "
            "Syntax colours: <a href='https://pygments.org'>Pygments</a>.</p>"))

    # ---- workspace -------------------------------------------------------------

    def choose_workspace(self) -> None:
        start = str(self.workspace.root) if self.workspace else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Open folder", start)
        if folder:
            self.set_workspace(folder)

    def set_workspace(self, folder: str) -> None:
        if self.busy:
            return
        try:
            ws = Workspace(folder)
        except WorkspaceError as e:
            QMessageBox.warning(self, "Open folder", str(e))
            return
        self.workspace = ws
        self.settings.setValue("workspace", str(ws.root))
        recent = [str(ws.root)] + [f for f in self._recent_folders() if f != str(ws.root)]
        self.settings.setValue("recent_folders", recent[:8])
        idx = self.fs_model.setRootPath(str(ws.root))
        self.tree.setRootIndex(idx)
        self.workspace = ws
        self._load_skills()
        model = self.model_box.currentText()
        self.agent = Agent(self.base_url, ws, self._approve, model="auto" if model in self.image_models else model,
                           http=self.http,
                           mcp=self.mcp, skills=self.skills)
        self._configure_agent()
        self._start_mcp()  # servers may use ${workspace}, and run in the open folder
        self.setWindowTitle(f"{ws.root.name} — Hotseat")
        self.chat_id = None
        self.entries = []
        self._load_chat_history()
        self._info(f"Workspace: `{ws.root}`")
        self._refresh_chats()
        self._update_context()
        self._update_buttons()

    # ---- appearance --------------------------------------------------------------------

    def apply_appearance(self) -> None:
        """The light/dark theme and the code colours, from the client settings."""
        theme.apply(client_setting(self.settings, "client/appearance"))
        viewers.CODE_THEME = client_setting(self.settings, "client/code_theme")
        if hasattr(self, "_iconized"):
            self._refresh_icons()
            self._update_context()
            self._sync_view_menus()
        if hasattr(self, "tabs"):
            for i in range(self.tabs.count()):
                self.tabs.widget(i).apply_theme(viewers.CODE_THEME)
            self._diff_hl.rehighlight()
            self._shade_diff()
            self._dirty = True

    def _system_scheme_changed(self, *_):
        if client_setting(self.settings, "client/appearance") == "system":
            self.apply_appearance()

    def _set_auto_approve(self, on: bool) -> None:
        self._auto_approve = on
        self.settings.setValue("review/auto_apply", on)

    def _configure_agent(self) -> None:
        if not self.agent:
            return
        self.agent.commands = command_settings(self.settings)
        self.agent.disabled_tools = disabled_tools(self.settings)
        self.agent.web = web_settings(self.settings)
        self.agent.max_tokens = client_setting(self.settings, "client/max_tokens")
        self.agent.compact_threshold = client_setting(self.settings, "client/compact_percent") / 100
        self.agent.model_ctx = self.model_ctx
        self.agent.model_caps = self.model_caps
        self.agent.media = media_limits(self.settings)
        self.agent.speech_models = self.speech_models
        self.agent.check_answers = str(self.settings.value("tools/check_answers", True)).lower() not in ("false", "0")

    def new_chat(self) -> None:
        if self.busy or not self.agent:
            return
        self.agent.reset()
        self.chat_id = None
        self.entries = []
        self._load_chat_history()
        self._info(f"New chat. Workspace: `{self.workspace.root}`")
        self._refresh_chats()
        self._update_context()
        self._update_buttons()

    # ---- saved chats ------------------------------------------------------------

    def _save_chat(self) -> None:
        if not self.agent or not self.workspace or not any(e.kind == "user" for e in self.entries):
            return
        if not self.chat_id:
            self.chat_id = new_chat_id()
            first = next(e for e in self.entries if e.kind == "user")
            self._title = title_for(first.text or "Attached: " + ", ".join(a["name"] for a in first.attachments))
        try:
            self.store.save({
                "id": self.chat_id, "title": getattr(self, "_title", "") or "(untitled)",
                "workspace": str(self.workspace.root), "model": self.model_box.currentText(),
                "last_model": self.agent.last_model, "messages": self.agent.messages,
                "entries": [e.to_dict() for e in self.entries],
            })
        except OSError as e:
            self.status.showMessage(f"Couldn't save the chat: {e}", 8000)
            return
        self.settings.setValue("last_chat", self.chat_id)
        self._refresh_chats()
        self._update_buttons()

    def _refresh_chats(self) -> None:
        self.chat_list.clear()
        if not self.workspace:
            return
        for c in self.store.list(str(self.workspace.root)):
            when = time.strftime("%Y-%m-%d %H:%M", time.localtime(c.updated))
            item = QListWidgetItem(f"{c.title}\n{when}")  # plain text: used for tests and accessibility
            item.setData(Qt.UserRole, c.id)
            item.setData(TwoLineDelegate.TITLE, c.title)
            item.setData(TwoLineDelegate.DETAIL, when)
            item.setData(TwoLineDelegate.BOLD, c.id == self.chat_id)
            item.setToolTip(c.title)
            self.chat_list.addItem(item)

    def open_chat(self, chat_id: str) -> None:
        if self.busy or not chat_id or chat_id == self.chat_id and self.entries:
            return
        try:
            data = self.store.load(chat_id)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Open chat", f"Can't read that chat: {e}")
            return
        ws = data.get("workspace", "")
        if not self.workspace or Path(ws).resolve() != self.workspace.root:
            if not Path(ws).is_dir():
                QMessageBox.warning(self, "Open chat", f"Its folder no longer exists: {ws}")
                return
            self.set_workspace(ws)
        self.agent.reset()
        self.agent.messages = data.get("messages", [])
        self.agent.last_model = data.get("last_model")
        if data.get("model"):
            self.model_box.setCurrentText(data["model"])
        self.entries = [Entry.from_dict(e) for e in data.get("entries", [])]
        self._load_chat_history()
        self.chat_id, self._title = chat_id, data.get("title", "")
        self.settings.setValue("last_chat", chat_id)
        self._dirty = True
        self._refresh_chats()
        self._update_context()
        self._update_buttons()

    def _chat_menu(self, pos) -> None:
        item = self.chat_list.itemAt(pos)
        if not item:
            return
        self.chat_context_menu(item.data(Qt.UserRole)).exec(self.chat_list.viewport().mapToGlobal(pos))

    def chat_context_menu(self, chat_id: str) -> QMenu:
        menu = QMenu(self)
        menu.addAction(icon("message-plus"), "Open", lambda: self.open_chat(chat_id)).setEnabled(not self.busy)
        menu.addAction(icon("pencil"), "Rename…", lambda: self.rename_chat(chat_id))
        menu.addAction(icon("export"), "Export as Markdown…", lambda: self.export_chat(chat_id))
        menu.addSeparator()
        menu.addAction(icon("trash"), "Delete…", lambda: self.delete_chat(chat_id)).setEnabled(
            not (self.busy and chat_id == self.chat_id))
        return menu

    def delete_chat(self, chat_id: str) -> None:
        if QMessageBox.question(self, "Delete chat", "Delete this chat? This can't be undone.") != QMessageBox.Yes:
            return
        self.store.delete(chat_id)
        if chat_id == self.chat_id:
            self.chat_id = None
            self.new_chat()
        self._refresh_chats()

    # ---- sending ---------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def send(self) -> None:
        text = self.input.toPlainText().strip()
        atts = list(self.attachments)
        if not (text or atts) or self.busy or not self.agent:
            return
        if self.model_box.currentText() in self.image_models:
            self._send_picture(text, atts)
            return
        expanded, skill = self.skills.expand_slash(text) if text.startswith("/") else (text, None)
        content = build_content(expanded, atts)
        self._remember(text)
        self.input.clear()
        self.attachments.clear()
        self._render_attachments()
        self.entries.append(Entry("user", text, started=time.time(), attachments=[a.meta() for a in atts],
                                  note=f"skill: {skill}" if skill else ""))
        self._route = ("", "")
        self._dirty = True
        self._save_chat()
        self._run(functools.partial(self.agent.send, content=content), text)

    def _send_picture(self, text: str, atts: list) -> None:
        """The message is the prompt for the selected image model; the picture becomes the answer.
        Not part of the conversation the language models see."""
        model = self.model_box.currentText()
        if atts:
            self.status.showMessage(f"{model} makes pictures from a prompt only; remove the attachments first.", 8000)
            return
        if not text:
            return
        info = self.image_models.get(model, {})
        negative = self.negative_edit.text().strip() if info.get("negative_prompt") else ""
        seed_text = self.seed_edit.text().strip()
        if seed_text and not seed_text.isdigit():
            self.status.showMessage("The seed is a whole number (or empty for a random one).", 8000)
            return
        seed = int(seed_text) if seed_text else None
        self._remember(text)
        self.input.clear()
        note = " · ".join(x for x in (f"avoid: {negative}" if negative else "",
                                      f"seed {seed}" if seed is not None else "") if x)
        self.entries.append(Entry("user", text, started=time.time(), note=note))
        self._step = Entry.working("assistant", model=model, route="image",
                                   note=f"making a {info.get('size', '')} picture".replace("a  ", "a "))
        self.entries.append(self._step)
        self._dirty = True
        self._save_chat()
        self._picture_job = PictureJob(self.base_url, model, text, negative or None, seed)
        self._run(self._picture_job.run)

    def compact_now(self) -> None:
        if self.busy or not self.agent:
            return
        if len(self.agent.messages) < 4:
            self.status.showMessage("Nothing to compact yet.", 5000)
            return
        self._run(self.agent.compact)

    def _run(self, fn, *args) -> None:
        self.worker = threading.Thread(target=fn, args=(*args, self.bridge.event.emit), daemon=True)
        self.worker.start()
        self._update_buttons()

    def stop(self) -> None:
        if self._picture_job is not None and self.busy:
            self.status.showMessage("Stopping…")
            self._picture_job.cancel()
            return
        if self.agent and self.busy:
            self.status.showMessage("Stopping…")
            self.agent.cancel()
            if self.pending:
                self._resolve(False, reason="")

    def _approve(self, change) -> tuple[bool, str]:  # worker thread
        if self._auto_approve and not must_review(change):
            return True, ""
        pending = PendingApproval(change)
        self.bridge.approval.emit(pending)
        pending.done.wait()
        return pending.approved, pending.reason

    # ---- events (UI thread) -----------------------------------------------------

    def _on_event(self, ev: Event) -> None:
        now = time.time()
        if isinstance(ev, RequestStarted):
            self._end_step()
            model, route = self._route
            self._step = Entry.working("assistant", model=model or self.model_box.currentText(), route=route)
            self.entries.append(self._step)
        elif isinstance(ev, Routed):
            # A chat continues on its model (sent by name): the route would just say "explicit".
            route = "" if ev.route.startswith("explicit") and self.model_box.currentText() == "auto" else ev.route
            if self._step:
                self._step.model, self._step.route = ev.model, route if not self._route[0] else ""
                if ev.reason:
                    self._step.details["reason"] = ev.reason
            self._route = (ev.model, route)
        elif isinstance(ev, (TextDelta, ReasoningDelta, ToolCallDelta)):
            step = self._step or self._new_step()
            step.count_token()
            if isinstance(ev, TextDelta):
                step.text += ev.text
            elif isinstance(ev, ReasoningDelta):
                step.reasoning += ev.text
            else:
                step.writing = f"{ev.name} → {ev.target}" if ev.target else ev.name
        elif isinstance(ev, PictureMade):
            if self._step:
                self._step.note = ""
                self._step.text = f"Seed `{ev.seed}`, made on `{ev.runner}` in {ev.seconds:.1f} s."
                if ev.negative_prompt and not self._step_had_own_negative():
                    self._step.text += f" Avoided (the model's default): {ev.negative_prompt}."
                if ev.full_prompt:
                    self._step.text += f" Full prompt (with the model's own text): {ev.full_prompt}"
                for note in ev.notes:
                    self._step.text += f"\n\n*Note: {note}.*"
                self._step.attachments = [self._picture_meta(path, data) for path, data in ev.files]
            self.seed_edit.setText(str(ev.seed))        # the seed used: send again to repeat it
        elif isinstance(ev, ContentReplaced):
            if self._step:
                self._step.text = ev.text
        elif isinstance(ev, Stats):
            if self._step and ev.tokens_per_s:
                self._step.tps = ev.tokens_per_s
            if self._step:
                self._step.details.update({k: v for k, v in (
                    ("prompt_tokens", ev.prompt_tokens), ("cached_tokens", ev.cached_tokens),
                    ("prompt_per_second", ev.prompt_per_second), ("completion_tokens", ev.completion_tokens),
                    ("tokens_per_s", ev.tokens_per_s), ("context_tokens", ev.context_tokens)) if v is not None})
            self._update_context()
        elif isinstance(ev, ToolStarted):
            self._end_step()
            self.entries.append(Entry.working("tool", tool={"id": ev.call_id, "name": ev.name, "args": ev.args}))
        elif isinstance(ev, ToolOutput):
            entry = next((e for e in reversed(self.entries)
                          if e.kind == "tool" and e.tool.get("id") == ev.call_id), None)
            if entry is not None:
                out = entry.tool.get("result", "") + ev.text
                entry.tool["result"] = out[-65536:]
                entry.note = "running"
        elif isinstance(ev, ToolFinished):
            entry = next((e for e in reversed(self.entries)
                          if e.kind == "tool" and e.tool.get("id") == ev.call_id), None)
            if entry is not None:
                entry.tool["summary"] = ev.summary
                entry.tool["result"] = ev.result
                entry.note = ""
                entry.finish(ev.ok)
                if ev.name in WRITE_TOOLS and ev.ok:
                    self._reload_open_file(entry.tool.get("args", {}).get("path", ""))
        elif isinstance(ev, Compacting):
            self._end_step()
            what = {"auto": "Compacting the conversation (it reached the threshold)",
                    "overflow": "Compacting the conversation (it no longer fit the model's context)"}
            self._compact_entry = Entry.working("compact", text=what.get(ev.reason, "Compacting the conversation"))
            self.entries.append(self._compact_entry)
            self._update_context()
        elif isinstance(ev, CompactProgress):
            if self._compact_entry:
                self._compact_entry.count_token()
                self._compact_entry.tokens = ev.tokens
        elif isinstance(ev, Compacted):
            e = self._compact_entry or Entry.working("compact")
            details = []
            if ev.summarized:
                details.append(f"{ev.summarized} messages summarised")
            if ev.pruned:
                details.append(f"{ev.pruned} old tool outputs removed")
            if ev.error:
                e.text = f"Compaction failed: {ev.error}"
            elif details:
                e.text = f"Compacted: ~{ev.before:,} → ~{ev.after:,} tokens ({', '.join(details)})"
            else:
                e.text = "Nothing to compact yet"
            if ev.summary:
                e.details["summary"] = ev.summary
            e.finish(not ev.error)
            self._compact_entry = None
            self._update_context()
            self._save_chat()
        elif isinstance(ev, Checking):
            self._end_step()
            self._check_entry = Entry.working("check", text="Checking the answer against what was actually done")
            self.entries.append(self._check_entry)
        elif isinstance(ev, Checked):
            e = getattr(self, "_check_entry", None) or Entry.working("check")
            if ev.verified:
                if self._step in self.entries:   # the model's "Verified": nothing to read
                    self.entries.remove(self._step)
                self._step = None
                e.text = "Checked: the answer matches what was done"
            elif ev.changed:
                e.text = "Checked: the answer claimed more than was done; the model made the missing changes"
            else:
                e.text = "Checked: the answer claimed more than was done; the model corrected it"
            e.finish(True)
            self._check_entry = None
        elif isinstance(ev, Finished):
            self._picture_job = None
            self._end_step(ok=not (ev.error or ev.cancelled))
            if getattr(self, "_check_entry", None):  # stopped or failed during the check
                self._check_entry.finish(False)
                self._check_entry = None
            if ev.record:
                self.entries.append(Entry("record", "Done in this task: " + " · ".join(ev.record)))
            for e in self.entries:  # anything still running ended with the turn
                if e.status == WORKING:
                    e.finish(not (ev.error or ev.cancelled))
            if ev.error:
                self.entries.append(Entry("error", ev.error, status=FAILED))
                self.status.showMessage("Failed")
            elif ev.cancelled:
                self.entries.append(Entry("error", "Stopped.", status=FAILED))
                self.status.showMessage("Stopped")
            else:
                self.status.showMessage("Done")
            self._hide_review()
            self._update_context()
            self._save_chat()
            QTimer.singleShot(0, self._update_buttons)
        self._dirty = True

    def _step_had_own_negative(self) -> bool:
        """The prompt before this picture came with a negative prompt of its own (shown on it)."""
        users = [e for e in self.entries if e.kind == "user"]
        return bool(users and users[-1].note.startswith("avoid: "))

    def _negative_edited(self, text: str) -> None:
        model = self.model_box.currentText()
        if model in self.image_models:
            self.settings.setValue(f"images/negative/{model}", text)

    def _show_negative(self, model: str) -> None:
        """The image options under the message: Seed for image models, Avoid for those whose guidance uses
        a negative prompt."""
        info = self.image_models.get(model)
        self.input.setPlaceholderText("Describe the picture" if info else
                                      "Ask about your files, or tell the model what to change")
        uses = bool(info and info.get("negative_prompt"))
        self.image_row.setVisible(bool(info))
        self.negative_row.setVisible(uses)
        if uses:
            self.negative_edit.setText(str(self.settings.value(f"images/negative/{model}", "") or ""))
            default = info.get("default_negative_prompt") or ""
            self.negative_edit.setPlaceholderText(f"the model's default: {default}" if default else
                                                  "what the picture should not show (negative prompt)")

    @staticmethod
    def _picture_meta(path: str, data: bytes) -> dict:
        """A made picture as an answer's attachment: a preview (kept with the chat) and its file."""
        from .attachments import _png_b64
        img = QImage.fromData(data)
        side = 512
        thumb = img.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation) if not img.isNull() else None
        return {"name": Path(path).name if path else "picture.png", "kind": "image", "size": len(data),
                "path": path, "show": 256, "thumb": _png_b64(thumb) if thumb is not None else ""}

    def _new_step(self) -> Entry:
        model, route = self._route
        self._step = Entry.working("assistant", model=model or self.model_box.currentText())
        self.entries.append(self._step)
        return self._step

    def _end_step(self, ok: bool = True) -> None:
        if self._step is not None:
            self._step.finish(ok)
            self._step = None

    def _info(self, text: str) -> None:
        self.entries.append(Entry("info", text))
        self._dirty = True

    def _tick(self) -> None:
        if any(e.status == WORKING for e in self.entries[-12:]):
            self._dirty = True  # elapsed times and speeds move

    def _animate(self) -> None:
        if any(e.status == WORKING for e in self.entries[-12:]):
            self.transcript.advance()

    def _render_if_dirty(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        bar = self.transcript.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 30 and not getattr(self, "_keep_scroll", False)
        self._keep_scroll = False
        keep = bar.value()
        self.transcript.setHtml(render(self.entries))
        # Right after setHtml, Qt sizes the scroll range with a wrong viewport height and fixes it on the
        # next event; restoring the position in between made the view jump (by hundreds of pixels, once a
        # second while something runs). Set the range from the laid-out document first.
        doc_height = self.transcript.document().documentLayout().documentSize().height()
        bar.setMaximum(max(0, int(doc_height) - self.transcript.viewport().height()))
        bar.setValue(bar.maximum() if at_bottom else min(keep, bar.maximum()))

    def _update_context(self) -> None:
        if not self.agent or not self.agent.messages:
            self.context_meter.clear()
            return
        a = self.agent
        self.context_meter.show_state(*context_summary(
            a.context_used, a.context_limit, client_setting(self.settings, "client/compact_percent"),
            a.last_model or a.model, compacting=self._compact_entry is not None))

    def _update_buttons(self) -> None:
        busy = self.busy
        has_ws = self.agent is not None
        self.send_btn.setEnabled(has_ws)
        self._style_send_button(busy)
        self.act_new.setEnabled(has_ws and not busy)
        self.act_open.setEnabled(not busy)
        self.act_send.setEnabled(has_ws and not busy)
        self.act_attach.setEnabled(has_ws and not busy)
        self.act_stop.setEnabled(busy)
        self.act_compact.setEnabled(has_ws and not busy)
        has_chat = self.chat_id is not None
        self.act_rename.setEnabled(has_chat)
        self.act_export.setEnabled(has_chat or any(e.kind == "user" for e in self.entries))
        self.act_delete_chat.setEnabled(has_chat and not busy)
        self.act_copy_answer.setEnabled(any(e.kind == "assistant" and e.text for e in self.entries))
        self.act_open_file.setEnabled(has_ws)
        self.recent_menu.setEnabled(not busy)
        self.chat_list.setEnabled(not busy)
        self.input.setEnabled(has_ws)

    # ---- review panel ----------------------------------------------------------

    def _on_approval(self, pending: PendingApproval) -> None:
        self.pending = pending
        ch = pending.change
        self.allow_prefix_box.hide()
        self.allow_prefix_box.setChecked(False)
        if isinstance(ch, CommandRequest):
            from .commands import SHELLS
            self.review_title.setText("The model wants to run a command")
            self.diff_view.setPlainText(f"{SHELLS.get(ch.shell, ch.shell)} · {ch.cwd}\n\n{ch.command}")
            self.diff_view.setExtraSelections([])
            self.apply_btn.setText("Run")
            self.reject_btn.setText("Deny")
            self.reason_edit.setPlaceholderText("Reason, if you deny (sent to the model)")
            prefix = ch.suggested_prefix()
            if prefix and not ch.warnings:
                self.allow_prefix_box.setText(f"Don't ask again for commands starting with “{prefix}”")
                self.allow_prefix_box.setProperty("prefix", prefix)
                self.allow_prefix_box.show()
        elif isinstance(ch, McpCall):
            self.review_title.setText(f"The model wants to call {ch.server} › {ch.tool} (MCP)")
            self.diff_view.setPlainText(json.dumps(ch.args, indent=2, ensure_ascii=False) if ch.args else "(no arguments)")
            self.diff_view.setExtraSelections([])
            self.apply_btn.setText("Allow")
            self.reject_btn.setText("Deny")
            self.reason_edit.setPlaceholderText("Reason, if you deny (sent to the model)")
        else:
            self.review_title.setText(f"The model wants to {ch.summary}")
            self.diff_view.setPlainText(ch.diff)
            self._shade_diff()
            self.apply_btn.setText("Apply")
            self.reject_btn.setText("Reject")
            self.reason_edit.setPlaceholderText("Reason, if you reject (sent to the model)")
        noun = "command" if isinstance(ch, CommandRequest) else "call" if isinstance(ch, McpCall) else "change"
        warnings = getattr(ch, "warnings", None) or []
        self.review_warn.setText("\n".join(f"⚠ Safety check: this {noun} {w}." for w in warnings))
        self.review_warn.setVisible(bool(warnings))
        self.reason_edit.clear()
        self.review.show()
        self.apply_btn.setFocus()
        tool = next((e for e in reversed(self.entries) if e.kind == "tool" and e.status == WORKING), None)
        if tool:
            tool.note = "waiting for your review"
            self._dirty = True
        self.status.showMessage("Review the command: Run or Deny" if isinstance(ch, CommandRequest) else
                                "Review the tool call: Allow or Deny" if isinstance(ch, McpCall) else
                                "Review the change: Apply or Reject")

    def _shade_diff(self) -> None:
        """Added and removed lines as full-width tinted rows."""
        t = theme.current()
        sels = []
        block = self.diff_view.document().begin()
        while block.isValid():
            text = block.text()
            color = None
            if text.startswith("+") and not text.startswith("+++"):
                color = t.added
            elif text.startswith("-") and not text.startswith("---"):
                color = t.removed
            if color:
                sel = QTextEdit.ExtraSelection()
                sel.format.setBackground(QColor(color))
                sel.format.setProperty(QTextFormat.FullWidthSelection, True)
                sel.cursor = QTextCursor(block)
                sels.append(sel)
            block = block.next()
        self.diff_view.setExtraSelections(sels)

    def _resolve(self, approved: bool, reason: str | None = None) -> None:
        pending, self.pending = self.pending, None
        if pending is None:
            return
        pending.approved = approved
        pending.reason = self.reason_edit.text().strip() if reason is None else reason
        if approved and isinstance(pending.change, CommandRequest) and self.allow_prefix_box.isChecked():
            self._allow_command_prefix(self.allow_prefix_box.property("prefix"))
        pending.done.set()
        self._hide_review()

    def _allow_command_prefix(self, prefix: str) -> None:
        allow = command_settings(self.settings).allowlist
        if prefix and prefix not in allow:
            self.settings.setValue("commands/allowlist", allow + [prefix])
        if str(self.settings.value("commands/approval", "always")) == "always":
            self.settings.setValue("commands/approval", "allowlist")
        self._configure_agent()
        self.status.showMessage(f"Commands starting with “{prefix}” now run without asking (Options › Tools › Commands)", 8000)

    def _hide_review(self) -> None:
        if self.pending:  # turn ended while waiting
            self._resolve(False, "")
        self.review.hide()

    # ---- hotseat status ----------------------------------------------------------

    def _poll(self) -> None:
        if self._polling:
            return
        self._polling = True

        def run():
            try:
                st = self.http.get(self.base_url + "/hotseat/status", timeout=2).json()
                if not self._models_loaded:
                    data = self.http.get(self.base_url + "/v1/models", timeout=2).json()["data"]
                    self.bridge.models.emit([m for m in data if m.get("role") != "router"])
            except Exception:
                st = None
            finally:
                self._polling = False
            self.bridge.status.emit(st)

        threading.Thread(target=run, daemon=True).start()

    @property
    def _local_url(self) -> bool:
        return httpx.URL(self.base_url).host in ("127.0.0.1", "localhost", "::1")

    def _on_status(self, st: dict | None) -> None:
        self.act_start.setEnabled(st is None and self._local_url and not self._restarting)
        self.act_restart.setEnabled(self._local_url and not self.busy and not self._restarting)
        self.act_stop_hotseat.setEnabled(st is not None and self._local_url and not self.busy)
        proc = self.hotseat_proc
        starting = proc is not None and proc.poll() is None
        if st is None:
            if self._restarting:
                self._hotseat_status("Hotseat: restarting…")
                self.start_btn.setVisible(False)
                return
            if not starting and self.auto_start and not self._auto_started and self._local_url:
                self._auto_started = True  # once; after that the button is the way to retry
                self.start_hotseat()
                return
            if starting:
                self._hotseat_status("Hotseat: starting…")
            elif proc is not None:
                self._hotseat_status(f"Hotseat: stopped (exit code {proc.returncode}; see {self._serve_log})")
            else:
                self._hotseat_status("Hotseat: not running")
            self.start_btn.setVisible(not starting and self._local_url)
            return
        self.start_btn.setVisible(False)
        main = st.get("main") or {}
        if st.get("busy"):
            text = "making a picture with " + str(st["busy"]).removeprefix("image:")
        elif st.get("swapping_to"):
            text = f"loading {st['swapping_to']}"
        elif main.get("model"):
            text = f"{main['model']} loaded"
        else:
            text = "running, no model loaded"
        owner = " (started elsewhere)" if proc is None else ""
        self._hotseat_status(f"Hotseat: {text}{owner}")

    def _on_models(self, models: list[dict]) -> None:
        self._models_loaded = True
        self.speech_models.clear()
        self.speech_models.update({m["id"]: m.get("proofread_with") or "" for m in models
                                   if m.get("role") == "speech" and m.get("ready")})
        models = [m for m in models if m.get("role") != "speech"]      # not something to chat with
        ids = [m["id"] for m in models]
        self.image_models = {m["id"]: m for m in models if m.get("role") == "image"}
        self.model_ctx.clear()
        self.model_ctx.update({m["id"]: m["ctx"] for m in models if m.get("ctx")})
        self.model_caps.clear()
        self.model_caps.update({m["id"]: {c for c, score in m["capabilities"].items() if score}
                                for m in models if m.get("capabilities") and m.get("role") != "router"})
        self._update_context()
        current = self.model_box.currentText()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(ids)
        self.model_box.setCurrentText(current if current in ids else "auto")
        self.model_box.blockSignals(False)
        self._show_negative(self.model_box.currentText())
        self._rebuild_model_menu()

    def _model_changed(self, model: str) -> None:
        if self.agent and model and model not in self.image_models:   # the chat keeps its language model
            self.agent.model = model
        self._show_negative(model)
        if model in self.image_models:
            info = self.image_models[model]
            self.status.showMessage(f"{model} makes a picture from each message ({info.get('size', '')}, "
                                    f"{info.get('steps', '?')} steps). {info.get('description', '')}", 10000)
        self._rebuild_model_menu()

    @property
    def _serve_log(self) -> Path:
        log_dir = Path(os.environ.get("TEMP", "/tmp"))
        try:
            from ..config import load_config
            log_dir = load_config(self.config_path).log_path
            log_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return log_dir / "hotseat-serve.log"

    def start_hotseat(self) -> None:
        from ..backend.procutil import bind_to_hotseat, popen_kwargs
        from ..config import default_config_path

        if self.hotseat_proc is not None and self.hotseat_proc.poll() is None:
            return
        config = Path(self.config_path or default_config_path()).resolve()
        port = httpx.URL(self.base_url).port or 8642
        log_path = self._serve_log
        log = open(log_path, "ab")
        self.hotseat_proc = subprocess.Popen(
            [sys.executable, "-m", "hotseat", "serve", "--config", str(config), "--port", str(port)],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **popen_kwargs())
        log.close()
        bind_to_hotseat(self.hotseat_proc)  # it stops when this window closes
        self._models_loaded = False
        self.start_btn.setVisible(False)
        self._hotseat_status("Hotseat: starting…")
        self.status.showMessage(f"Starting Hotseat (log: {log_path})", 8000)

    # ---- options and restart ---------------------------------------------------------

    def open_options(self) -> None:
        from .options import OptionsDialog
        from .settings import Settings

        try:
            settings = Settings.load(self.config_path)
        except Exception as e:
            QMessageBox.warning(self, "Options", f"Can't read the settings: {e}")
            return
        dlg = OptionsDialog(settings, self, client=self.settings, mcp_path=self.mcp_path,
                            workspace=str(self.workspace.root) if self.workspace else "",
                            skills_dir=self.skills_dir)
        if getattr(self, "_options_page", None):
            dlg.show_page(self._options_page)
            self._options_page = None
        dlg.exec()
        if not dlg.saved:
            return
        self._configure_agent()
        self.apply_appearance()
        self._update_context()
        if dlg.mcp_changed:
            self._start_mcp()
        if dlg.skills_changed:
            self._load_skills()
        if dlg.images_changed or dlg.speech_changed:
            self._models_loaded = False          # the model box lists the image models: fetch them again
        if not dlg.hotseat_changed:
            self.status.showMessage("Saved.", 5000)
            return
        if not self._url_given:
            from ..config import load_config
            cfg = load_config(settings.hotseat_path)
            host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
            self._new_url = f"http://{host}:{cfg.port}"
        else:
            self._new_url = self.base_url
        if not self._local_url:
            self.status.showMessage("Saved. Restart the harness on its machine to apply the changes.", 10000)
            return
        if self.busy:
            QMessageBox.information(self, "Options", "Saved. The harness restarts to apply the changes "
                                    "once you start it again; a reply is still running now.")
            return
        answer = QMessageBox.question(self, "Options", "Saved. Restart the harness now to apply the changes? "
                                      "The loaded model is unloaded.")
        if answer == QMessageBox.Yes:
            self.restart_hotseat()

    def restart_hotseat(self) -> None:
        if self.busy or self._restarting:
            return
        self._restarting = True
        self._hotseat_status("Hotseat: restarting…")
        self.status.showMessage("Restarting Hotseat…")
        proc, old_url = self.hotseat_proc, self.base_url

        def stop():
            # Always ask Hotseat to stop itself: it then unloads its models cleanly. (Killing
            # the process would not do: the venv's python.exe is a launcher, and its child would
            # keep the port and the llama-servers.)
            try:
                try:
                    r = self.http.post(old_url + "/hotseat/shutdown", timeout=5)
                    if r.status_code != 200 and proc is None:
                        self.bridge.stopped.emit(f"the running Hotseat server refused to stop: {r.text[:200]}")
                        return
                except httpx.HTTPError:
                    pass  # already gone
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    try:
                        self.http.get(old_url + "/health", timeout=1)
                    except httpx.HTTPError:
                        break
                    time.sleep(0.3)
                else:
                    if proc is None:
                        self.bridge.stopped.emit("the running Hotseat server did not stop within 30 s")
                        return
                if proc is not None and proc.poll() is None:
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                self.bridge.stopped.emit("")
            except Exception as e:
                self.bridge.stopped.emit(str(e))

        threading.Thread(target=stop, daemon=True).start()

    def _on_stopped(self, error: str) -> None:
        self._restarting = False
        if error:
            QMessageBox.warning(self, "Restart", f"Couldn't restart: {error}")
            return
        self.base_url = getattr(self, "_new_url", self.base_url).rstrip("/")
        if self.agent:
            self.agent.base_url = self.base_url
        self.hotseat_proc = None
        self._auto_started = True  # this is the start; the poll below must not auto-start another
        self.start_hotseat()
        self._poll()

    # ---- files ---------------------------------------------------------------------

    def selected_folder(self) -> Path | None:
        """The folder selected in the Files panel (a selected file's folder); the project folder if
        nothing is selected; None without one."""
        if not self.workspace:
            return None
        idx = self.tree.currentIndex()
        if idx.isValid():
            path = Path(self.fs_model.filePath(idx))
            folder = path if path.is_dir() else path.parent
            if folder.is_dir():
                return folder
        return self.workspace.root

    def save_picture(self, src: Path) -> None:
        """Save to…: a copy of a made picture in a folder chosen in a dialog that opens in the folder
        selected in the Files panel."""
        if not src.is_file():
            self.status.showMessage(f"The picture's file isn't on this computer (any more): {src}", 8000)
            return
        start = self.selected_folder() or src.parent
        folder = QFileDialog.getExistingDirectory(self, f"Save {src.name} to", str(start))
        if not folder:
            return
        dest = Path(folder) / src.name
        if dest.exists() and QMessageBox.question(
                self, "Save picture", f"{dest.name} is already in {folder}. Replace it?") != QMessageBox.Yes:
            return
        try:
            shutil.copyfile(src, dest)
        except OSError as e:
            QMessageBox.warning(self, "Save picture", f"Can't save it there: {e}")
            return
        where = self.workspace.rel(dest) if self.workspace and dest.resolve().is_relative_to(self.workspace.root) \
            else str(dest)
        self.status.showMessage(f"Saved {where}", 6000)
        idx = self.fs_model.index(str(dest))
        if idx.isValid():
            self.tree.setCurrentIndex(idx)

    def _tree_menu(self, pos) -> None:
        idx = self.tree.indexAt(pos)
        if not idx.isValid() or not self.workspace:
            return
        path = Path(self.fs_model.filePath(idx))
        rel = self.workspace.rel(path)
        menu = QMenu(self)
        if path.is_file():
            menu.addAction("Open", lambda: self.open_file(path))
        menu.addAction("Insert path into message", lambda: self.input.insertPlainText(rel + " "))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _open_index(self, idx) -> None:
        path = Path(self.fs_model.filePath(idx))
        if path.is_file():
            self.open_file(path)

    def _editor_for(self, path: Path) -> int:
        for i in range(self.tabs.count()):
            if self.tabs.widget(i).path == path:
                return i
        return -1

    def open_file(self, path: Path) -> None:
        if not self.workspace:
            return
        path = path.resolve()
        i = self._editor_for(path)
        if i >= 0:
            self.tabs.setCurrentIndex(i)
            self.act_filepane.setChecked(True)     # also when it was switched off: the file was asked for
            self._update_file_pane()
            return
        text = newline = None
        if kind_for(path) != "image":
            try:
                text, newline = self.workspace._read_text(path)
            except WorkspaceError as e:
                self.status.showMessage(str(e), 6000)
                return
        view = FileView(path, self.workspace.rel(path), text, newline or "\n")
        view.modification_changed.connect(lambda _m, v=view: self._retitle(v))
        i = self.tabs.addTab(view, path.name)
        self.tabs.setTabToolTip(i, view.rel)
        self.tabs.setCurrentIndex(i)
        self.act_filepane.setChecked(True)     # also when it was switched off: the file was asked for
        self._update_file_pane()

    def _update_file_pane(self) -> None:
        """The pane with the opened files is there while a file is open and View › File pane is on. It takes its width
        from the chat and gives it back, and comes back as wide as it was."""
        self.act_filepane.setEnabled(self.tabs.count() > 0)
        show = self.tabs.count() > 0 and self.act_filepane.isChecked()
        if show != self.tabs.isHidden():
            return
        left, chat, width = self.split.sizes()
        if self.left_tabs.isHidden():
            left = self._side_width            # what it comes back with
        else:
            self._side_width = left
        if show:
            self.tabs.show()
            room = chat - self.split.widget(1).minimumSizeHint().width()
            width = max(self.tabs.minimumSizeHint().width(), min(self._tabs_width, room))
            self.split.setSizes([left, chat - width, width])
            self._tabs_shown_at = self.split.sizes()[2]
        else:
            if width and width != self._tabs_shown_at:      # dragged, not just squeezed by a small window
                self._tabs_width = width
            self.tabs.hide()
            self.split.setSizes([left, chat + width, 0])

    def _retitle(self, view: FileView) -> None:
        i = self.tabs.indexOf(view)
        if i >= 0:
            self.tabs.setTabText(i, view.path.name + (" ●" if view.modified else ""))

    def save_current(self) -> None:
        view = self.tabs.currentWidget()
        if isinstance(view, FileView) and view.save():
            self.status.showMessage(f"Saved {view.rel}", 4000)

    def _close_tab(self, i: int) -> None:
        view = self.tabs.widget(i)
        if view.modified:
            answer = QMessageBox.question(
                self, "Unsaved changes", f"Save changes to {view.rel}?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if answer == QMessageBox.Cancel:
                return
            if answer == QMessageBox.Save:
                view.save()
        self.tabs.removeTab(i)
        view.deleteLater()
        if self.tabs.count() == 0:
            self._update_file_pane()

    def _reload_open_file(self, rel: str) -> None:
        if not self.workspace or not rel:
            return
        try:
            path = self.workspace.resolve(rel)
        except WorkspaceError:
            return
        i = self._editor_for(path)
        if i < 0:
            return
        view = self.tabs.widget(i)
        if view.modified:
            self.status.showMessage(f"{view.rel} changed on disk; your unsaved edits in the tab were kept", 8000)
            return
        if view.kind == "image":
            view.reload()
        else:
            view.reload(*self.workspace._read_text(path))

    # ---- closing -----------------------------------------------------------------

    def closeEvent(self, ev) -> None:
        unsaved = [self.tabs.widget(i).rel for i in range(self.tabs.count()) if self.tabs.widget(i).modified]
        if unsaved:
            answer = QMessageBox.question(
                self, "Unsaved changes", "Close without saving " + ", ".join(unsaved) + "?",
                QMessageBox.Discard | QMessageBox.Cancel)
            if answer != QMessageBox.Discard:
                ev.ignore()
                return
        if self.busy and self.agent:
            self.agent.cancel()
            self._hide_review()
            self.worker.join(timeout=3)
            for e in self.entries:
                e.finish(False)
        self._save_chat()
        self.mcp.close()
        for timer in (self._poll_timer, self._render_timer, self._clock, self._anim):
            timer.stop()  # a closed window must not poll, and above all not auto-start a hotseat
        proc = self.hotseat_proc
        if proc and proc.poll() is None:
            # Let Hotseat stop itself so it saves the models' KV caches; the window is gone
            # meanwhile. (It runs in this process's job, so it would otherwise die with us.)
            self.hide()
            QApplication.processEvents()
            try:
                self.http.post(self.base_url + "/hotseat/shutdown", timeout=3)
                proc.wait(timeout=60)
            except Exception:
                proc.terminate()
        super().closeEvent(ev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Desktop client for Hotseat, the local model router.")
    ap.add_argument("workspace", nargs="?", help="Folder the model may read and change.")
    ap.add_argument("--url", default=None, help=f"Hotseat URL (default {DEFAULT_URL}, from hotseat.yaml).")
    ap.add_argument("--no-start", action="store_true", help="Don't start Hotseat if it isn't running.")
    args = ap.parse_args(argv)
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)  # QtWebEngine (HTML preview) needs it first
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Hotseat")
    try:                                  # a fresh install: make the workspace's folders
        from ..config import load_config
        load_config(None).ensure_workspace()
    except Exception:
        pass
    win = MainWindow(args.url, args.workspace, auto_start=not args.no_start)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

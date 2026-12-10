"""Native desktop client (Qt / PySide6) for the harness.

    uv run harness gui [WORKSPACE] [--url http://127.0.0.1:8642]

Left: the workspace's files. Middle: the chat, with a review panel for each change the model wants
to make. Right: files you open, editable and saveable.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction, QColor, QFontDatabase, QKeySequence, QShortcut, QTextDocument,
    QSyntaxHighlighter, QTextCharFormat,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QSizePolicy, QSplitter, QTabWidget,
    QTextBrowser,
    QToolBar, QTreeView, QVBoxLayout, QWidget,
)

try:
    from PySide6.QtWidgets import QFileSystemModel
except ImportError:  # moved to QtGui in some builds
    from PySide6.QtGui import QFileSystemModel

from .agent import (
    WRITE_TOOLS, Agent, ContentReplaced, Event, Finished, ReasoningDelta, RequestStarted, Routed, Stats,
    TextDelta,
    ToolFinished, ToolStarted,
)
from .workspace import Change, Workspace, WorkspaceError

def default_url() -> str:
    """$HARNESS_URL, else the host and port in harness.yaml."""
    if os.environ.get("HARNESS_URL"):
        return os.environ["HARNESS_URL"]
    try:
        from ..config import load_config
        cfg = load_config()
        host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
        return f"http://{host}:{cfg.port}"
    except Exception:
        return "http://127.0.0.1:8642"


DEFAULT_URL = default_url()
_MD_FEATURES = QTextDocument.MarkdownFeature(
    QTextDocument.MarkdownFeature.MarkdownDialectGitHub.value | QTextDocument.MarkdownFeature.MarkdownNoHTML.value)


# ---- transcript -------------------------------------------------------------

@dataclass
class Entry:
    kind: str                 # user | assistant | tool | error | info
    text: str = ""
    reasoning: str = ""
    header: str = ""
    tool: dict = field(default_factory=dict)


def _tool_label(name: str, args: dict) -> str:
    target = args.get("path") or args.get("pattern") or ""
    if name == "search_files" and args.get("path"):
        target = f"{args['pattern']} in {args['path']}"
    return f"{name} {target}".strip()


_MD_SPECIAL = "\\`*_[]<>#|~"


def md_escape(text: str) -> str:
    return "".join("\\" + c if c in _MD_SPECIAL else c for c in text)


def md_plain(text: str) -> str:
    """Escape text so Markdown shows it as written (no headings, lists or emphasis)."""
    lines = []
    for line in text.splitlines():
        line = md_escape(line.strip())
        if re.match(r"[-+]\s", line):
            line = "\\" + line
        else:  # "1. x" -> "1\. x"
            line = re.sub(r"^(\d+)([.)])(\s)", r"\1\\\2\3", line)
        lines.append(line)
    return "\n".join(lines)


def render_markdown(entries: list[Entry], live: bool = False) -> str:
    """`live`: the last entry is still streaming, so its reasoning is shown in full."""
    parts: list[str] = []
    for n, e in enumerate(entries):
        if e.kind == "user":
            parts.append("---\n\n**You**\n\n" + e.text)
        elif e.kind == "assistant":
            block = []
            if e.header:
                block.append(e.header)
            if e.reasoning.strip():
                thought = e.reasoning.strip()
                if live and n == len(entries) - 1:
                    if len(thought) > 700:
                        thought = "…" + thought[-700:]
                    block.append("\n".join("> " + line for line in md_plain(thought).splitlines() if line))
                else:  # finished: one line, so the answer stands out
                    words = len(thought.split())
                    first = " ".join(thought.split()[:24])
                    block.append(f"> *Thought ({words} words): {md_plain(first)}…*")
            if e.text:
                block.append(e.text)
            if block:
                parts.append("\n\n".join(block))
        elif e.kind == "tool":
            t = e.tool
            state = t.get("summary") or "running…"
            mark = "✓" if t.get("ok") else ("✗" if "ok" in t else "…")
            parts.append(f"{mark} `{_tool_label(t['name'], t.get('args', {}))}` — {md_escape(state)}")
        elif e.kind == "error":
            parts.append(f"**Error:** {md_escape(e.text)}")
        else:
            parts.append(f"*{e.text}*")
    return "\n\n".join(parts)


class DiffHighlighter(QSyntaxHighlighter):
    def __init__(self, doc):
        super().__init__(doc)
        self.add, self.rem, self.meta = QTextCharFormat(), QTextCharFormat(), QTextCharFormat()
        self.add.setForeground(QColor("#2f9e44"))
        self.rem.setForeground(QColor("#d9480f"))
        self.meta.setForeground(QColor("#4c6ef5"))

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
    stopped = Signal(str)   # the old harness is gone (message: "" or an error); start the new one


class MessageBox(QPlainTextEdit):
    submitted = Signal()

    def keyPressEvent(self, ev):  # Enter sends, Shift+Enter adds a line
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not ev.modifiers() & Qt.ShiftModifier:
            self.submitted.emit()
            return
        super().keyPressEvent(ev)


class Editor(QPlainTextEdit):
    def __init__(self, path: Path, rel: str, newline: str):
        super().__init__()
        self.path, self.rel, self.newline = path, rel, newline
        self.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.setLineWrapMode(QPlainTextEdit.NoWrap)


# ---- main window ----------------------------------------------------------------

class MainWindow(QMainWindow):
    def __init__(self, base_url: str | None = None, workspace: str | None = None, *,
                 http: httpx.Client | None = None, settings: QSettings | None = None,
                 poll_ms: int = 3000, auto_start: bool = True, config_path: str | Path | None = None):
        super().__init__()
        self._url_given = base_url is not None
        self.base_url = (base_url or default_url()).rstrip("/")
        self.config_path = config_path
        self.auto_start = auto_start
        self.http = http or httpx.Client(timeout=httpx.Timeout(10, read=None))
        self.settings = settings or QSettings("local-model-harness", "client")
        self.bridge = Bridge()
        self.bridge.event.connect(self._on_event)
        self.bridge.approval.connect(self._on_approval)
        self.bridge.status.connect(self._on_status)
        self.bridge.models.connect(self._on_models)
        self.bridge.stopped.connect(self._on_stopped)

        self.workspace: Workspace | None = None
        self.agent: Agent | None = None
        self.entries: list[Entry] = []
        self.worker: threading.Thread | None = None
        self.pending: PendingApproval | None = None
        self.harness_proc: subprocess.Popen | None = None
        self._auto_approve = False
        self._dirty = False
        self._wait_started: float | None = None
        self._routed_model = ""
        self._step_header_shown = False
        self._models_loaded = False
        self._polling = False
        self._last_stats = ""
        self._auto_started = False
        self._restarting = False

        self.setWindowTitle("Harness")
        self.resize(1400, 860)
        self._build_ui()

        self._render_timer = QTimer(self, interval=80, timeout=self._render_if_dirty)
        self._render_timer.start()
        self._clock = QTimer(self, interval=1000, timeout=self._tick)
        self._clock.start()
        self._poll_timer = QTimer(self, interval=poll_ms, timeout=self._poll)
        self._poll_timer.start()
        QTimer.singleShot(0, self._poll)

        folder = workspace or self.settings.value("workspace", "")
        if folder and Path(folder).is_dir():
            self.set_workspace(folder)
        else:
            self._info("Open a folder to start. The model can read and change files only inside it.")
        self._update_buttons()

    # ---- layout --------------------------------------------------------------

    def _build_ui(self) -> None:
        tb = QToolBar("Main", self, movable=False)
        self.addToolBar(tb)
        self.act_open = QAction("Open folder…", self, triggered=self.choose_workspace)
        self.act_new = QAction("New chat", self, triggered=self.new_chat)
        self.act_options = QAction("Options…", self, triggered=self.open_options)
        tb.addAction(self.act_open)
        tb.addAction(self.act_new)
        tb.addAction(self.act_options)
        tb.addSeparator()
        tb.addWidget(QLabel(" Model "))
        self.model_box = QComboBox(minimumContentsLength=22)
        self.model_box.addItem("auto")
        self.model_box.currentTextChanged.connect(self._model_changed)
        self.model_box.setToolTip("auto lets the harness choose a model for each conversation")
        tb.addWidget(self.model_box)
        tb.addSeparator()
        self.auto_box = QCheckBox("Apply changes without asking")
        self.auto_box.toggled.connect(lambda on: setattr(self, "_auto_approve", on))
        tb.addWidget(self.auto_box)
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        tb.addWidget(spacer)
        self.harness_label = QLabel("Harness: checking…")
        tb.addWidget(self.harness_label)
        self.start_btn = QPushButton("Start harness", clicked=self.start_harness)
        self.start_btn.setToolTip("Runs the harness in the background; it stops when this window closes.")
        self.start_btn.hide()
        tb.addWidget(self.start_btn)

        # files
        self.fs_model = QFileSystemModel(self)
        self.fs_model.setReadOnly(True)
        self.tree = QTreeView(headerHidden=True)
        self.tree.setModel(self.fs_model)
        for col in (1, 2, 3):
            self.tree.hideColumn(col)
        self.tree.doubleClicked.connect(self._open_index)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)

        # chat
        self.transcript = QTextBrowser(openExternalLinks=True)
        self.transcript.setFrameShape(QFrame.NoFrame)
        self.transcript.document().setDocumentMargin(14)

        self.review = QFrame(frameShape=QFrame.StyledPanel)
        rv = QVBoxLayout(self.review)
        self.review_title = QLabel()
        self.review_title.setWordWrap(True)
        f = self.review_title.font()
        f.setBold(True)
        self.review_title.setFont(f)
        self.diff_view = QPlainTextEdit(readOnly=True)
        self.diff_view.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.diff_view.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._diff_hl = DiffHighlighter(self.diff_view.document())
        self.reason_edit = QLineEdit(placeholderText="Reason, if you reject (sent to the model)")
        self.apply_btn = QPushButton("Apply", clicked=lambda: self._resolve(True))
        self.reject_btn = QPushButton("Reject", clicked=lambda: self._resolve(False))
        self.apply_btn.setDefault(True)
        row = QHBoxLayout()
        row.addWidget(self.reason_edit, 1)
        row.addWidget(self.reject_btn)
        row.addWidget(self.apply_btn)
        rv.addWidget(self.review_title)
        rv.addWidget(self.diff_view, 1)
        rv.addLayout(row)
        self.review.hide()

        self.input = MessageBox(placeholderText="Ask about your files, or tell the model what to change.  "
                                                "Enter sends, Shift+Enter starts a new line.")
        self.input.setMaximumHeight(140)
        self.input.submitted.connect(self.send)
        self.send_btn = QPushButton("Send", clicked=self.send)
        self.stop_btn = QPushButton("Stop", clicked=self.stop)
        buttons = QVBoxLayout()
        buttons.addWidget(self.send_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch(1)
        input_row = QHBoxLayout()
        input_row.addWidget(self.input, 1)
        input_row.addLayout(buttons)

        chat = QWidget()
        cv = QVBoxLayout(chat)
        cv.setContentsMargins(0, 0, 0, 0)
        chat_split = QSplitter(Qt.Vertical)
        chat_split.addWidget(self.transcript)
        chat_split.addWidget(self.review)
        chat_split.setStretchFactor(0, 3)
        chat_split.setStretchFactor(1, 2)
        cv.addWidget(chat_split, 1)
        cv.addLayout(input_row)

        # editors
        self.tabs = QTabWidget(tabsClosable=True, documentMode=True, movable=True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        empty = QLabel("Double-click a file to open it here.", alignment=Qt.AlignCenter)
        empty.setEnabled(False)
        self.tabs_empty = empty

        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.addWidget(self.tabs)
        rlay.addWidget(empty)
        self.tabs.hide()

        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.tree)
        split.addWidget(chat)
        split.addWidget(right)
        split.setSizes([260, 640, 500])
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        QShortcut(QKeySequence.Save, self, activated=self.save_current)
        self.status = self.statusBar()
        self.status.showMessage("Ready")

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
        idx = self.fs_model.setRootPath(str(ws.root))
        self.tree.setRootIndex(idx)
        self.agent = Agent(self.base_url, ws, self._approve, model=self.model_box.currentText(), http=self.http)
        self.setWindowTitle(f"{ws.root.name} — Harness")
        self.entries = []
        self._info(f"Workspace: `{ws.root}`")
        self._update_buttons()

    def new_chat(self) -> None:
        if self.busy or not self.agent:
            return
        self.agent.reset()
        self.entries = []
        self._info(f"New chat. Workspace: `{self.workspace.root}`")

    # ---- sending ---------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def send(self) -> None:
        text = self.input.toPlainText().strip()
        if not text or self.busy or not self.agent:
            return
        self.input.clear()
        self.entries.append(Entry("user", text))
        self._step_header_shown = False
        self._last_stats = ""
        self._dirty = True
        agent = self.agent
        self.worker = threading.Thread(target=agent.send, args=(text, self.bridge.event.emit), daemon=True)
        self.worker.start()
        self._update_buttons()

    def stop(self) -> None:
        if self.agent and self.busy:
            self.status.showMessage("Stopping…")
            self.agent.cancel()
            if self.pending:
                self._resolve(False, reason="")

    def _approve(self, change: Change) -> tuple[bool, str]:  # worker thread
        if self._auto_approve:
            return True, ""
        pending = PendingApproval(change)
        self.bridge.approval.emit(pending)
        pending.done.wait()
        return pending.approved, pending.reason

    # ---- events (UI thread) -----------------------------------------------------

    def _on_event(self, ev: Event) -> None:
        if isinstance(ev, RequestStarted):
            self._wait_started = time.monotonic()
            self.entries.append(Entry("assistant"))
        elif isinstance(ev, Routed):
            self._routed_model = ev.model
            if not self._step_header_shown:
                self._last_assistant().header = f"**{md_escape(ev.model)}**" + (f" · `{ev.route}`" if ev.route else "")
                self._step_header_shown = True
        elif isinstance(ev, TextDelta):
            self._wait_started = None
            self._last_assistant().text += ev.text
            self.status.showMessage(f"{self._routed_model} is writing…")
        elif isinstance(ev, ContentReplaced):
            self._last_assistant().text = ev.text
        elif isinstance(ev, ReasoningDelta):
            self._wait_started = None
            self._last_assistant().reasoning += ev.text
            self.status.showMessage(f"{self._routed_model} is thinking…")
        elif isinstance(ev, ToolStarted):
            self._wait_started = None
            self.entries.append(Entry("tool", tool={"id": ev.call_id, "name": ev.name, "args": ev.args}))
            self.status.showMessage(f"Running {ev.name}…")
        elif isinstance(ev, ToolFinished):
            entry = next((e for e in reversed(self.entries)
                          if e.kind == "tool" and e.tool.get("id") == ev.call_id), None)
            if entry is not None:
                entry.tool.update(ok=ev.ok, summary=ev.summary)
                if ev.name in WRITE_TOOLS and ev.ok:
                    self._reload_open_file(entry.tool.get("args", {}).get("path", ""))
        elif isinstance(ev, Stats):
            parts = [self._routed_model]
            if ev.tokens_per_s:
                parts.append(f"{ev.tokens_per_s:.1f} tokens/s")
            if ev.prompt_tokens:
                parts.append(f"{ev.prompt_tokens:,} new prompt tokens")
            self._last_stats = " · ".join(p for p in parts if p)
        elif isinstance(ev, Finished):
            self._wait_started = None
            self.entries = [e for e in self.entries
                            if not (e.kind == "assistant" and not (e.text or e.reasoning or e.header))]
            if ev.error:
                self.entries.append(Entry("error", ev.error))
                self.status.showMessage("Failed")
            elif ev.cancelled:
                self._info("Stopped.")
                self.status.showMessage("Stopped")
            else:
                self.status.showMessage(self._last_stats or "Done")
            self._hide_review()
            QTimer.singleShot(0, self._update_buttons)
        self._dirty = True

    def _last_assistant(self) -> Entry:
        for e in reversed(self.entries):
            if e.kind == "assistant":
                return e
        e = Entry("assistant")
        self.entries.append(e)
        return e

    def _info(self, text: str) -> None:
        self.entries.append(Entry("info", text))
        self._dirty = True

    def _tick(self) -> None:
        if self._wait_started is not None:
            s = int(time.monotonic() - self._wait_started)
            who = self._routed_model or "the harness"
            self.status.showMessage(f"Waiting for {who} · {s} s  (a model load or a long prompt can take minutes)")

    def _render_if_dirty(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        bar = self.transcript.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 30
        keep = bar.value()
        # No raw HTML: model output like "</function>" would otherwise be parsed as tags.
        self.transcript.document().setMarkdown(render_markdown(self.entries, live=self.busy), _MD_FEATURES)
        bar.setValue(bar.maximum() if at_bottom else keep)

    def _update_buttons(self) -> None:
        busy = self.busy
        has_ws = self.agent is not None
        self.send_btn.setEnabled(has_ws and not busy)
        self.stop_btn.setEnabled(busy)
        self.act_new.setEnabled(has_ws and not busy)
        self.act_open.setEnabled(not busy)
        self.input.setEnabled(has_ws)

    # ---- review panel ----------------------------------------------------------

    def _on_approval(self, pending: PendingApproval) -> None:
        self.pending = pending
        ch = pending.change
        self.review_title.setText(f"The model wants to {ch.summary}")
        self.diff_view.setPlainText(ch.diff)
        self.reason_edit.clear()
        self.review.show()
        self.apply_btn.setFocus()
        self.status.showMessage("Review the change: Apply or Reject")

    def _resolve(self, approved: bool, reason: str | None = None) -> None:
        pending, self.pending = self.pending, None
        if pending is None:
            return
        pending.approved = approved
        pending.reason = self.reason_edit.text().strip() if reason is None else reason
        pending.done.set()
        self._hide_review()

    def _hide_review(self) -> None:
        if self.pending:  # turn ended while waiting
            self._resolve(False, "")
        self.review.hide()

    # ---- harness status ----------------------------------------------------------

    def _poll(self) -> None:
        if self._polling:
            return
        self._polling = True

        def run():
            try:
                st = self.http.get(self.base_url + "/harness/status", timeout=2).json()
                if not self._models_loaded:
                    data = self.http.get(self.base_url + "/v1/models", timeout=2).json()["data"]
                    self.bridge.models.emit([m["id"] for m in data if m.get("role") != "router"])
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
        proc = self.harness_proc
        starting = proc is not None and proc.poll() is None
        if st is None:
            if self._restarting:
                self.harness_label.setText("Harness: restarting…")
                self.start_btn.hide()
                return
            if not starting and self.auto_start and not self._auto_started and self._local_url:
                self._auto_started = True  # once; after that the button is the way to retry
                self.start_harness()
                return
            if starting:
                self.harness_label.setText("Harness: starting…")
            elif proc is not None:
                self.harness_label.setText(f"Harness: stopped (exit code {proc.returncode}; see {self._serve_log})")
            else:
                self.harness_label.setText("Harness: not running")
            self.start_btn.setVisible(not starting and self._local_url)
            return
        self.start_btn.hide()
        main = st.get("main") or {}
        if st.get("swapping_to"):
            text = f"loading {st['swapping_to']}"
        elif main.get("model"):
            text = f"{main['model']} loaded"
        else:
            text = "running, no model loaded"
        owner = " (started elsewhere)" if proc is None else ""
        self.harness_label.setText(f"Harness: {text}{owner}")

    def _on_models(self, ids: list[str]) -> None:
        self._models_loaded = True
        current = self.model_box.currentText()
        self.model_box.blockSignals(True)
        self.model_box.clear()
        self.model_box.addItems(ids)
        self.model_box.setCurrentText(current if current in ids else "auto")
        self.model_box.blockSignals(False)

    def _model_changed(self, model: str) -> None:
        if self.agent and model:
            self.agent.model = model

    @property
    def _serve_log(self) -> Path:
        log_dir = Path(os.environ.get("TEMP", "/tmp"))
        try:
            from ..config import load_config
            log_dir = load_config(self.config_path).log_path
            log_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        return log_dir / "harness-serve.log"

    def start_harness(self) -> None:
        from ..backend.procutil import bind_to_harness, popen_kwargs
        from ..config import default_config_path

        if self.harness_proc is not None and self.harness_proc.poll() is None:
            return
        config = Path(self.config_path or default_config_path()).resolve()
        port = httpx.URL(self.base_url).port or 8642
        log_path = self._serve_log
        log = open(log_path, "ab")
        self.harness_proc = subprocess.Popen(
            [sys.executable, "-m", "harness", "serve", "--config", str(config), "--port", str(port)],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **popen_kwargs())
        log.close()
        bind_to_harness(self.harness_proc)  # it stops when this window closes
        self._models_loaded = False
        self.start_btn.hide()
        self.harness_label.setText("Harness: starting…")
        self.status.showMessage(f"Starting the harness (log: {log_path})", 8000)

    # ---- options and restart ---------------------------------------------------------

    def open_options(self) -> None:
        from .options import OptionsDialog
        from .settings import Settings

        try:
            settings = Settings.load(self.config_path)
        except Exception as e:
            QMessageBox.warning(self, "Options", f"Can't read the settings: {e}")
            return
        dlg = OptionsDialog(settings, self)
        dlg.exec()
        if not dlg.saved:
            return
        if not self._url_given:
            from ..config import load_config
            cfg = load_config(settings.harness_path)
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
            self.restart_harness()

    def restart_harness(self) -> None:
        if self.busy or self._restarting:
            return
        self._restarting = True
        self.harness_label.setText("Harness: restarting…")
        self.status.showMessage("Restarting the harness…")
        proc, old_url = self.harness_proc, self.base_url

        def stop():
            # Always ask the harness to stop itself: it then unloads its models cleanly. (Killing
            # the process would not do: the venv's python.exe is a launcher, and its child would
            # keep the port and the llama-servers.)
            try:
                try:
                    r = self.http.post(old_url + "/harness/shutdown", timeout=5)
                    if r.status_code != 200 and proc is None:
                        self.bridge.stopped.emit(f"the running harness refused to stop: {r.text[:200]}")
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
                        self.bridge.stopped.emit("the running harness did not stop within 30 s")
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
        self.harness_proc = None
        self.start_harness()
        self._poll()

    # ---- files ---------------------------------------------------------------------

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
        i = self._editor_for(path.resolve())
        if i >= 0:
            self.tabs.setCurrentIndex(i)
            return
        try:
            text, newline = self.workspace._read_text(path.resolve())
        except WorkspaceError as e:
            self.status.showMessage(str(e), 6000)
            return
        ed = Editor(path.resolve(), self.workspace.rel(path.resolve()), newline)
        ed.setPlainText(text)
        ed.document().setModified(False)
        ed.document().modificationChanged.connect(lambda _m, ed=ed: self._retitle(ed))
        i = self.tabs.addTab(ed, path.name)
        self.tabs.setTabToolTip(i, ed.rel)
        self.tabs.setCurrentIndex(i)
        self.tabs.show()
        self.tabs_empty.hide()

    def _retitle(self, ed: Editor) -> None:
        i = self.tabs.indexOf(ed)
        if i >= 0:
            self.tabs.setTabText(i, ed.path.name + (" ●" if ed.document().isModified() else ""))

    def save_current(self) -> None:
        ed = self.tabs.currentWidget()
        if not isinstance(ed, Editor):
            return
        with open(ed.path, "w", encoding="utf-8", newline=ed.newline) as f:
            f.write(ed.toPlainText())
        ed.document().setModified(False)
        self.status.showMessage(f"Saved {ed.rel}", 4000)

    def _close_tab(self, i: int) -> None:
        ed = self.tabs.widget(i)
        if ed.document().isModified():
            answer = QMessageBox.question(
                self, "Unsaved changes", f"Save changes to {ed.rel}?",
                QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
            if answer == QMessageBox.Cancel:
                return
            if answer == QMessageBox.Save:
                self.tabs.setCurrentIndex(i)
                self.save_current()
        self.tabs.removeTab(i)
        if self.tabs.count() == 0:
            self.tabs.hide()
            self.tabs_empty.show()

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
        ed = self.tabs.widget(i)
        if ed.document().isModified():
            self.status.showMessage(f"{ed.rel} changed on disk; your unsaved edits in the tab were kept", 8000)
            return
        text, ed.newline = self.workspace._read_text(path)
        ed.setPlainText(text)
        ed.document().setModified(False)

    # ---- closing -----------------------------------------------------------------

    def closeEvent(self, ev) -> None:
        unsaved = [self.tabs.widget(i).rel for i in range(self.tabs.count())
                   if self.tabs.widget(i).document().isModified()]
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
        if self.harness_proc and self.harness_proc.poll() is None:
            self.harness_proc.terminate()
        super().closeEvent(ev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Desktop client for the local model harness.")
    ap.add_argument("workspace", nargs="?", help="Folder the model may read and change.")
    ap.add_argument("--url", default=None, help=f"Harness URL (default {DEFAULT_URL}, from harness.yaml).")
    ap.add_argument("--no-start", action="store_true", help="Don't start the harness if it isn't running.")
    args = ap.parse_args(argv)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Harness")
    win = MainWindow(args.url, args.workspace, auto_start=not args.no_start)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

"""Views for the right-hand pane: code with syntax highlighting, Markdown and HTML as code and/or
rendered preview, and images.

The HTML preview is a Chromium view (QtWebEngine) with JavaScript off. Local CSS, images and fonts
next to the file load; requests to the network are blocked, so a preview can't contact anything.
"""

from __future__ import annotations

import bisect
from collections import defaultdict
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor, QDesktopServices, QFont, QImageReader, QPalette, QPixmap, QSyntaxHighlighter, QTextCharFormat,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QHBoxLayout, QLabel, QPlainTextEdit, QScrollArea, QSizePolicy,
    QSplitter, QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

try:  # Chromium, for HTML with real CSS
    from PySide6.QtWebEngineCore import (
        QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor,
    )
    from PySide6.QtWebEngineWidgets import QWebEngineView
except ImportError:  # pragma: no cover - the fallback renders HTML with Qt's basic CSS support
    QWebEngineView = None

from .widgets import fix_mono, mono_font  # noqa: E402

IMAGE_SUFFIXES = {"." + bytes(f).decode().lower() for f in QImageReader.supportedImageFormats()}
MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdown", ".mkd"}
HTML_SUFFIXES = {".html", ".htm", ".xhtml"}
MAX_HIGHLIGHT_CHARS = 500_000  # bigger files are shown without colours (re-lexing would lag)


def kind_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return "image"
    if suffix in MARKDOWN_SUFFIXES:
        return "markdown"
    if suffix in HTML_SUFFIXES:
        return "html"
    return "text"


def dark_palette() -> bool:
    return QApplication.palette().color(QPalette.Base).lightness() < 128


# ---- syntax highlighting -----------------------------------------------------------------

def lexer_for(path: Path):
    from pygments.lexers import get_lexer_for_filename
    from pygments.util import ClassNotFound

    try:
        # Keep token offsets equal to document offsets.
        return get_lexer_for_filename(path.name, stripnl=False, stripall=False, ensurenl=False)
    except ClassNotFound:
        return None


class CodeHighlighter(QSyntaxHighlighter):
    """Pygments colours. The whole document is lexed (so multi-line strings and comments are
    right), again shortly after each edit; highlightBlock applies the stored spans per line."""

    def __init__(self, document, lexer):
        super().__init__(document)
        from pygments.styles import get_style_by_name

        self.lexer = lexer
        self.style = get_style_by_name("monokai" if dark_palette() else "default")
        self._formats: dict = {}
        self._spans: dict[int, list[tuple[int, int, QTextCharFormat]]] = {}
        self._timer = QTimer(self, singleShot=True, interval=300, timeout=self.relex)
        document.contentsChange.connect(self._changed)
        self.relex()

    def _changed(self, _pos, removed, added):
        if removed or added:  # not our own format changes
            self._timer.start()

    def _format(self, ttype) -> QTextCharFormat:
        if ttype not in self._formats:
            st = self.style.style_for_token(ttype)
            f = QTextCharFormat()
            if st.get("color"):
                f.setForeground(QColor("#" + st["color"]))
            if st.get("bold"):
                f.setFontWeight(QFont.Bold)
            if st.get("italic"):
                f.setFontItalic(True)
            self._formats[ttype] = f
        return self._formats[ttype]

    def relex(self) -> None:
        text = self.document().toPlainText()
        spans: dict[int, list] = defaultdict(list)
        if len(text) <= MAX_HIGHLIGHT_CHARS:
            starts = [0] + [i + 1 for i, c in enumerate(text) if c == "\n"]
            for index, ttype, value in self.lexer.get_tokens_unprocessed(text):
                fmt = self._format(ttype)
                if not fmt.foreground().style() and not fmt.fontWeight() > QFont.Normal and not fmt.fontItalic():
                    continue
                pos, end = index, index + len(value)
                while pos < end:  # split tokens that span lines
                    line = bisect.bisect_right(starts, pos) - 1
                    line_end = starts[line + 1] - 1 if line + 1 < len(starts) else len(text)
                    stop = min(end, line_end)
                    if stop > pos:
                        spans[line].append((pos - starts[line], stop - pos, fmt))
                    pos = max(stop, line_end + 1) if stop == line_end else stop
        self._spans = spans
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:
        for start, length, fmt in self._spans.get(self.currentBlock().blockNumber(), ()):
            self.setFormat(start, length, fmt)


class Editor(QPlainTextEdit):
    def __init__(self, path: Path, rel: str, newline: str):
        super().__init__()
        self.path, self.rel, self.newline = path, rel, newline
        self.setFont(mono_font(10))
        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setTabStopDistance(4 * self.fontMetrics().horizontalAdvance(" "))
        self.highlighter = None
        lexer = lexer_for(path)
        if lexer is not None:
            self.highlighter = CodeHighlighter(self.document(), lexer)

    def load(self, text: str) -> None:
        """Replace the text (opening or reloading a file), coloured at once."""
        self.setPlainText(text)
        self.document().setModified(False)
        if self.highlighter is not None:
            self.highlighter._timer.stop()
            self.highlighter.relex()


# ---- previews --------------------------------------------------------------------------------

if QWebEngineView is not None:
    class _BlockNetwork(QWebEngineUrlRequestInterceptor):
        def interceptRequest(self, info):
            if info.requestUrl().scheme() in ("http", "https", "ws", "wss", "ftp"):
                info.block(True)

    class _Page(QWebEnginePage):
        """Shows the document it was given; clicked links open in the system browser instead."""

        def acceptNavigationRequest(self, url, nav_type, is_main_frame):
            if nav_type == QWebEnginePage.NavigationTypeLinkClicked:
                if url.scheme() in ("http", "https", "mailto"):
                    QDesktopServices.openUrl(url)
                return False
            return True

    class HtmlPreview(QWebEngineView):
        engine = "chromium"

        def __init__(self):
            super().__init__()
            self._profile = QWebEngineProfile()  # off the record: no cookies or cache on disk
            self._interceptor = _BlockNetwork(self._profile)
            self._profile.setUrlRequestInterceptor(self._interceptor)
            self.setPage(_Page(self._profile, self))
            s = self.settings()
            s.setAttribute(QWebEngineSettings.JavascriptEnabled, False)
            s.setAttribute(QWebEngineSettings.LocalContentCanAccessRemoteUrls, False)
            s.setAttribute(QWebEngineSettings.PluginsEnabled, False)

        def show_html(self, html: str, path: Path) -> None:
            base = QUrl.fromLocalFile(str(path))
            if len(html.encode("utf-8")) < 1_900_000:  # setHtml's limit is 2 MB
                self.setHtml(html, base)
            else:
                self.load(base)  # the version on disk
else:  # pragma: no cover
    HtmlPreview = None


class BasicHtmlPreview(QTextBrowser):
    """Fallback without QtWebEngine: Qt's own HTML subset (basic CSS, no scripts)."""
    engine = "basic"

    def __init__(self):
        super().__init__(openExternalLinks=True)

    def show_html(self, html: str, path: Path) -> None:
        self.setSearchPaths([str(path.parent)])
        self.setHtml(html)


class MarkdownPreview(QTextBrowser):
    def __init__(self):
        super().__init__(openExternalLinks=True)
        self.document().setDocumentMargin(16)
        self.code_bg = "#2b2f36" if dark_palette() else "#f1f3f5"

    def show_markdown(self, text: str, path: Path) -> None:
        self.setSearchPaths([str(path.parent)])  # relative images
        bar = self.verticalScrollBar()
        keep = bar.value()
        doc = QTextDocument()
        doc.setMarkdown(text)  # GitHub dialect; inline HTML allowed (it never runs scripts)
        # Qt writes each code line as its own <pre>; shade them so a fenced block reads as one block.
        html = fix_mono(doc.toHtml()).replace('<pre style="', f'<pre style=" background-color:{self.code_bg};')
        self.setHtml(html)
        bar.setValue(keep)


class ImageView(QWidget):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.fit = True
        self.label = QLabel(alignment=Qt.AlignCenter)
        self.label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.scroll = QScrollArea(widgetResizable=False, alignment=Qt.AlignCenter)
        self.scroll.setWidget(self.label)
        self.info = QLabel()
        self.info.setEnabled(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.scroll, 1)
        lay.addWidget(self.info)
        self._timer = QTimer(self, singleShot=True, interval=80, timeout=self.render_image)
        self.reload()

    def reload(self) -> None:
        reader = QImageReader(str(self.path))
        self.natural = reader.size()
        self.error = "" if reader.canRead() else (reader.errorString() or "can't read this image")
        size = self.path.stat().st_size if self.path.exists() else 0
        dims = f"{self.natural.width()} × {self.natural.height()} px · " if self.natural.isValid() else ""
        self.info.setText(f"  {dims}{size / 1024:,.0f} KB · {self.path.suffix[1:].upper()}")
        self.render_image()

    def render_image(self) -> None:
        if self.error:
            self.label.setText(self.error)
            self.label.resize(self.scroll.viewport().size())
            return
        reader = QImageReader(str(self.path))
        target = self.natural
        avail = self.scroll.viewport().size() - QSize(8, 8)
        if self.fit and target.isValid() and (target.width() > avail.width() or target.height() > avail.height()):
            target = target.scaled(avail, Qt.KeepAspectRatio)
        if target.isValid():
            reader.setScaledSize(target)  # SVGs render crisply at this size; bitmaps are smoothed
        pix = QPixmap.fromImage(reader.read())
        self.label.setPixmap(pix)
        self.label.resize(pix.size())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.fit:
            self._timer.start()


# ---- the tab ----------------------------------------------------------------------------------

class FileView(QWidget):
    """One open file. `editor` is None for images. Markdown and HTML have Code / Preview / Split."""

    modification_changed = Signal(bool)

    def __init__(self, path: Path, rel: str, text: str | None = None, newline: str = "\n"):
        super().__init__()
        self.path, self.rel, self.kind = path, rel, kind_for(path)
        self.editor: Editor | None = None
        self.preview = None
        self.image: ImageView | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        if self.kind == "image":
            self.image = ImageView(path)
            bar = self._mode_bar([("Fit", "fit"), ("100%", "actual")], "fit", self._set_zoom)
            lay.addWidget(bar)
            lay.addWidget(self.image, 1)
            return

        self.editor = Editor(path, rel, newline)
        self.editor.load(text or "")
        self.editor.document().modificationChanged.connect(self.modification_changed)
        if self.kind == "text":
            lay.addWidget(self.editor, 1)
            return

        if self.kind == "markdown":
            self.preview = MarkdownPreview()
        else:
            self.preview = HtmlPreview() if HtmlPreview is not None else BasicHtmlPreview()
        self.split = QSplitter(Qt.Horizontal)
        self.split.addWidget(self.editor)
        self.split.addWidget(self.preview)
        modes = [("Code", "code"), ("Preview", "preview"), ("Split", "split")]
        lay.addWidget(self._mode_bar(modes, "preview", self.set_mode))
        lay.addWidget(self.split, 1)
        self._refresh = QTimer(self, singleShot=True, interval=400, timeout=self.refresh_preview)
        self.editor.textChanged.connect(self._refresh.start)
        self.set_mode("preview")
        self.refresh_preview()

    def _mode_bar(self, modes, current, on_pick) -> QWidget:
        bar = QWidget()
        row = QHBoxLayout(bar)
        row.setContentsMargins(6, 3, 6, 3)
        row.setSpacing(2)
        self.mode_buttons = QButtonGroup(bar)
        self.mode_buttons.setExclusive(True)
        for label, key in modes:
            b = QToolButton(text=label, checkable=True, autoRaise=True)
            b.setChecked(key == current)
            b.clicked.connect(lambda _=False, k=key: on_pick(k))
            self.mode_buttons.addButton(b)
            row.addWidget(b)
        row.addStretch(1)
        if self.kind == "html":
            note = QLabel("JavaScript off · network blocked" if HtmlPreview is not None else "basic HTML preview")
            note.setEnabled(False)
            row.addWidget(note)
        return bar

    # ---- modes ---------------------------------------------------------------------------

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.editor.setVisible(mode in ("code", "split"))
        self.preview.setVisible(mode in ("preview", "split"))
        if mode == "split":
            QTimer.singleShot(0, self._halve)  # once the layout has the real width
        for b in self.mode_buttons.buttons():
            b.setChecked(b.text().lower() == mode)
        if mode != "code":
            self.refresh_preview()

    def _halve(self) -> None:
        total = max(self.split.width(), 2)
        self.split.setSizes([total // 2, total - total // 2])

    def _set_zoom(self, mode: str) -> None:
        self.image.fit = mode == "fit"
        self.image.render_image()

    def refresh_preview(self) -> None:
        if self.preview is None or not self.preview.isVisible() and getattr(self, "mode", "") == "code":
            return
        text = self.editor.toPlainText()
        if self.kind == "markdown":
            self.preview.show_markdown(text, self.path)
        else:
            self.preview.show_html(text, self.path)

    # ---- file state -----------------------------------------------------------------------

    @property
    def modified(self) -> bool:
        return self.editor is not None and self.editor.document().isModified()

    def save(self) -> bool:
        if self.editor is None:
            return False
        with open(self.path, "w", encoding="utf-8", newline=self.editor.newline) as f:
            f.write(self.editor.toPlainText())
        self.editor.document().setModified(False)
        return True

    def reload(self, text: str | None = None, newline: str | None = None) -> None:
        """Show the file's new content (after the model changed it)."""
        if self.image is not None:
            self.image.reload()
            return
        self.editor.load(text or "")
        if newline:
            self.editor.newline = newline
        self.refresh_preview()

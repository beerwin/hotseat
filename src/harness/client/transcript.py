"""The chat transcript: entries with status, timing and speed, rendered to HTML.

Every output line carries a status marker (an animated blue dot while working, a green tick when
done, a red cross when it failed), how long it took, and tokens per second, so a slow answer
visibly progresses.
"""

from __future__ import annotations

import html
import math
import re
import time
from dataclasses import asdict, dataclass, field, fields

from PySide6.QtCore import QPointF, QUrl, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QTextDocument
from PySide6.QtWidgets import QTextBrowser

from . import theme
from .widgets import _MONO_CSS, fix_mono, shade_code

WORKING, DONE, FAILED = "working", "done", "failed"
BUSY_URL = QUrl("status:busy")
BLUE = QColor("#3b82f6")
_MD_FEATURES = QTextDocument.MarkdownFeature(
    QTextDocument.MarkdownFeature.MarkdownDialectGitHub.value | QTextDocument.MarkdownFeature.MarkdownNoHTML.value)


@dataclass
class Entry:
    kind: str                      # user | assistant | tool | compact | error | info
    text: str = ""
    reasoning: str = ""
    model: str = ""
    route: str = ""
    tool: dict = field(default_factory=dict)   # id, name, args, summary
    status: str = DONE
    started: float = 0.0           # wall-clock times, so saved chats still make sense
    first_token: float = 0.0
    ended: float = 0.0
    tokens: int = 0                # streamed tokens (one per delta)
    tps: float = 0.0               # llama-server's own measurement, when it arrives
    writing: str = ""              # a tool call being written: "write_file → notes.md"
    note: str = ""                 # extra detail, e.g. "waiting for your review"

    @classmethod
    def working(cls, kind: str, **kw) -> "Entry":
        return cls(kind, status=WORKING, started=time.time(), **kw)

    def finish(self, ok: bool = True) -> None:
        if self.status == WORKING:
            self.status = DONE if ok else FAILED
            self.ended = time.time()

    def count_token(self) -> None:
        self.tokens += 1
        if not self.first_token:
            self.first_token = time.time()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Entry":
        known = {f.name for f in fields(cls)}
        e = cls(**{k: v for k, v in d.items() if k in known})
        if e.status == WORKING:  # saved while running (the client was closed mid-answer)
            e.status, e.note = FAILED, "interrupted"
        return e


# ---- formatting -----------------------------------------------------------------------

def fmt_elapsed(seconds: float) -> str:
    s = int(seconds)
    return f"{s} s" if s < 60 else f"{s // 60}:{s % 60:02d}"


def speed(e: Entry, now: float) -> float:
    if e.tps:
        return e.tps
    if e.tokens >= 2 and e.first_token:
        span = (e.ended or now) - e.first_token
        return e.tokens / span if span > 0.5 else 0.0
    return 0.0


def meta(e: Entry, now: float) -> str:
    """'1:42 · 7.3 tok/s' for a line."""
    parts = []
    if e.started:
        parts.append(fmt_elapsed((e.ended or now) - e.started))
    tps = speed(e, now)
    if tps:
        parts.append(f"{tps:.1f} tok/s")
    return " · ".join(parts)


_md_cache: dict[tuple, str] = {}


def md_html(text: str) -> str:
    """Markdown to an HTML fragment (raw HTML in the text is shown as text)."""
    key = (text, theme.current().dark)
    if key in _md_cache:
        return _md_cache[key]
    doc = QTextDocument()
    doc.setMarkdown(text, _MD_FEATURES)
    m = re.search(r"<body[^>]*>(.*)</body>", doc.toHtml(), re.S)
    out = shade_code(fix_mono(m.group(1))) if m else html.escape(text)
    if len(_md_cache) > 400:
        _md_cache.clear()
    _md_cache[key] = out
    return out


def marker(e: Entry) -> str:
    if e.status == WORKING:
        return f'<img src="{BUSY_URL.toString()}" width="12" height="12"> '
    if e.status == FAILED:
        return '<span style="color:#e03131; font-weight:bold">✗</span> '
    return '<span style="color:#2f9e44; font-weight:bold">✓</span> '


def _grey(text: str) -> str:
    return f'<span style="color:{theme.current().muted}">{text}</span>'


def _tool_label(name: str, args: dict) -> str:
    target = args.get("path") or args.get("pattern") or ""
    if name == "search_files" and args.get("path"):
        target = f"{args['pattern']} in {args['path']}"
    return f"{name} {target}".strip()


def render(entries: list[Entry], now: float | None = None) -> str:
    now = now or time.time()
    out: list[str] = []
    for i, e in enumerate(entries):
        m = meta(e, now)
        stats = _grey(" · " + html.escape(m)) if m else ""
        if e.kind == "user":
            t = theme.current()
            out.append(f'<table width="100%" cellspacing="0" cellpadding="10" bgcolor="{t.user_bg}" '
                       f'style="margin-top:{14 if i else 0}px; margin-bottom:6px"><tr><td>'
                       f'<b>You</b>{md_html(e.text)}</td></tr></table>')
        elif e.kind == "info":
            grey = theme.current().muted
            out.append(f'<p style="color:{grey}"><i>{md_html(e.text)}</i></p>' if "`" in e.text
                       else f'<p style="color:{grey}"><i>{html.escape(e.text)}</i></p>')
        elif e.kind == "assistant":
            head = marker(e) + f"<b>{html.escape(e.model or 'model')}</b>"
            if e.route:
                head += _grey(f" · <code>{html.escape(e.route)}</code>")
            head += stats
            if e.status == WORKING and not e.tokens:
                head += _grey(" · waiting for the model (loading it or reading the prompt can take minutes)")
            wrote = e.writing.split(" ")[0] in ("write_file", "edit_file")
            if e.writing and (e.status == WORKING or wrote):
                verb = "writing" if e.status == WORKING else "wrote"
                head += _grey(f" · {verb} <code>{html.escape(e.writing)}</code>")
            if e.tokens and (e.status == WORKING or wrote):
                head += _grey(f" · {e.tokens:,} tokens")
            if e.note:
                head += _grey(" · " + html.escape(e.note))
            out.append(f"<p>{head}</p>")
            thought = e.reasoning.strip()
            if thought:
                if e.status == WORKING and not e.text:
                    shown = ("…" + thought[-700:]) if len(thought) > 700 else thought
                    out.append(f'<p style="color:{theme.current().muted}; margin-left:18px"><i>{html.escape(shown)}</i></p>')
                else:  # finished thinking: one line, so the answer stands out
                    words = thought.split()
                    out.append(f'<p style="color:{theme.current().muted}; margin-left:18px"><i>Thought ({len(words)} words): '
                               f'{html.escape(" ".join(words[:24]))}…</i></p>')
            if e.text:
                out.append(md_html(e.text))
        elif e.kind == "tool":
            t = e.tool
            label = f"<code>{html.escape(_tool_label(t.get('name', ''), t.get('args', {})))}</code>"
            summary = t.get("summary") or ("running…" if e.status == WORKING else "")
            line = marker(e) + label + (f" — {html.escape(summary)}" if summary else "")
            if e.note:
                line += _grey(" · " + html.escape(e.note))
            if e.ended and e.ended - e.started >= 1 or e.status == WORKING:
                line += stats
            out.append(f"<p>{line}</p>")
        elif e.kind == "compact":
            text = e.text or "Compacting the conversation"
            if e.status == WORKING and e.tokens:
                text += f" · summary {e.tokens:,} tokens"
            out.append(f"<p>{marker(e)}{html.escape(text)}{stats}</p>")
        elif e.kind == "error":
            out.append(f'<p>{marker(Entry("error", status=FAILED))}<b>Error:</b> {html.escape(e.text)}</p>')
    return "\n".join(out)


# ---- the widget, with the animated "working" dot ------------------------------------------

class Transcript(QTextBrowser):
    """QTextBrowser whose status:busy image is redrawn every frame (a pulsing blue dot)."""

    FRAMES = 16

    def __init__(self):
        super().__init__(openExternalLinks=True)
        self.document().setDefaultStyleSheet(f"code, pre {{ font-family: {_MONO_CSS}; }}")
        self.frame = 0
        self._images = [self._draw(i) for i in range(self.FRAMES)]

    def _draw(self, i: int) -> QImage:
        size = 24  # drawn at 2x, shown at 12 px
        img = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        phase = (1 - math.cos(2 * math.pi * i / self.FRAMES)) / 2      # 0..1..0
        halo = QColor(BLUE)
        halo.setAlphaF(0.35 * (1 - phase))
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        r = 6 + 5 * phase
        p.drawEllipse(QPointF(12, 12), r, r)
        p.setBrush(BLUE)
        p.drawEllipse(QPointF(12, 12), 6, 6)
        p.end()
        img.setDevicePixelRatio(2)
        return img

    def loadResource(self, kind, url):
        if url == BUSY_URL:
            return self._images[self.frame]
        return super().loadResource(kind, url)

    def advance(self) -> None:
        """Next animation frame: swap the image in place, without re-laying out the text."""
        self.frame = (self.frame + 1) % self.FRAMES
        self.document().addResource(QTextDocument.ImageResource, BUSY_URL, self._images[self.frame])
        self.viewport().update()


def chat_markdown(entries: list[Entry], title: str) -> str:
    """A chat as a Markdown document (File › Export)."""
    out = [f"# {title}", ""]
    for e in entries:
        m = meta(e, e.ended or e.started or time.time())
        if e.kind == "user":
            out += ["## You", "", e.text, ""]
        elif e.kind == "assistant":
            head = f"**{e.model or 'model'}**" + (f" · `{e.route}`" if e.route else "") + (f" · {m}" if m else "")
            out += [head, ""]
            if e.text:
                out += [e.text, ""]
        elif e.kind == "tool":
            mark = "✗" if e.status == FAILED else "✓"
            label = _tool_label(e.tool.get("name", ""), e.tool.get("args", {}))
            summary = e.tool.get("summary", "")
            out += [f"- {mark} `{label}`" + (f" — {summary}" if summary else ""), ""]
        elif e.kind == "compact":
            out += [f"> {e.text}", ""]
        elif e.kind == "error":
            out += [f"> **Error:** {e.text}", ""]
    return "\n".join(out).rstrip() + "\n"

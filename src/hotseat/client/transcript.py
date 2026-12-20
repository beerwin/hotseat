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

from PySide6.QtCore import QPointF, QRectF, QUrl, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QTextDocument
from PySide6.QtWidgets import QTextBrowser

from . import theme
from .widgets import _MONO_CSS, fix_mono, shade_code

WORKING, DONE, FAILED = "working", "done", "failed"
BUSY_URL = QUrl("status:busy")
DONE_URL = QUrl("status:done")
FAILED_URL = QUrl("status:failed")
GREEN, RED = QColor("#2f9e44"), QColor("#e03131")
BLUE = QColor("#3b82f6")
_MD_FEATURES = QTextDocument.MarkdownFeature(
    QTextDocument.MarkdownFeature.MarkdownDialectGitHub.value | QTextDocument.MarkdownFeature.MarkdownNoHTML.value)


@dataclass
class Entry:
    kind: str                      # user | assistant | tool | compact | check | record | error | info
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
    details: dict = field(default_factory=dict)   # route reason, token stats, compaction summary
    expanded: list = field(default_factory=list)  # sections the user opened: thinking, details, summary
    attachments: list = field(default_factory=list)  # files sent with a message: name, kind, size, rel, thumb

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
    """The entry's status icon: images drawn for the screen (Transcript), not font glyphs, which
    Windows may take from a bitmap font at this size."""
    url = BUSY_URL if e.status == WORKING else FAILED_URL if e.status == FAILED else DONE_URL
    return f'<img src="{url.toString()}" width="16" height="16" style="vertical-align: middle"> '


def _grey(text: str) -> str:
    return f'<span style="color:{theme.current().muted}">{text}</span>'


def _tool_label(name: str, args: dict) -> str:
    if name == "run_command":
        cmd = " ".join(str(args.get("command", "")).split())
        return "$ " + (cmd if len(cmd) <= 90 else cmd[:89] + "…")
    if name == "use_skill":
        return f"skill › {args.get('name', '')}"
    if name == "read_skill_file":
        return f"skill › {args.get('name', '')} › {args.get('path', '')}"
    if name == "web_search":
        src = args.get("source") or "all"
        return f"web search › {args.get('query', '')}" + ("" if src in ("all", "web") else f" ({src})")
    if name == "web_fetch":
        return f"web › {args.get('url', '')}"
    if name.startswith("mcp__") and name.count("__") >= 2:  # mcp__<server>__<tool>
        _, server, tool = name.split("__", 2)
        return f"{server} › {tool}"
    target = args.get("path") or args.get("pattern") or ""
    if name == "search_files" and args.get("path"):
        target = f"{args['pattern']} in {args['path']}"
    if name in ("open_media", "transcribe") and (args.get("start") or args.get("end")):
        target = f"{target} {args.get('start') or '0:00'}–{args.get('end') or 'end'}"
    return f"{name} {target}".strip()


MAX_SHOWN = 12_000  # characters of a tool argument or result shown when expanded
THUMBS: dict[str, str] = {}  # thumb:<key> -> base64 PNG, for the chat view's loadResource


SAVE_PICTURE = "savepicture"   # link scheme: savepicture:<percent-encoded path of the made picture>


def _pictures_html(atts: list[dict]) -> str:
    """Pictures an image model made: shown larger, each a link to its file, and Save to… (a copy in a
    folder of the user's choosing)."""
    import hashlib
    from pathlib import Path
    from urllib.parse import quote
    t = theme.current()
    out = []
    for a in atts:
        thumb = ""
        if a.get("thumb"):
            key = hashlib.sha1(a["thumb"].encode()).hexdigest()[:16]
            THUMBS[key] = a["thumb"]
            thumb = f'<img src="thumb:{key}" height="{int(a.get("show", 256))}">'
        path = a.get("path", "")
        url = html.escape(Path(path).as_uri(), quote=True) if path and Path(path).is_absolute() else ""
        name = html.escape(a.get("name") or path)
        save = ""
        if url:
            thumb, name = f'<a href="{url}">{thumb}</a>', f'<a href="{url}">{name}</a>'
            save = f' · <a href="{SAVE_PICTURE}:{quote(path, safe="")}">Save to…</a>'
        out.append(f'<p>{thumb}<br><span style="color:{t.muted}">{name}{save}</span></p>')
    return "".join(out)


def _attachments_html(atts: list[dict]) -> str:
    import hashlib

    from .attachments import human_size
    t = theme.current()
    pics, files = [], []
    for a in atts:
        label = html.escape(a.get("rel") or a.get("name", ""))
        if a.get("kind") in ("image", "video") and a.get("thumb"):
            key = hashlib.sha1(a["thumb"].encode()).hexdigest()[:16]
            THUMBS[key] = a["thumb"]
            pics.append(f'<img src="thumb:{key}" height="96" title="{label}"> ')
        what = a.get("note") or human_size(a.get("size", 0))
        files.append(f'<code>{label}</code> <span style="color:{t.muted}">{html.escape(what)}</span>')
    out = ""
    if pics:
        out += "<p>" + "".join(pics) + "</p>"
    return out + f'<p style="color:{t.muted}">Attached: ' + " · ".join(files) + "</p>"


def _toggle(i: int, section: str, label: str, e: Entry) -> str:
    """A ▸/▾ link that opens or closes one section of an entry (handled by the window)."""
    arrow = "▾" if section in e.expanded else "▸"
    return (f'<a href="toggle:{i}:{section}" style="color:{theme.current().muted}; text-decoration:none">'
            f'{arrow} {label}</a>')


def _block(text: str) -> str:
    """Monospace, wrapped, shaded: tool arguments and results."""
    if len(text) > MAX_SHOWN:
        text = text[:MAX_SHOWN] + f"\n… ({len(text) - MAX_SHOWN:,} more characters)"
    return (f'<pre style="white-space:pre-wrap; background-color:{theme.current().code_bg}; '
            f'margin-left:18px; margin-top:2px; margin-bottom:6px">{html.escape(text)}</pre>')


def _indented(inner: str) -> str:
    return f'<p style="color:{theme.current().muted}; margin-left:18px; margin-top:0">{inner}</p>'


def _step_details(d: dict) -> list[str]:
    lines = []
    if d.get("reason"):
        lines.append(f"Why this model: {d['reason']}")
    if d.get("prompt_tokens") is not None:
        read = f"Read {d['prompt_tokens']:,} new prompt tokens"
        if d.get("cached_tokens"):
            read += f" ({d['cached_tokens']:,} more came from the cache)"
        if d.get("prompt_per_second"):
            read += f" at {d['prompt_per_second']:.1f} tok/s"
        lines.append(read)
    if d.get("completion_tokens") is not None:
        wrote = f"Wrote {d['completion_tokens']:,} tokens"
        if d.get("tokens_per_s"):
            wrote += f" at {d['tokens_per_s']:.1f} tok/s"
        lines.append(wrote)
    if d.get("context_tokens"):
        lines.append(f"Context in use: {d['context_tokens']:,} tokens")
    return lines


def _args_block(args: dict) -> str:
    parts = []
    for k, v in args.items():
        if isinstance(v, str) and ("\n" in v or len(v) > 100):
            parts.append(_indented(html.escape(k) + ":") + _block(v))
        else:
            parts.append(_indented(f"{html.escape(k)}: <code>{html.escape(str(v))}</code>"))
    return "".join(parts)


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
                       f'<b>You</b>{_grey(" · " + html.escape(e.note)) if e.note else ""}'
                       f'{md_html(e.text) if e.text else ""}'
                       f'{_attachments_html(e.attachments) if e.attachments else ""}</td></tr></table>')
        elif e.kind == "info":
            grey = theme.current().muted
            out.append(f'<p style="color:{grey}"><i>{md_html(e.text)}</i></p>' if "`" in e.text
                       else f'<p style="color:{grey}"><i>{html.escape(e.text)}</i></p>')
        elif e.kind == "assistant":
            head = marker(e) + f"<b>{html.escape(e.model or 'model')}</b>"
            if e.route:
                head += _grey(f" · <code>{html.escape(e.route)}</code>")
            head += stats
            if e.status == WORKING and not e.tokens and not e.note:
                head += _grey(" · waiting for the model (loading it or reading the prompt can take minutes)")
            wrote = e.writing.split(" ")[0] in ("write_file", "edit_file")
            if e.writing and (e.status == WORKING or wrote):
                verb = "writing" if e.status == WORKING else "wrote"
                head += _grey(f" · {verb} <code>{html.escape(e.writing)}</code>")
            if e.tokens and (e.status == WORKING or wrote):
                head += _grey(f" · {e.tokens:,} tokens")
            if e.note:
                head += _grey(" · " + html.escape(e.note))
            details = _step_details(e.details)
            if details:
                head += _grey(" · ") + _toggle(i, "details", "details", e)
            out.append(f"<p>{head}</p>")
            if details and "details" in e.expanded:
                out.append(_indented("<br>".join(html.escape(x) for x in details)))
            thought = e.reasoning.strip()
            if thought:
                words = len(thought.split())
                label = f"Thinking… {words:,} words" if e.status == WORKING and not e.text else f"Thinking · {words:,} words"
                out.append(f'<p style="margin-left:18px; margin-top:0">{_toggle(i, "thinking", label, e)}</p>')
                if "thinking" in e.expanded:
                    out.append(_indented("<i>" + html.escape(thought).replace("\n", "<br>") + "</i>"))
            if e.text:
                out.append(md_html(e.text))
            if e.attachments:
                out.append(_pictures_html(e.attachments))
        elif e.kind == "tool":
            t = e.tool
            label = f"<code>{html.escape(_tool_label(t.get('name', ''), t.get('args', {})))}</code>"
            summary = t.get("summary") or ("running…" if e.status == WORKING else "")
            line = marker(e) + label + (f" — {html.escape(summary)}" if summary else "")
            if e.note:
                line += _grey(" · " + html.escape(e.note))
            if e.ended and e.ended - e.started >= 1 or e.status == WORKING:
                line += stats
            if t.get("args") or t.get("result"):
                line += _grey(" · ") + _toggle(i, "details", "details", e)
            out.append(f"<p>{line}</p>")
            if "details" in e.expanded:
                if t.get("args"):
                    out.append(_indented("<b>Arguments</b>") + _args_block(t["args"]))
                if t.get("result"):
                    out.append(_indented("<b>Result</b> (what the model got back)") + _block(t["result"]))
        elif e.kind == "compact":
            text = e.text or "Compacting the conversation"
            if e.status == WORKING and e.tokens:
                text += f" · summary {e.tokens:,} tokens"
            line = f"{marker(e)}{html.escape(text)}{stats}"
            if e.details.get("summary"):
                line += _grey(" · ") + _toggle(i, "summary", "summary", e)
            out.append(f"<p>{line}</p>")
            if e.details.get("summary") and "summary" in e.expanded:
                out.append(_block(e.details["summary"]))
        elif e.kind == "check":
            out.append(f"<p>{marker(e)}{html.escape(e.text or 'Checking the answer against the record')}{stats}</p>")
        elif e.kind == "record":
            out.append(f'<p style="color:{theme.current().muted}">{html.escape(e.text)}</p>')
        elif e.kind == "error":
            out.append(f'<p>{marker(Entry("error", status=FAILED))}<b>Error:</b> {html.escape(e.text)}</p>')
    return "\n".join(out)


# ---- the widget, with the animated "working" dot ------------------------------------------

class Transcript(QTextBrowser):
    """QTextBrowser with the status icons: a spinning blue dot (redrawn every frame), a green tick and a
    red cross. They are drawn at the screen's pixel ratio: Qt scales text-document images without
    smoothing, so an image of any other size looks jagged."""

    FRAMES = 16      # at the window's 60 ms tick: one turn in about a second
    SIZE = 16        # logical pixels

    def __init__(self):
        super().__init__(openExternalLinks=True)
        self.document().setDefaultStyleSheet(f"code, pre {{ font-family: {_MONO_CSS}; }}")
        self.frame = 0
        self._ratio = 0.0
        self._redraw_icons()

    def _screen_ratio(self) -> float:
        return max(1.0, self.devicePixelRatioF())

    def _redraw_icons(self) -> None:
        self._ratio = self._screen_ratio()
        self._images = [self._draw(self._busy, i) for i in range(self.FRAMES)]
        self._done = self._draw(self._tick)
        self._failed = self._draw(self._cross)

    def _draw(self, paint, *args) -> QImage:
        """An icon drawn in 16x16 logical units onto exactly as many pixels as the screen shows."""
        px = max(self.SIZE, round(self.SIZE * self._ratio))
        img = QImage(px, px, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(px / self.SIZE, px / self.SIZE)
        paint(p, *args)
        p.end()
        img.setDevicePixelRatio(px / self.SIZE)
        return img

    def _busy(self, p: QPainter, i: int) -> None:
        """A blue dot with an arc spinning around it on a faint track."""
        c = self.SIZE / 2
        width = 1.8
        radius = c - width / 2 - 0.5
        box = QRectF(c - radius, c - radius, 2 * radius, 2 * radius)
        track = QColor(BLUE)
        track.setAlphaF(0.22)
        p.setPen(QPen(track, width))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(box)
        pen = QPen(QColor(BLUE), width)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        start = 90 - 360 * i / self.FRAMES                               # clockwise
        p.drawArc(box, int(start * 16), int(-110 * 16))
        breath = (1 - math.cos(4 * math.pi * i / self.FRAMES)) / 2       # two breaths a turn
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(BLUE).lighter(100 + int(30 * breath)))
        r = 2.6 + 0.5 * breath
        p.drawEllipse(QPointF(c, c), r, r)

    @staticmethod
    def _stroke(color: QColor) -> QPen:
        pen = QPen(color, 2.1)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        return pen

    def _tick(self, p: QPainter) -> None:
        p.setPen(self._stroke(GREEN))
        p.drawPolyline([QPointF(3.4, 8.6), QPointF(6.6, 11.8), QPointF(12.8, 4.6)])

    def _cross(self, p: QPainter) -> None:
        p.setPen(self._stroke(RED))
        p.drawLine(QPointF(4.4, 4.4), QPointF(11.6, 11.6))
        p.drawLine(QPointF(11.6, 4.4), QPointF(4.4, 11.6))

    def _check_ratio(self) -> None:
        """Moved to a screen with other scaling: redraw the icons for it."""
        if self._screen_ratio() != self._ratio:
            self._redraw_icons()
            doc = self.document()
            for url, img in ((BUSY_URL, self._images[self.frame]), (DONE_URL, self._done), (FAILED_URL, self._failed)):
                doc.addResource(QTextDocument.ImageResource, url, img)
            doc.markContentsDirty(0, doc.characterCount())

    def paintEvent(self, event) -> None:
        self._check_ratio()
        super().paintEvent(event)

    def loadResource(self, kind, url):
        if url == BUSY_URL:
            return self._images[self.frame]
        if url == DONE_URL:
            return self._done
        if url == FAILED_URL:
            return self._failed
        if url.scheme() == "thumb" and url.path() in THUMBS:
            import base64
            return QImage.fromData(base64.b64decode(THUMBS[url.path()]))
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
        elif e.kind in ("compact", "check", "record"):
            out += [f"> {e.text}", ""]
        elif e.kind == "error":
            out += [f"> **Error:** {e.text}", ""]
    return "\n".join(out).rstrip() + "\n"

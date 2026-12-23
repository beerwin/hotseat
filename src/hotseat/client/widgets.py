"""Small widgets shared by the main window and the Options dialog."""

from __future__ import annotations

import re

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QApplication, QLabel, QSizePolicy, QWidget, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
)


MONO_FAMILIES = ["Cascadia Mono", "Consolas",                          # Windows
                 "SF Mono", "Menlo", "Monaco",                            # macOS
                 "JetBrains Mono", "DejaVu Sans Mono", "Ubuntu Mono", "Noto Sans Mono", "Liberation Mono",  # Linux
                 "Courier New", "monospace"]
_MONO_CSS = ", ".join(f"'{f}'" for f in MONO_FAMILIES)


def mono_font(point_size: float = 10) -> QFont:
    """A good monospace font (Qt's system fixed font on Windows is a thin 9 pt Courier New)."""
    f = QFont()
    f.setFamilies(MONO_FAMILIES)
    f.setStyleHint(QFont.Monospace)
    f.setPointSizeF(point_size)
    return f


def fix_mono(html: str) -> str:
    """Qt's Markdown-to-HTML output sets code in Courier New; use the monospace font list instead."""
    return re.sub(r"font-family:'(Courier New|Courier|monospace)'", f"font-family:{_MONO_CSS}", html)


def shade_code(html: str) -> str:
    """Qt writes each line of a code block as its own <pre>; give them the theme's code background
    so a fenced block reads as one block."""
    from . import theme
    return html.replace('<pre style="', f'<pre style=" background-color:{theme.current().code_bg};')


class Hint(QLabel):
    """Dimmed, word-wrapped help text that is exactly as tall as its text.

    Layouts size word-wrapped labels from a guessed width, so they come out too tall (gaps) or,
    inside scroll areas, one line tall (cut-off text). This label fixes its height to the actual
    width every time it is resized."""

    def __init__(self, text: str = "", dim: bool = True):
        super().__init__(text)
        self.setTextFormat(Qt.PlainText)  # help mentions things like <port>
        self.setWordWrap(True)
        self.setEnabled(not dim)  # disabled = the platform's dimmed text colour, in both themes
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setMinimumWidth(80)

    def text_height(self, width: int) -> int:
        """Height of the wrapped text at `width`. (QLabel.heightForWidth sometimes answers one line
        too many, which leaves a gap.)"""
        m = self.contentsMargins()
        inner = max(1, width - m.left() - m.right())
        rect = QFontMetrics(self.font()).boundingRect(QRect(0, 0, inner, 100_000), Qt.TextWordWrap, self.text())
        return rect.height() + m.top() + m.bottom()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        h = self.text_height(self.width())
        if h > 0 and h != self.height():
            self.setFixedHeight(h)


class ElidedLabel(QLabel):
    """One dimmed line, shortened in the middle to fit; the full text is its tooltip."""

    def __init__(self, text: str):
        super().__init__(text)
        self.setTextFormat(Qt.PlainText)
        self.setEnabled(False)
        self.setToolTip(text)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

    def paintEvent(self, ev):
        painter = QPainter(self)
        text = self.fontMetrics().elidedText(self.text(), Qt.ElideMiddle, self.width())
        self.style().drawItemText(painter, self.rect(), int(Qt.AlignLeft | Qt.AlignVCenter), self.palette(),
                                  self.isEnabled(), text, self.foregroundRole())


class TwoLineDelegate(QStyledItemDelegate):
    """A list item drawn as a title (bold when flagged), shortened to fit, over a smaller grey line."""

    TITLE, DETAIL, BOLD = Qt.UserRole + 1, Qt.UserRole + 2, Qt.UserRole + 3

    def paint(self, painter, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        opt.text = ""
        style = opt.widget.style() if opt.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        r = option.rect.adjusted(8, 5, -8, -5)
        selected = bool(option.state & QStyle.State_Selected)
        title_font = QFont(option.font)
        title_font.setBold(bool(index.data(self.BOLD)))
        small = QFont(option.font)
        small.setPointSizeF(option.font.pointSizeF() * 0.9)
        fm, fm_small = QFontMetrics(title_font), QFontMetrics(small)
        pal = option.palette
        painter.save()
        # A selected row's background is the stylesheet's soft accent (theme.accent_soft), made for normal
        # text: the palette's highlightedText is for the strong accent (white), unreadable on the soft one.
        painter.setPen(pal.text().color())
        painter.setFont(title_font)
        painter.drawText(r.left(), r.top() + fm.ascent(),
                         fm.elidedText(index.data(self.TITLE) or "", Qt.ElideRight, r.width()))
        painter.setFont(small)
        painter.setPen(pal.text().color() if selected else pal.placeholderText().color())
        painter.drawText(r.left(), r.top() + fm.height() + 2 + fm_small.ascent(),
                         fm_small.elidedText(index.data(self.DETAIL) or "", Qt.ElideRight, r.width()))
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), QFontMetrics(option.font).height() * 2 + 14)


# ---- context meter (status bar) ------------------------------------------------------------

LEVEL_COLORS = {"ok": None, "soon": "#f59f00", "due": "#f59f00", "full": "#e03131", "unknown": None}


def context_summary(used: int, limit: int | None, compact_pct: int, model: str = "",
                    compacting: bool = False) -> tuple[str, str, str, float]:
    """(text, level, tooltip, fill 0..1) for the status bar. level: ok | soon | due | full | unknown."""
    if compacting:
        frac = used / limit if limit else 0.0
        return ("Context · compacting…", "soon",
                "Summarising the older part of this chat so it takes less of the model's context.", frac)
    if not limit:
        return (f"Context ~{used:,} tokens", "unknown",
                "The model's context window is known after its first reply (with auto, Hotseat picks the model).",
                0.0)
    frac = min(used / limit, 1.0)
    p = 100 * used / limit
    tip = [f"This chat uses about {used:,} of the {limit:,} tokens {model or 'the model'} can hold "
           f"({p:.0f}%). Measured at the last reply, plus an estimate of what was added since."]
    if compact_pct:
        at = int(limit * compact_pct / 100)
        if p >= compact_pct:
            note, level = "compacts before your next message", "due"
        elif p >= compact_pct - 10:
            note, level = "compacting soon", "soon"
        else:
            note, level = f"compacts at {compact_pct}%", "ok"
        left = max(at - used, 0)
        tip.append(f"At {compact_pct}% ({at:,} tokens) the older part of the chat is summarised automatically"
                   + (f"; about {left:,} tokens from now." if left else "; that happens before the next request."))
    else:
        if p >= 90:
            note, level = "almost full: compact or start a new chat", "full"
        elif p >= 75:
            note, level = "filling up (automatic compaction is off)", "soon"
        else:
            note, level = "automatic compaction off", "ok"
        tip.append("Automatic compaction is off (Options › Client › Chat); press Compact to summarise the older part.")
    return f"Context {used:,} / {limit:,} ({p:.0f}%) · {note}", level, "\n".join(tip), frac


class ContextMeter(QWidget):
    """Status bar: a thin bar showing how full the model's context is, and a short text."""

    def __init__(self):
        super().__init__()
        from PySide6.QtWidgets import QHBoxLayout, QProgressBar

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(8)
        self.bar = QProgressBar(textVisible=False, maximum=1000)
        self.bar.setFixedSize(110, 6)
        self.label = QLabel()
        lay.addWidget(self.bar)
        lay.addWidget(self.label)
        self.bar.hide()

    def show_state(self, text: str, level: str, tooltip: str, fill: float) -> None:
        from . import theme
        t = theme.current()
        color = LEVEL_COLORS.get(level) or (t.muted if level == "unknown" else t.accent)
        self.bar.setStyleSheet(f"QProgressBar {{ background: {t.border}; border: none; border-radius: 3px; }}"
                               f" QProgressBar::chunk {{ background: {color}; border-radius: 3px; }}")
        self.bar.setValue(int(fill * 1000))
        self.bar.setVisible(level != "unknown")
        self.label.setText(text)
        self.label.setStyleSheet(f"color: {LEVEL_COLORS[level]};" if LEVEL_COLORS.get(level) else "")
        self.setToolTip(tooltip)

    def clear(self) -> None:
        self.bar.hide()
        self.label.setText("")
        self.setToolTip("")

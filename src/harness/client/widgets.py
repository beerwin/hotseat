"""Small widgets shared by the main window and the Options dialog."""

from __future__ import annotations

import re

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication, QLabel, QSizePolicy, QStyle, QStyledItemDelegate, QStyleOptionViewItem,
)


MONO_FAMILIES = ["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"]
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
        painter.setPen(pal.highlightedText().color() if selected else pal.text().color())
        painter.setFont(title_font)
        painter.drawText(r.left(), r.top() + fm.ascent(),
                         fm.elidedText(index.data(self.TITLE) or "", Qt.ElideRight, r.width()))
        painter.setFont(small)
        painter.setPen(pal.highlightedText().color() if selected else pal.placeholderText().color())
        painter.drawText(r.left(), r.top() + fm.height() + 2 + fm_small.ascent(),
                         fm_small.elidedText(index.data(self.DETAIL) or "", Qt.ElideRight, r.width()))
        painter.restore()

    def sizeHint(self, option, index):
        return QSize(option.rect.width(), QFontMetrics(option.font).height() * 2 + 14)

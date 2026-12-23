"""The client's look: light and dark palettes, a stylesheet, and the code colour themes.

Fusion is the base style everywhere (Qt's Windows 11 style needs the Segoe Fluent Icons font that
Windows 10 lacks); the palettes follow JetBrains' new UI: neutral greys and one blue accent.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Theme:
    dark: bool
    window: str        # chrome: toolbar, sidebar, status bar
    base: str          # content: chat, editors, inputs
    alt: str           # hover, alternating rows
    border: str
    text: str
    muted: str
    accent: str
    accent_hover: str
    accent_text: str
    accent_soft: str   # selection behind normal text
    code_bg: str       # code blocks in rendered Markdown
    user_bg: str       # your messages in the chat
    added: str         # diff lines
    removed: str


LIGHT = Theme(False, window="#f7f8fa", base="#ffffff", alt="#eef0f3", border="#dfe1e5", text="#1e1f22",
              muted="#6c707e", accent="#3574f0", accent_hover="#2c64d6", accent_text="#ffffff",
              accent_soft="#d4e2ff", code_bg="#f2f3f5", user_bg="#edf3ff", added="#e6f4ea", removed="#fdecec")
DARK = Theme(True, window="#2b2d30", base="#1e1f22", alt="#35373b", border="#3e4045", text="#dfe1e5",
             muted="#8b8e94", accent="#3574f0", accent_hover="#4a83f2", accent_text="#ffffff",
             accent_soft="#2e436e", code_bg="#2b2d30", user_bg="#25324d", added="#1f3324", removed="#3d2224")

_current = LIGHT


def current() -> Theme:
    return _current


def system_is_dark() -> bool:
    app = QApplication.instance()
    return bool(app) and app.styleHints().colorScheme() == Qt.ColorScheme.Dark


def palette_for(t: Theme) -> QPalette:
    p = QPalette()
    c = QColor
    for group in (QPalette.Active, QPalette.Inactive):
        p.setColor(group, QPalette.Window, c(t.window))
        p.setColor(group, QPalette.WindowText, c(t.text))
        p.setColor(group, QPalette.Base, c(t.base))
        p.setColor(group, QPalette.AlternateBase, c(t.alt))
        p.setColor(group, QPalette.Text, c(t.text))
        p.setColor(group, QPalette.Button, c(t.base))
        p.setColor(group, QPalette.ButtonText, c(t.text))
        p.setColor(group, QPalette.Highlight, c(t.accent))
        p.setColor(group, QPalette.HighlightedText, c(t.accent_text))
        p.setColor(group, QPalette.ToolTipBase, c(t.window))
        p.setColor(group, QPalette.ToolTipText, c(t.text))
        p.setColor(group, QPalette.PlaceholderText, c(t.muted))
        p.setColor(group, QPalette.Link, c(t.accent))
        p.setColor(group, QPalette.Mid, c(t.border))
        p.setColor(group, QPalette.Midlight, c(t.alt))
        p.setColor(group, QPalette.Dark, c(t.border))
        p.setColor(group, QPalette.Light, c(t.base))
        p.setColor(group, QPalette.Shadow, c("#000000"))
    for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
        p.setColor(QPalette.Disabled, role, c(t.muted))
    p.setColor(QPalette.Disabled, QPalette.Base, c(t.window))
    p.setColor(QPalette.Disabled, QPalette.Button, c(t.window))
    p.setColor(QPalette.Disabled, QPalette.Highlight, c(t.border))
    return p


def _arrows(t: Theme) -> dict[str, str]:
    """Small SVG arrows in the theme's colour (stylesheet-styled spin boxes and combo boxes need
    their own arrow images). Written once per colour to the workspace's temp folder."""
    import tempfile
    from pathlib import Path

    try:
        from ..config import load_config
        folder = load_config(None).temp_path / "theme"
    except Exception:                    # no readable settings: the system's temp folder
        folder = Path(tempfile.gettempdir()) / "hotseat-theme"
    folder.mkdir(parents=True, exist_ok=True)
    shapes = {"down": "M1 3 L5 7 L9 3", "up": "M1 7 L5 3 L9 7"}
    out = {}
    for name, d in shapes.items():
        f = folder / f"{name}-{t.muted.strip('#')}.svg"
        if not f.exists():
            f.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">'
                         f'<path d="{d}" fill="none" stroke="{t.muted}" stroke-width="1.6" '
                         f'stroke-linecap="round" stroke-linejoin="round"/></svg>', encoding="utf-8")
        out[name] = f.as_posix()
    return out


def stylesheet(t: Theme) -> str:
    a = _arrows(t)
    return f"""
QComboBox, QSpinBox, QDoubleSpinBox {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 6px;
    padding: 3px 8px; min-height: 20px; selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t.muted}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t.accent}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{ background: {t.window}; color: {t.muted}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url({a['down']}); width: 10px; height: 10px; }}
QComboBox QAbstractItemView {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 6px; padding: 4px;
    selection-background-color: {t.accent_soft}; selection-color: {t.text}; outline: none; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right;
    width: 20px; border: none; border-top-right-radius: 6px; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right;
    width: 20px; border: none; border-bottom-right-radius: 6px; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {t.alt}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({a['up']}); width: 8px; height: 8px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({a['down']}); width: 8px; height: 8px; }}
QCheckBox {{ spacing: 8px; }}
QTabBar::close-button {{ subcontrol-position: right; }}

QToolBar {{ background: {t.window}; border: none; border-bottom: 1px solid {t.border}; padding: 4px 6px; spacing: 4px; }}
QToolBar QToolButton {{ border: none; border-radius: 6px; padding: 5px 10px; }}
QToolBar QToolButton:hover {{ background: {t.alt}; }}
QToolBar QToolButton {{ padding: 6px; }}
QToolBar QToolButton:pressed {{ background: {t.border}; }}
QToolBar QToolButton:checked {{ background: {t.accent_soft}; }}
QToolBar QToolButton:disabled {{ color: {t.muted}; }}
QToolBar::separator {{ background: {t.border}; width: 1px; margin: 6px 6px; }}
QStatusBar {{ background: {t.window}; border-top: 1px solid {t.border}; color: {t.muted}; }}
QStatusBar QLabel {{ color: {t.muted}; padding: 0 8px; }}
QSplitter::handle {{ background: {t.border}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}

QPushButton {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 6px; padding: 5px 14px; min-height: 18px; }}
QPushButton:hover {{ background: {t.alt}; }}
QPushButton:pressed {{ background: {t.border}; }}
QPushButton:disabled {{ color: {t.muted}; background: {t.window}; }}
QPushButton[primary="true"] {{ background: {t.accent}; color: {t.accent_text}; border: 1px solid {t.accent}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {t.accent_hover}; border-color: {t.accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {t.border}; border-color: {t.border}; color: {t.muted}; }}

QLineEdit {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 6px; padding: 5px 8px;
    selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
QLineEdit:focus {{ border: 1px solid {t.accent}; }}
QLineEdit:disabled {{ background: {t.window}; color: {t.muted}; }}
QDialog QPlainTextEdit {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 6px; padding: 4px; }}
QDialog QPlainTextEdit:focus {{ border: 1px solid {t.accent}; }}
QLabel#reviewWarn {{ color: {"#f0b45a" if t.dark else "#9a5b00"}; background: {"#3a2f1c" if t.dark else "#fff4e0"};
    border: 1px solid {"#6b5226" if t.dark else "#f0c987"}; border-radius: 6px; padding: 6px 8px; }}
QFrame#composer {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 12px; }}
QFrame#composer[focused="true"] {{ border: 1px solid {t.accent}; }}
QPlainTextEdit#message {{ background: transparent; border: none; padding: 2px;
    selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
QPushButton#send {{ background: {t.accent}; border: none; border-radius: 17px; padding: 0;
    min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px; }}
QPushButton#send:hover {{ background: {t.accent_hover}; }}
QPushButton#send:disabled {{ background: {t.border}; }}
QPushButton#send[mode="stop"] {{ background: #e5484d; }}
QPushButton#send[mode="stop"]:hover {{ background: #d13438; }}
QToolButton#composerTool {{ border: none; border-radius: 6px; padding: 3px 8px; color: {t.muted}; }}
QToolButton#composerTool:hover {{ background: {t.alt}; color: {t.text}; }}
QToolButton#composerTool:disabled {{ color: {t.border}; }}
QFrame#searchRow {{ background: {t.alt}; border-radius: 8px; }}
QFrame#searchRow QLineEdit {{ border: none; background: transparent; padding: 3px 4px; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {t.muted}; border: none; border-bottom: 2px solid transparent;
    padding: 6px 12px; margin-right: 2px; }}
QTabBar::tab:hover {{ color: {t.text}; background: {t.alt}; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ color: {t.text}; border-bottom: 2px solid {t.accent}; }}

QTreeView, QListWidget {{ background: {t.window}; border: none; outline: none; }}
QTreeView::item, QListWidget::item {{ padding: 3px 4px; border-radius: 6px; }}
QTreeView::item:hover, QListWidget::item:hover {{ background: {t.alt}; }}
QTreeView::item:selected, QListWidget::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
QTreeWidget#optionsTree {{ background: {t.window}; border: none; border-right: 1px solid {t.border}; padding-right: 6px; }}
QTreeWidget#optionsTree::item {{ padding: 4px 6px; }}
QTreeWidget#optionsTree::branch {{ background: {t.window}; }}
QTableView::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}

QTextBrowser {{ border: none; selection-background-color: {t.accent_soft}; selection-color: {t.text}; }}
QScrollArea {{ border: none; }}
QGroupBox {{ border: 1px solid {t.border}; border-radius: 8px; margin-top: 0; padding: 8px 6px 4px 6px; background: {t.base}; }}
QLabel#section {{ font-size: 13pt; font-weight: 600; padding: 14px 2px 6px 2px; }}
QLabel#pageTitle {{ font-size: 13pt; font-weight: 600; padding: 2px 2px 6px 2px; }}
QFrame#chip {{ background: {t.alt}; border: 1px solid {t.border}; border-radius: 8px; }}
QFrame#review {{ background: {t.window}; border: 1px solid {t.border}; border-radius: 8px; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {t.border}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QMenuBar {{ background: {t.window}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 4px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {t.alt}; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 8px; }}
QMenu::icon {{ padding-left: 8px; }}
QMenu {{ background: {t.base}; border: 1px solid {t.border}; border-radius: 8px; padding: 4px; }}
QMenu::item {{ padding: 5px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {t.accent_soft}; color: {t.text}; }}
QToolTip {{ background: {t.window}; color: {t.text}; border: 1px solid {t.border}; padding: 4px 6px; }}
"""


def apply(mode: str = "system") -> Theme:
    """mode: system | light | dark. Sets the style, palette, stylesheet and font of the app."""
    global _current
    app = QApplication.instance()
    dark = system_is_dark() if mode == "system" else mode == "dark"
    _current = DARK if dark else LIGHT
    if app is None:
        return _current
    app.setStyle("Fusion")
    app.setPalette(palette_for(_current))
    if "Segoe UI" in QFontDatabase.families():
        app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(stylesheet(_current))
    return _current


# ---- code colours ------------------------------------------------------------------------

CODE_THEMES = ["auto", "github-dark", "one-dark", "dracula", "nord", "monokai", "solarized-dark",
               "gruvbox-dark", "xcode", "solarized-light", "gruvbox-light", "vs"]


def _github_light():
    from pygments.style import Style
    from pygments.token import (
        Comment, Error, Generic, Keyword, Name, Number, Operator, Punctuation, String, Token,
    )

    class GitHubLight(Style):  # GitHub's Primer light colours
        name = "github-light"
        background_color = "#ffffff"
        highlight_color = "#f2f6fc"
        styles = {
            Token: "#1f2328", Punctuation: "#1f2328", Comment: "italic #6e7781", Comment.Preproc: "#cf222e",
            Keyword: "#cf222e", Keyword.Constant: "#0550ae", Keyword.Type: "#cf222e", Operator.Word: "#cf222e",
            Name.Builtin: "#0550ae", Name.Builtin.Pseudo: "#0550ae", Name.Function: "#8250df",
            Name.Function.Magic: "#8250df", Name.Class: "#953800", Name.Decorator: "#8250df",
            Name.Tag: "#116329", Name.Attribute: "#0550ae", Name.Constant: "#0550ae",
            Name.Variable: "#953800", Name.Exception: "#953800", Name.Label: "#953800",
            String: "#0a3069", String.Doc: "#0a3069", String.Escape: "#0550ae", String.Regex: "#116329",
            Number: "#0550ae", Generic.Heading: "bold #0550ae", Generic.Subheading: "bold #0550ae",
            Generic.Emph: "italic", Generic.Strong: "bold", Generic.Inserted: "#116329",
            Generic.Deleted: "#82071e", Generic.Prompt: "#6e7781", Error: "#82071e",
        }
    return GitHubLight


def code_style(name: str = "auto"):
    """The Pygments style for code. "auto": GitHub light or dark, matching the app."""
    from pygments.styles import get_style_by_name

    if name == "auto":
        return get_style_by_name("github-dark") if _current.dark else _github_light()
    try:
        return get_style_by_name(name)
    except Exception:
        return code_style("auto")


def code_colors(name: str = "auto") -> dict:
    """Editor colours for a code theme: background, text, current line, gutter."""
    from pygments.token import Token

    style = code_style(name)
    t = _current
    if name == "auto":  # sit on the app's own background
        bg, line = t.base, t.alt if not t.dark else "#26282b"
    else:
        bg = style.background_color or t.base
        line = style.highlight_color or t.alt
    text = (style.style_for_token(Token).get("color") or "").strip("#")
    fg = f"#{text}" if text else t.text
    dark_bg = QColor(bg).lightness() < 128
    return {"bg": bg, "fg": fg, "line": line, "gutter": t.muted if dark_bg == t.dark else ("#6e7681" if dark_bg else "#8c959f"),
            "gutter_current": fg}

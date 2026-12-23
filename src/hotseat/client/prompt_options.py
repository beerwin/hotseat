"""Options › Models › System prompts: the default system prompt and one per model, kept in prompts.yaml.

Hotseat adds them to chat requests after the caller's own system prompt, and reads the file again
when it changes, so saving needs no restart."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit, QSplitter, QVBoxLayout, QWidget,
)
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap
from ruamel.yaml.scalarstring import LiteralScalarString

from ..prompts import parse_prompts
from .widgets import Hint, TwoLineDelegate

HEADER = ("# System prompts Hotseat adds to chat requests, after the caller's own system prompt.\n"
          "# `default` is for every model without its own; a model's own prompt replaces it.\n"
          "# Read again when this file changes: edits apply to the next request.\n")


def _yaml() -> YAML:
    y = YAML()
    y.indent(mapping=2, sequence=4, offset=2)
    y.width = 4096
    return y


def _scalar(text: str):
    """Multi-line prompts as `|` blocks, so the file stays readable."""
    text = text.strip()
    return LiteralScalarString(text + "\n") if "\n" in text else text


def _panel(title: str, hint: str) -> tuple[QWidget, QGroupBox]:
    panel = QWidget()
    lay = QVBoxLayout(panel)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    lay.addWidget(QLabel(title, objectName="section"))
    lay.addWidget(Hint(hint))
    box = QGroupBox()
    lay.addWidget(box, 1)
    return panel, box


class PromptDoc:
    """prompts.yaml read for editing: comments and unknown keys are kept when it is saved."""

    def __init__(self, path: Path, data: CommentedMap):
        self.path, self.data = Path(path), data

    @classmethod
    def load(cls, path: Path) -> "PromptDoc":
        path = Path(path)
        if not path.exists():
            return cls(path, CommentedMap())
        text = path.read_text(encoding="utf-8")
        parse_prompts(text)                                   # validates; raises on a broken file
        data = _yaml().load(text)
        return cls(path, data if isinstance(data, CommentedMap) else CommentedMap())

    def default(self) -> str:
        return str(self.data.get("default") or "").strip()

    def models(self) -> dict[str, str]:
        m = self.data.get("models") or {}
        return {str(k): str(v or "").strip() for k, v in m.items()} if isinstance(m, dict) else {}

    def save(self, default: str, models: dict[str, str]) -> None:
        if "default" in self.data or default.strip():
            self.data["default"] = _scalar(default)
        own = {k: v.strip() for k, v in models.items() if v.strip()}
        section = self.data.get("models")
        if not isinstance(section, CommentedMap):
            section = CommentedMap()
        for k in [k for k in section if str(k) not in own]:
            del section[k]
        for k, v in own.items():
            if str(section.get(k) or "").strip() != v:
                section[k] = _scalar(v)
        if section or "models" in self.data:
            self.data["models"] = section
        header = not self.data.ca.comment              # a new file (or one without a top comment)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            if header:
                f.write(HEADER)
            _yaml().dump(self.data, f)


class PromptsTab(QWidget):
    """A default prompt, then a list of the main models with each one's own prompt."""

    def __init__(self, doc: PromptDoc, model_ids: list[str], parent=None):
        super().__init__(parent)
        self.doc = doc
        self._initial = (doc.default(), {k: v for k, v in doc.models().items() if v})
        self.prompts: dict[str, str] = dict(self._initial[1])
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(Hint(f"The harness adds these to every chat request (the desktop client, Claude Code, other "
                           f"tools) after the caller's own system prompt, for the model it picked or the one asked "
                           f"for. Saved changes apply to the next request, no restart. Image models have "
                           f"their own: Image models › Added to prompts. File: {doc.path}"))

        dpanel, dbox = _panel("Default", "For every model without its own prompt. Empty: none.")
        dl = QVBoxLayout(dbox)
        self.default_edit = QPlainTextEdit(objectName="default_prompt")
        self.default_edit.setPlaceholderText("e.g. Answer in English. Keep answers short.")
        self.default_edit.setPlainText(self._initial[0])
        self.default_edit.textChanged.connect(self._refresh_details)
        dl.addWidget(self.default_edit)

        mpanel, mbox = _panel("Per model", "A model's own prompt replaces the default for that model. "
                                           "Empty: the default.")
        ml = QHBoxLayout(mbox)
        self.list = QListWidget()
        self.list.setItemDelegate(TwoLineDelegate(self.list))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        known = list(dict.fromkeys(model_ids))
        extra = [k for k in self.prompts if k not in known]  # prompts for models not in the list: kept
        for mid in known + extra:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, mid)
            item.setData(TwoLineDelegate.TITLE, mid + ("" if mid in known else "  (not in the model list)"))
            self.list.addItem(item)
        self.model_edit = QPlainTextEdit(objectName="model_prompt")
        self.model_edit.textChanged.connect(self._model_edited)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.list)
        split.addWidget(self.model_edit)
        split.setSizes([260, 700])
        ml.addWidget(split)
        self.list.currentRowChanged.connect(self._select)

        outer = QSplitter(Qt.Vertical)
        outer.addWidget(dpanel)
        outer.addWidget(mpanel)
        outer.setSizes([220, 420])
        lay.addWidget(outer, 1)
        self._refresh_details()
        if self.list.count():
            self.list.setCurrentRow(0)
        else:
            self.model_edit.setEnabled(False)
            self.model_edit.setPlaceholderText("No models in the model list yet.")

    def current_model(self) -> str | None:
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _select(self, _row: int) -> None:
        mid = self.current_model()
        self.model_edit.blockSignals(True)
        self.model_edit.setPlainText(self.prompts.get(mid, "") if mid else "")
        self.model_edit.blockSignals(False)
        self.model_edit.setPlaceholderText(f"Empty: {mid} uses the default prompt." if mid else "")

    def _model_edited(self) -> None:
        mid = self.current_model()
        if not mid:
            return
        text = self.model_edit.toPlainText()
        if text.strip():
            self.prompts[mid] = text
        else:
            self.prompts.pop(mid, None)
        self._refresh_details()

    def _refresh_details(self) -> None:
        has_default = bool(self.default_edit.toPlainText().strip())
        for i in range(self.list.count()):
            item = self.list.item(i)
            own = self.prompts.get(item.data(Qt.UserRole), "").strip()
            item.setData(TwoLineDelegate.DETAIL, "own: " + own.splitlines()[0] if own else
                         ("uses the default" if has_default else "no prompt"))

    def values(self) -> tuple[str, dict[str, str]]:
        return (self.default_edit.toPlainText().strip(),
                {k: v.strip() for k, v in self.prompts.items() if v.strip()})

    def changed(self) -> bool:
        return self.values() != self._initial

    def save(self) -> None:
        default, models = self.values()
        self.doc.save(default, models)
        self._initial = (default, dict(models))

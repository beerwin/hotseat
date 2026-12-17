"""Saved conversations: one JSON file per chat, so they survive restarts of the client."""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

VERSION = 1


@dataclass
class ChatInfo:
    id: str
    title: str
    workspace: str
    updated: float


def new_chat_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def app_dir() -> Path:
    """The client's own folder: chats, MCP servers, skills, logs.
    Windows %APPDATA%, macOS ~/Library/Application Support, Linux $XDG_DATA_HOME or ~/.local/share."""
    home = Path.home()
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or home / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = home / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    folder, old = base / "hotseat", base / "local-model-harness"   # the project's old name
    if not folder.exists() and old.is_dir():
        try:
            old.rename(folder)                    # chats, MCP servers and skills move with it
        except OSError:
            return old                            # in use: keep using it this time
    return folder


def default_dir() -> Path:
    return app_dir() / "chats"


class ChatStore:
    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder or default_dir())

    def _path(self, chat_id: str) -> Path:
        if not chat_id or any(c in chat_id for c in "/\\:"):
            raise ValueError(f"bad chat id {chat_id!r}")
        return self.folder / f"{chat_id}.json"

    def save(self, chat: dict) -> None:
        """chat: id, title, workspace, messages (the model's history), entries (the transcript), ..."""
        self.folder.mkdir(parents=True, exist_ok=True)
        data = dict(chat, version=VERSION, updated=time.time())
        data.setdefault("created", data["updated"])
        path = self._path(chat["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)  # never leave a half-written chat

    def load(self, chat_id: str) -> dict:
        return json.loads(self._path(chat_id).read_text(encoding="utf-8"))

    def rename(self, chat_id: str, title: str) -> None:
        """Change a chat's title without moving it up the list (its time stays)."""
        path = self._path(chat_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        data["title"] = title
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def delete(self, chat_id: str) -> None:
        self._path(chat_id).unlink(missing_ok=True)

    def list(self, workspace: str | None = None) -> list[ChatInfo]:
        """Newest first; only chats of `workspace` when given."""
        out = []
        if not self.folder.is_dir():
            return out
        want = os.path.normcase(os.path.normpath(workspace)) if workspace else None
        for f in self.folder.glob("*.json"):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ws = d.get("workspace", "")
            if want and os.path.normcase(os.path.normpath(ws)) != want:
                continue
            out.append(ChatInfo(d.get("id", f.stem), d.get("title") or "(untitled)", ws, d.get("updated", 0)))
        return sorted(out, key=lambda c: c.updated, reverse=True)


def title_for(text: str, limit: int = 60) -> str:
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"

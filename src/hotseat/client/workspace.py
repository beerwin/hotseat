"""File access for the client's model, confined to one workspace folder.

Reads happen directly. Writes are two-step: `prepare_write` / `prepare_edit` return a `Change`
(with a diff) that the user can look at, and `apply` writes it, refusing if the file changed on
disk in between.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

# The model's own working files, inside the open folder (its file tools reach nothing outside):
# SCRATCH is emptied when a task ends; KEEP holds helper scripts worth reusing in this project.
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".avif"})
HOTSEAT_DIR = ".hotseat"
SCRATCH = f"{HOTSEAT_DIR}/tmp"
KEEP = f"{HOTSEAT_DIR}/scripts"

SKIP_DIRS = {
    HOTSEAT_DIR, ".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".idea", ".vs", "dist", "build", "bin", "obj",
}
MAX_READ_BYTES = 2_000_000


class WorkspaceError(Exception):
    """A tool call the workspace refuses; the message goes back to the model."""


@dataclass
class Change:
    path: str               # relative to the workspace, with forward slashes
    abs_path: Path
    old: str | None         # None: the file does not exist yet
    new: str
    newline: str = "\n"     # line ending to write with (kept from the existing file)
    warnings: list = field(default_factory=list, compare=False)  # safety check: why it must be reviewed

    @property
    def created(self) -> bool:
        return self.old is None

    @property
    def diff(self) -> str:
        old_lines = (self.old or "").splitlines(keepends=True)
        new_lines = self.new.splitlines(keepends=True)
        lines = difflib.unified_diff(
            old_lines, new_lines,
            fromfile="/dev/null" if self.created else f"a/{self.path}", tofile=f"b/{self.path}",
        )
        return "".join(line if line.endswith("\n") else line + "\n" for line in lines)

    @property
    def stats(self) -> tuple[int, int]:
        added = removed = 0
        for line in self.diff.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                added += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed += 1
        return added, removed

    @property
    def summary(self) -> str:
        added, removed = self.stats
        verb = "create" if self.created else "edit"
        return f"{verb} {self.path} (+{added} -{removed})"


class Workspace:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"{root} is not a folder")

    # ---- the model's scratch folder ----------------------------------------

    def is_scratch(self, path: str) -> bool:
        rel = path.replace("\\", "/").lower()
        while rel.startswith("./"):
            rel = rel[2:]
        return rel == SCRATCH or rel.startswith(SCRATCH + "/")

    def prepare_scratch(self) -> None:
        """Make sure git ignores .hotseat/ (via .git/info/exclude, leaving .gitignore alone)."""
        old, new = self.root / ".harness", self.root / HOTSEAT_DIR     # the folder's old name
        if old.is_dir() and not new.exists():
            try:
                old.rename(new)                   # kept helper scripts come along
            except OSError:
                pass
        exclude = self.root / ".git" / "info" / "exclude"
        if not (self.root / ".git").is_dir():
            return
        try:
            text = exclude.read_text(encoding="utf-8") if exclude.exists() else ""
            if f"/{HOTSEAT_DIR}/" not in text.split():
                exclude.parent.mkdir(parents=True, exist_ok=True)
                exclude.write_text(text + ("" if not text or text.endswith("\n") else "\n")
                                   + f"# Hotseat client's working files\n/{HOTSEAT_DIR}/\n", encoding="utf-8")
        except OSError:
            pass

    def clear_scratch(self) -> None:
        """Delete the scratch folder (a file still open elsewhere stays until next time)."""
        import shutil
        scratch = self.root / SCRATCH
        if scratch.is_dir():
            shutil.rmtree(scratch, ignore_errors=True)

    def kept_scripts(self) -> list[str]:
        keep = self.root / KEEP
        return sorted(p.relative_to(keep).as_posix() for p in keep.rglob("*") if p.is_file()) if keep.is_dir() else []

    # ---- paths -----------------------------------------------------------

    def resolve(self, path: str | None) -> Path:
        raw = (path or ".").strip() or "."
        p = Path(raw)
        p = (p if p.is_absolute() else self.root / p).resolve()
        if p != self.root and self.root not in p.parents:
            raise WorkspaceError(f"{raw} is outside the workspace ({self.root})")
        return p

    def rel(self, p: Path) -> str:
        r = p.relative_to(self.root).as_posix()
        return r or "."

    # ---- reading ---------------------------------------------------------

    def list_files(self, path: str = ".", recursive: bool = False, limit: int = 400) -> str:
        base = self.resolve(path)
        if not base.is_dir():
            raise WorkspaceError(f"{path} is not a folder")
        out: list[str] = []
        if recursive:
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                d = Path(dirpath)
                for f in sorted(filenames):
                    out.append(self.rel(d / f))
                    if len(out) >= limit:
                        return "\n".join(out) + f"\n... (stopped at {limit} entries)"
        else:
            for child in sorted(base.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower())):
                out.append(self.rel(child) + ("/" if child.is_dir() else ""))
                if len(out) >= limit:
                    return "\n".join(out) + f"\n... (stopped at {limit} entries)"
        return "\n".join(out) if out else "(empty folder)"

    def _not_text(self, p: Path) -> None:
        """Models try to open attachments whose contents they were already given: say so."""
        from .media import AUDIO_SUFFIXES, VIDEO_SUFFIXES
        suffix = p.suffix.lower()
        kind = ("an audio" if suffix in AUDIO_SUFFIXES else "a video" if suffix in VIDEO_SUFFIXES
                else "an image" if suffix in _IMAGE_SUFFIXES else None)
        if kind:
            what = {"an audio": "its sound is", "a video": "its frames and sound are"}.get(kind, "it is")
            raise WorkspaceError(f"{self.rel(p)} is {kind} file and can't be read as text. If it was attached to a "
                                 f"message, {what} already in the conversation: answer from that. Otherwise open "
                                 f"it with open_media (without that tool, ask the user to attach it).")

    def _read_text(self, p: Path) -> tuple[str, str]:
        """Text with \\n line endings, and the file's own line ending."""
        if not p.is_file():
            raise WorkspaceError(f"{self.rel(p)} does not exist or is not a file")
        if p.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError(f"{self.rel(p)} is larger than {MAX_READ_BYTES // 1_000_000} MB")
        raw = p.read_bytes()
        if b"\0" in raw[:8192]:
            raise WorkspaceError(f"{self.rel(p)} is a binary file")
        text = raw.decode("utf-8", errors="replace")
        newline = "\r\n" if "\r\n" in text else "\n"
        return text.replace("\r\n", "\n"), newline

    def read_file(self, path: str, offset: int = 1, limit: int = 2000) -> str:
        p = self.resolve(path)
        self._not_text(p)
        text, _ = self._read_text(p)
        lines = text.split("\n")
        if text.endswith("\n"):
            lines.pop()
        start = max(1, int(offset or 1))
        end = min(len(lines), start - 1 + max(1, int(limit or 2000)))
        body = "\n".join(lines[start - 1:end])
        if start == 1 and end == len(lines):
            return body if body else "(empty file)"
        return f"[lines {start}-{end} of {len(lines)}]\n{body}"

    def search(self, pattern: str, path: str = ".", glob: str | None = None, limit: int = 200) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise WorkspaceError(f"invalid regular expression: {e}") from e
        base = self.resolve(path)
        files = [base] if base.is_file() else []
        if base.is_dir():
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
                files += [Path(dirpath) / f for f in sorted(filenames)]
        hits: list[str] = []
        for f in files:
            if glob and not fnmatch.fnmatch(f.name, glob):
                continue
            try:
                text, _ = self._read_text(f)
            except WorkspaceError:
                continue
            for n, line in enumerate(text.split("\n"), 1):
                if rx.search(line):
                    hits.append(f"{self.rel(f)}:{n}: {line.strip()[:200]}")
                    if len(hits) >= limit:
                        return "\n".join(hits) + f"\n... (stopped at {limit} matches)"
        return "\n".join(hits) if hits else "no matches"

    # ---- writing ---------------------------------------------------------

    def prepare_write(self, path: str, content: str, append: bool = False) -> Change:
        p = self.resolve(path)
        if p.is_dir():
            raise WorkspaceError(f"{path} is a folder")
        old, newline = self._read_text(p) if p.exists() else (None, "\n")
        content = content.replace("\r\n", "\n")
        if append and old:
            content = old + ("" if old.endswith("\n") or content.startswith("\n") else "\n") + content
        return Change(self.rel(p), p, old, content, newline)

    def prepare_edit(self, path: str, old_text: str, new_text: str, replace_all: bool = False) -> Change:
        p = self.resolve(path)
        text, newline = self._read_text(p)
        old_text = old_text.replace("\r\n", "\n")
        new_text = new_text.replace("\r\n", "\n")
        if not old_text:
            raise WorkspaceError("old_text is empty; use write_file to create or replace a whole file")
        count = text.count(old_text)
        if count == 0:
            raise WorkspaceError(f"old_text was not found in {self.rel(p)}; read the file again and copy the text exactly")
        if count > 1 and not replace_all:
            raise WorkspaceError(f"old_text occurs {count} times in {self.rel(p)}; include more surrounding lines "
                                 "to make it unique, or set replace_all")
        new = text.replace(old_text, new_text) if replace_all else text.replace(old_text, new_text, 1)
        return Change(self.rel(p), p, text, new, newline)

    def apply(self, change: Change) -> str:
        p = change.abs_path
        current = self._read_text(p)[0] if p.exists() else None
        if current != change.old:
            raise WorkspaceError(f"{change.path} changed on disk since the change was prepared; read it again")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8", newline=change.newline) as f:
            f.write(change.new)
        added, removed = change.stats
        return f"{'created' if change.created else 'edited'} {change.path} (+{added} -{removed})"

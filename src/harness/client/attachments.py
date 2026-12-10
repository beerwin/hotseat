"""Files and images attached to a message (dropped, pasted or picked with the paperclip).

Text files are put into the message as fenced code. Images are sent as OpenAI image parts
(base64 data URLs); the harness then routes the chat to a vision model.
"""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import asdict, dataclass
from pathlib import Path

from functools import lru_cache

from .workspace import Workspace, WorkspaceError

# Qt is imported inside the functions that handle images, so the agent (which only needs
# text_of / has_images) stays free of GUI dependencies.

MAX_TEXT_BYTES = 256 * 1024      # ~70k tokens: more would crowd out the conversation
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_SIDE = 1568            # bigger images are scaled down: same detail for the model, fewer tokens
THUMB_SIDE = 160


@lru_cache(maxsize=1)
def image_suffixes() -> frozenset:
    from PySide6.QtGui import QImageReader
    return frozenset({"." + bytes(f).decode().lower() for f in QImageReader.supportedImageFormats()} - {".svg", ".svgz"})


class AttachError(Exception):
    """Why a file can't be attached; shown to the user."""


@dataclass
class Attachment:
    name: str
    kind: str              # text | image
    size: int              # bytes of the original
    rel: str = ""          # path inside the workspace, if it is there
    text: str = ""         # text files
    data_url: str = ""     # images, as sent to the model
    thumb: str = ""        # images: small PNG, base64, for the chat

    def meta(self) -> dict:
        """What the chat transcript keeps (no file contents)."""
        d = asdict(self)
        d.pop("text")
        d.pop("data_url")
        return d


def human_size(n: int) -> str:
    return f"{n} B" if n < 1024 else f"{n / 1024:.0f} KB" if n < 1024 ** 2 else f"{n / 1024 ** 2:.1f} MB"


def _png_b64(img) -> str:
    from PySide6.QtCore import QBuffer, QIODevice
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return base64.b64encode(bytes(buf.data())).decode()


def _encode_image(img) -> tuple[str, str]:
    """(data URL for the model, thumbnail) from a loaded QImage."""
    from PySide6.QtCore import QBuffer, QIODevice, Qt
    if max(img.width(), img.height()) > MAX_IMAGE_SIDE:
        img = img.scaled(MAX_IMAGE_SIDE, MAX_IMAGE_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    if img.hasAlphaChannel():
        img.save(buf, "PNG")
        mime = "image/png"
    else:  # photos and screenshots: JPEG is a fraction of the size
        img.save(buf, "JPEG", 90)
        mime = "image/jpeg"
    data = base64.b64encode(bytes(buf.data())).decode()
    thumb = img.scaled(THUMB_SIDE, THUMB_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    return f"data:{mime};base64,{data}", _png_b64(thumb)


def from_image(img, name: str) -> Attachment:
    """A pasted image (no file)."""
    if img.isNull():
        raise AttachError("the clipboard image is empty")
    url, thumb = _encode_image(img)
    return Attachment(name, "image", len(url) * 3 // 4, data_url=url, thumb=thumb)


def from_file(path: str | Path, workspace: Workspace | None = None) -> Attachment:
    p = Path(path).resolve()
    if p.is_dir():
        raise AttachError(f"{p.name} is a folder; attach files, or ask about the folder by name")
    if not p.is_file():
        raise AttachError(f"{p} does not exist")
    size = p.stat().st_size
    rel = ""
    if workspace is not None:
        try:
            rel = workspace.rel(workspace.resolve(str(p)))
        except WorkspaceError:
            rel = ""
    if p.suffix.lower() in image_suffixes():
        if size > MAX_IMAGE_BYTES:
            raise AttachError(f"{p.name} is larger than {human_size(MAX_IMAGE_BYTES)}")
        from PySide6.QtGui import QImage
        img = QImage(str(p))
        if img.isNull():
            raise AttachError(f"{p.name} can't be read as an image")
        url, thumb = _encode_image(img)
        return Attachment(p.name, "image", size, rel=rel, data_url=url, thumb=thumb)
    if size > MAX_TEXT_BYTES:
        raise AttachError(f"{p.name} is {human_size(size)}; text attachments can be up to "
                          f"{human_size(MAX_TEXT_BYTES)}" + (" (the model can read it with its tools instead)" if rel else ""))
    raw = p.read_bytes()
    if b"\0" in raw[:8192]:
        kind = mimetypes.guess_type(p.name)[0] or "binary"
        raise AttachError(f"{p.name} is a {kind} file; only text files and images can be attached")
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n")
    return Attachment(p.name, "text", size, rel=rel, text=text)


def _fence(text: str) -> str:
    fence = "```"
    while fence in text:
        fence += "`"
    return fence


def _language(name: str) -> str:
    try:
        from pygments.lexers import get_lexer_for_filename
        return get_lexer_for_filename(name).aliases[0]
    except Exception:
        return ""


def build_content(text: str, attachments: list[Attachment]):
    """The user message content: a string, or OpenAI content parts when there are images."""
    body = text.strip() or "Please look at the attached file" + ("s." if len(attachments) > 1 else ".")
    for a in attachments:
        if a.kind == "text":
            f = _fence(a.text)
            label = a.rel or a.name
            body += f"\n\nAttached file `{label}`:\n{f}{_language(a.name)}\n{a.text.rstrip()}\n{f}"
    images = [a for a in attachments if a.kind == "image"]
    if not images:
        return body
    names = ", ".join(a.rel or a.name for a in images)
    body += f"\n\n(Attached image{'s' if len(images) > 1 else ''}: {names})"
    return [{"type": "text", "text": body}] + [{"type": "image_url", "image_url": {"url": a.data_url}} for a in images]


def text_of(content) -> str:
    """The text of a message's content, whether a string or a list of parts."""
    if isinstance(content, str) or content is None:
        return content or ""
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def has_images(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)

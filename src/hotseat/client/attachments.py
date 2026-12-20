"""Files, images, audio and video attached to a message (dropped, pasted or picked with the paperclip).

Text files are put into the message as fenced code. Images are sent as OpenAI image parts
(base64 data URLs); Hotseat then routes the chat to a vision model. Audio goes as input_audio
parts (16 kHz WAV) and a video as frames plus its sound (see media.py); Hotseat routes those to
a model that hears.
"""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import asdict, dataclass
from pathlib import Path

from functools import lru_cache

from .media import (AUDIO_SUFFIXES, VIDEO_SUFFIXES, Clip, MediaError, MediaLimits, audio_part, clock,
                    prepare_audio, prepare_video)
from .workspace import Workspace, WorkspaceError

# Qt is imported inside the functions that handle images, so the agent (which only needs
# text_of / has_images) stays free of GUI dependencies.

MAX_TEXT_BYTES = 256 * 1024      # ~70k tokens: more would crowd out the conversation
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_MEDIA_BYTES = 4 * 1024 ** 3   # audio and video are converted, so only the result's size matters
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
    kind: str              # text | image | audio | video
    size: int              # bytes of the original
    rel: str = ""          # path inside the workspace, if it is there
    text: str = ""         # text files
    data_url: str = ""     # images, as sent to the model
    thumb: str = ""        # images and videos: small PNG, base64, for the chat
    duration: float = 0.0  # audio and video, seconds
    note: str = ""         # audio and video: what was sent (frames, sound, cut)
    parts: list = None     # audio and video: the content parts sent to the model

    def meta(self) -> dict:
        """What the chat transcript keeps (no file contents)."""
        d = asdict(self)
        for k in ("text", "data_url", "parts"):
            d.pop(k)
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


def _from_media(p: Path, size: int, rel: str, limits: MediaLimits, clip: Clip | None = None) -> Attachment:
    clip = clip or Clip()
    if size > MAX_MEDIA_BYTES:
        raise AttachError(f"{p.name} is larger than {human_size(MAX_MEDIA_BYTES)}")
    try:
        video = p.suffix.lower() in VIDEO_SUFFIXES
        prep = prepare_video(p, limits, clip) if video else prepare_audio(p, limits, clip)
    except MediaError as e:
        raise AttachError(str(e)) from e
    label = rel or p.name
    heard_to = clock(prep.start + limits.max_audio_s)      # where cut sound stops
    cut = "" if not prep.audio_cut else \
        f" (only {clock(prep.start)} to {heard_to})" if prep.start else f" (the first {clock(limits.max_audio_s)})"
    part = "" if clip.end is None and not prep.start else f", {clock(prep.start)} to {clock(prep.end)}"
    length = clock(prep.duration) if not part else f"{clock(prep.start)} to {clock(prep.end)} of {clock(prep.duration)}"
    clean = ", noise reduced" if clip.reduce_noise and prep.audio_wav else ""
    parts: list = []
    if prep.frames:
        thumb = ""
        if prep.audio_wav:   # first, so the model knows the frames below happen while it plays
            if prep.audio_cut:
                head = (f"[{label}: its sound track{clean}, only {clock(prep.start)} to {heard_to} (cut); the frames "
                        f"below cover {'this part of' if part else 'the whole'} video, {clock(prep.start)} to "
                        f"{clock(prep.end)}, labelled with their times]")
            else:
                head = (f"[{label}: its sound track{clean}, {clock(prep.start)} to {clock(prep.end)}; the frames below are from "
                        f"the same time span, labelled with their times]")
            parts += [{"type": "text", "text": head},
                      audio_part(prep.audio_wav)]
        for t, jpeg in prep.frames:
            parts.append({"type": "text", "text": f"[{label} at {clock(t)}]"})
            parts.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}})
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QImage
        first = QImage.fromData(prep.frames[0][1])
        if not first.isNull():
            thumb = _png_b64(first.scaled(THUMB_SIDE, THUMB_SIDE, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        note = (f"video, {length}: {len(prep.frames)} frame{'s' if len(prep.frames) > 1 else ''}, one every "
                f"{prep.interval:.3g} s, " + (f"and its sound{cut}{clean}" if prep.audio_wav else
                   "no sound" if clip.sound else "its sound was not opened"))
        return Attachment(p.name, "video", size, rel=rel, thumb=thumb, duration=prep.duration, note=note, parts=parts)
    parts = [{"type": "text", "text": f"[{label}{part}{cut}{clean}]"}, audio_part(prep.audio_wav)]
    return Attachment(p.name, "audio", size, rel=rel, duration=prep.duration,
                      note=f"audio, {length}{cut}{clean}" + ("" if clip.frames else ", only its sound was opened"),
                      parts=parts)


def from_file(path: str | Path, workspace: Workspace | None = None,
              limits: MediaLimits | None = None, clip: Clip | None = None) -> Attachment:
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
    if p.suffix.lower() in AUDIO_SUFFIXES | VIDEO_SUFFIXES:
        return _from_media(p, size, rel, limits or MediaLimits(), clip)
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
        raise AttachError(f"{p.name} is a {kind} file; only text, images, audio and video can be attached")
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


def perceive(a: Attachment) -> str:
    """What to tell the model about media in a message. Small models take a missing audio tool to mean that
    they can't hear, even with the sound in front of them (Gemma 4 E4B wrote a transcript in its thinking,
    then refused)."""
    if a.kind == "audio":
        what, sense = "Its sound is", "hear it"
    elif a.kind == "video" and not has_audio(a.parts):
        what, sense = "Its frames are", "see them"
    elif a.kind == "video":
        what, sense = "Its frames and sound are", "see and hear them"
    else:
        what, sense = "It is", "see it"
    return (f"{what} in this message and you {sense} directly: answer from that yourself. No tool is needed to "
            "transcribe, translate or describe it, and there is no need to open the file (but if you have the "
            "transcribe tool, use that for the spoken words).")


def build_content(text: str, attachments: list[Attachment]):
    """The user message content: a string, or OpenAI content parts when there are images."""
    body = text.strip() or "Please look at the attached file" + ("s." if len(attachments) > 1 else ".")
    for a in attachments:
        if a.kind == "text":
            f = _fence(a.text)
            label = a.rel or a.name
            body += f"\n\nAttached file `{label}`:\n{f}{_language(a.name)}\n{a.text.rstrip()}\n{f}"
    images = [a for a in attachments if a.kind == "image"]
    media = [a for a in attachments if a.kind in ("audio", "video")]
    if not images and not media:
        return body
    if images:
        names = ", ".join(a.rel or a.name for a in images)
        body += f"\n\n(Attached image{'s' if len(images) > 1 else ''}: {names})"
    for a in media:
        body += f"\n\n(Attached {a.rel or a.name}: {a.note}. {perceive(a)})"
    parts = [{"type": "text", "text": body}] + [{"type": "image_url", "image_url": {"url": a.data_url}} for a in images]
    for a in media:
        parts += a.parts or []
    return parts


def text_of(content) -> str:
    """The text of a message's content, whether a string or a list of parts."""
    if isinstance(content, str) or content is None:
        return content or ""
    return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")


def has_images(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)


def has_audio(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "input_audio" for p in content)


def has_media(content) -> bool:
    return has_images(content) or has_audio(content)

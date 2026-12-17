"""Turn OpenAI or Anthropic request bodies into the facts routing needs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)
_IMAGE_TYPES = {"image", "image_url", "input_image"}
_AUDIO_TYPES = {"input_audio", "audio", "audio_url"}
_VIDEO_TYPES = {"input_video", "video", "video_url"}   # decoded into frames: needs vision


@dataclass
class Features:
    requested_model: str = "auto"
    system_text: str = ""
    first_user_text: str = ""
    # The latest user message that carries real text (not only tool results), reminders stripped.
    last_prompt: str = ""
    total_chars: int = 0
    has_images: bool = False
    has_audio: bool = False
    has_tools: bool = False
    max_tokens: int | None = None

    @property
    def has_media(self) -> bool:
        """Images or audio: the model's media file (mmproj) must be loaded."""
        return self.has_images or self.has_audio

    @property
    def approx_tokens(self) -> int:
        # ~3 chars/token: deliberately pessimistic so context checks don't overflow.
        return self.total_chars // 3


def _walk(content) -> tuple[str, set, bool]:
    """Return (text, media kinds ("image", "audio"), has_plain_text) of a content value."""
    if content is None:
        return "", set(), False
    if isinstance(content, str):
        return content, set(), bool(content.strip())
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content), set(), True
    texts, media, plain = [], set(), False
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            plain = plain or bool(part.strip())
            continue
        if not isinstance(part, dict):
            continue
        t = part.get("type")
        if t in _IMAGE_TYPES or t in _VIDEO_TYPES:
            media.add("image")
        elif t in _AUDIO_TYPES:
            media.add("audio")
        elif t in ("text", "input_text"):
            texts.append(part.get("text", ""))
            plain = plain or bool(part.get("text", "").strip())
        elif t == "tool_result":
            sub, sub_media, _ = _walk(part.get("content"))
            texts.append(sub)
            media |= sub_media
        elif t == "tool_use":
            texts.append(json.dumps(part.get("input", {})))
    return "\n".join(texts), media, plain


def _strip(text: str) -> str:
    return _REMINDER.sub("", text).strip()


def _finish(f: Features, messages: list, extra_chars: int) -> Features:
    total = len(f.system_text) + extra_chars
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        text, media, plain = _walk(msg.get("content"))
        if msg.get("tool_calls"):
            text += json.dumps(msg["tool_calls"])
        total += len(text)
        f.has_images = f.has_images or "image" in media
        f.has_audio = f.has_audio or "audio" in media
        if role == "user":
            if not f.first_user_text:
                f.first_user_text = text
            if plain:
                f.last_prompt = _strip(text)
    f.total_chars = total
    return f


def features_from_openai(body: dict) -> Features:
    f = Features(requested_model=str(body.get("model") or "auto"))
    f.max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    tools = body.get("tools") or body.get("functions")
    f.has_tools = bool(tools)
    messages = body.get("messages") or []
    system = [
        _walk(m.get("content"))[0]
        for m in messages
        if isinstance(m, dict) and m.get("role") in ("system", "developer")
    ]
    f.system_text = "\n".join(system)
    rest = [m for m in messages if isinstance(m, dict) and m.get("role") not in ("system", "developer")]
    return _finish(f, rest, len(json.dumps(tools)) if tools else 0)


def features_from_anthropic(body: dict) -> Features:
    f = Features(requested_model=str(body.get("model") or "auto"))
    f.max_tokens = body.get("max_tokens")
    tools = body.get("tools")
    f.has_tools = bool(tools)
    f.system_text = _walk(body.get("system"))[0]
    return _finish(f, body.get("messages") or [], len(json.dumps(tools)) if tools else 0)

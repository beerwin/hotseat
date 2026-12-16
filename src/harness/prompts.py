"""System prompts the harness adds to chat requests: one default, and one per model that replaces it.

They live in prompts.yaml (next to harness.yaml):

    default: |
      Answer in English.
    models:
      qwen3-coder-30b-a3b: |
        Prefer small, focused changes.

The harness adds the prompt for the model it picked (or the one the request named) after the caller's
own system prompt, never replacing it. The file is read again when it changes, so edits apply to the
next request without a restart. A missing file: no prompts.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from ruamel.yaml import YAML

log = logging.getLogger("harness.prompts")


class SystemPrompts(BaseModel):
    default: str = ""
    models: dict[str, str] = Field(default_factory=dict)

    @field_validator("default", mode="before")
    @classmethod
    def _text(cls, v):
        return "" if v is None else str(v)

    @field_validator("models", mode="before")
    @classmethod
    def _model_texts(cls, v):
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("models must map model ids to prompts")
        return {str(k): "" if t is None else str(t) for k, t in v.items()}

    def for_model(self, model_id: str) -> tuple[str, str]:
        """(prompt, where from: "model" | "default" | ""): the model's own when it has one, else the default."""
        own = self.models.get(model_id, "").strip()
        if own:
            return own, "model"
        default = self.default.strip()
        return (default, "default") if default else ("", "")


def parse_prompts(text: str) -> SystemPrompts:
    data = YAML(typ="safe").load(text) or {}
    if not isinstance(data, dict):
        raise ValueError("prompts.yaml must be a mapping with `default` and `models`")
    return SystemPrompts.model_validate(data)


class PromptFile:
    """prompts.yaml, read again whenever it changes. A broken file keeps the last good prompts (and is
    logged), so a typo never stops requests."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._stamp: tuple[int, int] | None = None
        self._prompts = SystemPrompts()

    def get(self) -> SystemPrompts:
        try:
            st = self.path.stat()
        except OSError:
            self._stamp, self._prompts = None, SystemPrompts()
            return self._prompts
        stamp = (st.st_mtime_ns, st.st_size)
        if stamp != self._stamp:
            try:
                self._prompts = parse_prompts(self.path.read_text(encoding="utf-8"))
            except Exception as e:
                log.warning("can't read %s (keeping the previous system prompts): %s", self.path, e)
            self._stamp = stamp
        return self._prompts


def add_system_openai(body: dict, text: str) -> dict:
    """The prompt after the leading system message (normalize_openai has put them all there), or as one."""
    if not text:
        return body
    messages = list(body.get("messages") or [])
    first = messages[0] if messages and isinstance(messages[0], dict) else None
    if first is not None and first.get("role") in ("system", "developer"):
        content = first.get("content")
        if isinstance(content, list):
            content = [*content, {"type": "text", "text": text}]
        else:
            content = f"{content}\n\n{text}" if content else text
        messages[0] = dict(first, content=content)
    else:
        messages.insert(0, {"role": "system", "content": text})
    return dict(body, messages=messages)


def add_system_anthropic(body: dict, text: str) -> dict:
    """The prompt after the top-level system prompt (a string or text blocks), or as it."""
    if not text:
        return body
    system = body.get("system")
    if isinstance(system, list):
        system = [*system, {"type": "text", "text": text}]
    else:
        system = f"{system}\n\n{text}" if system else text
    return dict(body, system=system)

"""Reshape requests so strict chat templates accept them.

Many templates (Qwen among them) raise "System message must be at the beginning" when a system
message appears after the first position. Claude Code sends exactly that: a role "system" entry
inside `messages`, besides the top-level `system`. These functions move every such message into
the leading system prompt.
"""

from __future__ import annotations

_SYSTEM_ROLES = ("system", "developer")


def _text_blocks(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content if isinstance(content, list) else [content]:
        if isinstance(part, str):
            blocks.append({"type": "text", "text": part})
        elif isinstance(part, dict) and part.get("type") == "text":
            blocks.append({"type": "text", "text": part.get("text", "")})
    return blocks


def normalize_anthropic(body: dict) -> dict:
    messages = body.get("messages") or []
    inline = [m for m in messages if isinstance(m, dict) and m.get("role") in _SYSTEM_ROLES]
    if not inline:
        return body
    system = body.get("system")
    blocks = [{"type": "text", "text": system}] if isinstance(system, str) and system else list(system or [])
    for m in inline:
        blocks += _text_blocks(m.get("content"))
    rest = [m for m in messages if not (isinstance(m, dict) and m.get("role") in _SYSTEM_ROLES)]
    return dict(body, system=blocks, messages=rest)


def normalize_openai(body: dict) -> dict:
    messages = body.get("messages") or []
    sys_idx = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") in _SYSTEM_ROLES]
    if not sys_idx or sys_idx == [0]:
        return body
    texts = [
        "\n".join(b["text"] for b in _text_blocks(messages[i].get("content")))
        for i in sys_idx
    ]
    merged = {"role": "system", "content": "\n\n".join(t for t in texts if t)}
    rest = [m for i, m in enumerate(messages) if i not in set(sys_idx)]
    return dict(body, messages=[merged, *rest])

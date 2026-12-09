"""Ask the small router model what kind of task a prompt is."""

from __future__ import annotations

import json
import logging
import re

import httpx

from ..registry import TASK_CAPABILITIES

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You route tasks to specialist models. Classify the user's task into exactly one category:
- code: writing, reading, reviewing, debugging or explaining software, scripts, configs or shell commands
- reasoning: math, logic puzzles, proofs, planning, careful multi-step analysis
- chat: conversation, writing and editing prose, summarizing, translation, simple factual questions
Reply with JSON only."""

MAX_PROMPT_CHARS = 4000


class Classifier:
    def __init__(self, manager, http: httpx.AsyncClient, timeout_s: float):
        self.manager = manager
        self.http = http
        self.timeout_s = timeout_s

    def request_body(self, text: str) -> dict:
        if len(text) > MAX_PROMPT_CHARS:
            half = MAX_PROMPT_CHARS // 2
            text = text[:half] + "\n...\n" + text[-half:]
        return {
            "model": self.manager.registry.router.id,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Task:\n{text}"},
            ],
            "temperature": 0,
            "max_tokens": 24,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "route",
                    "schema": {
                        "type": "object",
                        "properties": {"capability": {"type": "string", "enum": list(TASK_CAPABILITIES)}},
                        "required": ["capability"],
                    },
                },
            },
        }

    async def classify(self, text: str) -> str | None:
        if not text.strip():
            return None
        try:
            async with self.manager.use(self.manager.registry.router.id) as lease:
                r = await self.http.post(
                    lease.base_url + "/v1/chat/completions",
                    json=self.request_body(text),
                    timeout=self.timeout_s,
                )
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"] or ""
        except Exception as e:
            log.warning("classifier failed: %s", e)
            return None
        return parse_capability(content)


def parse_capability(content: str) -> str | None:
    try:
        cap = json.loads(content).get("capability")
        if cap in TASK_CAPABILITIES:
            return cap
    except (ValueError, AttributeError):
        pass
    m = re.search(r"\b(" + "|".join(TASK_CAPABILITIES) + r")\b", content.lower())
    return m.group(1) if m else None

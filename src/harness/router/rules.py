"""Cheap deterministic routing rules, tried before the router model."""

from __future__ import annotations

import re

from .features import Features

# One hit from these is enough to call a task code.
_STRONG_CODE = [
    re.compile(p, re.M | re.I)
    for p in (
        r"```",
        r"^diff --git",
        r"^@@ .* @@",
        r"\bdef \w+\(",
        r"#include\s*[<\"]",
        r"\bTraceback \(most recent call last\)",
        r"\bpublic (static )?(class|void|async)\b",
        r"\bfunction \w+\s*\(",
        r"=>\s*\{",
    )
]
# Two different hits from these are enough.
_WEAK_CODE = [
    re.compile(p, re.I)
    for p in (
        r"\b[\w./\\-]+\.(py|js|ts|tsx|jsx|cs|cpp|cc|c|h|hpp|rs|go|java|kt|rb|php|sql|sh|ps1|vue|html|css|json|yaml|yml|toml)\b",
        r"\b(refactor|compile[sd]?|compiler|debug|stack ?trace|unit tests?|regex|repository|repo|commit|pull request)\b",
        r"\b(function|method|class|variable|bug|exception|endpoint|api|script|query)\b",
        r"\b(python|javascript|typescript|c#|c\+\+|rust|golang|java|sql|bash|powershell)\b",
    )
]


def rule_capability(f: Features) -> tuple[str | None, str]:
    """Return (capability, reason), or (None, "") when the rules can't tell."""
    if f.has_audio:
        return "audio", "request contains audio"
    if f.has_images:
        return "vision", "request contains an image"
    text = f.last_prompt
    if not text:
        return None, ""
    for pat in _STRONG_CODE:
        if pat.search(text):
            return "code", f"code marker {pat.pattern!r}"
    weak = [p.pattern for p in _WEAK_CODE if p.search(text)]
    if len(weak) >= 2:
        return "code", "code vocabulary"
    return None, ""

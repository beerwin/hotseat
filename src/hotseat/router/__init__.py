"""Decide which model serves a request."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from ..config import HotseatConfig
from ..downloader import is_downloaded
from ..registry import CAPABILITIES, Registry
from .features import Features, features_from_anthropic, features_from_openai
from .policy import NoSuitableModel, choose
from .rules import rule_capability
from .session import SessionStore

log = logging.getLogger(__name__)

__all__ = [
    "BadRoute",
    "Decision",
    "Features",
    "NoSuitableModel",
    "Router",
    "features_from_anthropic",
    "features_from_openai",
]


class BadRoute(ValueError):
    pass


@dataclass
class Decision:
    model_id: str
    capability: str | None
    source: str  # explicit | background | sticky | rule | classifier | default
    reason: str


class Router:
    def __init__(self, cfg: HotseatConfig, registry: Registry, manager, classifier=None):
        self.cfg = cfg
        self.registry = registry
        self.manager = manager
        self.classifier = classifier
        self.sessions = SessionStore(cfg.session_ttl_s)

    def unavailable(self) -> frozenset[str]:
        """Without auto_download, only models already on disk can be routed to."""
        if self.cfg.auto_download:
            return frozenset()
        return frozenset(
            m.id for m in self.registry.main_models() if not is_downloaded(m, self.cfg.models_path)
        )

    async def decide(self, f: Features) -> Decision:
        req = (f.requested_model or "auto").strip()
        if req in self.registry:
            return Decision(req, None, "explicit", "requested by name")

        low = req.lower()
        forced = None
        if low.startswith("auto:"):
            forced = low.split(":", 1)[1]
            if forced not in CAPABILITIES:
                raise BadRoute(f"unknown capability {forced!r}; use one of {', '.join(CAPABILITIES)}")
        elif not f.has_media and any(p in low for p in self.cfg.background_model_patterns):
            return Decision(self.registry.router.id, None, "background", f"{req} is a background model")

        required = set()
        if f.has_tools:
            required.add("tools")
        if f.has_images:
            required.add("vision")
        if f.has_audio:
            required.add("audio")
        min_ctx = f.approx_tokens + min(f.max_tokens or 1024, self.cfg.max_output_reserve)

        key = None if forced else self.sessions.key(f)
        if key:
            entry = self.sessions.get(key)
            if entry and entry.model_id in self.registry:
                spec = self.registry.get(entry.model_id)
                if all(spec.has(r) for r in required) and spec.ctx >= min_ctx:
                    return Decision(entry.model_id, entry.capability, "sticky", "same conversation")

        if forced:
            cap, source, reason = forced, "explicit", f"requested {req}"
        else:
            cap, reason = rule_capability(f)
            source = "rule"
            if cap is None and self.classifier is not None:
                cap = await self.classifier.classify(f.last_prompt)
                source, reason = "classifier", "router model"
            if cap is None:
                cap, source, reason = self.cfg.default_capability, "default", "no signal"

        choice = choose(
            self.registry,
            cap,
            required,
            min_ctx,
            self.cfg.vram_budget_mb,
            current_id=self.manager.main_id if self.manager is not None else None,
            hysteresis=self.cfg.swap_hysteresis,
            unavailable=self.unavailable(),
        )
        if key:
            self.sessions.put(key, choice.model_id, cap)
        return Decision(choice.model_id, cap, source, f"{reason}; {choice.reason}")

"""Pick a concrete model for a capability."""

from __future__ import annotations

from dataclasses import dataclass

from ..registry import Registry


class NoSuitableModel(RuntimeError):
    pass


@dataclass
class Choice:
    model_id: str
    reason: str


def choose(
    registry: Registry,
    capability: str,
    required: set[str],
    min_ctx: int,
    budget_mb: int,
    current_id: str | None = None,
    hysteresis: int = 0,
    unavailable: frozenset[str] = frozenset(),
) -> Choice:
    """unavailable: ids that can't be used right now (e.g. not downloaded)."""
    cands = [
        m
        for m in registry.main_models()
        if all(m.has(r) for r in required) and m.vram_mb <= budget_mb and m.id not in unavailable
    ]
    if not cands:
        need = ", ".join(sorted(required)) or "nothing"
        missing = " (some are not downloaded; see `harness models`)" if unavailable else ""
        raise NoSuitableModel(f"no available model supports {need} within {budget_mb} MB of VRAM{missing}")

    notes = []
    fit = [m for m in cands if m.ctx >= min_ctx]
    if not fit:
        fit = [max(cands, key=lambda m: m.ctx)]
        notes.append(f"prompt needs ~{min_ctx} tokens, using the largest context")

    best = max(fit, key=lambda m: m.score(capability))  # ties keep registry order
    current = next((m for m in fit if m.id == current_id), None)
    if (
        current is not None
        and current is not best
        and current.score(capability) > 0
        and current.score(capability) >= best.score(capability) - hysteresis
    ):
        notes.append(f"kept loaded model ({capability} {current.score(capability)} vs {best.score(capability)})")
        return Choice(current.id, "; ".join(notes))
    notes.append(f"best for {capability} ({best.score(capability)})")
    return Choice(best.id, "; ".join(notes))

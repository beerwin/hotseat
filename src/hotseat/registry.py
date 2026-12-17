"""Model registry: which local models exist and what each is good at."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Capabilities a task can need. Scores per model are 0-10.
CAPABILITIES = ("chat", "code", "reasoning", "vision", "audio", "tools")
# Capabilities the router model chooses between when classifying a task.
TASK_CAPABILITIES = ("code", "reasoning", "chat")


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    role: Literal["main", "router"] = "main"
    description: str = ""
    # Either a Hugging Face repo + file names, or local paths.
    repo: str | None = None
    file: str | None = None
    mmproj: str | None = None
    path: Path | None = None
    mmproj_path: Path | None = None
    ctx: int = 8192
    vram_mb: int = 0
    size_mb: int | None = None
    capabilities: dict[str, int] = Field(default_factory=dict)
    args: list[str] = Field(default_factory=list)
    # This model's own llama-server program (else hotseat.yaml's llama_server), e.g. a newer build
    # for a model the usual one can't run. May differ per system: {windows: ..., linux: ...}.
    llama_server: str | None = None
    # Runner(s) from hotseat.yaml's runners, by name; a list is tried in order (the next one when a
    # runner is missing here or the model fails to start on it). May differ per system.
    runner: list[str] = Field(default_factory=list)
    # Runner(s) for requests with images (when the model has an mmproj), if they differ: e.g. a fast build
    # whose vision support is broken for this model runs text, another build runs images. Empty: runner.
    vision_runner: list[str] = Field(default_factory=list)
    # Extra flags for one runner or runner kind only, e.g. {ik_llama.cpp: [-rtr], cuda-b13171: [-ub, 1024]}.
    runner_args: dict[str, list[str]] = Field(default_factory=dict)

    @field_validator("llama_server", mode="before")
    @classmethod
    def _this_system(cls, v):
        from .config import for_platform
        v = for_platform(v)
        return str(v) if v not in (None, "") else None

    @field_validator("runner", "vision_runner", mode="before")
    @classmethod
    def _runner_list(cls, v):
        from .config import for_platform
        v = for_platform(v)
        if v in (None, ""):
            return []
        return [str(x) for x in v] if isinstance(v, list) else [str(v)]

    @field_validator("runner_args", mode="before")
    @classmethod
    def _runner_args(cls, v):
        if not isinstance(v, dict):
            return v
        return {str(k): [str(x) for x in (a if isinstance(a, list) else str(a).split())] for k, a in v.items()}

    def args_for(self, runner) -> list[str]:
        """This model's args on a runner: the runner's own, the model's, then those for its kind and name."""
        from .runners import merge_args
        return merge_args(runner.args, self.args, self.runner_args.get(runner.kind, []), self.runner_args.get(runner.name, []))

    @field_validator("capabilities")
    @classmethod
    def _known_capabilities(cls, v: dict[str, int]) -> dict[str, int]:
        unknown = set(v) - set(CAPABILITIES)
        if unknown:
            raise ValueError(f"unknown capabilities {sorted(unknown)}; known: {CAPABILITIES}")
        for name, score in v.items():
            if not 0 <= score <= 10:
                raise ValueError(f"capability {name} score {score} is outside 0-10")
        return v

    @field_validator("args", mode="before")
    @classmethod
    def _stringify_args(cls, v):
        return [str(x) for x in v] if isinstance(v, list) else v

    @model_validator(mode="after")
    def _has_source(self) -> "ModelSpec":
        if self.path is None and not (self.repo and self.file):
            raise ValueError(f"model {self.id}: give either path, or repo and file")
        return self

    def score(self, capability: str) -> int:
        return self.capabilities.get(capability, 0)

    def has(self, capability: str) -> bool:
        return self.score(capability) > 0


class Registry:
    def __init__(self, models: list[ModelSpec]):
        self.models: dict[str, ModelSpec] = {}
        for m in models:
            if m.id in self.models:
                raise ValueError(f"duplicate model id {m.id}")
            if m.id == "auto" or m.id.startswith("auto:"):
                raise ValueError(f"model id {m.id} is reserved")
            self.models[m.id] = m
        routers = [m for m in models if m.role == "router"]
        if len(routers) != 1:
            raise ValueError(f"registry needs exactly one router model, found {len(routers)}")
        self.router: ModelSpec = routers[0]
        if not self.main_models():
            raise ValueError("registry needs at least one main model")

    def __contains__(self, model_id: str) -> bool:
        return model_id in self.models

    def get(self, model_id: str) -> ModelSpec:
        try:
            return self.models[model_id]
        except KeyError:
            raise KeyError(f"unknown model {model_id!r}") from None

    def main_models(self) -> list[ModelSpec]:
        return [m for m in self.models.values() if m.role == "main"]


def resolve_paths(spec: ModelSpec, base: Path) -> ModelSpec:
    """A model's relative `path` / `mmproj_path` read from base (the folder of models.yaml), as the
    other settings' relative paths are."""
    # A Windows path (D:/...) in a file shared with WSL counts as absolute everywhere: left as it is.
    update = {f: base / p for f in ("path", "mmproj_path")
              if (p := getattr(spec, f)) is not None
              and not p.is_absolute() and not PureWindowsPath(p).is_absolute()}
    return spec.model_copy(update=update) if update else spec


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return Registry([resolve_paths(ModelSpec(**m), path.parent) for m in data.get("models", [])])

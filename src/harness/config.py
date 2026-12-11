"""Harness settings, loaded from config/harness.yaml."""

from __future__ import annotations

import glob
import os
import shutil
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# A setting may differ per system: {windows: ..., macos: ..., linux: ..., default: ...}.
PLATFORM = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
PLATFORM_KEYS = {"windows", "macos", "linux", "default"}


def is_per_platform(v) -> bool:
    return isinstance(v, dict) and bool(v) and set(v) <= PLATFORM_KEYS


def for_platform(v, platform: str = PLATFORM):
    """This system's value of a per-platform setting (None: not set for it); other values as they are."""
    if is_per_platform(v):
        return v.get(platform, v.get("default"))
    return v


def llama_server_candidates() -> list[str]:
    """Where llama.cpp's server usually is when it isn't on PATH."""
    home = Path.home()
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA", "")
        return sorted(glob.glob(os.path.join(local, "Microsoft", "WinGet", "Packages", "ggml.llamacpp*",
                                             "llama-server.exe")))
    found = ["/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server",       # Homebrew (Apple silicon, Intel/Linux)
             "/home/linuxbrew/.linuxbrew/bin/llama-server", str(home / ".linuxbrew/bin/llama-server"),
             str(home / ".local/bin/llama-server"), "/usr/bin/llama-server", "/snap/bin/llama-server",
             str(home / "llama.cpp/build/bin/llama-server"), str(home / "src/llama.cpp/build/bin/llama-server")]
    return [p for p in found if os.path.isfile(p) and os.access(p, os.X_OK)]


INSTALL_HINT = {
    "windows": "winget install ggml.llamacpp",
    "macos": "brew install llama.cpp",
    "linux": "brew install llama.cpp, your distribution's llama.cpp package, or a build from "
             "https://github.com/ggml-org/llama.cpp (cmake -B build -DGGML_VULKAN=ON or -DGGML_CUDA=ON)",
}[PLATFORM]


class HarnessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # llama-server binary: a path/name, or a full command list (tests use a fake server).
    llama_server: str | list[str] = "llama-server"
    # Relative paths below are resolved against the directory holding harness.yaml.
    registry: Path = Path("models.yaml")
    models_dir: Path = Path("../models")
    log_dir: Path = Path("../logs")

    host: str = "127.0.0.1"
    port: int = 8642
    backend_host: str = "127.0.0.1"

    startup_timeout_s: float = 600
    # While a streamed request waits (model load, long prompt), send a keepalive this often so
    # clients don't time out: llama-server sends nothing until the prompt is processed.
    stream_keepalive_s: float = 10
    idle_ttl_s: float = 0          # 0: never unload for idleness, only to load the model a request needs
    vram_budget_mb: int = 7500
    auto_download: bool = False
    preload_router: bool = True
    # Save a model's KV cache to disk when it is unloaded and restore it when it loads again,
    # so long conversations don't have to re-read their prompt.
    save_kv_cache: bool = True
    kv_cache_dir: Path = Path("../cache/kv")
    # Load a model's vision file (mmproj) only for requests with images. Text-only work then uses
    # less VRAM, and llama-server can save its KV cache (it refuses to with a vision file loaded).
    load_vision_on_demand: bool = True

    classifier: bool = True
    classifier_timeout_s: float = 30
    default_capability: str = "chat"
    # Requested model names containing one of these go to the router model (background calls).
    background_model_patterns: list[str] = Field(default_factory=lambda: ["haiku"])
    # Output tokens reserved when checking whether a prompt fits a model's context.
    max_output_reserve: int = 4096
    # Keep the loaded model if its score is within this many points of the best one.
    swap_hysteresis: int = 1
    session_ttl_s: float = 3600
    # Debugging: write every incoming request body to this folder.
    dump_dir: Path | None = None

    config_dir: Path = Field(default=Path("."), exclude=True)

    def resolve(self, p: Path) -> Path:
        p = Path(os.path.expandvars(os.path.expanduser(str(p))))
        return p if p.is_absolute() else (self.config_dir / p).resolve()

    @property
    def models_path(self) -> Path:
        return self.resolve(self.models_dir)

    @property
    def log_path(self) -> Path:
        return self.resolve(self.log_dir)

    @property
    def kv_cache_path(self) -> Path:
        return self.resolve(self.kv_cache_dir)

    @property
    def registry_path(self) -> Path:
        return self.resolve(self.registry)

    def llama_server_command(self, override: str | None = None) -> list[str]:
        """The llama-server command line; `override` is a model's own program (a path or a name)."""
        if override:
            p = os.path.expandvars(os.path.expanduser(override))
            if not Path(p).is_absolute() and (os.sep in p or "/" in p):
                p = str(self.resolve(Path(p)))
            found = p if Path(p).is_file() else shutil.which(p)
            if not found:
                raise FileNotFoundError(f"llama-server not found ({override!r}, set for this model in the registry)")
            return [found]
        if isinstance(self.llama_server, list):
            return [os.path.expandvars(x) for x in self.llama_server]
        p = os.path.expandvars(os.path.expanduser(self.llama_server))
        if Path(p).is_file():
            return [p]
        found = shutil.which(p)
        if found:
            return [found]
        if Path(p).name in ("llama-server", "llama-server.exe"):
            hits = llama_server_candidates()
            if hits:
                return [hits[0]]
        raise FileNotFoundError(
            f"llama-server not found ({self.llama_server!r}). Install llama.cpp ({INSTALL_HINT}) "
            "or set llama_server in harness.yaml."
        )


def default_config_path() -> Path:
    env = os.environ.get("HARNESS_CONFIG")
    if env:
        return Path(env)
    local = Path.cwd() / "config" / "harness.yaml"
    if local.is_file():
        return local
    return PROJECT_ROOT / "config" / "harness.yaml"


def load_config(path: str | Path | None = None) -> HarnessConfig:
    path = Path(path) if path else default_config_path()
    data = {}
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data = {k: for_platform(v) for k, v in data.items()}
    cfg = HarnessConfig(**{k: v for k, v in data.items() if v is not None})
    cfg.config_dir = path.resolve().parent
    return cfg

"""Hotseat settings, loaded from config/hotseat.yaml."""

from __future__ import annotations

import glob
import logging
import os
import shutil
import sys
from pathlib import Path

from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Starting settings and model list for a new workspace (shipped with the package).
DEFAULTS_DIR = Path(__file__).resolve().parent / "defaults"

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


class RunnerSpec(BaseModel):
    """A named llama-server program (see hotseat.runners)."""
    model_config = ConfigDict(extra="forbid")

    # A path (relative to this folder) or a name on PATH, or a command list; may differ per system.
    # Not set for this system: the runner isn't available here.
    path: str | list[str] | dict | None = None
    kind: Literal["llama.cpp", "ik_llama.cpp", "llamafile"] = "llama.cpp"
    args: list[str] | dict = Field(default_factory=list)   # added to every model run on it; may differ per system
    # Environment variables for its llama-server, e.g. {GGML_PIN_MAX_THREADS: 24}; may differ per system.
    env: dict = Field(default_factory=dict)
    description: str = ""

    @field_validator("args", mode="before")
    @classmethod
    def _stringify(cls, v):
        if isinstance(v, dict):
            return {k: [str(x) for x in (a or [])] for k, a in v.items()}
        return [str(x) for x in v] if isinstance(v, list) else v

    @field_validator("env", mode="before")
    @classmethod
    def _env_strings(cls, v):
        if v is None:
            return {}
        if not isinstance(v, dict):
            raise ValueError("env: a mapping of variable names to values")
        if is_per_platform(v):
            return {k: {str(n): str(x) for n, x in (e or {}).items()} for k, e in v.items()}
        return {str(n): str(x) for n, x in v.items()}


class HotseatConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # llama-server binary: a path/name, or a full command list (tests use a fake server).
    llama_server: str | list[str] = "llama-server"
    # Named llama-server builds (llama.cpp versions, CUDA/Vulkan/CPU builds, ik_llama.cpp); models pick
    # one with `runner:`. The default runner runs models that don't (else llama_server above does).
    runners: dict[str, RunnerSpec] = Field(default_factory=dict)
    default_runner: str | None = None
    # The workspace's folders. Relative paths are resolved against the directory holding hotseat.yaml,
    # so by default everything is in the workspace (the folder above it); missing ones are created.
    runners_dir: Path = Path("../runners")     # every runner in its own folder: <runners_dir>/<name>
    build_dir: Path = Path("../build")         # building runners: sources (src), build tools (tools), logs
    temp_dir: Path = Path("../temp")           # downloads in progress, copies and builds before they are moved in
    cache_dir: Path = Path("../cache")         # saved caches (what each runner supports; KV caches below)
    registry: Path = Path("models.yaml")
    images: Path = Path("images.yaml")        # image models (stable-diffusion.cpp); a missing file: none
    images_dir: Path = Path("../images")       # pictures the image models made
    speech: Path = Path("speech.yaml")        # speech recognition (whisper.cpp); a missing file: none
    prompts: Path = Path("prompts.yaml")      # system prompts added to chat requests; a missing file: none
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
    _config_file: Path | None = PrivateAttr(default=None)   # the hotseat.yaml it was loaded from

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

    @property
    def images_path(self) -> Path:
        return self.resolve(self.images)

    @property
    def speech_path(self) -> Path:
        return self.resolve(self.speech)

    @property
    def prompts_path(self) -> Path:
        return self.resolve(self.prompts)

    @property
    def images_out_path(self) -> Path:
        return self.resolve(self.images_dir)

    @model_validator(mode="after")
    def _known_default_runner(self) -> "HotseatConfig":
        if self.default_runner and self.default_runner not in self.runners:
            raise ValueError(f"default_runner {self.default_runner!r} is not one of the runners "
                             f"({', '.join(self.runners) or 'none defined'})")
        return self

    @property
    def runners_path(self) -> Path:
        return self.resolve(self.runners_dir)

    @property
    def build_path(self) -> Path:
        return self.resolve(self.build_dir)

    @property
    def temp_path(self) -> Path:
        return self.resolve(self.temp_dir)

    @property
    def cache_path(self) -> Path:
        return self.resolve(self.cache_dir)

    @property
    def runner_info_file(self) -> Path:
        """Where what each runner supports (version, flags) is cached, per system."""
        return self.cache_path / f"runners-{PLATFORM}.json"

    def ensure_workspace(self) -> list[str]:
        """Set up what's missing of the workspace (a fresh install or an empty folder): hotseat.yaml and
        the model list from the starting ones, and the folders (ensure_dirs). Returns what can't be made."""
        failed = []
        for path, name in ((self._config_file, "hotseat.yaml"), (self.registry_path, "models.yaml")):
            if path is None or path.exists():
                continue
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(DEFAULTS_DIR / name, path)
                log.info("new workspace: wrote %s", path)
            except OSError as e:
                log.warning("can't create %s: %s", path, e)
                failed.append(str(path))
        return failed + self.ensure_dirs()

    def ensure_dirs(self) -> list[str]:
        """Create the workspace's folders that don't exist yet (a fresh install): runners, models, build,
        temp, cache, logs. Returns the ones that can't be created."""
        failed = []
        for p in (self.runners_path, self.models_path, self.build_path, self.temp_path, self.cache_path,
                  self.log_path):
            try:
                p.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                log.warning("can't create %s: %s", p, e)
                failed.append(str(p))
        return failed

    def runner(self, name: str):
        """A named runner, or None if it has no program on this system (FileNotFoundError: missing)."""
        from .runners import Runner, find_program
        if name == "default" and name not in self.runners:     # llama_server, as models without a runner use
            return Runner("default", self.llama_server_command())
        if name not in self.runners:
            raise KeyError(f"unknown runner {name!r}; runners: {', '.join(self.runners) or 'none defined'}")
        r = self.runners[name]
        path = for_platform(r.path)
        if path in (None, "", []):
            return None
        if isinstance(path, list):
            command = [os.path.expandvars(str(x)) for x in path]
        else:
            found = find_program(str(path), self.resolve)
            if not found and Path(str(path)).name in ("llama-server", "llama-server.exe") \
                    and not any(c in str(path) for c in "/\\"):     # also where installers put it (winget…)
                hits = llama_server_candidates()
                found = hits[0] if hits else None
            if not found:
                raise FileNotFoundError(f"runner {name!r}: {path} not found")
            command = [found]
        if r.kind == "llamafile":
            if PLATFORM != "windows" and len(command) == 1:
                # A llamafile also starts like a Windows program (MZ), so WSL would hand it to Windows,
                # where Linux paths don't exist; through sh it runs as itself, on any Unix.
                command = ["sh", *command]
            if "--server" not in command:
                command.append("--server")        # llamafile runs llama-server in its server mode
        return Runner(name, command, r.kind, list(for_platform(r.args) or []), r.description,
                      dict(for_platform(r.env) or {}))

    def default_runner_obj(self):
        from .runners import Runner
        if self.default_runner:
            r = self.runner(self.default_runner)
            if r is not None:
                return r
        return Runner("default", self.llama_server_command())

    def runners_for(self, spec, vision: bool = False) -> list:
        """The runners a model may start on, in the order to try: its llama_server, else its runner(s)
        (its vision_runner(s) when `vision` and it has some) that exist on this system, else the default.
        FileNotFoundError if none is usable."""
        from .runners import Runner
        if spec.llama_server:
            return [Runner(f"{spec.id}'s llama-server", self.llama_server_command(spec.llama_server))]
        names = (vision and spec.vision_runner) or spec.runner
        if not names:
            return [self.default_runner_obj()]
        out, missing = [], []
        for name in names:
            try:
                r = self.runner(name)
            except (KeyError, FileNotFoundError) as e:
                missing.append(str(e))
                continue
            if r is None:
                missing.append(f"runner {name!r} has no program for this system")
            else:
                out.append(r)
        if not out and len(missing) == len(names) and all("has no program for this system" in m for m in missing):
            # None of them is set up for this system (one config shared by several): the default runner.
            # A runner whose program is missing, or an unknown name, is a mistake and stays an error.
            try:
                default = self.default_runner_obj()
            except FileNotFoundError as e:
                missing.append(str(e))
                raise FileNotFoundError(f"no runner for {spec.id} is usable here: " + "; ".join(missing))
            log.info("%s: none of its runners (%s) is on this system; using %s", spec.id, ", ".join(names), default.name)
            out = [default]
        if not out:
            raise FileNotFoundError(f"no runner for {spec.id} is usable here: " + "; ".join(missing))
        return out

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
            f"llama-server not found ({self.llama_server!r}). Get one into the runners folder with "
            f"`hotseat runners install llama.cpp`, install llama.cpp ({INSTALL_HINT}), "
            "or set llama_server in hotseat.yaml."
        )


# The project's names before it was called Hotseat: still read, so an existing setup keeps working.
OLD_CONFIG_NAME = "harness.yaml"
OLD_ENV_PREFIX = "HARNESS_"


def env(name: str) -> str | None:
    """$HOTSEAT_<name>, else the old $HARNESS_<name>."""
    return os.environ.get(f"HOTSEAT_{name}") or os.environ.get(f"{OLD_ENV_PREFIX}{name}")


def _config_in(folder: Path) -> Path | None:
    for name in ("hotseat.yaml", OLD_CONFIG_NAME):
        if (folder / name).is_file():
            return folder / name
    return None


def default_config_path() -> Path:
    """$HOTSEAT_CONFIG; else config/hotseat.yaml in the current folder; else the source checkout's (when
    running from one). config/harness.yaml (the old name) is used where there's no hotseat.yaml. With none
    of them, the current folder becomes a new workspace: its config/hotseat.yaml (ensure_workspace
    writes it)."""
    given = env("CONFIG")
    if given:
        return Path(given)
    local = Path.cwd() / "config"
    for folder in (local, PROJECT_ROOT / "config"):
        found = _config_in(folder)
        if found:
            return found
    return local / "hotseat.yaml"


def load_config(path: str | Path | None = None) -> HotseatConfig:
    path = Path(path) if path else default_config_path()
    data = {}
    if path.is_file():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data = {k: for_platform(v) for k, v in data.items()}
    cfg = HotseatConfig(**{k: v for k, v in data.items() if v is not None})
    cfg.config_dir = path.resolve().parent
    cfg._config_file = path.resolve()
    return cfg

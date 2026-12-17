"""Runners: the llama-server programs models run on (llama.cpp builds and compatible forks).

hotseat.yaml names them:

    runners:
      vulkan:      {path: {windows: C:/…/llama-server.exe}, kind: llama.cpp}
      cuda-b13171: {path: ../runners/llama.cpp-b13171-cuda-12.4/llama-server.exe, args: [-fa, "on"]}
      ik_llama.cpp-b5432-cpu: {path: ../runners/ik_llama.cpp-b5432-cpu/llama-server.exe, kind: ik_llama.cpp}
    default_runner: vulkan

and a model picks one (or several, tried in order) with `runner:`; `runner_args:` adds flags for one
runner or kind only. Flags a runner doesn't know (from its --help) are left out, so one set of model
args works across builds: newer llama.cpp flags on an older build, mainline flags on ik_llama.cpp.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

KINDS = {
    "llama.cpp": "llama.cpp (github.com/ggml-org/llama.cpp)",
    "ik_llama.cpp": "ik_llama.cpp: faster CPU and hybrid MoE kernels (github.com/ikawrakow/ik_llama.cpp)",
    "llamafile": "llamafile: Mozilla's single-file llama.cpp with its own CPU kernels, run as "
                 "`llamafile --server` (github.com/mozilla-ai/llamafile)",
}
# Flags every llama-server has had for a long time; if a --help parse misses one of these it is
# incomplete, and nothing is filtered (better to pass an unknown flag than to drop -ngl).
_PROBE_FORMAT = "2"     # change when parsing changes, so cached runner info is read again
_CORE_FLAGS = {"-m", "--port", "-c"}     # not -ngl: CPU-only builds (ik_llama.cpp) leave it out
_FLAG_TOKEN = re.compile(r"--?[A-Za-z][\w.-]*")
_PLACEHOLDER = re.compile(r"[A-Z][A-Z0-9_]*|[\[<{(].*|.*\|.*|\.\.\.")
_NEG_NUMBER = re.compile(r"-[\d.]")    # a value such as -1, -0.5 or ik's "-op -1,0", not a flag


@dataclass
class Runner:
    """One way to run llama-server: a program (or command line), its kind and extra args."""
    name: str
    command: list[str]
    kind: str = "llama.cpp"
    args: list[str] = field(default_factory=list)
    description: str = ""
    env: dict[str, str] = field(default_factory=dict)    # added to its llama-server's environment

    @property
    def program(self) -> str:
        """The program file: the command itself, or its script when run by an interpreter (tests);
        mode flags after it (llamafile's --server) don't count."""
        files = [c for c in self.command if not c.startswith("-")]
        return files[-1] if files else self.command[0]

    def identity(self) -> str:
        """Changes when the program changes (another build): a saved KV cache is only restored into
        the build that wrote it. Not its name or folder: renaming or moving a runner keeps its caches."""
        p = Path(self.program)
        try:
            st = p.stat()
            return f"{p.name}:{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            return str(p)


@dataclass
class RunnerInfo:
    version: str = ""      # e.g. "b8575 (5b8a5c0b)"
    backend: str = ""      # cuda, vulkan, metal, cpu (from the libraries beside the program)
    built_with: str = ""
    flags: set[str] | None = None   # flags its --help lists; None: unknown (nothing is filtered)
    error: str = ""


def _run(command: list[str], arg: str, timeout: float = 30) -> str:
    kw = {"creationflags": 0x08000000} if sys.platform == "win32" else {}   # no console window
    r = subprocess.run([*command, arg], capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL,
                       encoding="utf-8", errors="replace", **kw)
    return (r.stdout or "") + (r.stderr or "")


def parse_flags(help_text: str) -> set[str] | None:
    """Flags listed in llama-server --help output (None if it doesn't look like a full list)."""
    flags: set[str] = set()
    for line in help_text.splitlines():
        s = line.strip()
        if not s.startswith("-"):
            continue
        # the option column: flags and their value placeholders (N, FNAME, [on|off|auto], <x>), up to
        # the description
        for tok in s.split():
            t = tok.rstrip(",")
            if _FLAG_TOKEN.fullmatch(t):
                flags.add(t)
            elif not _PLACEHOLDER.fullmatch(t):
                break
    return flags if _CORE_FLAGS <= flags else None


def parse_version(text: str) -> tuple[str, str]:
    m = re.search(r"version:\s*(\d+)\s*\(([0-9a-f]+)\)", text)                  # "version: 8575 (65097181e)"
    n = re.search(r"version:\s*([\w.+-]+)\s*\(build (\d+), commit ([0-9a-f]+)\)", text)   # "version: 1.1.1-dev (build 13159, commit fad91a8ee)"
    version = f"b{m.group(1)} ({m.group(2)})" if m else f"b{n.group(2)} ({n.group(3)}, v{n.group(1)})" if n else ""
    lf = re.search(r"llamafile v?(\d+\.\d+\.\d+)", text)
    if lf:                                                            # "llamafile v0.10.7" (+ its llama.cpp's)
        version = f"llamafile {lf.group(1)}" + (f", llama.cpp {version}" if version else "")
    b = re.search(r"built with (.+)", text)
    return version, (b.group(1).strip() if b else "")


def detect_backend(program: str) -> str:
    folder = Path(program).parent
    names = {p.name.lower() for p in folder.glob("*")} if folder.is_dir() else set()
    for lib, backend in (("cuda", "cuda"), ("vulkan", "vulkan"), ("hip", "rocm"), ("metal", "metal"), ("sycl", "sycl")):
        if any(n.startswith(("ggml-" + lib, "libggml-" + lib)) for n in names):
            return backend
    if any(n.startswith(("cublas", "cudart")) for n in names):      # forks that link the backend in statically
        return "cuda"
    return "cpu" if names else ""


class RunnerProbe:
    """Version, backend and known flags of runners, cached on disk per program build."""

    def __init__(self, cache_file: Path | None = None):
        self.cache_file = cache_file
        self._mem: dict[str, RunnerInfo] = {}

    def _load(self) -> dict:
        try:
            return json.loads(self.cache_file.read_text(encoding="utf-8")) if self.cache_file else {}
        except (OSError, ValueError):
            return {}

    def info(self, runner: Runner, refresh: bool = False) -> RunnerInfo:
        key = hashlib.sha256((" ".join(runner.command) + "|" + runner.identity() + "|" + _PROBE_FORMAT)
                             .encode()).hexdigest()[:20]
        if not refresh and key in self._mem:
            return self._mem[key]
        disk = self._load()
        if not refresh and key in disk:
            d = disk[key]
            info = RunnerInfo(d.get("version", ""), d.get("backend", ""), d.get("built_with", ""),
                              set(d["flags"]) if d.get("flags") is not None else None, d.get("error", ""))
        else:
            info = RunnerInfo(backend=detect_backend(runner.program))
            try:
                info.version, info.built_with = parse_version(_run(runner.command, "--version"))
                info.flags = parse_flags(_run(runner.command, "--help"))
            except (OSError, subprocess.SubprocessError) as e:
                info.error = str(e)
            if self.cache_file:
                disk[key] = {"name": runner.name, "version": info.version, "backend": info.backend,
                             "built_with": info.built_with, "error": info.error,
                             "flags": sorted(info.flags) if info.flags is not None else None}
                try:
                    self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                    self.cache_file.write_text(json.dumps(disk, indent=1), encoding="utf-8")
                except OSError:
                    pass
        self._mem[key] = info
        return info


def split_flags(args: list[str]) -> list[list[str]]:
    """Args grouped as [flag, its values...] (values: tokens up to the next flag)."""
    groups: list[list[str]] = []
    for a in args:
        a = str(a)
        if a.startswith("-") and not _NEG_NUMBER.match(a) and len(a) > 1:
            groups.append([a])
        elif groups:
            groups[-1].append(a)
        else:
            groups.append([a])
    return groups


def filter_args(args: list[str], flags: set[str] | None) -> tuple[list[str], list[str]]:
    """(args the runner knows, flags left out). Unknown runner flags: everything is kept."""
    if flags is None:
        return [str(a) for a in args], []
    kept, dropped = [], []
    for g in split_flags(args):
        flag = g[0].split("=", 1)[0]
        if flag.startswith("-") and flag not in flags:
            dropped.append(flag)
        else:
            kept += g
    return kept, dropped


def merge_args(*parts: list[str]) -> list[str]:
    """Join arg lists; a flag given again later replaces the earlier one (with its values)."""
    out: list[list[str]] = []
    for part in parts:
        for g in split_flags([str(a) for a in part]):
            if g[0].startswith("-"):
                out = [x for x in out if x[0] != g[0]]
            out.append(g)
    return [a for g in out for a in g]


def find_program(value: str, resolve) -> str | None:
    """A runner's program: a path (relative to the config folder) or a name on PATH."""
    p = os.path.expandvars(os.path.expanduser(value))
    if not Path(p).is_absolute() and (os.sep in p or "/" in p):
        p = str(resolve(Path(p)))
    if Path(p).is_file():
        return p
    return shutil.which(p)

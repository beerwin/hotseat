"""Build a runner (llama-server) from source, for projects that publish no official builds for this
system (ik_llama.cpp). Projects that do (llama.cpp) are downloaded instead; see runner_tools.get_runner.

On Windows the build tools are portable and kept in <runners_dir>/.tools, so nothing is installed
system-wide and nothing needs administrator rights: GCC (WinLibs' MinGW-w64 build), CMake and Ninja, each
from its project's GitHub releases with the SHA-256 GitHub publishes. GCC rather than clang: these projects
are developed with GCC on Linux, and their code leans on headers GCC's C++ library includes indirectly. Elsewhere the system's cmake and C++
compiler are used. NVIDIA's compiler on Windows works only with Microsoft's (Visual Studio), so CUDA
builds are offered only where nvcc and a compiler it accepts are found."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import PLATFORM, HarnessConfig

# Portable build tools (name, GitHub repo, release asset pattern). Linux uses the system's compiler and
# these CMake and Ninja only when it has none of its own (installing them needs root).
LINUX_TOOLS = [
    ("cmake", "Kitware/CMake", r"^cmake-[\d.]+-linux-x86_64\.tar\.gz$"),
    ("ninja", "ninja-build/ninja", r"^ninja-linux\.zip$"),
]
WINDOWS_CFLAGS = "-D_WIN32_WINNT=0x0A00 -Wa,-muse-unaligned-vector-move"
WINDOWS_TOOLS = [
    ("gcc", "brechtsanders/winlibs_mingw", r"^winlibs-x86_64-posix-seh-gcc-[\d.]+-mingw-w64ucrt-[\d.]+-r\d+\.zip$"),
    ("cmake", "Kitware/CMake", r"^cmake-[\d.]+-windows-x86_64\.zip$"),
    ("ninja", "ninja-build/ninja", r"^ninja-win\.zip$"),
]


class BuildCancelled(Exception):
    pass


@dataclass
class Toolchain:
    cmake: str
    generator: str                       # "Ninja" or "Unix Makefiles"
    env: dict[str, str]
    cmake_args: list[str] = field(default_factory=list)   # compiler choice etc.
    description: str = ""
    runtime_dir: Path | None = None   # Windows: the toolchain's DLLs, copied beside a build that needs them
    objdump: str | None = None


@dataclass
class SourceRef:
    repo: str
    ref: str          # what was asked for: a branch, tag or commit
    sha: str
    number: int       # commits up to it (llama.cpp's build numbers count the same way)


# ---- GitHub ---------------------------------------------------------------------------------------


class GitHubLimit(RuntimeError):
    pass


def github(path: str, client: httpx.Client) -> httpx.Response:
    """A GitHub API call. Anonymous calls are limited to 60 an hour; GITHUB_TOKEN or GH_TOKEN, if set,
    raises that to 5000."""
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = client.get("https://api.github.com/" + path, headers=headers)
    if r.status_code in (403, 429) and r.headers.get("x-ratelimit-remaining") == "0":
        reset = r.headers.get("x-ratelimit-reset", "")
        when = time.strftime("%H:%M", time.localtime(int(reset))) if reset.isdigit() else "within an hour"
        raise GitHubLimit(f"GitHub's limit for {'this token' if token else 'lookups without an account (60 an hour)'} "
                          f"is used up until {when}. Try again then"
                          + ("." if token else ", or set GITHUB_TOKEN to a GitHub token (no scopes needed)."))
    r.raise_for_status()
    return r


_gh = github


def resolve_source(repo: str, ref: str, client: httpx.Client) -> SourceRef:
    """The commit a branch, tag or sha names, and its build number (the count of commits up to it)."""
    if ref in ("", "latest"):
        ref = _gh(f"repos/{repo}", client).json()["default_branch"]
    sha = _gh(f"repos/{repo}/commits/{ref}", client).json()["sha"]
    r = _gh(f"repos/{repo}/commits?sha={sha}&per_page=1", client)
    m = re.search(r'[?&]page=(\d+)>; rel="last"', r.headers.get("link", ""))
    return SourceRef(repo, ref, sha, int(m.group(1)) if m else len(r.json()))


def _safe_extract(archive: Path, dest: Path) -> None:
    if archive.name.endswith(".tar.gz"):
        from .runner_tools import _extract
        _extract(archive, dest)
        return
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():               # no absolute paths or .. in the archive
            if member.startswith(("/", "\\")) or ".." in Path(member).parts or ":" in member:
                raise RuntimeError(f"{archive.name}: unsafe path in the archive: {member}")
        z.extractall(dest)


def _fetch(url: str, dest: Path, client: httpx.Client, echo, sha256: str = "") -> None:
    import hashlib
    h = hashlib.sha256()
    with client.stream("GET", url, follow_redirects=True) as r:
        r.raise_for_status()
        done, last = 0, 0.0
        with open(dest, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if time.monotonic() - last > 5:
                    echo(f"  {dest.name}: {done / 1048576:.0f} MB")
                    last = time.monotonic()
    echo(f"  {dest.name}: {done / 1048576:.0f} MB, done")
    if sha256 and h.hexdigest() != sha256:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: SHA-256 doesn't match the release's ({h.hexdigest()} vs {sha256})")


# ---- tools ----------------------------------------------------------------------------------------


def _tool_dir(tools: Path, name: str) -> Path | None:
    """The newest complete copy of a tool in .tools (a folder <name>-<system>-<release> with a .ok marker)."""
    found = sorted((p for p in tools.glob(f"{name}-{PLATFORM}-*") if (p / ".ok").exists()), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def _get_tool(tools: Path, name: str, repo: str, pattern: str, client: httpx.Client, echo) -> Path:
    have = _tool_dir(tools, name)
    if have:
        return have
    rel = _gh(f"repos/{repo}/releases/latest", client).json()
    asset = next((a for a in rel["assets"] if re.match(pattern, a["name"])), None)
    if asset is None:
        raise RuntimeError(f"{repo} {rel['tag_name']} has no file matching {pattern}")
    folder = tools / f"{name}-{PLATFORM}-{rel['tag_name']}"
    echo(f"getting {name} {rel['tag_name']} ({repo})")
    tools.mkdir(parents=True, exist_ok=True)
    archive = tools / asset["name"]
    _fetch(asset["browser_download_url"], archive, client, echo, (asset.get("digest") or "").removeprefix("sha256:"))
    shutil.rmtree(folder, ignore_errors=True)
    _safe_extract(archive, folder)
    archive.unlink(missing_ok=True)
    if PLATFORM != "windows":                     # zip files don't keep the executable bit
        for p in folder.rglob("*"):
            if p.is_file() and (p.parent.name == "bin" or p.name == name):
                p.chmod(p.stat().st_mode | 0o755)
    (folder / ".ok").write_text(json.dumps({"repo": repo, "release": rel["tag_name"], "file": asset["name"],
                                            "sha256": asset.get("digest", "")}))
    return folder


def _find(folder: Path, exe: str) -> Path:
    hit = next(iter(sorted((p for p in folder.rglob(exe) if p.is_file()),
                           key=lambda p: (p.parent.name != "bin", len(p.parts)))), None)
    if hit is None:
        raise RuntimeError(f"{exe} not found in {folder}")
    return hit


def toolchain(cfg: HarnessConfig, client: httpx.Client, echo=print, *, fetch: bool = True) -> Toolchain:
    """The tools to build with. Windows: the portable ones in <runners_dir>/.tools (downloaded the first
    time when `fetch`). Elsewhere: the system's cmake and compiler."""
    if PLATFORM == "windows":
        tools = cfg.runners_path / ".tools"
        dirs = {}
        for name, repo, pattern in WINDOWS_TOOLS:
            d = _tool_dir(tools, name)
            if d is None:
                if not fetch:
                    raise FileNotFoundError(f"{name} is not in {tools} yet")
                d = _get_tool(tools, name, repo, pattern, client, echo)
            dirs[name] = d
        gcc = _find(dirs["gcc"], "gcc.exe")
        cmake = _find(dirs["cmake"], "cmake.exe")
        ninja = _find(dirs["ninja"], "ninja.exe")
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([str(gcc.parent), str(cmake.parent), str(ninja.parent), env.get("PATH", "")])
        return Toolchain(str(cmake), "Ninja", env,
                         ["-DCMAKE_C_COMPILER=gcc", "-DCMAKE_CXX_COMPILER=g++",
                          f"-DCMAKE_MAKE_PROGRAM={ninja.as_posix()}",
                          # Windows 10 APIs everywhere (MinGW assumes an older Windows; the projects set it
                          # for their own code but not for all vendored libraries, e.g. cpp-httplib).
                          # -muse-unaligned-vector-move: GCC on Windows can't keep the stack 32-byte aligned
                          # (GCC bug 54412), so its aligned AVX stores to stack slots (vmovaps ymm, [rsp+..])
                          # crash at random; the assembler makes them unaligned moves, as fast on aligned data.
                          f"-DCMAKE_C_FLAGS={WINDOWS_CFLAGS}", f"-DCMAKE_CXX_FLAGS={WINDOWS_CFLAGS}",
                          # one llama-server.exe, without the toolchain's runtime DLLs beside it
                          "-DCMAKE_EXE_LINKER_FLAGS=-static",
                          # ggml's own thread pool, not OpenMP: GCC's libgomp wakes its threads slowly on
                          # Windows, and generation syncs them hundreds of times per token (ik coder:
                          # 2.4 tok/s with it, 14.8 without; prompts the same)
                          "-DGGML_OPENMP=OFF"],
                         " + ".join(d.name for d in dirs.values()), gcc.parent,
                         str(gcc.parent / "objdump.exe") if (gcc.parent / "objdump.exe").exists() else None)
    cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        hint = ("sudo apt install build-essential (or your distribution's compiler packages)" if PLATFORM == "linux"
                else "xcode-select --install")
        raise FileNotFoundError(f"building needs a C++ compiler; install one: {hint}")
    cmake, ninja = shutil.which("cmake"), shutil.which("ninja")
    if cmake:
        return Toolchain(cmake, "Ninja" if ninja else "Unix Makefiles", dict(os.environ), [],
                         f"system cmake, {Path(cxx).name}")
    if PLATFORM != "linux":
        raise FileNotFoundError("building needs cmake: brew install cmake")
    tools = cfg.runners_path / ".tools"          # no cmake: portable CMake and Ninja (no root needed)
    dirs = {}
    for name, repo, pattern in LINUX_TOOLS:
        d = _tool_dir(tools, name)
        if d is None:
            if not fetch:
                raise FileNotFoundError(f"{name} is not in {tools} yet")
            d = _get_tool(tools, name, repo, pattern, client, echo)
        dirs[name] = d
    cmake_p, ninja_p = _find(dirs["cmake"], "cmake"), _find(dirs["ninja"], "ninja")
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([str(cmake_p.parent), str(ninja_p.parent), env.get("PATH", "")])
    return Toolchain(str(cmake_p), "Ninja", env, [f"-DCMAKE_MAKE_PROGRAM={ninja_p}"],
                     f"{Path(cxx).name} + " + " + ".join(d.name for d in dirs.values()))


def build_variants(tc: Toolchain | None = None) -> list[str]:
    """What can be built here: cpu always (on macOS it includes Metal); cuda and vulkan where their
    compilers are found and work with this toolchain."""
    out = ["cpu"]
    if PLATFORM != "windows":       # nvcc on Windows needs Microsoft's compiler, not the portable GCC
        if shutil.which("nvcc"):
            out.append("cuda")
        if shutil.which("glslc"):
            out.append("vulkan")
    return out


# ---- build ----------------------------------------------------------------------------------------


def fetch_source(cfg: HarnessConfig, kind: str, src: SourceRef, client: httpx.Client, echo=print) -> Path:
    """The source at that commit, in <runners_dir>/.src/<kind>-<sha7> (kept for later builds)."""
    root = cfg.runners_path / ".src"
    folder = root / f"{kind}-{src.sha[:7]}"
    if (folder / ".ok").exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    echo(f"getting {src.repo} at {src.sha[:9]} (build {src.number})")
    archive = root / f"{kind}-{src.sha[:7]}.zip"
    _fetch(f"https://api.github.com/repos/{src.repo}/zipball/{src.sha}", archive, client, echo)
    tmp = root / f".{kind}-{src.sha[:7]}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    _safe_extract(archive, tmp)
    archive.unlink(missing_ok=True)
    top = [p for p in tmp.iterdir() if p.is_dir()]
    if len(top) != 1:
        raise RuntimeError(f"unexpected source archive layout: {[p.name for p in tmp.iterdir()]}")
    shutil.rmtree(folder, ignore_errors=True)
    top[0].rename(folder)
    shutil.rmtree(tmp, ignore_errors=True)
    stamp_build_info(folder, src)
    (folder / ".ok").write_text(json.dumps({"repo": src.repo, "ref": src.ref, "sha": src.sha, "number": src.number}))
    return folder


def stamp_build_info(folder: Path, src: SourceRef) -> None:
    """A source archive has no git history, so the build would report "version: 0 (unknown)";
    write the build number and commit into its build-info script instead."""
    p = folder / "cmake" / "build-info.cmake"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    text = re.sub(r"set\(BUILD_NUMBER 0\)", f"set(BUILD_NUMBER {src.number})", text, count=1)
    text = re.sub(r'set\(BUILD_COMMIT "unknown"\)', f'set(BUILD_COMMIT "{src.sha[:9]}")', text, count=1)
    p.write_text(text, encoding="utf-8")


def cmake_configure_args(tc: Toolchain, source: Path, build_dir: Path, variant: str) -> list[str]:
    args = [tc.cmake, "-S", str(source), "-B", str(build_dir), "-G", tc.generator,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DGGML_NATIVE=ON",            # for this CPU (its AVX2/AVX-512 etc.): the fastest here
            "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_CURL=OFF",
            "-DLLAMA_BUILD_TESTS=OFF", *tc.cmake_args]
    if variant == "cuda":
        args.append("-DGGML_CUDA=ON")
    elif variant == "vulkan":
        args.append("-DGGML_VULKAN=ON")
    return args


def _run_logged(cmd: list[str], env: dict, log: Path, echo, cancel: threading.Event | None) -> None:
    """Run a build step at low priority (the machine stays usable), its output to the log; progress,
    warnings' count and errors to echo."""
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00004000 | 0x08000000     # BELOW_NORMAL_PRIORITY_CLASS | CREATE_NO_WINDOW
    else:
        kw["preexec_fn"] = lambda: os.nice(10)
    with open(log, "a", encoding="utf-8", errors="replace") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                encoding="utf-8", errors="replace", **kw)
        stop = threading.Event()

        def watch():
            while not stop.wait(0.5):
                if cancel is not None and cancel.is_set():
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                                       creationflags=0x08000000)
                    else:
                        proc.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
        last_progress = 0.0
        try:
            for line in proc.stdout:
                f.write(line)
                s = line.rstrip()
                step = re.match(r"\[(\d+)/(\d+)\]", s)
                if step:
                    if time.monotonic() - last_progress > 10 or step.group(1) == step.group(2):
                        echo(f"  compiling {step.group(1)}/{step.group(2)}")
                        last_progress = time.monotonic()
                elif re.search(r"\berror\b|CMake Error|FAILED", s) and "-Werror" not in s:
                    echo("  " + s[:300])
            code = proc.wait()
        finally:
            stop.set()
    if cancel is not None and cancel.is_set():
        raise BuildCancelled("cancelled")
    if code != 0:
        raise RuntimeError(f"{Path(cmd[0]).stem} {'--build' if '--build' in cmd else 'configure'} failed "
                           f"(exit {code}); the full output is in {log}")


def _imports(objdump: str, binary: Path) -> list[str]:
    out = subprocess.run([objdump, "-p", str(binary)], capture_output=True, text=True, timeout=60,
                         creationflags=0x08000000 if os.name == "nt" else 0)
    return re.findall(r"DLL Name:\s*(\S+)", out.stdout)


def copy_runtime_dlls(tc: Toolchain, exe: Path) -> list[str]:
    """Copy the toolchain DLLs the program needs (and theirs) beside it: e.g. GCC's OpenMP runtime,
    which CMake links dynamically even when everything else is static."""
    if tc.runtime_dir is None or tc.objdump is None:
        return []
    copied, todo = [], [exe]
    while todo:
        for dll in _imports(tc.objdump, todo.pop()):
            src = tc.runtime_dir / dll
            if src.is_file() and not (exe.parent / dll).exists():
                shutil.copy2(src, exe.parent / dll)
                copied.append(dll)
                todo.append(exe.parent / dll)
    return copied


def _version(exe: Path) -> list[str]:
    out = subprocess.run([str(exe), "--version"], capture_output=True, text=True, timeout=60,
                         creationflags=0x08000000 if os.name == "nt" else 0)
    lines = (out.stdout + out.stderr).strip().splitlines()
    if out.returncode != 0:
        raise OSError(f"exit {out.returncode}: {' / '.join(lines[-3:])}")
    return lines


def build(cfg: HarnessConfig, kind: str, repo: str, ref: str, variant: str, name: str | None, echo=print,
          client: httpx.Client | None = None, cancel: threading.Event | None = None,
          jobs: int | None = None) -> tuple[str, Path, str]:
    """Build llama-server from `repo` at `ref` into <runners_dir>/<name>. Returns (name, its path,
    a description)."""
    client = client or httpx.Client(timeout=httpx.Timeout(30, read=300))
    tc = toolchain(cfg, client, echo)
    if variant not in build_variants(tc):
        raise ValueError(f"can't build {variant!r} here; can build: {', '.join(build_variants(tc))}")
    src = resolve_source(repo, ref, client)
    name = name or f"{kind}-b{src.number}-{variant}"
    folder = cfg.runners_path / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; pick another name or delete it")
    source = fetch_source(cfg, kind, src, client, echo)
    if cancel is not None and cancel.is_set():
        raise BuildCancelled("cancelled")
    build_dir = source / f"build-{PLATFORM}-{variant}"
    logs = cfg.runners_path / ".builds"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{name}.log"
    log.write_text(f"{kind} {repo} {src.sha} (build {src.number}), {variant}, tools: {tc.description}\n", encoding="utf-8")
    env = dict(tc.env, GIT_DIR=str(source / ".no-git"))   # never pick up a repository around the folder
    shutil.rmtree(build_dir, ignore_errors=True)          # from scratch: no cache from other tools or flags
    echo(f"configuring ({tc.description})")
    _run_logged(cmake_configure_args(tc, source, build_dir, variant), env, log, echo, cancel)
    jobs = jobs or os.cpu_count() or 4
    echo(f"building llama-server with {jobs} jobs at low priority (a few minutes)")
    _run_logged([tc.cmake, "--build", str(build_dir), "--config", "Release", "--target", "llama-server",
                 "-j", str(jobs)], env, log, echo, cancel)
    exe_name = "llama-server.exe" if PLATFORM == "windows" else "llama-server"
    built = next(iter(sorted(build_dir.rglob(exe_name), key=lambda p: len(p.parts))), None)
    if built is None:
        raise RuntimeError(f"the build finished but made no {exe_name}; see {log}")
    folder.mkdir(parents=True)
    shutil.copy2(built, folder / exe_name)
    for lib in built.parent.glob("*.dll" if PLATFORM == "windows" else "*.so*"):
        shutil.copy2(lib, folder / lib.name)
    if PLATFORM == "macos":
        for lib in built.parent.glob("*.dylib"):
            shutil.copy2(lib, folder / lib.name)
        for metal in build_dir.rglob("*.metal"):
            shutil.copy2(metal, folder / metal.name)
    exe = folder / exe_name
    runtime = copy_runtime_dlls(tc, exe)
    if runtime:
        echo(f"  with the toolchain's {', '.join(runtime)}")
    try:
        version = _version(exe)
    except (OSError, subprocess.SubprocessError) as e:
        shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError(f"the built llama-server doesn't start: {e}")
    (folder / "build-info.json").write_text(json.dumps({
        "kind": kind, "repo": repo, "ref": src.ref, "commit": src.sha, "build": src.number, "variant": variant,
        "tools": tc.description, "built": time.strftime("%Y-%m-%d %H:%M"), "version": version[:2],
        "cmake": cmake_configure_args(tc, Path("<source>"), Path("<build>"), variant)[1:]}, indent=2), encoding="utf-8")
    echo(f"built {exe}: {' / '.join(version[:2])}")
    desc = f"{kind} b{src.number} ({src.sha[:9]}), {variant.upper() if variant == 'cpu' else variant}, built here from source for this CPU"
    return name, exe, desc

"""Build a runner (llama-server) from source, for projects that publish no official builds for this
system (ik_llama.cpp). Projects that do (llama.cpp) are downloaded instead; see runner_tools.get_runner.

On Windows the build tools are portable and kept in <runners_dir>/.tools, so nothing is installed
system-wide and nothing needs administrator rights: GCC (WinLibs' MinGW-w64 build), CMake and Ninja, each
from its project's GitHub releases with the SHA-256 GitHub publishes. GCC rather than clang: these projects
are developed with GCC on Linux, and their code leans on headers GCC's C++ library includes indirectly. Elsewhere the system's cmake and C++
compiler are used. NVIDIA's compiler on Windows works only with Microsoft's (Visual Studio), so CUDA
builds are offered only where nvcc and a compiler it accepts are found.

A build may carry local patches (unified diffs): they are applied to a copy of the source, kept beside
the runner (<runner>/patches) and named in its build-info.json, so `rebuild` can build it again, from the
same commit or a newer one, with the same patches."""

from __future__ import annotations

import hashlib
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
        tools = cfg.build_path / "tools"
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
    tools = cfg.build_path / "tools"          # no cmake: portable CMake and Ninja (no root needed)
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
    """The source at that commit, in <build_dir>/src/<kind>-<sha7> (kept for later builds)."""
    root = cfg.build_path / "src"
    folder = root / f"{kind}-{src.sha[:7]}"
    if (folder / ".ok").exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    temp = cfg.temp_path
    temp.mkdir(parents=True, exist_ok=True)
    echo(f"getting {src.repo} at {src.sha[:9]} (build {src.number})")
    archive = temp / f"{kind}-{src.sha[:7]}.zip"
    _fetch(f"https://api.github.com/repos/{src.repo}/zipball/{src.sha}", archive, client, echo)
    tmp = temp / f"{kind}-{src.sha[:7]}.unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    _safe_extract(archive, tmp)
    archive.unlink(missing_ok=True)
    top = [p for p in tmp.iterdir() if p.is_dir()]
    if len(top) != 1:
        raise RuntimeError(f"unexpected source archive layout: {[p.name for p in tmp.iterdir()]}")
    shutil.rmtree(folder, ignore_errors=True)
    shutil.move(str(top[0]), str(folder))
    shutil.rmtree(tmp, ignore_errors=True)
    stamp_build_info(folder, src)
    (folder / ".ok").write_text(json.dumps({"repo": src.repo, "ref": src.ref, "sha": src.sha, "number": src.number}))
    return folder


def build_log(cfg: HarnessConfig, name: str) -> Path:
    """A runner's build log: <build_dir>/logs/<name>-<system>.log (one build folder serves every system)."""
    return cfg.build_path / "logs" / f"{name}-{PLATFORM}.log"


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
          jobs: int | None = None, patches: list[Path] = (), dest: Path | None = None) -> tuple[str, Path, str]:
    """Build llama-server from `repo` at `ref`, with local `patches` applied, into <runners_dir>/<name>
    (or `dest`). Returns (name, its path, a description)."""
    client = client or httpx.Client(timeout=httpx.Timeout(30, read=300))
    tc = toolchain(cfg, client, echo)
    if variant not in build_variants(tc):
        raise ValueError(f"can't build {variant!r} here; can build: {', '.join(build_variants(tc))}")
    src = resolve_source(repo, ref, client)
    name = name or f"{kind}-b{src.number}-{variant}"
    folder = dest or cfg.runners_path / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; pick another name or delete it")
    patches = [Path(x) for x in patches]
    for pf in patches:
        if not pf.is_file():
            raise FileNotFoundError(f"patch {pf} not found")
    source = fetch_source(cfg, kind, src, client, echo)
    if patches:
        source = patched_source(source, patches, echo, cfg.temp_path)
    if cancel is not None and cancel.is_set():
        raise BuildCancelled("cancelled")
    build_dir = source / f"build-{PLATFORM}-{variant}"
    log = build_log(cfg, name)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"{kind} {repo} {src.sha} (build {src.number}), {variant}, tools: {tc.description}"
                   + (f", patches: {', '.join(pf.name for pf in patches)}" if patches else "") + "\n", encoding="utf-8")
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
    if patches:
        (folder / "patches").mkdir()
        for pf in patches:                  # kept with the runner: a rebuild applies them again
            shutil.copy2(pf, folder / "patches" / pf.name)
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
        "patches": [{"file": pf.name, "sha256": hashlib.sha256(pf.read_bytes()).hexdigest()} for pf in patches],
        "cmake": cmake_configure_args(tc, Path("<source>"), Path("<build>"), variant)[1:]}, indent=2), encoding="utf-8")
    echo(f"built {exe}: {' / '.join(version[:2])}")
    desc = f"{kind} b{src.number} ({src.sha[:9]}), {variant.upper() if variant == 'cpu' else variant}, built here from source for this CPU"
    if patches:
        desc += f", with local patches ({', '.join(pf.stem for pf in patches)})"
    return name, exe, desc


# ---- local patches --------------------------------------------------------------------------------


class PatchError(RuntimeError):
    pass


_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _patch_target(header: str, root: Path) -> Path:
    """The file a +++ line names, under root: `diff -u` and `git diff` paths alike (a/, b/, ../x/ prefixes
    are dropped until the rest names a file in the tree)."""
    raw = header[4:].split("\t")[0].strip()
    parts = [x for x in raw.replace("\\", "/").split("/") if x not in ("", ".")]
    if not parts or raw.startswith("/") or ":" in parts[0]:
        raise PatchError(f"unsafe or empty path in the patch: {raw!r}")
    for i in range(len(parts)):
        rest = parts[i:]
        if ".." in rest:
            continue
        if (root.joinpath(*rest)).is_file():
            return root.joinpath(*rest)
    raise PatchError(f"the patch changes {raw}, which isn't in this source")


def apply_patch(text: str, root: Path, label: str = "patch") -> list[Path]:
    """Apply a unified diff to existing files under root. Each hunk must match its context and removed
    lines exactly; it may have moved (the file changed elsewhere). Nothing is written unless every hunk
    applies. Returns the files changed."""
    lines = text.splitlines()
    files: list[tuple[Path, list[tuple[int, list[str], list[str]]]]] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            if lines[i][4:].startswith("/dev/null") or lines[i + 1][4:].startswith("/dev/null"):
                raise PatchError(f"{label}: adding or removing files isn't supported")
            files.append((_patch_target(lines[i + 1], root), []))
            i += 2
            continue
        m = _HUNK.match(lines[i])
        if m and files:
            start, old, new = int(m.group(1)), [], []
            want_old = int(m.group(2)) if m.group(2) is not None else 1
            want_new = int(m.group(4)) if m.group(4) is not None else 1
            i += 1
            while i < len(lines) and (len(old) < want_old or len(new) < want_new):
                ln = lines[i]
                if ln.startswith("\\"):           # "\ No newline at end of file"
                    i += 1
                    continue
                tag, body = (ln[:1], ln[1:]) if ln else (" ", "")
                if tag == " ":
                    old.append(body)
                    new.append(body)
                elif tag == "-":
                    old.append(body)
                elif tag == "+":
                    new.append(body)
                else:
                    raise PatchError(f"{label}: malformed hunk at line {i + 1}")
                i += 1
            files[-1][1].append((start, old, new))
            continue
        i += 1
    if not files:
        raise PatchError(f"{label}: no changes found (not a unified diff?)")
    out: dict[Path, str] = {}
    for path, hunks in files:
        raw = out.get(path) or path.read_bytes().decode("utf-8")
        nl = "\r\n" if "\r\n" in raw else "\n"
        body = raw.split(nl)
        offset = 0
        for n, (start, old, new) in enumerate(hunks, 1):
            at = _find_block(body, old, max(0, start - 1 + offset))
            if at is None:
                raise PatchError(f"{label}: change {n} to {path.relative_to(root).as_posix()} (near line {start}) "
                                 "doesn't match this source; the patch needs updating for it")
            body[at:at + len(old)] = new
            offset = at - (start - 1) + len(new) - len(old)
        out[path] = nl.join(body)
    for path, content in out.items():
        path.write_bytes(content.encode("utf-8"))
    return list(out)


def _find_block(body: list[str], block: list[str], near: int) -> int | None:
    """Where `block` starts in body, the nearest match to line `near`."""
    if not block:
        return min(near, len(body))
    for d in range(len(body) + 1):
        for at in ((near - d, near + d) if d else (near,)):
            if 0 <= at <= len(body) - len(block) and body[at:at + len(block)] == block:
                return at
    return None


def patched_source(source: Path, patches: list[Path], echo=print, temp: Path | None = None) -> Path:
    """A copy of `source` with the patches applied, beside it: <source>-p<hash of the patches> (kept, like
    the source, for later builds); made in `temp` first."""
    digest = hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in patches)).hexdigest()[:8]
    folder = source.parent / f"{source.name}-p{digest}"
    if (folder / ".ok").exists():
        return folder
    tmp = (temp or source.parent) / f"{folder.name}.patching"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)
    def skip(folder, names):          # the source's own build folders and marker, not cmake/build-info.cmake
        if Path(folder) != source:
            return []
        return [n for n in names if n == ".ok" or (n.startswith("build-") and (source / n).is_dir())]
    shutil.copytree(source, tmp, ignore=skip)
    try:
        for p in patches:
            echo(f"applying {p.name}")
            apply_patch(p.read_text(encoding="utf-8"), tmp, p.name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(folder, ignore_errors=True)
    shutil.move(str(tmp), str(folder))
    (folder / ".ok").write_text(json.dumps({"source": source.name, "patches": [p.name for p in patches]}))
    return folder


# ---- rebuild --------------------------------------------------------------------------------------


@dataclass
class Recipe:
    """How a runner was built here (from its build-info.json)."""
    kind: str
    repo: str
    commit: str
    build: int
    variant: str
    patches: list[Path]
    built: str = ""

    def describe(self) -> str:
        p = f", patches: {', '.join(x.name for x in self.patches)}" if self.patches else ""
        return f"{self.repo} b{self.build} ({self.commit[:9]}), {self.variant}{p}; built {self.built or '?'}"


def recipe(folder: Path) -> Recipe:
    """A source-built runner's recipe; ValueError for runners that weren't built here."""
    info_file = Path(folder) / "build-info.json"
    try:
        info = json.loads(info_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"{folder.name} wasn't built here from source (no build-info.json); downloaded "
                         "runners are updated by getting a newer release")
    except (OSError, ValueError) as e:
        raise ValueError(f"{info_file}: {e}")
    patches = []
    for p in info.get("patches") or []:
        f = Path(folder) / "patches" / p["file"]
        if not f.is_file():
            raise ValueError(f"{folder.name}: its patch {p['file']} is missing from {f.parent}")
        patches.append(f)
    return Recipe(info["kind"], info["repo"], info["commit"], int(info.get("build") or 0), info["variant"], patches,
                  info.get("built", ""))


def rebuilt_name(name: str, kind: str, number: int, variant: str) -> str:
    """The name of a newer build of runner `name`: its build number replaced (ik_llama.cpp-b5451-cpu-pinned
    -> ik_llama.cpp-b5460-cpu-pinned)."""
    new = re.sub(r"-b\d+(?=-|$)", f"-b{number}", name, count=1)
    return new if new != name else f"{kind}-b{number}-{variant}"


def rebuild(cfg: HarnessConfig, name: str, folder: Path, ref: str = "", new_name: str | None = None, echo=print,
            client: httpx.Client | None = None, cancel: threading.Event | None = None,
            jobs: int | None = None) -> tuple[str, Path, str]:
    """Build runner `name` (in `folder`) again with its recipe: from its own commit (ref "") in place, with
    today's build tools; or from `ref` ("latest": the newest source) as a new runner, `new_name` or its name
    with the new build number. Returns (name, path of llama-server, description)."""
    client = client or httpx.Client(timeout=httpx.Timeout(30, read=300))
    r = recipe(folder)
    src = resolve_source(r.repo, ref or r.commit, client)
    if src.sha != r.commit or new_name:
        target = new_name or rebuilt_name(name, r.kind, src.number, r.variant)
        if target == name:
            raise ValueError("a newer build needs another name")
        echo(f"{name}: b{r.build} -> b{src.number} ({src.sha[:9]}) as {target}")
        return build(cfg, r.kind, r.repo, src.sha, r.variant, target, echo, client, cancel, jobs, r.patches)
    if ref and ref != r.commit:
        echo(f"{name} is already at the newest commit of {r.repo} (b{src.number}); building it again")
    # Same commit: build in the temp folder, then swap the folders (fails while a model runs on it).
    new = cfg.temp_path / f"{name}.rebuild"
    shutil.rmtree(new, ignore_errors=True)
    patch_copies = cfg.temp_path / f"{name}.patches"
    shutil.rmtree(patch_copies, ignore_errors=True)
    if r.patches:                          # the build copies them in; keep them out of the folder it replaces
        patch_copies.mkdir(parents=True)
        for p in r.patches:
            shutil.copy2(p, patch_copies / p.name)
    try:
        _, exe, desc = build(cfg, r.kind, r.repo, src.sha, r.variant, name, echo, client, cancel, jobs,
                             [patch_copies / p.name for p in r.patches], dest=new)
    finally:
        shutil.rmtree(patch_copies, ignore_errors=True)
    old = cfg.temp_path / f"{name}.old"
    shutil.rmtree(old, ignore_errors=True)
    try:
        shutil.move(str(folder), str(old))
    except OSError as e:
        shutil.rmtree(new, ignore_errors=True)
        raise RuntimeError(f"can't replace {folder} (is a model running on it? stop the harness first): {e}")
    shutil.move(str(new), str(folder))
    shutil.rmtree(old, ignore_errors=True)
    exe = folder / exe.name
    echo(f"rebuilt {exe}")
    return name, exe, desc

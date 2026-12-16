"""`harness runners …`: list, check, install and benchmark llama-server builds."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import random
import re
import shutil
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import PLATFORM, HarnessConfig
from .registry import ModelSpec, Registry
from .runners import Runner, RunnerProbe, filter_args

# Each kind's official repository. A runner is downloaded when that repository's releases have builds
# for this system (llama.cpp), and built from its source when they don't (ik_llama.cpp publishes none).
SOURCES = {
    "llama.cpp": {"repo": "ggml-org/llama.cpp", "prefix": "llama-",
                  # Windows: cudart-llama-bin-<build>.zip; Linux: cudart-llama-<tag>-bin-<build>.tar.gz
                  "cudart": ["cudart-llama-bin-{build}.zip", "cudart-llama-{tag}-bin-{build}.tar.gz"]},
    "ik_llama.cpp": {"repo": "ikawrakow/ik_llama.cpp", "prefix": "ik_llama-", "cudart": ""},
    # One portable program for every system: "full" bundles its GPU libraries (Vulkan; its CUDA library
    # needs compute capability 7.5+), "thin" is CPU only.
    "llamafile": {"repo": "mozilla-ai/llamafile", "prefix": "llamafile-", "cudart": "",
                  "single": {"full": "llamafile-{tag}", "thin": "llamafile-{tag}-thin"}},
}
_OS_WORD = {"windows": "win", "linux": "ubuntu", "macos": "macos"}[PLATFORM]
_OTHER_ARCH = ("x64|x86_64|amd64" if platform.machine().lower() in ("arm64", "aarch64") else "arm64|aarch64") + "|s390x"
_ARCHIVES = (".zip", ".tar.gz")     # Windows and macOS builds are zips, Linux ones tarballs


# ---- list / check --------------------------------------------------------------------------------


@dataclass
class RunnerRow:
    name: str
    kind: str
    available: str          # "yes", or why not
    version: str = ""
    backend: str = ""
    program: str = ""
    models: tuple[str, ...] = ()


def runner_rows(cfg: HarnessConfig, reg: Registry, probe: RunnerProbe, refresh: bool = False) -> list[RunnerRow]:
    users: dict[str, list[str]] = {}
    for m in reg.models.values():
        if m.llama_server:
            continue
        try:
            name = cfg.runners_for(m)[0].name          # the runner it would start on now
        except FileNotFoundError:
            name = m.runner[0]
        users.setdefault(name, []).append(m.id)
        if m.vision_runner and (m.mmproj or m.mmproj_path):
            try:
                vname = cfg.runners_for(m, vision=True)[0].name
            except FileNotFoundError:
                vname = m.vision_runner[0]
            if vname != name:
                users.setdefault(vname, []).append(f"{m.id} (images)")
    rows = []
    names = list(cfg.runners) + ([] if cfg.default_runner else ["default"])
    for name in names:
        try:
            r = cfg.runner(name)
        except (KeyError, FileNotFoundError) as e:
            rows.append(RunnerRow(name, cfg.runners[name].kind if name in cfg.runners else "llama.cpp", str(e),
                                  models=tuple(users.get(name, ()))))
            continue
        if r is None:
            rows.append(RunnerRow(name, cfg.runners[name].kind, f"not set for {PLATFORM}", models=tuple(users.get(name, ()))))
            continue
        info = probe.info(r, refresh)
        rows.append(RunnerRow(name, r.kind, "yes" if not info.error else info.error, info.version, info.backend,
                              r.program, tuple(users.get(name, ()))))
    return rows


def check_models(cfg: HarnessConfig, reg: Registry, probe: RunnerProbe) -> list[tuple[str, str, list[str], str]]:
    """Per model: (model, runner it would start on, flags left out there, problem)."""
    out = []
    for m in reg.models.values():
        variants = [(m.id, False)]
        if m.vision_runner and (m.mmproj or m.mmproj_path):
            variants.append((f"{m.id} (images)", True))
        for label, vision in variants:
            try:
                runner = cfg.runners_for(m, vision)[0]
            except FileNotFoundError as e:
                out.append((label, "-", [], str(e)))
                continue
            info = probe.info(runner)
            _, dropped = filter_args(m.args_for(runner), info.flags)
            out.append((label, runner.name, dropped, info.error))
    return out


# ---- install -------------------------------------------------------------------------------------


def _gh(path: str, client: httpx.Client) -> dict | list:
    from .runner_build import github
    return github(path, client).json()


def available_builds(release: dict, kind: str) -> list[str]:
    """Builds in a release for this system, e.g. win-cuda-12.4-x64, win-cpu-haswell-avx2."""
    src = SOURCES[kind]
    tag = release["tag_name"]
    if src.get("single"):
        names = {a["name"] for a in release.get("assets", [])}
        return [b for b, pattern in src["single"].items() if pattern.format(tag=tag) in names]
    pre = f"{src['prefix']}{tag}-bin-"
    out = []
    for a in release.get("assets", []):
        n = a["name"]
        ext = next((e for e in _ARCHIVES if n.endswith(e)), None)
        if n.startswith(pre) and ext and n[len(pre):].startswith(_OS_WORD):
            build = n[: -len(ext)][len(pre):]
            if not re.search(rf"-({_OTHER_ARCH})(\b|$)", build):      # builds for another kind of CPU
                out.append(build)
    return sorted(out)


def find_release(kind: str, tag: str, client: httpx.Client) -> dict:
    repo = SOURCES[kind]["repo"]
    if tag != "latest":
        return _gh(f"repos/{repo}/releases/tags/{tag}", client)
    for rel in _gh(f"repos/{repo}/releases?per_page=15", client):   # the newest release that has builds
        if available_builds(rel, kind):
            return rel
    raise RuntimeError(f"no recent {kind} release has builds for {PLATFORM}")


def _download(asset: dict, dest: Path, client: httpx.Client, echo) -> None:
    want = (asset.get("digest") or "").removeprefix("sha256:")
    h = hashlib.sha256()
    with client.stream("GET", asset["browser_download_url"], follow_redirects=True) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            done = 0
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
        echo(f"  {asset['name']}: {done / 1048576:.0f} MB")
    if want and h.hexdigest() != want:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"{asset['name']}: SHA-256 doesn't match the release's ({h.hexdigest()} vs {want})")
    if not want:
        echo(f"  (the release gives no SHA-256 for {asset['name']}; not verified)")


@dataclass
class Plan:
    """How to get a runner: "download" an official release's build, or "build" from the official source."""
    kind: str
    method: str              # "download" or "build"
    version: str             # release tag, or "b<number> (<sha>)" of the commit to build
    variants: list[str]      # builds to download, or what can be built here (cpu, cuda, vulkan)
    note: str = ""
    ref: str = ""            # build: the commit


def _official_release(kind: str, tag: str, client: httpx.Client) -> dict | None:
    """The official release (tag, or the newest with builds) with builds for this system, if any."""
    try:
        return find_release(kind, tag, client)
    except RuntimeError:
        return None
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return None
        raise


def plan(cfg: HarnessConfig, kind: str, tag: str, client: httpx.Client) -> Plan:
    """Download when the official repository has release builds for this system; build from its source
    only when it has none (never build what is released)."""
    from . import runner_build
    if kind not in SOURCES:
        raise ValueError(f"kind: one of {', '.join(SOURCES)}")
    repo = SOURCES[kind]["repo"]
    rel = _official_release(kind, tag, client)
    if rel is not None:
        return Plan(kind, "download", rel["tag_name"], available_builds(rel, kind),
                    f"official release {rel['tag_name']} of {repo} ({rel.get('published_at', '')[:10]})")
    if tag not in ("", "latest") and any(available_builds(r, kind) for r in _gh(f"repos/{repo}/releases?per_page=15", client)):
        raise ValueError(f"{repo} has no release {tag!r}; it publishes builds, so pick one of its releases "
                         "(source builds are only for projects without them)")
    src = runner_build.resolve_source(repo, tag, client)
    try:
        tc = runner_build.toolchain(cfg, client, fetch=False)
        tools = f"build tools: {tc.description}"
    except FileNotFoundError as e:
        tc = None
        if PLATFORM == "windows":
            tools = ("build tools: GCC (WinLibs), CMake and Ninja are downloaded first (about 330 MB, into "
                     f"{cfg.build_path / 'tools'})")
        elif "is not in" in str(e):
            tools = f"build tools: the system's compiler; CMake and Ninja are downloaded first (about 60 MB, into " \
                    f"{cfg.build_path / 'tools'})"
        else:
            tools = str(e)
    return Plan(kind, "build", f"b{src.number} ({src.sha[:9]})", runner_build.build_variants(tc),
                f"{repo} publishes no builds for {PLATFORM}: built here from its source at {src.ref}; {tools}",
                ref=src.sha)


def get_runner(cfg: HarnessConfig, kind: str, tag: str, variant: str, name: str | None, echo=print,
               client: httpx.Client | None = None, cancel=None, patches: list[Path] = ()) -> tuple[str, Path, str]:
    """Download or build a runner, as `plan` decides; `patches` (local unified diffs) only for builds.
    Returns (name, path of llama-server, description)."""
    from . import runner_build
    client = client or httpx.Client(timeout=httpx.Timeout(30, read=300))
    p = plan(cfg, kind, tag, client)
    if p.method == "download":
        if patches:
            raise ValueError(f"{kind} is downloaded as an official release build; patches apply only to builds "
                             "from source")
        name, exe = install(cfg, kind, p.version, variant, name, echo, client)
        return name, exe, f"{kind} {p.version}, official {variant} build"
    return runner_build.build(cfg, kind, SOURCES[kind]["repo"], p.ref, variant, name, echo, client, cancel,
                              patches=patches)


def install(cfg: HarnessConfig, kind: str, tag: str, build: str, name: str | None, echo=print,
            client: httpx.Client | None = None) -> tuple[str, Path]:
    """Download a release build into runners_dir/<name>; returns (name, path of llama-server)."""
    client = client or httpx.Client(timeout=httpx.Timeout(30, read=300))
    rel = find_release(kind, tag, client)
    tag = rel["tag_name"]
    builds = available_builds(rel, kind)
    if build not in builds:
        raise ValueError(f"{kind} {tag} has no build {build!r} for {PLATFORM}; builds: {', '.join(builds)}")
    src = SOURCES[kind]
    assets = {a["name"]: a for a in rel["assets"]}
    if src.get("single"):
        return _install_single(cfg, kind, tag, build, name, assets[src["single"][build].format(tag=tag)], echo, client)
    wanted = [next(n for n in (f"{src['prefix']}{tag}-bin-{build}{e}" for e in _ARCHIVES) if n in assets)]
    for pattern in (src["cudart"] if isinstance(src["cudart"], list) else [src["cudart"]]):
        cudart = pattern.format(tag=tag, build=build) if pattern else ""
        if "cuda" in build and cudart in assets:
            wanted.append(cudart)       # the CUDA runtime libraries the build needs
    name = name or default_name(kind, tag, build)
    folder = cfg.runners_path / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; pick another --name or delete it")
    dl = cfg.temp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    echo(f"{kind} {tag} ({src['repo']}), build {build} -> {folder}")
    for n in wanted:
        _download(assets[n], dl / n, client, echo)
    folder.mkdir(parents=True)
    try:
        _extract(dl / wanted[0], folder)
        exe = next((p for p in sorted(folder.rglob("llama-server*"), key=lambda p: len(p.parts))
                    if p.suffix in ("", ".exe") and p.is_file()), None)
        if exe is None:
            raise RuntimeError(f"{wanted[0]} has no llama-server")
        for n in wanted[1:]:            # the CUDA runtime goes next to llama-server, whatever its folders
            tmp = folder / ".unpack"
            _extract(dl / n, tmp)
            for f in tmp.rglob("*"):
                if f.is_file() or f.is_symlink():
                    os.replace(f, exe.parent / f.name)
            shutil.rmtree(tmp)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for n in wanted:
            (dl / n).unlink(missing_ok=True)
    if PLATFORM != "windows":
        exe.chmod(0o755)
    return name, exe


def _extract(archive: Path, dest: Path) -> None:
    """Unpack a .zip or .tar.gz, refusing absolute paths, .. and links that point outside."""
    import tarfile
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                if m.name.startswith(("/", "\\")) or ".." in Path(m.name).parts or (
                        (m.issym() or m.islnk()) and (m.linkname.startswith("/") or ".." in Path(m.linkname).parts)):
                    raise RuntimeError(f"{archive.name}: unsafe path in the archive: {m.name}")
                if not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
                    raise RuntimeError(f"{archive.name}: unexpected entry {m.name}")
            t.extractall(dest, filter="tar" if hasattr(tarfile, "data_filter") else None)
        return
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():               # no absolute paths or .. in the archive
            if member.startswith(("/", "\\")) or ".." in Path(member).parts:
                raise RuntimeError(f"{archive.name}: unsafe path in the archive: {member}")
        z.extractall(dest)


def _install_single(cfg: HarnessConfig, kind: str, tag: str, build: str, name: str | None, asset: dict, echo,
                    client: httpx.Client) -> tuple[str, Path]:
    """A release that is one program (llamafile): runners_dir/<name>/<kind>[.exe]."""
    name = name or default_name(kind, tag, build)
    folder = cfg.runners_path / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; pick another --name or delete it")
    dl = cfg.temp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    echo(f"{kind} {tag} ({SOURCES[kind]['repo']}), {build} -> {folder}")
    _download(asset, dl / asset["name"], client, echo)
    folder.mkdir(parents=True)
    exe = folder / (kind + (".exe" if PLATFORM == "windows" else ""))   # Windows runs it only as .exe
    shutil.move(str(dl / asset["name"]), exe)
    if PLATFORM != "windows":
        exe.chmod(0o755)
    return name, exe


def default_name(kind: str, version: str, variant: str) -> str:
    """e.g. llama.cpp-b13171-cuda-12.4, ik_llama.cpp-b5432-cpu."""
    short = re.sub(r"^main-", "", version).split("-")[0].split(" ")[0]
    v = re.sub(r"-?(x64|x86_64|arm64|amd64)$", "", re.sub(r"^(win|ubuntu|macos|linux)-", "", variant)) or "cpu"
    return f"{kind}-{short}-{v}"


def config_path(exe: Path, folder: Path | None = None) -> str:
    """How harness.yaml names a runner's program: its absolute path (with / separators)."""
    return Path(os.path.abspath(os.path.expanduser(str(exe)))).as_posix()


def in_runners_dir(cfg: HarnessConfig, program: str | Path) -> bool:
    """Whether a program is in a runner's own folder under runners_dir (<runners_dir>/<name>/…)."""
    try:
        rel = Path(program).resolve().relative_to(cfg.runners_path.resolve())
    except ValueError:
        return False
    return len(rel.parts) >= 2


# Folders bigger than this aren't a runner's own (e.g. /usr/bin): copying them is refused.
_ADOPT_MAX_FILES, _ADOPT_MAX_BYTES = 3000, 8 * 1024 ** 3


def adopt(cfg: HarnessConfig, name: str, program: str | Path, echo=print) -> Path:
    """Copy a runner that lives elsewhere (its program's folder, with the libraries beside it) into
    <runners_dir>/<name>; returns the program's path there. The original is left as it is."""
    program = Path(program).resolve()
    src = program.parent
    dest = cfg.runners_path / name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists")
    files = [f for f in src.rglob("*") if f.is_file()]
    size = sum(f.stat().st_size for f in files)
    if len(files) > _ADOPT_MAX_FILES or size > _ADOPT_MAX_BYTES:
        raise ValueError(f"{src} holds {len(files)} files ({size / 1024 ** 3:.1f} GB), more than one program's "
                         f"folder; copy the runner's files into {dest} yourself")
    echo(f"copying {src} ({size / 1024 ** 2:.0f} MB) to {dest}")
    cfg.ensure_dirs()
    tmp = cfg.temp_path / f"{name}.copy"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp, symlinks=True)
    shutil.move(str(tmp), str(dest))
    return dest / program.name


def tidy(cfg: HarnessConfig, harness_yaml: Path, echo=print) -> list[str]:
    """Put this system's runners in the runners folder with absolute paths: one that lives elsewhere is
    copied into <runners_dir>/<name>; a path given relatively, with ~ or as a bare name becomes absolute.
    Other systems' paths are kept. Returns what changed."""
    from ruamel.yaml.comments import CommentedMap

    from .client.settings import Settings, _scalar
    from .config import PLATFORM, for_platform, is_per_platform
    s = Settings.load(harness_yaml)
    runners = s.harness_doc.get("runners") or {}
    done = []
    for name, entry in runners.items():
        if not isinstance(entry, dict):
            continue
        raw = for_platform(entry.get("path"))
        if raw in (None, "") or isinstance(raw, list):      # not on this system, or a command line
            continue
        try:
            r = cfg.runner(str(name))
        except (KeyError, FileNotFoundError) as e:
            echo(f"{name}: skipped ({e})")
            continue
        if r is None:
            continue
        program = Path(r.program)
        if in_runners_dir(cfg, program):
            new = config_path(program)
            what = "absolute path"
        else:
            new = config_path(adopt(cfg, str(name), program, echo))
            what = f"copied from {program.parent}"
        if str(raw) == new:
            continue
        path = entry.get("path")
        if is_per_platform(path) and PLATFORM in path:
            path[PLATFORM] = _scalar(new)
        else:                         # shared by every system (or their default): this system's own now
            m = CommentedMap()
            m[PLATFORM] = _scalar(new)
            if is_per_platform(path):
                m.update(path)
            elif path:
                m["default"] = path
            m.fa.set_flow_style()
            entry["path"] = m
        done.append(f"{name}: {what} -> {new}")
    if done:
        s.save_harness_doc()
    return done


def rename_runner(cfg: HarnessConfig, harness_yaml: Path, old: str, new: str) -> list[str]:
    """Rename runner `old` to `new` everywhere: its entry (same place and comments), default_runner, the
    models' runner, vision_runner and runner_args, and its folder under runners_dir. Returns what changed."""
    from .client.settings import Settings, _scalar
    from .config import PLATFORM, is_per_platform
    s = Settings.load(harness_yaml)
    runners = s.harness_doc.get("runners")
    if not runners or old not in runners:
        raise KeyError(f"no runner called {old!r}")
    if new in runners:
        raise ValueError(f"there is already a runner called {new!r}")
    done = []
    entry = runners[old]
    program = None
    try:
        r = cfg.runner(old)
        program = Path(r.program) if r is not None else None
    except (KeyError, FileNotFoundError):
        pass
    if program is not None and in_runners_dir(cfg, program):
        top = cfg.runners_path / program.resolve().relative_to(cfg.runners_path.resolve()).parts[0]
        if top.name == old:
            dest = cfg.runners_path / new
            if dest.exists():
                raise FileExistsError(f"{dest} already exists")
            try:
                os.replace(top, dest)
            except OSError as e:
                raise RuntimeError(f"can't rename {top} (is a model running on it? stop the harness first): {e}")
            new_path = config_path(dest / program.resolve().relative_to(top.resolve()))
            path = entry.get("path")
            if is_per_platform(path):
                path[PLATFORM] = _scalar(new_path)
            else:
                entry["path"] = _scalar(new_path)
            done.append(f"folder {top.name} -> {dest.name}")
    pos = list(runners).index(old)
    comment = runners.ca.items.pop(old, None)
    del runners[old]
    runners.insert(pos, new, entry)
    if comment is not None:
        runners.ca.items[new] = comment
    done.append(f"runner {old} -> {new}")
    d = s.harness_doc.get("default_runner")
    if d == old:
        s.harness_doc["default_runner"] = new
        done.append("default_runner")
    elif is_per_platform(d):
        for k in list(d):
            if d[k] == old:
                d[k] = new
                done.append(f"default_runner ({k})")
    s.save_harness_doc()
    models = []

    def swap(container, key) -> bool:
        v = container[key]
        if isinstance(v, list):
            hit = old in v
            for i, x in enumerate(v):
                if x == old:
                    v[i] = new
            return hit
        if isinstance(v, dict) and is_per_platform(v):
            return any([swap(v, k) for k in list(v)])
        if v == old:
            container[key] = new
            return True
        return False
    for m in s.models_doc.get("models") or []:
        hit = any([swap(m, k) for k in ("runner", "vision_runner") if k in m])
        ra = m.get("runner_args")
        if isinstance(ra, dict) and old in ra:
            pos = list(ra).index(old)
            val = ra.pop(old)
            ra.insert(pos, new, val)
            hit = True
        if hit:
            models.append(str(m.get("id")))
    if models:
        s.save_models_doc()
        done.append(f"models: {', '.join(models)}")
    return done


def register(harness_yaml: Path, name: str, exe: Path, kind: str, description: str = "", *,
             like: str | None = None) -> None:
    """Add a runner to harness.yaml (as this system's path, see config_path), keeping the file's comments.
    `like`: copy that runner's args and environment (a newer build of it)."""
    from .client.settings import Settings
    s = Settings.load(harness_yaml)
    path = config_path(exe, harness_yaml.parent)
    runners = s.runners()
    base = runners.get(like, {}) if like else {}
    runners[name] = {"path": path, "kind": kind, "args": list(base.get("args") or []),
                     "env": dict(base.get("env") or {}), "description": description}
    s._apply_runners(runners)
    s.save_harness_doc()


def runner_elsewhere(path_value) -> bool:
    """Whether a runner (its `path` in harness.yaml) also runs on other systems: then a newer build made
    here goes before it in models' runner lists instead of replacing it."""
    from .config import PLATFORM, is_per_platform
    if not path_value:
        return False
    return not (is_per_platform(path_value) and set(path_value) <= {PLATFORM})


def rename_runner_in(names: list[str], old: str, new: str, keep_old: bool = False) -> list[str]:
    """A runner list with `old` replaced by `new` (keep_old: `new` put before `old`)."""
    if old not in names:
        return list(names)
    out = [x for x in names if x != new]
    i = out.index(old)
    if keep_old:
        out.insert(i, new)
    else:
        out[i] = new
    return out


def _switch_in(container, key, old: str, new: str, keep_old: bool) -> bool:
    """Switch runner `old` to `new` in container[key] (a model's runner value), in place (comments kept);
    of a per-system value only this system's (or the default, keeping `old`)."""
    from ruamel.yaml.comments import CommentedSeq

    from .config import PLATFORM, is_per_platform
    v = container[key]
    if isinstance(v, dict) and is_per_platform(v):
        if PLATFORM in v:
            return _switch_in(v, PLATFORM, old, new, keep_old)
        return "default" in v and _switch_in(v, "default", old, new, True)
    if isinstance(v, list):
        if old not in v:
            return False
        want = rename_runner_in([str(x) for x in v], old, new, keep_old)
        while len(v) > len(want):
            v.pop()
        for i, x in enumerate(want):
            if i < len(v):
                v[i] = x
            else:
                v.append(x)
        return True
    if v == old:
        if keep_old:
            seq = CommentedSeq([new, old])
            seq.fa.set_flow_style()
            container[key] = seq
        else:
            container[key] = new
        return True
    return False


def switch_models(harness_yaml: Path, old: str, new: str) -> list[str]:
    """Make the models that run on runner `old` start on `new` (models.yaml, comments kept): `new` replaces
    `old`, or goes before it when `old` also serves other systems. Returns the models' ids."""
    from .client.settings import Settings
    s = Settings.load(harness_yaml)
    entry = (s.harness_doc.get("runners") or {}).get(old) or {}
    keep_old = runner_elsewhere(entry.get("path"))
    changed = []
    for m in s.models_doc.get("models") or []:
        hits = [_switch_in(m, k, old, new, keep_old) for k in ("runner", "vision_runner") if k in m]
        if any(hits):
            changed.append(str(m.get("id")))
    if changed:
        s.save_models_doc()
    return changed


# ---- bench ---------------------------------------------------------------------------------------


def bench_prompt(root: Path, chars: int) -> str:
    files = sorted([*(root / "src").rglob("*.py")]) or [Path(__file__)]
    text = ""
    while len(text) < chars:
        for p in files:
            text += f"\n### {p.name}\n{p.read_text(encoding='utf-8', errors='replace')}"
            if len(text) >= chars:
                break
    return text[:chars] + "\n\nIn three sentences, what does this code do?"


def _vram_mb() -> int | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


async def bench_one(cfg: HarnessConfig, spec: ModelSpec, files, runner: Runner, probe: RunnerProbe,
                    prompt: str, max_tokens: int = 160) -> dict:
    from .backend.llama_server import LlamaServer, free_port
    info = probe.info(runner)
    args, dropped = filter_args(spec.args_for(runner), info.flags)
    srv = LlamaServer(spec, files, runner.command, cfg.backend_host, free_port(cfg.backend_host), cfg.log_path / "bench",
                      runner=runner, model_args=args, dropped=dropped, runner_info=info)
    res = {"model": spec.id, "runner": runner.name, "kind": runner.kind, "version": info.version,
           "backend": info.backend, "left_out": dropped}
    t0 = time.monotonic()
    try:
        await srv.start(cfg.startup_timeout_s)
        res["load_s"] = round(time.monotonic() - t0, 1)
        res["vram_mb"] = _vram_mb()
        async with httpx.AsyncClient(timeout=httpx.Timeout(10, read=1800)) as c:
            r = await c.post(srv.base_url + "/v1/chat/completions", json={
                "model": spec.id, "max_tokens": max_tokens, "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            tm = r.json().get("timings", {})
        res.update(prompt_tokens=tm.get("prompt_n"), prompt_tps=round(tm.get("prompt_per_second", 0), 1),
                   gen_tokens=tm.get("predicted_n"), gen_tps=round(tm.get("predicted_per_second", 0), 1))
    except Exception as e:
        msg = (str(e).splitlines() or [""])[0][:300]
        res["error"] = msg or f"{type(e).__name__} (the server closed the connection: did it crash? see its log)"
    finally:
        await srv.stop()
    return res


async def bench(cfg: HarnessConfig, spec: ModelSpec, files, runners: list[Runner], probe: RunnerProbe, prompt: str,
                rounds: int = 1, gap: tuple[float, float] = (5, 20), echo=print) -> list[dict]:
    """Each runner in turn (rounds times), with a random pause between runs: the GPU stays warm, as it
    does in use, and no runner always goes first on a cool card."""
    out = []
    for rnd in range(rounds):
        for i, runner in enumerate(runners):
            if out:
                await asyncio.sleep(random.uniform(*gap))
            res = await bench_one(cfg, spec, files, runner, probe, prompt)
            res["round"] = rnd + 1
            echo(json.dumps(res))
            out.append(res)
    return out

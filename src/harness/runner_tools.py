"""`harness runners …`: list, check, install and benchmark llama-server builds."""

from __future__ import annotations

import asyncio
import hashlib
import json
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

# Where `install` gets builds. ik_llama.cpp's own repository publishes no binaries; Thireus's fork
# builds its releases with GitHub Actions (author github-actions[bot]).
SOURCES = {
    "llama.cpp": {"repo": "ggml-org/llama.cpp", "prefix": "llama-", "cudart": "cudart-llama-bin-{build}.zip"},
    "ik_llama.cpp": {"repo": "Thireus/ik_llama.cpp", "prefix": "ik_llama-", "cudart": "ik_llama-cudart-{tag}-bin-{build}.zip"},
}
_OS_WORD = {"windows": "win", "linux": "ubuntu", "macos": "macos"}[PLATFORM]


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
    r = client.get("https://api.github.com/" + path, headers={"Accept": "application/vnd.github+json"})
    r.raise_for_status()
    return r.json()


def available_builds(release: dict, kind: str) -> list[str]:
    """Builds in a release for this system, e.g. win-cuda-12.4-x64, win-cpu-haswell-avx2."""
    src = SOURCES[kind]
    tag = release["tag_name"]
    pre = f"{src['prefix']}{tag}-bin-"
    out = []
    for a in release.get("assets", []):
        n = a["name"]
        if n.startswith(pre) and n.endswith(".zip") and n[len(pre):].startswith(_OS_WORD):
            out.append(n[len(pre):-4])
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
    wanted = [f"{src['prefix']}{tag}-bin-{build}.zip"]
    cudart = src["cudart"].format(tag=tag, build=build)
    if "cuda" in build and cudart in assets:
        wanted.append(cudart)           # the CUDA runtime DLLs the build needs
    short = re.sub(r"^main-", "", tag).split("-")[0]
    name = name or f"{'ik-' if kind == 'ik_llama.cpp' else ''}{short}-{build.removeprefix(_OS_WORD + '-')}"
    folder = cfg.runners_path / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists; pick another --name or delete it")
    dl = cfg.runners_path / ".downloads"
    dl.mkdir(parents=True, exist_ok=True)
    echo(f"{kind} {tag} ({src['repo']}), build {build} -> {folder}")
    for n in wanted:
        _download(assets[n], dl / n, client, echo)
    folder.mkdir(parents=True)
    for n in wanted:
        with zipfile.ZipFile(dl / n) as z:
            for member in z.namelist():           # no absolute paths or .. in the archive
                if member.startswith(("/", "\\")) or ".." in Path(member).parts:
                    raise RuntimeError(f"{n}: unsafe path in the archive: {member}")
            z.extractall(folder)
        (dl / n).unlink(missing_ok=True)
    exe = next((p for p in sorted(folder.rglob("llama-server*")) if p.suffix in ("", ".exe") and p.is_file()), None)
    if exe is None:
        shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError(f"{wanted[0]} has no llama-server")
    if PLATFORM != "windows":
        exe.chmod(0o755)
    return name, exe


def register(harness_yaml: Path, name: str, exe: Path, kind: str, description: str = "") -> None:
    """Add a runner to harness.yaml (as this system's path, relative to its folder when it can be),
    keeping the file's comments."""
    import os

    from .client.settings import Settings
    s = Settings.load(harness_yaml)
    try:
        path = Path(os.path.relpath(Path(exe).resolve(), harness_yaml.parent.resolve())).as_posix()
    except ValueError:                               # another drive (Windows)
        path = Path(exe).resolve().as_posix()
    runners = s.runners()
    runners[name] = {"path": path, "kind": kind, "args": [], "description": description}
    s._apply_runners(runners)
    s.save_harness_doc()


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
        res["error"] = str(e).splitlines()[0][:300]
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

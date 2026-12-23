"""Runners: named llama-server builds, chosen per model, with flags filtered to what each knows."""

import json
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

from hotseat.backend.kvcache import KVCache
from hotseat.config import HotseatConfig
from hotseat.manager import ModelManager
from hotseat.registry import ModelSpec, Registry
from hotseat.runners import (Runner, RunnerProbe, detect_backend, filter_args, merge_args, parse_flags,
                             parse_version)

from conftest import FAKE, make_config, make_registry

FAKE_CMD = [sys.executable, str(FAKE)]

MAINLINE_HELP = """----- common params -----

-h,    --help, --usage                  print usage and exit
--version                               show version and build info
-t,    --threads N                      number of CPU threads to use during generation (default: -1)
-c,    --ctx-size N                     size of the prompt context (default: 4096, 0 = loaded from model)
-ub,   --ubatch-size N                  physical maximum batch size (default: 512)
-fa,   --flash-attn [on|off|auto]       set Flash Attention use ('on', 'off', or 'auto', default: 'auto')
-ngl,  --gpu-layers, --n-gpu-layers N   max. number of layers to store in VRAM (default: -1)
-ncmoe, --n-cpu-moe N                   keep the Mixture of Experts (MoE) weights of the first N layers in the CPU
-nopo, --no-op-offload                  disable offloading host tensor operations to device (default: false)
-m,    --model FNAME                    model path to load
--port PORT                             port to listen (default: 8080)
                                        (env: LLAMA_ARG_PORT)
"""
IK_HELP = """usage: llama-server [options]
  -m,    --model FNAME                    model path
  -c,    --ctx-size N                     size of the prompt context
  -ngl,  --gpu-layers N                   number of layers to store in VRAM
  -ncmoe, --n-cpu-moe N                   keep MoE weights of the first N layers in CPU memory
  -rtr,  --run-time-repack                repack tensors if interleaved variant is available
  -op,   --offload-policy POLICY          set per-layer offload policy as layer_id,0|1 pairs, comma-separated
  --port PORT                             port to listen
"""


def test_parse_flags():
    main = parse_flags(MAINLINE_HELP)
    assert {"-ncmoe", "--n-cpu-moe", "-nopo", "--no-op-offload", "-fa", "--flash-attn", "-ngl", "--gpu-layers"} <= main
    assert "--usage" in main and "-1" not in main and "--env" not in main
    ik = parse_flags(IK_HELP)
    assert {"-rtr", "--run-time-repack", "-op", "--n-cpu-moe"} <= ik and "--no-op-offload" not in ik
    assert parse_flags("usage: something else\n  -x  a flag") is None      # not a llama-server help: unknown


def test_parse_version():
    assert parse_version("version: 8575 (5b8a5c0b)\nbuilt with MSVC 19.44.35217.0 for Windows AMD64") == (
        "b8575 (5b8a5c0b)", "MSVC 19.44.35217.0 for Windows AMD64")
    assert parse_version("version: 1.1.1-dev (build 13159, commit fad91a8ee)\nbuilt with Clang 22.1.8 for Windows x86_64") == (
        "b13159 (fad91a8ee, v1.1.1-dev)", "Clang 22.1.8 for Windows x86_64")
    assert parse_version("garbage") == ("", "")


def test_filter_args_drops_unknown_flags_with_their_values():
    args = ["-ngl", 99, "--n-cpu-moe", 99, "--no-op-offload", "-ub", 512, "--load-mode", "none", "--temp", "-0.5",
            "-fa", "on", "--spec-type=ngram-mod"]
    kept, dropped = filter_args(args, {"-ngl", "--n-cpu-moe", "-ub", "--temp", "-fa"})
    assert kept == ["-ngl", "99", "--n-cpu-moe", "99", "-ub", "512", "--temp", "-0.5", "-fa", "on"]
    assert dropped == ["--no-op-offload", "--load-mode", "--spec-type"]
    assert filter_args(args, None) == ([str(a) for a in args], [])          # flags unknown: keep everything
    assert filter_args(["-op", "-1,0", "-ngl", "99"], {"-op", "-ngl"}) == (["-op", "-1,0", "-ngl", "99"], [])


def test_merge_args_later_flags_win():
    assert merge_args(["-fa", "on", "-ub", "512"], ["-ngl", "99", "-ub", "128"], ["-rtr"]) == \
        ["-fa", "on", "-ngl", "99", "-ub", "128", "-rtr"]


def test_detect_backend(tmp_path):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"MZ")
    assert detect_backend(str(exe)) == "cpu"
    (tmp_path / "ggml-vulkan.dll").write_bytes(b"")
    assert detect_backend(str(exe)) == "vulkan"
    (tmp_path / "ggml-cuda.dll").write_bytes(b"")
    assert detect_backend(str(exe)) == "cuda"


def _exe(tmp_path, name):
    p = tmp_path / name / "llama-server.exe"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"MZ")
    return p


def test_runner_choice(tmp_path):
    a, b = _exe(tmp_path, "a"), _exe(tmp_path, "b")
    cfg = make_config(tmp_path, runners={
        "vulkan": {"path": str(a)},
        "cuda": {"path": {"windows": "b/llama-server.exe", "linux": "b/llama-server.exe", "macos": "b/llama-server.exe"},
                 "args": ["-fa", "on"]},
        "gone": {"path": "nowhere/llama-server.exe"},
        "other-os": {"path": {"plan9": "x"}},
        "ik": {"path": str(b), "kind": "ik_llama.cpp"},
    })
    spec = lambda **kw: ModelSpec(id="m", path=tmp_path / "x.gguf", **kw)   # noqa: E731
    assert cfg.runners_for(spec())[0].name == "default"                     # no runner: llama_server
    assert cfg.runner("default").command == cfg.llama_server_command()     # by name too (bench -r default)
    assert [r.name for r in cfg.runners_for(spec(runner="cuda"))] == ["cuda"]
    assert cfg.runners_for(spec(runner="cuda"))[0].command == [str(b)]      # relative to the config folder
    assert [r.name for r in cfg.runners_for(spec(runner=["gone", "other-os", "vulkan"]))] == ["vulkan"]
    assert [r.name for r in cfg.runners_for(spec(runner={"windows": "cuda", "linux": "cuda", "macos": "cuda"}))] == ["cuda"]
    with pytest.raises(FileNotFoundError, match="no runner for m is usable here: runner 'gone'"):
        cfg.runners_for(spec(runner=["gone", "nope"]))
    assert cfg.runners_for(spec(runner="cuda", llama_server=str(a)))[0].command == [str(a)]  # its own program wins
    v = spec(runner="ik", vision_runner=["gone", "vulkan"])
    assert [r.name for r in cfg.runners_for(v)] == ["ik"]                   # text
    assert [r.name for r in cfg.runners_for(v, vision=True)] == ["vulkan"]  # images
    assert [r.name for r in cfg.runners_for(spec(runner="ik"), vision=True)] == ["ik"]   # none: runner
    cfg2 = make_config(tmp_path, runners=cfg.runners, default_runner="ik")
    assert cfg2.runners_for(spec())[0].kind == "ik_llama.cpp"
    with pytest.raises(ValidationError, match="default_runner 'nope' is not one of the runners"):
        HotseatConfig(runners={"a": {"path": "x"}}, default_runner="nope")


def test_model_args_per_runner_and_kind():
    m = ModelSpec(id="m", path="x.gguf", args=["-ngl", 99, "-ub", 512],
                  runner_args={"ik_llama.cpp": ["-rtr", "-ub", "1024"], "cuda": "-ub 256 -fa on"})
    assert m.args_for(Runner("vulkan", ["x"], args=["-t", "24"])) == ["-t", "24", "-ngl", "99", "-ub", "512"]
    assert m.args_for(Runner("ik", ["x"], "ik_llama.cpp")) == ["-ngl", "99", "-rtr", "-ub", "1024"]
    assert m.args_for(Runner("cuda", ["x"], args=["-fa", "off"])) == ["-ngl", "99", "-ub", "256", "-fa", "on"]


def test_probe_caches_per_build(tmp_path):
    probe = RunnerProbe(tmp_path / "runners.json")
    r = Runner("fake", FAKE_CMD)
    info = probe.info(r)
    assert info.version == "b4242 (fa4e0001)" and info.built_with == "fake-cc for testing"
    assert {"-ngl", "--fake-fail"} <= info.flags and "--n-cpu-moe" not in info.flags
    again = RunnerProbe(tmp_path / "runners.json").info(r)                  # from the file, not re-run
    assert again.flags == info.flags and again.version == info.version


async def test_falls_back_to_the_next_runner_and_reports_it(tmp_path):
    reg = Registry([ModelSpec(id="router", role="router", path=tmp_path / "r.gguf"),
                    ModelSpec(id="m", path=tmp_path / "m.gguf", args=["-ngl", 99, "--n-cpu-moe", 99, "--fake-known"],
                              runner=["broken", "good"])])
    for f in ("r.gguf", "m.gguf"):
        (tmp_path / f).write_bytes(b"GGUF")
    cfg = make_config(tmp_path, runners={"broken": {"path": FAKE_CMD, "args": ["--fake-fail"]},
                                         "good": {"path": FAKE_CMD}})
    mgr = ModelManager(cfg, reg)
    try:
        async with mgr.use("m"):
            st = mgr.status()["main"]
        assert st["runner"] == "good" and st["runner_version"] == "b4242 (fa4e0001)"
        assert st["flags_left_out"] == ["--n-cpu-moe"]                     # the fake doesn't know it
        log = (tmp_path / "logs" / "m.log").read_text()
        assert "=== runner good (llama.cpp, b4242 (fa4e0001)" in log and "left out" in log and "--fake-known" in log
    finally:
        await mgr.shutdown()


async def test_images_start_on_the_vision_runner(tmp_path):
    reg = Registry([ModelSpec(id="router", role="router", path=tmp_path / "r.gguf"),
                    ModelSpec(id="m", path=tmp_path / "m.gguf", mmproj_path=tmp_path / "mm.gguf",
                              runner="text", vision_runner="img")])
    for f in ("r.gguf", "m.gguf", "mm.gguf"):
        (tmp_path / f).write_bytes(b"GGUF")
    cfg = make_config(tmp_path, runners={"text": {"path": FAKE_CMD}, "img": {"path": FAKE_CMD}},
                      load_vision_on_demand=True)
    mgr = ModelManager(cfg, reg)
    try:
        async with mgr.use("m"):
            assert mgr.status()["main"]["runner"] == "text"
        async with mgr.use("m", vision=True):
            st = mgr.status()["main"]
            assert st["runner"] == "img" and st["vision"]
    finally:
        await mgr.shutdown()


def test_crash_report_names_an_internal_error_not_the_gpu(tmp_path):
    from types import SimpleNamespace as NS
    from hotseat.runners import RunnerInfo
    reg = Registry([ModelSpec(id="router", role="router", path=tmp_path / "r.gguf"), ModelSpec(id="m", path=tmp_path / "m.gguf")])
    mgr = ModelManager(make_config(tmp_path), reg)
    srv = NS(spec=reg.get("m"), proc=NS(returncode=3221226505), alive=False, runner=Runner("ik-cpu", ["x"], "ik_llama.cpp"),
             runner_info=RunnerInfo("b1", "cpu"), log_tail=lambda n=12: "Failed to sample token\nsampling.cpp:760: Fatal error")
    mgr._main = srv
    msg = mgr.crash_report("m")
    assert "internal error" in msg and "ik-cpu" in msg and "watchdog" not in msg
    srv.log_tail, srv.runner_info = (lambda n=12: "ggml_vulkan: device lost"), RunnerInfo("b8575", "vulkan")
    assert "watchdog" in mgr.crash_report("m")
    mgr._main = None


def test_kv_cache_is_tied_to_the_build(tmp_path):
    class Srv:
        spec = ModelSpec(id="m", path=tmp_path / "m.gguf")
        files = type("F", (), {"model": tmp_path / "m.gguf"})()
        model_args = []
    a, b = _exe(tmp_path, "a"), _exe(tmp_path, "b")
    b.write_bytes(b"MZ another build")
    s1, s2, s3 = Srv(), Srv(), Srv()
    s1.runner, s2.runner, s3.runner = Runner("x", [str(a)]), Runner("x", [str(b)]), Runner("default", [str(a)])
    s4 = Srv()
    s4.runner = None
    assert KVCache.signature(s1) != KVCache.signature(s2)                  # another build: not restored
    assert KVCache.signature(s3) == KVCache.signature(s4)                  # the default runner: as before
    s5 = Srv()
    s5.runner = Runner("renamed", [str(a)])
    assert KVCache.signature(s5) == KVCache.signature(s1)                  # renaming a runner keeps its caches
    plain = str(a)                                                         # a runner that is just llama_server
    assert KVCache.signature(s1, plain) == KVCache.signature(s4, plain) != KVCache.signature(s2, plain)
    # Moving the runners or the models (to another folder; copies keep their times) keeps the caches.
    import shutil
    moved = tmp_path / "moved"
    moved.mkdir()
    shutil.copy2(a, moved / a.name)
    (tmp_path / "m.gguf").write_bytes(b"gguf")
    s6, s7 = Srv(), Srv()
    s6.runner, s7.runner = Runner("x", [str(a)]), Runner("x", [str(moved / a.name)])
    before = KVCache.signature(s6)
    shutil.copy2(tmp_path / "m.gguf", moved / "m.gguf")
    s7.files = type("F", (), {"model": moved / "m.gguf"})()
    assert KVCache.signature(s7) == before


# ---- hotseat runners install / bench / list -------------------------------------------------------

import hashlib  # noqa: E402
import io  # noqa: E402
import zipfile  # noqa: E402

import httpx  # noqa: E402

from hotseat import runner_tools  # noqa: E402


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)
    return buf.getvalue()


def fake_github(monkeypatch, tag="b9999", os_word="win", tamper=False):
    monkeypatch.setattr(runner_tools, "_OS_WORD", os_word)
    monkeypatch.setattr(runner_tools, "_OTHER_ARCH", "arm64|aarch64")     # as on an x64 machine
    main = _zip({"llama-server.exe": b"MZ server", "ggml-cuda.dll": b"cuda"})
    cudart = _zip({"cudart64_12.dll": b"rt"})
    assets = {f"llama-{tag}-bin-{os_word}-cuda-12.4-x64.zip": main, f"llama-{tag}-bin-{os_word}-vulkan-x64.zip": main,
              f"llama-{tag}-bin-macos-arm64.zip": main, f"llama-{tag}-bin-{os_word}-vulkan-arm64.zip": main, f"cudart-llama-bin-{os_word}-cuda-12.4-x64.zip": cudart}
    release = {"tag_name": tag, "published_at": "2026-12-11T00:00:00Z", "assets": [
        {"name": n, "browser_download_url": f"https://dl.example/{n}",
         "digest": "sha256:" + hashlib.sha256(b"x" if tamper and "cudart" in n else d).hexdigest()} for n, d in assets.items()]}
    seen = []

    def handler(req):
        seen.append(str(req.url))
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=[{"tag_name": "v1", "assets": []}, release] if "releases?" in str(req.url) else release)
        return httpx.Response(200, content=assets[req.url.path.lstrip("/")])
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_install_and_register(tmp_path, monkeypatch):
    client, seen = fake_github(monkeypatch)
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    rel = runner_tools.find_release("llama.cpp", "latest", client)          # skips the release without builds
    assert runner_tools.available_builds(rel, "llama.cpp") == ["win-cuda-12.4-x64", "win-vulkan-x64"]
    with pytest.raises(ValueError, match="no build 'win-rocm'"):
        runner_tools.install(cfg, "llama.cpp", "latest", "win-rocm", None, echo=lambda s: None, client=client)
    name, exe = runner_tools.install(cfg, "llama.cpp", "latest", "win-cuda-12.4-x64", None, echo=lambda s: None, client=client)
    assert name == "llama.cpp-b9999-cuda-12.4" and exe == tmp_path / "runners" / name / "llama-server.exe"
    assert (exe.parent / "cudart64_12.dll").is_file() and detect_backend(str(exe)) == "cuda"   # with its CUDA runtime
    assert not list((tmp_path / "temp" / "downloads").iterdir())
    with pytest.raises(FileExistsError):
        runner_tools.install(cfg, "llama.cpp", "latest", "win-cuda-12.4-x64", None, echo=lambda s: None, client=client)

    yml = tmp_path / "hotseat.yaml"
    yml.write_text("# my settings\nport: 8642   # keep this comment\n", encoding="utf-8")
    runner_tools.register(yml, name, exe, "llama.cpp", "official CUDA build")
    text = yml.read_text(encoding="utf-8")
    assert "# keep this comment" in text and "runners:" in text and f"runners/{name}/llama-server.exe" in text
    from hotseat.config import load_config
    cfg2 = load_config(yml)
    assert cfg2.runner(name).command == [exe.as_posix()] and cfg2.runners[name].description == "official CUDA build"


# ---- building from source ------------------------------------------------------------------------

from hotseat import runner_build  # noqa: E402

FAKE_CMAKE = r"""
import os, sys, pathlib
args = sys.argv[1:]
if "-S" in args:
    src, bdir = pathlib.Path(args[args.index("-S") + 1]), pathlib.Path(args[args.index("-B") + 1])
    info = (src / "cmake" / "build-info.cmake").read_text()
    assert "set(BUILD_NUMBER 0)" not in info and 'set(BUILD_COMMIT "unknown")' not in info, info
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "configure-args.txt").write_text(" ".join(args))
    if (src / "fail").exists():
        (bdir / "fail").write_text("")
    print("-- Configuring done")
elif "--build" in args:
    bdir = pathlib.Path(args[args.index("--build") + 1])
    if (bdir / "fail").exists():
        print("FAILED: ggml.c error: boom"); sys.exit(1)
    for i in (1, 2):
        print(f"[{i}/2] Building CXX object")
    (bdir / "bin").mkdir(exist_ok=True)
    (bdir / "bin" / os.environ["FAKE_EXE"]).write_bytes(b"MZ built")
"""


def fake_cmake(tmp_path, monkeypatch) -> runner_build.Toolchain:
    import os
    import stat
    script = tmp_path / "fake_cmake.py"
    script.write_text(FAKE_CMAKE, encoding="utf-8")
    if os.name == "nt":
        cmake = tmp_path / "cmake.bat"
        cmake.write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
    else:
        cmake = tmp_path / "cmake"
        cmake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        cmake.chmod(cmake.stat().st_mode | stat.S_IEXEC)
    exe = "llama-server.exe" if runner_build.PLATFORM == "windows" else "llama-server"
    tc = runner_build.Toolchain(str(cmake), "Ninja", dict(os.environ, FAKE_EXE=exe), ["-DCMAKE_C_COMPILER=clang"], "fake tools")
    monkeypatch.setattr(runner_build, "toolchain", lambda *a, **k: tc)
    monkeypatch.setattr(runner_build, "_version", lambda exe: ["version: 5432 (abcdef123)", "built with fake"])
    return tc


def ik_github(monkeypatch=None, sha="abcdef1234567890", number=5432):
    """ik_llama.cpp's repository: one release without builds, main at abcdef123…, 5432 commits."""
    source = _zip({f"ikawrakow-ik_llama.cpp-{sha[:7]}/cmake/build-info.cmake":
                   b'set(BUILD_NUMBER 0)\nset(BUILD_COMMIT "unknown")\n',
                   f"ikawrakow-ik_llama.cpp-{sha[:7]}/CMakeLists.txt": b"project(llama)\n"})
    seen = []

    def handler(req):
        u = str(req.url)
        seen.append(u)
        if "/releases/tags/" in u:
            return httpx.Response(404, json={"message": "Not Found"})
        if "/releases" in u:
            return httpx.Response(200, json=[{"tag_name": "t0002", "assets": []}])
        if "/zipball/" in u:
            return httpx.Response(200, content=source)
        if "/commits?" in u:
            return httpx.Response(200, json=[{"sha": sha}], headers={"link": '<https://api.github.com/repositories/1/'
                                  'commits?sha=x&per_page=1&page=2>; rel="next", <https://api.github.com/repositories/1/'
                                  f'commits?sha=x&per_page=1&page={number}>; rel="last"'})
        if "/commits/" in u:
            return httpx.Response(200, json={"sha": sha})
        return httpx.Response(200, json={"default_branch": "main"})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def test_plan_downloads_what_is_released_and_builds_the_rest(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    monkeypatch.setattr(runner_build, "toolchain", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no tools")))
    client, _ = fake_github(monkeypatch)
    p = runner_tools.plan(cfg, "llama.cpp", "latest", client)
    assert p.method == "download" and p.version == "b9999" and p.variants == ["win-cuda-12.4-x64", "win-vulkan-x64"]
    client, _ = ik_github()
    p = runner_tools.plan(cfg, "ik_llama.cpp", "latest", client)
    assert p.method == "build" and p.version == "b5432 (abcdef123)" and p.variants == ["cpu"] and p.ref.startswith("abcdef")
    assert "publishes no builds" in p.note
    assert runner_tools.default_name("ik_llama.cpp", p.version, "cpu") == "ik_llama.cpp-b5432-cpu"


def test_a_released_project_is_never_built(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    client, _ = fake_github(monkeypatch)
    real = client._transport.handle_request

    def handler(req):          # this tag is not one of its releases
        if "/releases/tags/b1" in str(req.url):
            return httpx.Response(404, json={})
        return real(req)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="publishes builds, so pick one of its releases"):
        runner_tools.plan(cfg, "llama.cpp", "b1", client)


def test_build_from_source(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    fake_cmake(tmp_path, monkeypatch)
    client, seen = ik_github()
    lines = []
    name, exe, desc = runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", None, echo=lines.append, client=client)
    assert name == "ik_llama.cpp-b5432-cpu" and exe.parent == tmp_path / "runners" / name and exe.read_bytes() == b"MZ built"
    assert "b5432 (abcdef123)" in desc and "built here from source" in desc
    info = json.loads((exe.parent / "build-info.json").read_text())
    assert info["commit"].startswith("abcdef") and info["build"] == 5432 and "-DGGML_NATIVE=ON" in info["cmake"]
    src = tmp_path / "build" / "src" / "ik_llama.cpp-abcdef1"
    assert (src / ".ok").exists() and "-DGGML_NATIVE=ON" in (src / f"build-{runner_build.PLATFORM}-cpu" / "configure-args.txt").read_text()
    assert any("compiling 2/2" in s for s in lines)
    assert runner_build.build_log(cfg, name).exists() and runner_build.build_log(cfg, name).parent == tmp_path / "build" / "logs"
    assert any("/zipball/abcdef" in u for u in seen)
    # The source is kept: a second build of the same commit doesn't download it again.
    seen.clear()
    runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", "again", echo=lambda s: None, client=client)
    assert not any("/zipball/" in u for u in seen)
    with pytest.raises(FileExistsError):
        runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", "again", echo=lambda s: None, client=client)
    with pytest.raises(ValueError, match="can't build 'cuda' here"):
        runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cuda", "x", echo=lambda s: None, client=client)


def test_build_failure_and_cancel(tmp_path, monkeypatch):
    import threading
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    fake_cmake(tmp_path, monkeypatch)
    client, _ = ik_github()
    src = tmp_path / "build" / "src" / "ik_llama.cpp-abcdef1"
    runner_build.fetch_source(cfg, "ik_llama.cpp", runner_build.resolve_source("ikawrakow/ik_llama.cpp", "main", client),
                              client, echo=lambda s: None)
    (src / "fail").write_text("")
    lines = []
    with pytest.raises(RuntimeError, match="cmake --build failed"):
        runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", "x", echo=lines.append, client=client)
    assert any("error: boom" in s for s in lines) and not (tmp_path / "runners" / "x").exists()
    stop = threading.Event()
    stop.set()
    with pytest.raises(runner_build.BuildCancelled):
        runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", "y", echo=lambda s: None, client=client, cancel=stop)


def test_portable_tools_are_fetched_once_and_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_build, "PLATFORM", "windows")
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    gcc_zip = "winlibs-x86_64-posix-seh-gcc-16.2.0-mingw-w64ucrt-14.0.0-r3.zip"
    files = {gcc_zip: _zip({"mingw64/bin/gcc.exe": b"MZ"}),
             "cmake-4.5.1-windows-x86_64.zip": _zip({"cmake-4.5.1-windows-x86_64/bin/cmake.exe": b"MZ"}),
             "ninja-win.zip": _zip({"ninja.exe": b"MZ"})}
    tamper = {"on": False}
    seen = []

    def handler(req):
        u = str(req.url)
        seen.append(u)
        if req.url.host == "api.github.com":
            repo = u.split("/repos/")[1].split("/releases")[0]
            name = {"brechtsanders/winlibs_mingw": gcc_zip,
                    "Kitware/CMake": "cmake-4.5.1-windows-x86_64.zip", "ninja-build/ninja": "ninja-win.zip"}[repo]
            digest = hashlib.sha256(b"x" if tamper["on"] else files[name]).hexdigest()
            return httpx.Response(200, json={"tag_name": "v1", "assets": [
                {"name": "other.zip", "browser_download_url": "https://dl.example/other.zip", "digest": ""},
                {"name": name, "browser_download_url": f"https://dl.example/{name}", "digest": "sha256:" + digest}]})
        return httpx.Response(200, content=files[req.url.path.lstrip("/")])
    client = httpx.Client(transport=httpx.MockTransport(handler))
    tamper["on"] = True
    with pytest.raises(RuntimeError, match="SHA-256 doesn't match"):
        runner_build.toolchain(cfg, client, echo=lambda s: None)
    tamper["on"] = False
    tc = runner_build.toolchain(cfg, client, echo=lambda s: None)
    assert tc.cmake.endswith("cmake.exe") and tc.generator == "Ninja" and "-DCMAKE_C_COMPILER=gcc" in tc.cmake_args
    assert "gcc-windows-v1" in tc.description
    assert "-DCMAKE_CXX_FLAGS=-D_WIN32_WINNT=0x0A00 -Wa,-muse-unaligned-vector-move" in tc.cmake_args
    assert "-DGGML_OPENMP=OFF" in tc.cmake_args and (tmp_path / "build" / "tools" / "cmake-windows-v1" / ".ok").exists()
    seen.clear()
    runner_build.toolchain(cfg, client, echo=lambda s: None)           # already there: nothing downloaded
    assert seen == []
    assert runner_build.build_variants() == ["cpu"]                     # no CUDA with the portable GCC


def test_github_rate_limit_is_explained(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    seen = []

    def handler(req):
        seen.append(req.headers.get("authorization"))
        return httpx.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1797120000"},
                              json={"message": "API rate limit exceeded"})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(runner_build.GitHubLimit, match="60 an hour.*set GITHUB_TOKEN"):
        runner_build.github("repos/x/y", client)
    monkeypatch.setenv("GITHUB_TOKEN", "t0ken")
    with pytest.raises(runner_build.GitHubLimit, match="this token"):
        runner_build.github("repos/x/y", client)
    assert seen == [None, "Bearer t0ken"]


def test_a_bare_llama_server_runner_is_found_where_installers_put_it(tmp_path, monkeypatch):
    from hotseat import config as config_mod
    exe = _exe(tmp_path, "winget")
    monkeypatch.setattr(config_mod, "llama_server_candidates", lambda: [str(exe)])
    monkeypatch.setattr(config_mod.shutil, "which", lambda name: None)
    cfg = make_config(tmp_path, runners={"llama.cpp-winget": {"path": "llama-server"}})
    assert cfg.runner("llama.cpp-winget").command == [str(exe)]


def test_llamafile_is_one_program_run_in_server_mode(tmp_path, monkeypatch):
    prog = b"MZ llamafile"
    release = {"tag_name": "0.10.7", "assets": [
        {"name": n, "browser_download_url": f"https://dl.example/{n}", "digest": "sha256:" + hashlib.sha256(prog).hexdigest()}
        for n in ("llamafile-0.10.7", "llamafile-0.10.7-thin", "whisperfile-0.10.7")]}

    def handler(req):
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=[release] if "releases?" in str(req.url) else release)
        return httpx.Response(200, content=prog)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    p = runner_tools.plan(cfg, "llamafile", "latest", client)
    assert p.method == "download" and p.variants == ["full", "thin"]
    name, exe, desc = runner_tools.get_runner(cfg, "llamafile", "latest", "full", None, echo=lambda s: None, client=client)
    assert name == "llamafile-0.10.7-full" and exe.read_bytes() == prog
    assert exe.name == ("llamafile.exe" if runner_tools.PLATFORM == "windows" else "llamafile")
    cfg2 = make_config(tmp_path, runners={"lf": {"path": str(exe), "kind": "llamafile"}})
    r = cfg2.runner("lf")
    lead = [] if runner_tools.PLATFORM == "windows" else ["sh"]     # WSL would run an MZ file on Windows
    assert r.command == [*lead, str(exe), "--server"] and r.program == str(exe)
    assert parse_version("llamafile v0.10.7\nversion: 13100 (abc1234)") == ("llamafile 0.10.7, llama.cpp b13100 (abc1234)", "")


def _tgz(files: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n, d in files.items():
            info = tarfile.TarInfo(n)
            info.size, info.mode = len(d), 0o755
            t.addfile(info, io.BytesIO(d))
        for n, target in (links or {}).items():
            info = tarfile.TarInfo(n)
            info.type, info.linkname = tarfile.SYMTYPE, target
            t.addfile(info)
    return buf.getvalue()


def test_linux_tarballs_install_with_their_cuda_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_tools, "_OS_WORD", "ubuntu")
    monkeypatch.setattr(runner_tools, "_OTHER_ARCH", "arm64|aarch64|s390x")
    tag = "b9999"
    main = _tgz({f"llama-{tag}/llama-server": b"ELF", f"llama-{tag}/libggml-cuda.so.0": b"so"},
                {f"llama-{tag}/libggml-cuda.so": "libggml-cuda.so.0"})
    assets = {f"llama-{tag}-bin-ubuntu-x64.tar.gz": main, f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz": main,
              f"llama-{tag}-bin-ubuntu-26.04-s390x.tar.gz": main, f"llama-{tag}-bin-ubuntu-arm64.tar.gz": main,
              f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz": _tgz({f"cudart-llama-{tag}/libcudart.so.12": b"rt"}),
              f"llama-{tag}-bin-ubuntu-vulkan-x64.tar.gz": _tgz({"../evil": b"x"})}
    release = {"tag_name": tag, "assets": [{"name": n, "browser_download_url": f"https://dl.example/{n}",
                                            "digest": "sha256:" + hashlib.sha256(d).hexdigest()} for n, d in assets.items()]}

    def handler(req):
        if req.url.host == "api.github.com":
            return httpx.Response(200, json=[release] if "releases?" in str(req.url) else release)
        return httpx.Response(200, content=assets[req.url.path.lstrip("/")])
    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    assert runner_tools.available_builds(release, "llama.cpp") == ["ubuntu-cuda-12.8-x64", "ubuntu-vulkan-x64", "ubuntu-x64"]
    assert runner_tools.default_name("llama.cpp", tag, "ubuntu-x64") == "llama.cpp-b9999-cpu"
    name, exe = runner_tools.install(cfg, "llama.cpp", tag, "ubuntu-cuda-12.8-x64", None, echo=lambda s: None, client=client)
    assert name == "llama.cpp-b9999-cuda-12.8" and exe.name == "llama-server" and exe.read_bytes() == b"ELF"
    assert (exe.parent / "libcudart.so.12").read_bytes() == b"rt"
    with pytest.raises(RuntimeError, match="unsafe path"):
        runner_tools.install(cfg, "llama.cpp", tag, "ubuntu-vulkan-x64", "v", echo=lambda s: None, client=client)


def test_a_model_whose_runners_are_all_elsewhere_uses_the_default(tmp_path):
    a = _exe(tmp_path, "a")
    from hotseat.config import PLATFORM
    elsewhere = {k: "x" for k in ("windows", "linux", "macos") if k != PLATFORM}
    cfg = make_config(tmp_path, runners={"here": {"path": str(a)}, "win-only": {"path": elsewhere}},
                      default_runner="here")
    spec = ModelSpec(id="m", path=tmp_path / "x.gguf", runner=["win-only"], vision_runner=["win-only"])
    assert [r.name for r in cfg.runners_for(spec)] == ["here"]
    assert [r.name for r in cfg.runners_for(spec, vision=True)] == ["here"]


def test_portable_linux_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_build, "PLATFORM", "linux")
    monkeypatch.setattr(runner_build.shutil, "which", lambda n: "/usr/bin/g++" if n in ("c++", "g++") else None)
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    files = {"cmake-4.5.1-linux-x86_64.tar.gz": _tgz({"cmake-4.5.1-linux-x86_64/bin/cmake": b"ELF",
                                                     "cmake-4.5.1-linux-x86_64/share/cmake-4.5/x": b""}),
             "ninja-linux.zip": _zip({"ninja": b"ELF"})}

    def handler(req):
        u = str(req.url)
        if req.url.host == "api.github.com":
            name = "cmake-4.5.1-linux-x86_64.tar.gz" if "Kitware" in u else "ninja-linux.zip"
            return httpx.Response(200, json={"tag_name": "v1", "assets": [
                {"name": name, "browser_download_url": f"https://dl.example/{name}",
                 "digest": "sha256:" + hashlib.sha256(files[name]).hexdigest()}]})
        return httpx.Response(200, content=files[req.url.path.lstrip("/")])
    tc = runner_build.toolchain(cfg, httpx.Client(transport=httpx.MockTransport(handler)), echo=lambda s: None)
    assert Path(tc.cmake).parts[-2:] == ("bin", "cmake") and tc.generator == "Ninja" and "g++" in tc.description
    assert (tmp_path / "build" / "tools" / "cmake-linux-v1" / ".ok").exists()
    if runner_build.os.name != "nt":
        import os as _os
        assert _os.access(tc.cmake, _os.X_OK)


def test_install_refuses_a_tampered_download(tmp_path, monkeypatch):
    client, _ = fake_github(monkeypatch, tamper=True)
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    with pytest.raises(RuntimeError, match="SHA-256 doesn't match"):
        runner_tools.install(cfg, "llama.cpp", "b9999", "win-cuda-12.4-x64", "x", echo=lambda s: None, client=client)


async def test_bench_compares_runners(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    cfg = make_config(tmp_path, runners={"a": {"path": FAKE_CMD}, "b": {"path": FAKE_CMD, "args": ["--fake-fail"]}})
    spec = ModelSpec(id="m", path=tmp_path / "m.gguf", args=["--n-cpu-moe", 99])
    from hotseat.downloader import ModelFiles
    lines = []
    res = await runner_tools.bench(cfg, spec, ModelFiles(tmp_path / "m.gguf", None), [cfg.runner("a"), cfg.runner("b")],
                                   RunnerProbe(), "hello", gap=(0, 0), echo=lines.append)
    assert [r["runner"] for r in res] == ["a", "b"] and len(lines) == 2
    assert "load_s" in res[0] and "error" not in res[0] and res[0]["left_out"] == ["--n-cpu-moe"]
    assert "exited" in res[1]["error"]


def test_cli_list_and_check(tmp_path):
    from typer.testing import CliRunner

    from hotseat.cli import app
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    (tmp_path / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, path: m.gguf}\n"
        "  - {id: coder, path: m.gguf, runner: [gone, fake], args: [-ngl, 99, --n-cpu-moe, 99]}\n"
        "  - {id: lost, path: m.gguf, runner: gone}\n", encoding="utf-8")
    import yaml
    (tmp_path / "hotseat.yaml").write_text(yaml.safe_dump({
        "llama_server": FAKE_CMD, "log_dir": "logs", "runners": {"fake": {"path": FAKE_CMD}, "gone": {"path": "no/such.exe"}},
        "default_runner": "fake"}), encoding="utf-8")
    r = CliRunner().invoke(app, ["runners", "list", "-c", str(tmp_path / "hotseat.yaml")])
    assert r.exit_code == 0, r.output
    assert "* fake" in r.output and "b4242 (fa4e0001)" in r.output and "models: router, coder" in r.output
    assert "gone" in r.output and "unavailable" in r.output
    r = CliRunner().invoke(app, ["runners", "check", "-c", str(tmp_path / "hotseat.yaml")])
    assert r.exit_code == 1
    assert "coder                    fake                 left out: --n-cpu-moe" in r.output
    assert "lost" in r.output and "PROBLEM: no runner for lost is usable here" in r.output


# ---- Options › Runners ----------------------------------------------------------------------------


def test_options_runners_tab_and_model_runner(tmp_path, qapp, monkeypatch):
    from hotseat.client import options
    from hotseat.client.options import OptionsDialog

    def no_dialogs(parent, title, text, *a, **kw):
        raise AssertionError(f"{title}: {text}")
    monkeypatch.setattr(options.QMessageBox, "warning", no_dialogs)
    from hotseat.client.settings import Settings
    from hotseat.config import PLATFORM, load_config
    from hotseat.registry import load_registry
    (tmp_path / "hotseat.yaml").write_text(
        "# settings\nregistry: models.yaml\nrunners:\n"
        "  vulkan:   # the winget build\n    path: {windows: C:/w/llama-server.exe, linux: /usr/bin/llama-server, "
        "macos: /opt/homebrew/bin/llama-server}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  - id: coder\n    path: c.gguf\n    args: [-ngl, 99]   # gpu\n"
                                          "  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"))
    assert dlg.r_table.rowCount() == 1 and dlg.runner_values()["vulkan"]["path"]
    dlg._new_runner()
    row = dlg.r_table.rowCount() - 1
    dlg.r_table.item(row, dlg.R_NAME).setText("ik")
    dlg.r_table.cellWidget(row, dlg.R_KIND).setCurrentText("ik_llama.cpp")
    dlg.r_table.item(row, dlg.R_PROGRAM).setText("runners/ik/llama-server.exe")
    dlg.r_table.item(row, dlg.R_ARGS).setText("-t 24")
    assert [dlg.f_default_runner.itemText(i) for i in range(dlg.f_default_runner.count())] == ["", "vulkan", "ik"]
    dlg.f_default_runner.setCurrentText("vulkan")
    dlg.model_list.setCurrentRow(0)
    dlg.m_runner.setCurrentText("nope")
    assert any("no runner called nope" in e for e in dlg.settings.validate(dlg.hotseat_values(), dlg.models, dlg.runner_values()))
    dlg.m_runner.setCurrentText("ik, vulkan")
    dlg.m_runner_args.setPlainText("ik_llama.cpp: -rtr -ger\n\nvulkan: -ub 256")
    dlg._save()
    assert dlg.saved or dlg.hotseat_changed
    text = (tmp_path / "hotseat.yaml").read_text(encoding="utf-8")
    assert "# the winget build" in text and "C:/w/llama-server.exe" in text and "/opt/homebrew" in text   # comments, other systems kept
    cfg = load_config(tmp_path / "hotseat.yaml")
    assert cfg.default_runner == "vulkan" and cfg.runners["ik"].kind == "ik_llama.cpp"
    assert cfg.runners["ik"].path == {PLATFORM: "runners/ik/llama-server.exe"} and cfg.runners["ik"].args == ["-t", "24"]
    coder = load_registry(tmp_path / "models.yaml").get("coder")
    assert coder.runner == ["ik", "vulkan"] and coder.runner_args == {"ik_llama.cpp": ["-rtr", "-ger"], "vulkan": ["-ub", "256"]}
    assert "# gpu" in (tmp_path / "models.yaml").read_text(encoding="utf-8")
    dlg.close()


def _wait(qapp, cond, timeout=10.0):
    import time as _t
    end = _t.monotonic() + timeout
    while not cond():
        qapp.processEvents()
        if _t.monotonic() > end:
            raise AssertionError("timed out")
        _t.sleep(0.01)


def test_get_runner_dialog_builds_or_downloads(tmp_path, qapp, monkeypatch):
    from hotseat.client import runner_dialog
    from hotseat.client.runner_dialog import GetRunnerDialog
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    plans = {"llama.cpp": runner_tools.Plan("llama.cpp", "download", "b9999", ["win-cpu-x64", "win-cuda-12.4-x64",
                                                                             "win-cuda-13.5-x64", "win-vulkan-x64"], "official"),
             "ik_llama.cpp": runner_tools.Plan("ik_llama.cpp", "build", "b5432 (abcdef123)", ["cpu"],
                                               "publishes no builds", ref="abcdef1234")}
    monkeypatch.setattr(runner_dialog, "plan", lambda cfg, kind, tag, client: plans[kind])
    calls = []

    def fake_get(cfg, kind, tag, variant, name, echo, client, cancel, patches=()):
        calls.append((kind, tag, variant, name))
        echo("compiling 1/1")
        return name, tmp_path / "runners" / name / "llama-server.exe", "built here"
    monkeypatch.setattr(runner_dialog, "get_runner", fake_get)
    dlg = GetRunnerDialog(cfg, client=object())
    _wait(qapp, lambda: dlg.variant.count() > 0)
    assert dlg.go.text() == "Download" and dlg.variant.currentText() == "win-cuda-12.4-x64"   # CUDA 12 first
    assert dlg.name.text() == "llama.cpp-b9999-cuda-12.4"
    dlg.kind.setCurrentText("ik_llama.cpp")
    _wait(qapp, lambda: dlg.go.text() == "Build" and dlg.variant.count() == 1)
    assert dlg.name.text() == "ik_llama.cpp-b5432-cpu" and "publishes no builds" in dlg.note.text()
    dlg.go.click()
    _wait(qapp, lambda: dlg.result_runner is not None)
    assert calls == [("ik_llama.cpp", "abcdef1234", "cpu", "ik_llama.cpp-b5432-cpu")]
    assert dlg.result_runner[0] == "ik_llama.cpp-b5432-cpu" and dlg.result_runner[2] == "ik_llama.cpp"
    assert "compiling 1/1" in dlg.log.toPlainText()


def test_options_adds_a_runner_it_got(tmp_path, qapp, monkeypatch):
    from hotseat.client import options, runner_dialog
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    monkeypatch.setattr(options.QMessageBox, "warning", lambda *a, **k: (_ for _ in ()).throw(AssertionError(a[2])))
    (tmp_path / "hotseat.yaml").write_text("registry: models.yaml\nrunners_dir: runners\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    exe = tmp_path / "runners" / "ik_llama.cpp-b5432-cpu" / "llama-server.exe"

    class Stub:
        def __init__(self, cfg, parent=None, client=None):
            assert cfg.runners_path == (tmp_path / "runners").resolve()
            self.result_runner = ("ik_llama.cpp-b5432-cpu", exe, "ik_llama.cpp", "built here")

        def exec(self):
            return options.QDialog.Accepted
    monkeypatch.setattr(runner_dialog, "GetRunnerDialog", Stub)
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"))
    dlg._get_runner()
    r = dlg.runner_values()["ik_llama.cpp-b5432-cpu"]
    assert r["path"] == exe.as_posix() and r["kind"] == "ik_llama.cpp"       # absolute
    assert dlg.f_default_runner.findText("ik_llama.cpp-b5432-cpu") >= 0
    dlg.close()


from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)


def test_runner_paths_are_absolute(tmp_path):
    cfg_dir = tmp_path / "proj" / "config"; cfg_dir.mkdir(parents=True)
    assert runner_tools.config_path(tmp_path / "runners" / "a" / "llama-server", cfg_dir) == \
        (tmp_path / "runners" / "a" / "llama-server").as_posix()
    assert runner_tools.config_path("~/llm/x") == (Path.home() / "llm" / "x").as_posix()
    assert runner_tools.config_path(cfg_dir / ".." / "x") == (tmp_path / "proj" / "x").as_posix()


def test_cpu_only_help_without_gpu_flags_is_still_a_full_list():
    from hotseat.runners import parse_flags
    help_text = """  -m,    --model FNAME        model path
         --port PORT          port
  -c,    --ctx-size N         size of the prompt context
  -op,   --offload-policy a,b ops to offload
  -fa,   --flash-attn [on|off|auto]
"""
    flags = parse_flags(help_text)
    assert flags is not None and "-ngl" not in flags and "--offload-policy" in flags
    assert filter_args(["-ngl", "99", "--no-op-offload", "-fa", "on"], flags) == (["-fa", "on"], ["-ngl", "--no-op-offload"])


# ---- runner environment, local patches, rebuilds ---------------------------------------------------


def test_runner_env_reaches_its_llama_server(tmp_path, monkeypatch):
    import asyncio
    from hotseat.backend import llama_server
    from hotseat.config import PLATFORM
    from hotseat.downloader import ModelFiles
    prog = tmp_path / "llama-server.exe"
    prog.write_bytes(b"MZ")
    cfg = make_config(tmp_path, runners={"pinned": {"path": {PLATFORM: str(prog)}, "kind": "ik_llama.cpp",
                                                    "env": {PLATFORM: {"GGML_PIN_MAX_THREADS": 24}}},
                                         "plain": {"path": str(prog)}})
    r = cfg.runner("pinned")
    assert r.env == {"GGML_PIN_MAX_THREADS": "24"} and cfg.runner("plain").env == {}
    seen = {}

    def fake_popen(args, **kw):
        seen.update(kw)
        raise OSError("not started in this test")
    monkeypatch.setattr(llama_server.subprocess, "Popen", fake_popen)
    spec = ModelSpec(id="m", path="m.gguf", ctx=512)
    srv = llama_server.LlamaServer(spec, ModelFiles(tmp_path / "m.gguf", None), r.command, "127.0.0.1", 1,
                                   tmp_path / "logs", runner=r)
    with pytest.raises(OSError):
        asyncio.run(srv.start(1))
    assert seen["env"]["GGML_PIN_MAX_THREADS"] == "24" and "PATH" in seen["env"]
    assert "=== environment: GGML_PIN_MAX_THREADS=24" in (tmp_path / "logs" / "m.log").read_text()
    with pytest.raises(ValidationError):
        make_config(tmp_path, runners={"bad": {"path": str(prog), "env": ["A=1"]}})


PATCH = """diff --git a/src/x.c b/src/x.c
--- a/src/x.c
+++ b/src/x.c
@@ -2,3 +2,4 @@ int f(void) {
 int a;
-int b;
+int b = 2;
+int c;
 int d;
@@ -10,2 +11,2 @@
 tail1
-tail2
+tail2 // changed
"""


def test_apply_patch(tmp_path):
    root = tmp_path / "src-tree"
    (root / "src").mkdir(parents=True)
    # Two lines more at the top than the patch was made against (it moved), and Windows line ends.
    lines = ["// new 1", "// new 2", "int f(void) {", "int a;", "int b;", "int d;", "x", "x", "x", "x", "x",
             "tail1", "tail2", ""]
    (root / "src" / "x.c").write_bytes("\r\n".join(lines).encode())
    changed = runner_build.apply_patch(PATCH, root, "t.patch")
    assert changed == [root / "src" / "x.c"]
    text = (root / "src" / "x.c").read_bytes().decode()
    assert "int b = 2;\r\nint c;\r\nint d;" in text and "tail2 // changed\r\n" in text and "\n" not in text.replace("\r\n", "")
    # Applied once already: the old lines are gone, so it doesn't match again, and nothing is written.
    before = (root / "src" / "x.c").read_bytes()
    with pytest.raises(runner_build.PatchError, match="change 1 to src/x.c .*doesn't match"):
        runner_build.apply_patch(PATCH, root, "t.patch")
    assert (root / "src" / "x.c").read_bytes() == before
    # diff -u's paths (../other-tree/…, a date after a tab) find the file too; paths can't leave the tree.
    du = PATCH.replace("--- a/src/x.c", "--- ../old/src/x.c\t2026-12-16").replace("+++ b/src/x.c", "+++ src/x.c\t2026-12-16")
    with pytest.raises(runner_build.PatchError, match="doesn't match"):     # found the file, then the hunk check
        runner_build.apply_patch(du, root)
    with pytest.raises(runner_build.PatchError, match="isn't in this source"):
        runner_build.apply_patch(PATCH.replace("+++ b/src/x.c", "+++ ../../etc/x.c"), root)
    with pytest.raises(runner_build.PatchError, match="no changes found"):
        runner_build.apply_patch("just text\n", root)


CMAKE_PATCH = """--- a/CMakeLists.txt
+++ b/CMakeLists.txt
@@ -1 +1 @@
-project(llama)
+project(llama) # patched
"""


def test_build_with_patches_then_rebuild(tmp_path, monkeypatch):
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    fake_cmake(tmp_path, monkeypatch)
    client, _ = ik_github()
    patch = tmp_path / "mine" / "pin.patch"
    patch.parent.mkdir()
    patch.write_text(CMAKE_PATCH, encoding="utf-8")
    lines = []
    name, exe, desc = runner_tools.get_runner(cfg, "ik_llama.cpp", "latest", "cpu", "ik-pinned", echo=lines.append,
                                              client=client, patches=[patch])
    folder = exe.parent
    assert "with local patches (pin)" in desc and "applying pin.patch" in lines
    assert (folder / "patches" / "pin.patch").read_text() == CMAKE_PATCH
    info = json.loads((folder / "build-info.json").read_text())
    assert info["patches"][0]["file"] == "pin.patch" and len(info["patches"][0]["sha256"]) == 64
    src = tmp_path / "build" / "src"
    patched = [p for p in src.iterdir() if p.name.startswith("ik_llama.cpp-abcdef1-p")]
    assert len(patched) == 1 and "# patched" in (patched[0] / "CMakeLists.txt").read_text()
    assert "# patched" not in (src / "ik_llama.cpp-abcdef1" / "CMakeLists.txt").read_text()   # the source stays clean
    r = runner_build.recipe(folder)
    assert (r.kind, r.commit[:6], r.build, r.variant, [p.name for p in r.patches]) == ("ik_llama.cpp", "abcdef", 5432, "cpu", ["pin.patch"])
    # The same commit again: in place, patches kept.
    (folder / "old-marker").write_text("")
    patch.unlink()                                     # the original is gone: the runner's own copy is used
    got = runner_build.rebuild(cfg, "ik-pinned", folder, "", echo=lines.append, client=client)
    assert got[0] == "ik-pinned" and got[1] == folder / exe.name and not (folder / "old-marker").exists()
    assert (folder / "patches" / "pin.patch").exists() and runner_build.recipe(folder).patches
    assert sorted(p.name for p in (tmp_path / "runners").iterdir() if not p.name.startswith(".")) == ["ik-pinned"]
    assert runner_build.build_log(cfg, "ik-pinned").exists()
    # A newer commit: a new runner named after it, with the same patches.
    newer, _ = ik_github(sha="bbbbbbb234567890", number=5440)
    got = runner_build.rebuild(cfg, "ik-pinned", folder, "latest", echo=lines.append, client=newer)
    assert got[0] == "ik_llama.cpp-b5440-cpu" and (got[1].parent / "patches" / "pin.patch").exists()
    assert runner_build.rebuilt_name("ik_llama.cpp-b5451-cpu-pinned", "ik_llama.cpp", 5460, "cpu") == "ik_llama.cpp-b5460-cpu-pinned"
    # A patch that no longer fits the source: a clear error, no runner.
    (folder / "patches" / "pin.patch").write_text(CMAKE_PATCH.replace("-project(llama)", "-project(other)"))
    newest, _ = ik_github(sha="ccccccc234567890", number=5450)
    with pytest.raises(runner_build.PatchError, match="pin.patch: change 1 to CMakeLists.txt"):
        runner_build.rebuild(cfg, "ik-pinned", folder, "latest", echo=lines.append, client=newest)
    assert not (tmp_path / "runners" / "ik_llama.cpp-b5450-cpu").exists()
    # Downloaded runners have no recipe.
    (tmp_path / "runners" / "dl").mkdir()
    with pytest.raises(ValueError, match="wasn't built here from source"):
        runner_build.recipe(tmp_path / "runners" / "dl")
    with pytest.raises(ValueError, match="patches apply only to builds"):
        client2, _ = fake_github(monkeypatch)
        runner_tools.get_runner(cfg, "llama.cpp", "latest", "win-vulkan-x64", None, echo=lambda s: None,
                                client=client2, patches=[folder / "patches" / "pin.patch"])


def test_register_like_and_switch_models(tmp_path):
    from hotseat.config import PLATFORM, load_config
    from hotseat.registry import load_registry
    other = "linux" if PLATFORM != "linux" else "windows"
    (tmp_path / "hotseat.yaml").write_text(
        "registry: models.yaml\nrunners:\n"
        f"  ik-old:   # built here\n    path: {{{PLATFORM}: runners/ik-old/llama-server.exe}}\n    kind: ik_llama.cpp\n"
        f"    args: {{{PLATFORM}: [--cpu-range, '0,2']}}\n    env: {{{PLATFORM}: {{GGML_PIN_MAX_THREADS: '24'}}}}\n"
        f"  shared:\n    path: {{{PLATFORM}: a/llama-server, {other}: b/llama-server}}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(
        "models:\n"
        "  - id: coder\n    path: c.gguf\n    runner: [ik-old, shared]   # ik first\n"
        "  - id: other\n    path: o.gguf\n    runner: shared\n"
        f"  - id: split\n    path: s.gguf\n    runner: {{{PLATFORM}: ik-old, {other}: shared}}\n"
        "  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    exe = tmp_path / "runners" / "ik-new" / "llama-server.exe"
    runner_tools.register(tmp_path / "hotseat.yaml", "ik-new", exe, "ik_llama.cpp", "newer", like="ik-old")
    cfg = load_config(tmp_path / "hotseat.yaml")
    assert cfg.runners["ik-new"].args == ["--cpu-range", "0,2"] and cfg.runners["ik-new"].env == {"GGML_PIN_MAX_THREADS": "24"}
    assert "# built here" in (tmp_path / "hotseat.yaml").read_text()
    assert runner_tools.switch_models(tmp_path / "hotseat.yaml", "ik-old", "ik-new") == ["coder", "split"]
    reg = load_registry(tmp_path / "models.yaml")
    assert reg.get("coder").runner == ["ik-new", "shared"] and reg.get("other").runner == ["shared"]
    text = (tmp_path / "models.yaml").read_text()
    assert "# ik first" in text and f"{other}: shared" in text
    # A runner that also serves other systems stays, after the new one.
    assert runner_tools.switch_models(tmp_path / "hotseat.yaml", "shared", "shared-2") == ["coder", "other"]
    reg = load_registry(tmp_path / "models.yaml")
    assert reg.get("coder").runner == ["ik-new", "shared-2", "shared"] and reg.get("other").runner == ["shared-2", "shared"]
    assert f"{other}: shared" in (tmp_path / "models.yaml").read_text()        # another system's value: untouched


def test_rebuild_dialog(tmp_path, qapp, monkeypatch):
    from hotseat.client import runner_dialog
    from hotseat.client.runner_dialog import RebuildRunnerDialog
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    folder = tmp_path / "runners" / "ik-pinned"
    (folder / "patches").mkdir(parents=True)
    (folder / "patches" / "pin.patch").write_text(CMAKE_PATCH)
    (folder / "build-info.json").write_text(json.dumps({
        "kind": "ik_llama.cpp", "repo": "ikawrakow/ik_llama.cpp", "commit": "abcdef1234", "build": 5432,
        "variant": "cpu", "built": "2026-12-16 10:00", "patches": [{"file": "pin.patch", "sha256": "x"}]}))
    monkeypatch.setattr(runner_dialog, "resolve_source",
                        lambda repo, ref, client: runner_build.SourceRef(repo, ref, "bbbbbbb234", 5440))
    calls = []

    def fake_rebuild(cfg, name, folder, ref, new_name, echo, client, cancel):
        calls.append((name, ref, new_name))
        echo("compiling 1/1")
        return (new_name or name), tmp_path / "runners" / (new_name or name) / "llama-server.exe", "built"
    monkeypatch.setattr(runner_dialog, "rebuild", fake_rebuild)
    dlg = RebuildRunnerDialog(cfg, "ik-pinned", folder, ["coder"], client=object())
    assert "b5432 (abcdef123), cpu, patches: pin.patch" in dlg.about.text() and dlg.go.text() == "Rebuild"
    _wait(qapp, lambda: "b5440" in dlg.newest_note.text())
    assert "8 commits after" in dlg.newest_note.text() and dlg.name.text() == "ik_llama.cpp-b5440-cpu"
    dlg.newest.setChecked(True)
    assert dlg.go.text() == "Build" and dlg.switch.isChecked() and "coder" in dlg.switch.text()
    dlg.name.setText("ik-pinned-new")
    dlg.go.click()
    _wait(qapp, lambda: dlg.result_runner is not None)
    assert calls == [("ik-pinned", "bbbbbbb234", "ik-pinned-new")] and "compiling 1/1" in dlg.log.toPlainText()
    # In place.
    dlg2 = RebuildRunnerDialog(cfg, "ik-pinned", folder, [], client=object())
    dlg2.go.click()
    _wait(qapp, lambda: dlg2.result_runner is not None)
    assert calls[-1] == ("ik-pinned", "", None) and dlg2.result_runner[0] == "ik-pinned"
    # Not built here: nothing to rebuild.
    (tmp_path / "runners" / "dl").mkdir()
    dlg3 = RebuildRunnerDialog(cfg, "dl", tmp_path / "runners" / "dl", [], client=object())
    assert "wasn't built here" in dlg3.about.text() and not dlg3.go.isEnabled()
    for d in (dlg, dlg2, dlg3):
        d.close()


def test_options_rebuild_adds_the_new_runner_and_moves_models(tmp_path, qapp, monkeypatch):
    from hotseat.client import options, runner_dialog
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    from hotseat.config import PLATFORM, load_config
    from hotseat.registry import load_registry
    monkeypatch.setattr(options.QMessageBox, "warning", lambda *a, **k: (_ for _ in ()).throw(AssertionError(a[2])))
    exe = tmp_path / "runners" / "ik-old" / "llama-server.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"MZ")
    (tmp_path / "hotseat.yaml").write_text(
        "registry: models.yaml\nrunners_dir: runners\nrunners:\n"
        f"  ik-old:\n    path: {{{PLATFORM}: runners/ik-old/llama-server.exe}}\n    kind: ik_llama.cpp\n"
        f"    args: [-t, '24']\n    env: {{GGML_PIN_MAX_THREADS: '24'}}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  - id: coder\n    path: c.gguf\n    runner: [ik-old]\n"
                                          "  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    new_exe = tmp_path / "runners" / "ik-new" / "llama-server.exe"

    class Stub:
        def __init__(self, cfg, name, folder, models, parent=None, client=None):
            assert name == "ik-old" and folder == exe.parent and models == ["coder"]
            self.result_runner = ("ik-new", new_exe, "newer build")
            self.switch = options.QCheckBox()
            self.switch.setChecked(True)

        def exec(self):
            return options.QDialog.Accepted
    monkeypatch.setattr(runner_dialog, "RebuildRunnerDialog", Stub)
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"))
    assert dlg.r_table.item(0, dlg.R_ENV).text() == "GGML_PIN_MAX_THREADS=24"
    dlg.r_table.setCurrentCell(0, dlg.R_NAME)
    dlg._rebuild_runner()
    r = dlg.runner_values()["ik-new"]
    assert r["path"] == new_exe.as_posix() and r["kind"] == "ik_llama.cpp"
    assert r["args"] == ["-t", "24"] and r["env"] == {"GGML_PIN_MAX_THREADS": "24"}
    assert dlg.models[0]["runner"] == ["ik-new"] and dlg.m_runner.currentText() in ("ik-new", "")
    dlg.r_table.item(1, dlg.R_ENV).setText("GGML_PIN_MAX_THREADS=12 GGML_PIN_SOFT=1")
    dlg.r_table.item(0, dlg.R_ENV).setText("not an assignment")          # keeps its last good value
    dlg._save()
    cfg = load_config(tmp_path / "hotseat.yaml")
    assert cfg.runners["ik-new"].env == {"GGML_PIN_MAX_THREADS": "12", "GGML_PIN_SOFT": "1"}
    assert cfg.runners["ik-old"].env == {"GGML_PIN_MAX_THREADS": "24"}
    assert load_registry(tmp_path / "models.yaml").get("coder").runner == ["ik-new"]
    dlg.close()


# ---- the runners folder: created when missing, every runner in it, absolute paths --------------------


def test_the_workspace_folders_are_created_when_missing(tmp_path):
    from hotseat.api.app import create_app
    from fastapi.testclient import TestClient
    app = tmp_path / "app"
    cfg = make_config(tmp_path, runners_dir=app / "runners", build_dir=app / "build", temp_dir=app / "temp",
                      cache_dir=app / "cache", models_dir=app / "models", log_dir=app / "logs")
    assert not app.exists()
    with TestClient(create_app(cfg, make_registry(tmp_path))):
        pass
    assert sorted(p.name for p in app.iterdir()) == ["build", "cache", "logs", "models", "runners", "temp"]
    blocked = tmp_path / "file"
    blocked.write_text("")
    assert make_config(tmp_path, runners_dir=blocked / "runners").ensure_dirs() == [str(blocked / "runners")]   # can't: no crash


def test_tidy_puts_every_runner_in_the_runners_folder(tmp_path):
    from hotseat.config import PLATFORM, load_config
    other = "linux" if PLATFORM != "linux" else "windows"
    exe = "llama-server.exe" if PLATFORM == "windows" else "llama-server"
    inside = tmp_path / "app" / "runners" / "ik" / exe
    inside.parent.mkdir(parents=True)
    inside.write_bytes(b"MZ")
    away = tmp_path / "winget" / "pkg" / exe                 # e.g. a winget install, with its libraries
    away.parent.mkdir(parents=True)
    away.write_bytes(b"MZ away")
    (away.parent / "ggml-base.dll").write_bytes(b"lib")
    (tmp_path / "app" / "config").mkdir()
    h = tmp_path / "app" / "config" / "hotseat.yaml"
    h.write_text(
        "registry: models.yaml\nrunners_dir: ../runners\nrunners:\n"
        f"  ik:     # built here\n    path: {{{PLATFORM}: ../runners/ik/{exe}, {other}: /x/ik}}\n    kind: ik_llama.cpp\n"
        f"  winget:\n    path: {away.as_posix()}\n"
        f"  elsewhere-only:\n    path: {{{other}: /y/llama-server}}\n", encoding="utf-8")
    (tmp_path / "app" / "config" / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, path: r.gguf, runner: winget}\n", encoding="utf-8")
    cfg = load_config(h)
    done = runner_tools.tidy(cfg, h, echo=lambda s: None)
    assert len(done) == 2 and "copied from" in done[1]
    cfg = load_config(h)
    assert cfg.runners["ik"].path == {PLATFORM: inside.as_posix(), other: "/x/ik"}
    copied = tmp_path / "app" / "runners" / "winget"
    assert cfg.runners["winget"].path == {PLATFORM: (copied / exe).as_posix(), "default": away.as_posix()}
    assert (copied / "ggml-base.dll").read_bytes() == b"lib" and away.exists()       # the original stays
    assert cfg.runners["elsewhere-only"].path == {other: "/y/llama-server"}
    assert "# built here" in h.read_text()
    assert runner_tools.tidy(load_config(h), h, echo=lambda s: None) == []          # nothing more to do
    assert runner_tools.in_runners_dir(cfg, copied / exe) and not runner_tools.in_runners_dir(cfg, away)
    # A program in a big shared folder (/usr/bin) isn't copied.
    big = tmp_path / "bin"
    big.mkdir()
    for i in range(runner_tools._ADOPT_MAX_FILES + 1):
        (big / f"f{i}").write_bytes(b"")
    with pytest.raises(ValueError, match="more than one program's folder"):
        runner_tools.adopt(cfg, "x", big / "f0")


def test_rename_runner_everywhere(tmp_path):
    from hotseat.config import PLATFORM, load_config
    from hotseat.registry import load_registry
    exe = "llama-server.exe" if PLATFORM == "windows" else "llama-server"
    other = "linux" if PLATFORM != "linux" else "windows"
    prog = tmp_path / "runners" / "llama.cpp-winget" / exe
    prog.parent.mkdir(parents=True)
    prog.write_bytes(b"MZ")
    h = tmp_path / "hotseat.yaml"
    h.write_text("registry: models.yaml\nrunners_dir: runners\nrunners:\n"
                 f"  first: {{path: {{{PLATFORM}: {prog.as_posix()}}}}}\n"
                 f"  llama.cpp-winget:   # the Vulkan build\n    path: {{{PLATFORM}: {prog.as_posix()}}}\n"
                 f"  last: {{path: {{{other}: x}}}}\n"
                 f"default_runner: {{{PLATFORM}: llama.cpp-winget, {other}: last}}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(
        "models:\n  - id: coder   # main\n    path: c.gguf\n    runner: [first, llama.cpp-winget]\n"
        "    vision_runner: llama.cpp-winget\n    runner_args: {llama.cpp-winget: [-ub, '256']}\n"
        "  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    done = runner_tools.rename_runner(load_config(h), h, "llama.cpp-winget", "llama.cpp-b8575-vulkan")
    assert done[0] == "folder llama.cpp-winget -> llama.cpp-b8575-vulkan" and "models: coder" in done
    cfg = load_config(h)
    assert list(cfg.runners) == ["first", "llama.cpp-b8575-vulkan", "last"]
    assert cfg.default_runner == "llama.cpp-b8575-vulkan"
    new_prog = tmp_path / "runners" / "llama.cpp-b8575-vulkan" / exe
    assert new_prog.exists() and cfg.runner("llama.cpp-b8575-vulkan").program == new_prog.as_posix()
    assert "# the Vulkan build" in h.read_text()
    coder = load_registry(tmp_path / "models.yaml").get("coder")
    assert coder.runner == ["first", "llama.cpp-b8575-vulkan"] and coder.vision_runner == ["llama.cpp-b8575-vulkan"]
    assert coder.runner_args == {"llama.cpp-b8575-vulkan": ["-ub", "256"]} and "# main" in (tmp_path / "models.yaml").read_text()
    with pytest.raises(ValueError, match="already a runner"):
        runner_tools.rename_runner(load_config(h), h, "first", "last")
    with pytest.raises(KeyError):
        runner_tools.rename_runner(load_config(h), h, "nope", "x")


def test_options_copies_a_chosen_program_into_the_runners_folder(tmp_path, qapp, monkeypatch):
    from hotseat.client import options
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    monkeypatch.setattr(options.QMessageBox, "warning", lambda *a, **k: (_ for _ in ()).throw(AssertionError(a[2])))
    asked = []
    monkeypatch.setattr(options.QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or options.QMessageBox.Yes)
    (tmp_path / "hotseat.yaml").write_text("registry: models.yaml\nrunners_dir: runners\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    away = tmp_path / "Downloads" / "llama" / "llama-server.exe"
    away.parent.mkdir(parents=True)
    away.write_bytes(b"MZ")
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"))
    dlg._new_runner()
    cfg = dlg._runner_config()
    assert cfg.ensure_dirs() == [] and cfg.runners_path.is_dir()
    dlg._set_runner_program(0, str(away), cfg)
    copied = tmp_path / "runners" / "runner1" / "llama-server.exe"
    assert copied.exists() and asked and "Copy" in asked[0]
    assert dlg.runner_values()["runner1"]["path"] == copied.as_posix()
    asked.clear()
    dlg._set_runner_program(0, str(copied), cfg)                 # already there: used as it is, no question
    assert not asked and dlg.runner_values()["runner1"]["path"] == copied.as_posix()
    dlg.close()


def test_options_finds_downloaded_models_with_a_default_runner(tmp_path, qapp):
    """The models page checks the models folder from the settings, which name a default runner (defined on
    the runners page): that mustn't make it look in the wrong folder."""
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    conf = tmp_path / "config"
    conf.mkdir()
    (conf / "hotseat.yaml").write_text(
        "registry: models.yaml\nmodels_dir: ../models\ndefault_runner: r\nrunners:\n  r: {path: llama-server}\n",
        encoding="utf-8")
    (conf / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, repo: a/b-GGUF, file: m.gguf}\n", encoding="utf-8")
    (tmp_path / "models" / "a__b-GGUF").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models" / "a__b-GGUF" / "m.gguf").write_bytes(b"GGUF")
    dlg = OptionsDialog(Settings.load(conf / "hotseat.yaml"))
    assert dlg._models_dir() == (tmp_path / "models").resolve()
    assert dlg._is_downloaded(dlg.settings.models()[0])
    dlg.close()


def test_options_shows_the_first_runner_of_a_list(tmp_path, qapp):
    """A model's runner list starts with the one it runs on: the field shows its start (not the end) and the
    whole list on hover."""
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    (tmp_path / "hotseat.yaml").write_text("registry: models.yaml\nrunners:\n  a: {path: a}\n  b: {path: b}\n",
                                           encoding="utf-8")
    (tmp_path / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, path: r.gguf, runner: [a-very-long-runner-name, b]}\n", encoding="utf-8")
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"))
    assert dlg.m_runner.currentText() == "a-very-long-runner-name, b"
    assert dlg.m_runner.lineEdit().cursorPosition() == 0
    assert dlg.m_runner.toolTip() == "a-very-long-runner-name, b"
    dlg.close()

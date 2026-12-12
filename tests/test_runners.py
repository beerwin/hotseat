"""Runners: named llama-server builds, chosen per model, with flags filtered to what each knows."""

import sys

import pytest
from pydantic import ValidationError

from harness.backend.kvcache import KVCache
from harness.config import HarnessConfig
from harness.manager import ModelManager
from harness.registry import ModelSpec, Registry
from harness.runners import (Runner, RunnerProbe, detect_backend, filter_args, merge_args, parse_flags,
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
        HarnessConfig(runners={"a": {"path": "x"}}, default_runner="nope")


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
    from harness.runners import RunnerInfo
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
    s1, s2, s3 = Srv(), Srv(), Srv()
    s1.runner, s2.runner, s3.runner = Runner("x", [str(a)]), Runner("x", [str(b)]), Runner("default", [str(a)])
    s4 = Srv()
    s4.runner = None
    assert KVCache.signature(s1) != KVCache.signature(s2)                  # another build: not restored
    assert KVCache.signature(s3) == KVCache.signature(s4)                  # the default runner: as before


# ---- harness runners install / bench / list -------------------------------------------------------

import hashlib  # noqa: E402
import io  # noqa: E402
import zipfile  # noqa: E402

import httpx  # noqa: E402

from harness import runner_tools  # noqa: E402


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for n, data in files.items():
            z.writestr(n, data)
    return buf.getvalue()


def fake_github(monkeypatch, tag="b9999", os_word="win", tamper=False):
    monkeypatch.setattr(runner_tools, "_OS_WORD", os_word)
    main = _zip({"llama-server.exe": b"MZ server", "ggml-cuda.dll": b"cuda"})
    cudart = _zip({"cudart64_12.dll": b"rt"})
    assets = {f"llama-{tag}-bin-{os_word}-cuda-12.4-x64.zip": main, f"llama-{tag}-bin-{os_word}-vulkan-x64.zip": main,
              f"llama-{tag}-bin-macos-arm64.zip": main, f"cudart-llama-bin-{os_word}-cuda-12.4-x64.zip": cudart}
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
    assert name == "b9999-cuda-12.4-x64" and exe == tmp_path / "runners" / name / "llama-server.exe"
    assert (exe.parent / "cudart64_12.dll").is_file() and detect_backend(str(exe)) == "cuda"   # with its CUDA runtime
    assert not list((tmp_path / "runners" / ".downloads").iterdir())
    with pytest.raises(FileExistsError):
        runner_tools.install(cfg, "llama.cpp", "latest", "win-cuda-12.4-x64", None, echo=lambda s: None, client=client)

    yml = tmp_path / "harness.yaml"
    yml.write_text("# my settings\nport: 8642   # keep this comment\n", encoding="utf-8")
    runner_tools.register(yml, name, exe, "llama.cpp", "official CUDA build")
    text = yml.read_text(encoding="utf-8")
    assert "# keep this comment" in text and "runners:" in text and f"runners/{name}/llama-server.exe" in text
    from harness.config import load_config
    cfg2 = load_config(yml)
    assert cfg2.runner(name).command == [str(exe)] and cfg2.runners[name].description == "official CUDA build"


def test_install_refuses_a_tampered_download(tmp_path, monkeypatch):
    client, _ = fake_github(monkeypatch, tamper=True)
    cfg = make_config(tmp_path, runners_dir=tmp_path / "runners")
    with pytest.raises(RuntimeError, match="SHA-256 doesn't match"):
        runner_tools.install(cfg, "llama.cpp", "b9999", "win-cuda-12.4-x64", "x", echo=lambda s: None, client=client)


async def test_bench_compares_runners(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    cfg = make_config(tmp_path, runners={"a": {"path": FAKE_CMD}, "b": {"path": FAKE_CMD, "args": ["--fake-fail"]}})
    spec = ModelSpec(id="m", path=tmp_path / "m.gguf", args=["--n-cpu-moe", 99])
    from harness.downloader import ModelFiles
    lines = []
    res = await runner_tools.bench(cfg, spec, ModelFiles(tmp_path / "m.gguf", None), [cfg.runner("a"), cfg.runner("b")],
                                   RunnerProbe(), "hello", gap=(0, 0), echo=lines.append)
    assert [r["runner"] for r in res] == ["a", "b"] and len(lines) == 2
    assert "load_s" in res[0] and "error" not in res[0] and res[0]["left_out"] == ["--n-cpu-moe"]
    assert "exited" in res[1]["error"]


def test_cli_list_and_check(tmp_path):
    from typer.testing import CliRunner

    from harness.cli import app
    (tmp_path / "m.gguf").write_bytes(b"GGUF")
    (tmp_path / "models.yaml").write_text(
        "models:\n  - {id: router, role: router, path: m.gguf}\n"
        "  - {id: coder, path: m.gguf, runner: [gone, fake], args: [-ngl, 99, --n-cpu-moe, 99]}\n"
        "  - {id: lost, path: m.gguf, runner: gone}\n", encoding="utf-8")
    import yaml
    (tmp_path / "harness.yaml").write_text(yaml.safe_dump({
        "llama_server": FAKE_CMD, "log_dir": "logs", "runners": {"fake": {"path": FAKE_CMD}, "gone": {"path": "no/such.exe"}},
        "default_runner": "fake"}), encoding="utf-8")
    r = CliRunner().invoke(app, ["runners", "list", "-c", str(tmp_path / "harness.yaml")])
    assert r.exit_code == 0, r.output
    assert "* fake" in r.output and "b4242 (fa4e0001)" in r.output and "models: router, coder" in r.output
    assert "gone" in r.output and "unavailable" in r.output
    r = CliRunner().invoke(app, ["runners", "check", "-c", str(tmp_path / "harness.yaml")])
    assert r.exit_code == 1
    assert "coder                    fake                 left out: --n-cpu-moe" in r.output
    assert "lost" in r.output and "PROBLEM: no runner for lost is usable here" in r.output


# ---- Options › Runners ----------------------------------------------------------------------------


def test_options_runners_tab_and_model_runner(tmp_path, qapp, monkeypatch):
    from harness.client import options
    from harness.client.options import OptionsDialog

    def no_dialogs(parent, title, text, *a, **kw):
        raise AssertionError(f"{title}: {text}")
    monkeypatch.setattr(options.QMessageBox, "warning", no_dialogs)
    from harness.client.settings import Settings
    from harness.config import PLATFORM, load_config
    from harness.registry import load_registry
    (tmp_path / "harness.yaml").write_text(
        "# settings\nregistry: models.yaml\nrunners:\n"
        "  vulkan:   # the winget build\n    path: {windows: C:/w/llama-server.exe, linux: /usr/bin/llama-server, "
        "macos: /opt/homebrew/bin/llama-server}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models:\n  - id: coder\n    path: c.gguf\n    args: [-ngl, 99]   # gpu\n"
                                          "  - {id: router, role: router, path: r.gguf}\n", encoding="utf-8")
    dlg = OptionsDialog(Settings.load(tmp_path / "harness.yaml"))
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
    assert any("no runner called nope" in e for e in dlg.settings.validate(dlg.harness_values(), dlg.models, dlg.runner_values()))
    dlg.m_runner.setCurrentText("ik, vulkan")
    dlg.m_runner_args.setPlainText("ik_llama.cpp: -rtr -ger\n\nvulkan: -ub 256")
    dlg._save()
    assert dlg.saved or dlg.harness_changed
    text = (tmp_path / "harness.yaml").read_text(encoding="utf-8")
    assert "# the winget build" in text and "C:/w/llama-server.exe" in text and "/opt/homebrew" in text   # comments, other systems kept
    cfg = load_config(tmp_path / "harness.yaml")
    assert cfg.default_runner == "vulkan" and cfg.runners["ik"].kind == "ik_llama.cpp"
    assert cfg.runners["ik"].path == {PLATFORM: "runners/ik/llama-server.exe"} and cfg.runners["ik"].args == ["-t", "24"]
    coder = load_registry(tmp_path / "models.yaml").get("coder")
    assert coder.runner == ["ik", "vulkan"] and coder.runner_args == {"ik_llama.cpp": ["-rtr", "-ger"], "vulkan": ["-ub", "256"]}
    assert "# gpu" in (tmp_path / "models.yaml").read_text(encoding="utf-8")
    dlg.close()


from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)

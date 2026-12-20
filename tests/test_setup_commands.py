"""`hotseat add / use / check` and `hotseat images install`: setting models up, with a faked Hugging Face and GitHub."""

import hashlib
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from hotseat import hub, image_setup, model_setup
from hotseat.backend.llama_server import free_port
from hotseat.cli import app
from hotseat.images import load_images
from hotseat.registry import load_registry

HERE = Path(__file__).parent
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the fake sd-cli is a shell script")


def gguf(meta: dict, pad: int = 0) -> bytes:
    """A GGUF file's header with these values, then a tokenizer nobody should read."""
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()

    def value(v):
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, list):
            return struct.pack("<IIQ", 9, 7, len(v)) + b"".join(struct.pack("<?", x) for x in v)
        return struct.pack("<I", 8) + text(v)
    body = b"".join(text(k) + value(v) for k, v in meta.items())
    return (b"GGUF" + struct.pack("<IQQ", 3, 0, len(meta) + 1) + body + text("tokenizer.ggml.tokens")
            + struct.pack("<I", 99) + b"\0" * pad)


def llama(layers=32, **more) -> dict:
    return {"general.architecture": "llama", "general.type": "model", "llama.block_count": layers, "llama.context_length": 131072,
            "llama.embedding_length": 4096, "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8,
            **{f"llama.{k}": v for k, v in more.items()}}


def checkpoint(*names) -> bytes:
    head = json.dumps({"__metadata__": {}, **{n: {"dtype": "F16"} for n in names}}).encode()
    return struct.pack("<Q", len(head)) + head


SDXL = checkpoint("conditioner.embedders.0.transformer.x", "conditioner.embedders.1.model.x", "model.diffusion_model.x")


@pytest.fixture
def space(tmp_path, monkeypatch):
    """A workspace (its own port: never the Hotseat someone is using) and a Hugging Face of {repo: {file: bytes}}."""
    conf = tmp_path / "config" / "hotseat.yaml"
    conf.parent.mkdir()
    conf.write_text(yaml.safe_dump({"port": free_port("127.0.0.1"), "preload_router": False, "startup_timeout_s": 30,
                                    "llama_server": [sys.executable, str(HERE / "fake_llama_server.py")]}))
    (tmp_path / "config" / "models.yaml").write_text(
        "# my models\nmodels:\n"
        "  - {id: router, role: router, path: r.gguf}\n"
        "  - id: old   # the one I had\n    path: old.gguf\n    mmproj_path: eyes.gguf\n    ctx: 8192\n"
        "    capabilities: {chat: 9, vision: 8, tools: 5}\n")
    for f in ("r.gguf", "old.gguf", "eyes.gguf"):
        (tmp_path / "config" / f).write_bytes(b"GGUF")
    repos, got = {}, []
    eyes = gguf({"general.architecture": "clip", "clip.has_vision_encoder": True})
    repos["me/Seer-8B-Instruct-GGUF"] = {
        "README.md": b"", "Seer-8B-Q4_K_M.gguf": gguf(llama()), "Seer-8B-UD-Q4_K_M.gguf": gguf(llama()),
        "Seer-8B-Q8_0.gguf": gguf(llama()), "mtp-Seer-8B-Q4_K_M.gguf": b"", "mmproj-BF16.gguf": eyes, "mmproj-F16.gguf": eyes}

    def download(repo, file, folder):
        got.append(f"{repo}/{file}")
        (folder / file).parent.mkdir(parents=True, exist_ok=True)
        (folder / file).write_bytes(repos[repo][file])
        return folder / file

    def listing(repo):
        if repo not in repos:
            raise ValueError(f"there is no {repo} on Hugging Face")
        return {f: len(b) for f, b in repos[repo].items()}
    monkeypatch.setattr(hub, "files", listing)
    monkeypatch.setattr(hub, "read_remote", lambda repo, file, client: lambda at, n: repos[repo][file][at:at + n])
    monkeypatch.setattr(hub, "chat_template", lambda repo: "{% if tools %}")
    monkeypatch.setattr(hub, "gguf_repos", lambda name: [f"them/{name}-GGUF"])
    monkeypatch.setattr(hub, "download", download)
    monkeypatch.setattr("huggingface_hub.hf_hub_download",
                        lambda repo_id, filename, local_dir: download(repo_id, filename, Path(local_dir)))

    class Space:
        path = tmp_path
        models = repos
        downloaded = got

        def run(self, *args):
            return CliRunner().invoke(app, [*args, "-c", str(conf)])

        def registry(self):
            return load_registry(tmp_path / "config" / "models.yaml")
    return Space()


def test_addresses():
    a = hub.Address
    for text, want in {
        "me/x": a("me/x"), "me/x/sub/y.gguf": a("me/x", "sub/y.gguf"), "https://huggingface.co/me/x": a("me/x"),
        "https://huggingface.co/me/x/tree/main": a("me/x"), "https://hf.co/me/x/": a("me/x"),
        "https://huggingface.co/me/x/resolve/main/sub/y.gguf?download=true": a("me/x", "sub/y.gguf"),
        "sd-turbo": None, "https://example.com/me/x": None,
    }.items():
        assert hub.parse_address(text) == want, text


def test_reading_a_file_in_parts():
    """A remote header is read a chunk at a time, each once, also from a server that ignores Range."""
    data, asked = bytes(range(256)) * 10, []

    def serve(ranges):
        def answer(r):
            asked.append(r.headers["range"])
            lo, hi = map(int, r.headers["range"][6:].split("-"))
            return httpx.Response(206, content=data[lo:hi + 1]) if ranges else httpx.Response(200, content=data)
        return httpx.Client(transport=httpx.MockTransport(answer))
    for ranges in (True, False):
        asked.clear()
        read = hub.read_remote("me/x", "y.gguf", serve(ranges), chunk=1000)
        assert read(0, 4) == data[:4] and read(990, 20) == data[990:1010] and read(2550, 99) == data[2550:]
        assert asked == ["bytes=0-999", "bytes=1000-1999", "bytes=2000-2999"]


def test_headers():
    meta = hub.gguf_metadata(lambda at, n: gguf({"a": 7, "b": "é", "c": True, "d": [True, False]}, 50)[at:at + n])
    assert meta == {"a": 7, "b": "é", "c": True, "d": [True, False]}
    for bad in (b"PK\3\4....", b"GGUF\3\0", b""):
        with pytest.raises(ValueError):
            hub.gguf_metadata(lambda at, n, bad=bad: bad[at:at + n])
        with pytest.raises(ValueError):
            hub.safetensors_names(lambda at, n, bad=bad: bad[at:at + n])


def test_picking_files():
    files = dict.fromkeys(["big/M-Q8_0-00001-of-00002.gguf", "big/M-Q8_0-00002-of-00002.gguf", "M-Q5_K_M.gguf", "mmproj-M-f16.gguf"], 1)
    assert model_setup.pick_file(files, None, "me/m") == "M-Q5_K_M.gguf"
    assert model_setup.pick_file(files, "q8_0", "me/m") == "big/M-Q8_0-00001-of-00002.gguf"
    assert model_setup.pick_mmproj(files) == "mmproj-M-f16.gguf" and model_setup.pick_mmproj({"M.gguf": 1}) is None
    with pytest.raises(ValueError, match="no Q2_K file; pick one"):
        model_setup.pick_file(files, "Q2_K", "me/m")
    with pytest.raises(ValueError, match="several Q4_0 files"):
        model_setup.pick_file({"A-Q4_0.gguf": 1, "B-Q4_0.gguf": 1}, None, "me/m")


def test_fitting_a_model_to_the_gpu():
    meta = llama()                                       # 32 layers x 8 heads x 128: 4 GB at 32k tokens
    assert model_setup.kv_mb(meta, 32768) == 4096
    assert model_setup.kv_mb(llama(full_attention_interval=4), 32768) == 1024
    small, middle, large = (model_setup.fit(meta, mb, 0, 7500) for mb in (2000, 5000, 20000))
    assert (small.ctx, small.args) == (32768, ["-ngl", "99"]) and small.vram_mb == 6596
    assert middle.ctx == 8192 + 8192 * (5000 + 2048 + 500 <= 7500) and middle.args == ["-ngl", "99"]
    assert large.args[0] == "-ngl" and 0 < int(large.args[1]) < 32 and large.vram_mb <= 7500
    moe = model_setup.fit(llama(expert_count=64), 18000, 800, 7500)
    assert "--n-cpu-moe" in moe.args and moe.vram_mb <= 7500
    assert model_setup.fit(meta, 5000, 800, 1000).args == ["-ngl", "0", "--no-mmproj-offload"]


def test_add_a_vision_model(space):
    r = space.run("add", "me/Seer-8B-Instruct-GGUF", "--no-test")
    assert r.exit_code == 0, r.output
    text = (space.path / "config" / "models.yaml").read_text()
    assert "# my models" in text and "# the one I had" in text
    m = space.registry().get("seer-8b")
    assert (m.file, m.mmproj) == ("Seer-8B-Q4_K_M.gguf", "mmproj-F16.gguf") and m.has("vision") and m.has("tools") and not m.has("audio")
    assert sorted(space.downloaded) == ["me/Seer-8B-Instruct-GGUF/Seer-8B-Q4_K_M.gguf", "me/Seer-8B-Instruct-GGUF/mmproj-F16.gguf"]
    assert "vision     old   (also: seer-8b)" in space.run("use").output        # it took nothing over
    r = space.run("add", "me/Seer-8B-Instruct-GGUF", "--no-test")                # again: nothing twice
    assert "already in" in r.output and len(space.downloaded) == 2 and len(space.registry().models) == 3
    r = space.run("add", "me/Seer-8B-Instruct-GGUF", "--quant", "Q8_0", "--no-senses", "--no-download", "--id", "seer-big")
    m = space.registry().get("seer-big")
    assert r.exit_code == 0 and m.file == "Seer-8B-Q8_0.gguf" and m.mmproj is None and not m.has("vision")


def test_add_for_a_task_and_try_it(space, monkeypatch):
    seen = []

    async def trial(cfg, reg, spec):
        seen.append((spec.id, spec.has("vision")))
        return model_setup.Trial("cpu", "Red.", True)
    monkeypatch.setattr(model_setup, "try_model", trial)
    r = space.run("add", "me/Seer-8B-Instruct-GGUF", "--for", "vision")
    assert r.exit_code == 0 and "shown a red picture, it says 'Red.'" in r.output and seen == [("seer-8b", True)]
    out = space.run("use").output
    assert "vision     seer-8b   (also: old)" in out and "chat       old" in out


def test_what_cannot_be_added_changes_nothing(space):
    before = (space.path / "config" / "models.yaml").read_text()
    space.models["me/raw"] = {"model.safetensors": b""}
    space.models["me/embed"] = {"e-Q8_0.gguf": gguf({"general.architecture": "nomic-bert"})}
    space.models["me/blind"] = {"b-Q4_0.gguf": gguf(llama())}
    for args, says in ((["me/raw"], "them/raw-GGUF"), (["me/embed"], "not a chat model"), (["me/nobody"], "there is no me/nobody"),
                       (["me/blind", "--for", "vision"], "can't see images"), (["me/blind", "--for", "cooking"], "use vision, audio"),
                       (["./gone.gguf"], "does not exist"), (["seer"], "give a Hugging Face repository")):
        r = space.run("add", *args)
        assert r.exit_code == 1 and says in r.output, (args, r.output)
    assert (space.path / "config" / "models.yaml").read_text() == before and not space.downloaded


def test_add_a_file_here(space):
    f = space.path / "mine" / "My Model.gguf"
    f.parent.mkdir()
    f.write_bytes(gguf(llama(layers=8)))
    assert space.run("add", str(f), "--no-test").exit_code == 0
    assert space.registry().get("my-model").path == f.resolve()


def test_use_wins_by_more_than_the_hysteresis(space):
    space.run("add", "me/Seer-8B-Instruct-GGUF", "--no-test")
    r = space.run("use", "seer-8b", "--for", "vision", "--for", "chat")
    reg = space.registry()
    assert r.exit_code == 0 and "vision 3 -> 10" in r.output
    assert reg.get("seer-8b").capabilities["vision"] == 10 and reg.get("old").capabilities["vision"] == 8
    assert reg.get("seer-8b").capabilities["chat"] == 10 and reg.get("old").capabilities["chat"] == 8       # was 9: too close
    assert reg.get("old").capabilities["tools"] == 5 and reg.get("router").capabilities == {}
    assert "Nothing to change" in space.run("use", "seer-8b", "--for", "vision").output
    space.run("use", "old", "--for", "vision")                                                              # and back
    assert "vision     old" in space.run("use").output and space.registry().get("seer-8b").has("vision")
    before = (space.path / "config" / "models.yaml").read_text()
    for args, says in ((["old", "--for", "audio"], "can't hear"), (["nope", "--for", "chat"], "unknown model"),
                       (["router", "--for", "chat"], "unknown model"), (["old", "--for", "x"], "unknown task")):
        r = space.run("use", *args)
        assert r.exit_code == 1 and says in r.output, r.output
    (space.path / "config" / "old.gguf").unlink()
    r = space.run("use", "old", "--for", "code")
    assert r.exit_code == 1 and "not downloaded" in r.output and (space.path / "config" / "models.yaml").read_text() == before
    assert space.run("use", "old").exit_code == 2


def test_check_starts_the_model(space):
    """With the fake llama-server: it starts with its vision file, gets the picture, and its answer is judged."""
    r = space.run("check", "old")
    assert "shown a red picture" in r.output and "old:" in r.output, r.output
    assert space.run("check", "nope").exit_code == 2
    (space.path / "config" / "eyes.gguf").unlink()
    r = space.run("check", "old")
    assert r.exit_code == 1 and "test failed" in r.output


def test_nothing_is_started_next_to_a_running_hotseat(space, monkeypatch):
    monkeypatch.setattr("hotseat.cli._running", lambda cfg: {"url": "http://x", "ours": True})
    monkeypatch.setattr(model_setup, "try_model", lambda *a: pytest.fail("started a model"))
    r = space.run("check", "old")
    assert r.exit_code == 0 and "Hotseat is running" in r.output


# ---- images install ----------------------------------------------------------------------------------


ASSETS = ["cudart-sd-bin-win-cu12-x64.zip", *(f"sd-master-abc-bin-{x}.zip" for x in (
    "Darwin-macOS-26.7.3-arm64", "Linux-Ubuntu-24.04-x86_64-rocm-10.1.0", "Linux-Ubuntu-24.04-x86_64-vulkan", "Linux-Ubuntu-24.04-x86_64",
    "win-cpu-x64", "win-cuda12-x64", "win-vulkan-x64"))]


def test_image_builds_for_this_system(monkeypatch, tmp_path):
    rel = {"assets": [{"name": n} for n in ASSETS]}
    intel, arm = "arm64|aarch64|s390x", "x64|x86_64|amd64|s390x"
    for system, other, gpu, names, default in (
            ("windows", intel, True, ["cpu", "cuda12", "vulkan"], "vulkan"), ("windows", intel, False, ["cpu", "cuda12", "vulkan"], "cpu"),
            ("linux", intel, True, ["cpu", "rocm-10.1.0", "vulkan"], "vulkan"), ("linux", arm, True, [], ""),
            ("macos", arm, False, ["metal"], "metal"), ("macos", intel, False, [], "")):
        monkeypatch.setattr(image_setup, "PLATFORM", system)
        monkeypatch.setattr(image_setup, "_OTHER_ARCH", other)
        monkeypatch.setattr(image_setup, "has_gpu", lambda gpu=gpu: gpu)
        got = image_setup.builds(rel)
        assert sorted(got) == names and image_setup.default_build(got) == default, system
    assert image_setup.runner_name("master-1266-da36a8e", "vulkan") == "stable-diffusion.cpp-b1266-vulkan"


def test_a_software_gpu_is_none(monkeypatch, tmp_path):
    monkeypatch.setattr(image_setup, "PLATFORM", "linux")
    monkeypatch.setattr(image_setup.ctypes.util, "find_library", lambda n: "libvulkan.so.1")
    monkeypatch.setattr(image_setup, "DRM", tmp_path)
    (tmp_path / "renderD128" / "device").mkdir(parents=True)           # WSL's: no PCI device behind it
    assert not image_setup.has_gpu()
    (tmp_path / "renderD128" / "device" / "vendor").write_text("0x10de")
    assert image_setup.has_gpu()


def test_recognizing_checkpoints(space):
    space.models["me/art"] = {
        "art-xl.safetensors": SDXL, "art-xl-lightning.safetensors": SDXL, "art15.safetensors": checkpoint("cond_stage_model.transformer.x"),
        "art2.safetensors": checkpoint("cond_stage_model.model.x"), "lora.safetensors": checkpoint("lora_unet_x"), "art.ckpt": b"PK"}

    def plan(file, like=None):
        return image_setup.plan(f"me/art/{file}", like, None)
    xl, fast, old, two = (plan(f"{f}.safetensors") for f in ("art-xl", "art-xl-lightning", "art15", "art2"))
    assert xl.settings["width"] == 1024 and xl.settings["steps"] == 20 and set(xl.extra) == {"vae", "tae"}
    assert fast.settings["steps"] == 4 and "scheduler" not in fast.settings and old.settings["width"] == two.settings["width"] == 512
    assert plan("art.ckpt", "sd1.5").settings["cfg_scale"] == 7.0 and image_setup.plan("sdxl", None, None).id == "sdxl-1.0"
    for file, says in (("lora.safetensors", "not a Stable Diffusion"), ("art.ckpt", "--like")):
        with pytest.raises(ValueError, match=says):
            plan(file)
    for model, says in (("me/art", "Pick one"), ("dall-e", "known: sd-turbo, sdxl-1.0"), ("./gone.safetensors", "does not exist")):
        with pytest.raises(ValueError, match=says):
            image_setup.plan(model, None, None)


@posix_only
def test_images_install(space, monkeypatch):
    script = f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_sd_cli.py"}" "$@"\n'.encode()

    def release(number, tampered=False):
        assets = []
        for build in ("x86_64", "x86_64-vulkan"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("sd-cli", script)
            digest = "0" * 64 if tampered else hashlib.sha256(buf.getvalue()).hexdigest()
            assets.append({"name": f"sd-master-abc-bin-Linux-Ubuntu-24.04-{build}.zip", "digest": "sha256:" + digest,
                           "browser_download_url": f"https://example/{build}", "_data": buf.getvalue()})
        return {"tag_name": f"master-{number}-abc", "assets": assets}
    newest = [release(1)]
    fetched = []

    def serve(r):
        fetched.append(r.url.path)
        return httpx.Response(200, content=next(a["_data"] for a in newest[0]["assets"] if a["name"].endswith(f"{r.url.path[1:]}.zip")))
    real = httpx.Client
    monkeypatch.setattr(image_setup, "_gh", lambda path, client: newest)
    monkeypatch.setattr(image_setup, "PLATFORM", "linux")
    monkeypatch.setattr(image_setup, "_OTHER_ARCH", "arm64|s390x")
    monkeypatch.setattr(image_setup, "has_gpu", lambda: True)
    monkeypatch.setattr("hotseat.cli.httpx.Client", lambda **kw: real(transport=httpx.MockTransport(serve)))
    monkeypatch.setattr("hotseat.cli._running", lambda cfg: None)
    blank = [True]                                                   # what the next test pictures look like
    monkeypatch.setattr(image_setup, "is_blank", lambda data: blank.pop(0) if blank else False)
    space.models.update({"stabilityai/sd-turbo": {"sd_turbo.safetensors": b"x"}, "madebyollin/taesd": {"diffusion_pytorch_model.safetensors": b"x"},
                         "madebyollin/taesdxl": {"diffusion_pytorch_model.safetensors": b"x"},
                         "madebyollin/sdxl-vae-fp16-fix": {"sdxl_vae.safetensors": b"x"}, "me/art": {"art-xl.safetensors": SDXL}})
    yaml_file = space.path / "config" / "images.yaml"

    assert "hotseat images install" in space.run("images").output
    r = space.run("images", "install")                               # blank on the GPU: the CPU build takes over
    assert r.exit_code == 0, r.output
    assert "made a blank picture" in r.output and "getting the CPU build" in r.output and "test picture: works" in r.output
    s = load_images(yaml_file)
    assert s.runner_for(s.models["sd-turbo"])[0] == "stable-diffusion.cpp-b1-cpu" and not s.missing_files(s.models["sd-turbo"])
    text = yaml_file.read_text()
    assert text.startswith("# Image models") and "../models/stabilityai__sd-turbo/sd_turbo.safetensors" in text
    assert "license" in r.output and not list((space.path / "temp").glob("image*")) and not list((space.path / "images").glob("*.png"))

    yaml_file.write_text(text.replace("steps: 4", "steps: 2   # enough for me"))
    n = len(fetched)
    r = space.run("images", "install", "me/art/art-xl.safetensors")  # another model: the program here is used
    s = load_images(yaml_file)
    assert r.exit_code == 0 and len(fetched) == n and s.models["art-xl"].vae and s.models["art-xl"].width == 1024, r.output
    newest[0] = release(2)
    r = space.run("images", "install", "--tag", "latest")            # a newer program: first choice, own settings kept
    s = load_images(yaml_file)
    assert r.exit_code == 0 and s.models["sd-turbo"].runner[0] == "stable-diffusion.cpp-b2-vulkan" and s.models["sd-turbo"].steps == 2
    assert "# enough for me" in yaml_file.read_text()
    assert "ready  on stable-diffusion.cpp-b2-vulkan" in space.run("images").output

    r = space.run("images", "install", "--build", "cuda12")
    assert r.exit_code == 1 and "builds: cpu, vulkan" in r.output
    newest[0] = release(3, tampered=True)
    r = space.run("images", "install", "--tag", "latest")
    assert r.exit_code == 1 and "SHA-256" in r.output and not (space.path / "runners" / "stable-diffusion.cpp-b3-vulkan").exists()
    # `-c` before the subcommand counts too
    conf = str(space.path / "config" / "hotseat.yaml")
    assert CliRunner().invoke(app, ["images", "-c", conf, "install", "--no-test"]).exit_code == 0

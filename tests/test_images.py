"""Image models (images.yaml): requests, sd-cli command lines, the endpoint and the main slot."""

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from hotseat.api.app import create_app
from hotseat.config import PLATFORM
from hotseat.images import ImageRequest, command, load_images
from hotseat.manager import ModelManager

from conftest import make_config, make_registry

ROOT = Path(__file__).resolve().parents[1]
FAKE_SD = Path(__file__).parent / "fake_sd_cli.py"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the fake sd-cli is a shell script")


def write_images_yaml(tmp_path: Path, runner_paths: dict) -> Path:
    data = {
        "runners": {name: {"path": {PLATFORM: p}, **({"args": ["-t", 24]} if name == "cpu" else {})}
                    for name, p in runner_paths.items()},
        "models": {
            "turbo": {"model": "m/turbo.safetensors", "tae": "m/taesd.safetensors", "runner": list(runner_paths),
                      "width": 512, "height": 512, "steps": 1, "cfg_scale": 1.0, "sampler": "euler_a"},
            "xl": {"model": "m/xl.safetensors", "vae": "m/missing-vae.safetensors", "runner": list(runner_paths),
                   "width": 1024, "height": 1024, "steps": 20, "args": ["--vae-tiling"]},
        },
    }
    (tmp_path / "m").mkdir(exist_ok=True)
    for f in ("turbo", "taesd", "xl"):
        (tmp_path / "m" / f"{f}.safetensors").write_bytes(b"x")
    p = tmp_path / "images.yaml"
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


def fake_runner(tmp_path: Path) -> Path:
    p = tmp_path / "bin" / "sd-cli"
    p.parent.mkdir(exist_ok=True)
    p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_SD}" "$@"\n')
    p.chmod(0o755)
    return p


def test_the_example_images_yaml_reads():
    s = load_images(ROOT / "examples" / "m4000-workstation" / "images.yaml")
    assert {"sd-turbo", "sdxl-1.0"} <= set(s.models)
    for m in s.models.values():
        assert m.runner and all(r in s.runners for r in m.runner), m.id
    assert 1 <= s.models["sd-turbo"].steps <= 4 and s.models["sdxl-1.0"].vae   # a turbo model: few steps


def test_a_missing_images_yaml_means_no_image_models(tmp_path):
    assert load_images(tmp_path / "nope.yaml").models == {}


def test_openai_requests():
    r = ImageRequest.from_openai({"prompt": " a fox ", "size": "768x512", "n": 2, "steps": "4", "seed": 7})
    assert (r.prompt, r.width, r.height, r.n, r.steps, r.seed) == ("a fox", 768, 512, 2, 4, 7)
    assert ImageRequest.from_openai({"prompt": "x", "seed": -1}).seed is None
    for bad in ({}, {"prompt": " "}, {"prompt": "x", "size": "big"}, {"prompt": "x", "size": "500x512"},
                {"prompt": "x", "n": 20}, {"prompt": "x", "steps": 0}, {"prompt": "x", "steps": "many"}):
        with pytest.raises(ValueError):
            ImageRequest.from_openai(bad)


def test_command_line(tmp_path):
    (tmp_path / "cpu-sd").write_text("")
    s = load_images(write_images_yaml(tmp_path, {"gpu": "missing/sd-cli", "cpu": "cpu-sd"}))
    req = ImageRequest(prompt="a fox", negative_prompt="blurry", seed=5, fast=True, steps=4, cfg_scale=4.0)
    name, cmd, env = command(s, s.models["turbo"], req, tmp_path / "o.png")
    assert name == "cpu"                       # the GPU runner isn't here
    m = tmp_path / "m"
    assert cmd == [str(tmp_path / "cpu-sd"), "-t", "24", "-m", str(m / "turbo.safetensors"),
                   "--tae", str(m / "taesd.safetensors"), "-W", "512", "-H", "512", "--steps", "4",
                   "--cfg-scale", "4.0", "--sampling-method", "euler_a", "-p", "a fox", "-n", "blurry",
                   "--seed", "5", "-o", str(tmp_path / "o.png")]
    _, cmd, _ = command(s, s.models["turbo"], ImageRequest(prompt="x", n=3), tmp_path / "o%d.png")
    assert "--tae" not in cmd and cmd[cmd.index("-b") + 1] == "3"
    assert int(cmd[cmd.index("--seed") + 1]) >= 0     # a random seed, recorded
    with pytest.raises(FileNotFoundError, match="missing-vae"):
        command(s, s.models["xl"], ImageRequest(prompt="x"), tmp_path / "o.png")
    with pytest.raises(FileNotFoundError, match="gpu"):
        command(s, s.models["turbo"], ImageRequest(prompt="x", runner="gpu"), tmp_path / "o.png")


def test_negative_prompts_only_with_guidance(tmp_path):
    from hotseat.images import negative_for
    s = load_images(write_images_yaml(tmp_path, {"cpu": "cpu-sd"}))
    turbo, xl = s.models["turbo"], s.models["xl"]          # guidance 1.0, and the default 7.0
    assert not turbo.uses_negative() and xl.uses_negative() and turbo.uses_negative(2.0)
    assert negative_for(turbo, ImageRequest(prompt="x", negative_prompt="blurry")) == ""
    assert negative_for(turbo, ImageRequest(prompt="x", negative_prompt="blurry", cfg_scale=3)) == "blurry"
    xl.negative_prompt = "text, watermark"
    assert negative_for(xl, ImageRequest(prompt="x")) == "text, watermark"            # the model's default
    assert negative_for(xl, ImageRequest(prompt="x", negative_prompt="blurry")) == "blurry"
    assert negative_for(xl, ImageRequest(prompt="x", negative_prompt="")) == ""       # none, on purpose
    assert ImageRequest.from_openai({"prompt": "x"}).negative_prompt is None
    assert ImageRequest.from_openai({"prompt": "x", "negative_prompt": " a "}).negative_prompt == "a"
    with pytest.raises(ValueError):
        ImageRequest.from_openai({"prompt": "x", "negative_prompt": 3})


def test_prompt_template(tmp_path):
    (tmp_path / "cpu-sd").write_text("")
    s = load_images(write_images_yaml(tmp_path, {"cpu": "cpu-sd"}))
    m = s.models["turbo"]
    assert m.full_prompt("a fox") == "a fox"
    m.prompt_template = " watercolour, soft light "
    assert m.full_prompt("a fox") == m.full_prompt("a fox, ") == "a fox, watercolour, soft light"
    m.prompt_template = "photo of {prompt}, {35 mm}"
    assert m.full_prompt("a {red} fox") == "photo of a {red} fox, {35 mm}"         # other braces are just text
    _, cmd, _ = command(s, m, ImageRequest(prompt="a fox"), tmp_path / "o.png")
    assert cmd[cmd.index("-p") + 1] == "photo of a fox, {35 mm}"


@posix_only
def test_the_full_prompt_is_reported(tmp_path):
    path = write_images_yaml(tmp_path, {"fake": str(fake_runner(tmp_path))})
    client, _ = app_client(tmp_path, path)
    with client:
        def make():
            d = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "a fox"}).json()["data"][0]
            args = json.loads(base64.b64decode(d["b64_json"])[4:])
            return args[args.index("-p") + 1], d.get("revised_prompt")
        assert make() == ("a fox", None)
        data = yaml.safe_load(path.read_text())
        data["models"]["turbo"]["prompt_template"] = "watercolour"
        path.write_text(yaml.safe_dump(data))                       # read for every picture
        assert make() == ("a fox, watercolour", "a fox, watercolour")
        models = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert models["turbo"]["prompt_template"] == "watercolour"


def app_client(tmp_path, images_yaml):
    cfg = make_config(tmp_path, images=images_yaml, images_dir=tmp_path / "pictures")
    return TestClient(create_app(cfg, make_registry(tmp_path))), cfg


@posix_only
def test_endpoint_makes_and_saves_pictures(tmp_path):
    client, cfg = app_client(tmp_path, write_images_yaml(tmp_path, {"fake": str(fake_runner(tmp_path))}))
    with client:
        models = {m["id"]: m for m in client.get("/v1/models").json()["data"]}
        assert models["turbo"]["role"] == "image" and models["turbo"]["size"] == "512x512"
        assert models["turbo"]["negative_prompt"] is False and models["xl"]["negative_prompt"] is True

        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "a fox", "n": 2,
                                                         "size": "256x256", "seed": 9})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["model"] == "turbo" and body["runner"] == "fake" and body["seed"] == 9
        assert len(body["data"]) == 2
        args = json.loads(base64.b64decode(body["data"][0]["b64_json"])[4:])
        assert args[args.index("-W") + 1] == "256" and args[args.index("-p") + 1] == "a fox"
        saved = sorted((tmp_path / "pictures").iterdir())
        assert [p.name for p in saved] == [Path(d["path"]).name for d in body["data"]]
        assert saved[0].name.startswith("turbo-") and saved[0].name.endswith("-1.png")
        assert not list((tmp_path / "temp").glob("image-*"))       # the work folder is gone

        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "a cat", "response_format": "url"})
        assert r.json()["data"][0]["url"].startswith("file://")
        assert r.json()["negative_prompt"] is None and r.json()["notes"] == []

        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "a cat", "negative_prompt": "dogs"})
        args = json.loads(base64.b64decode(r.json()["data"][0]["b64_json"])[4:])
        assert "-n" not in args and "needs guidance above 1" in r.json()["notes"][0]
        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "a cat", "negative_prompt": "dogs",
                                                         "cfg_scale": 2.5})
        args = json.loads(base64.b64decode(r.json()["data"][0]["b64_json"])[4:])
        assert args[args.index("-n") + 1] == "dogs" and r.json()["negative_prompt"] == "dogs" and not r.json()["notes"]

        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "fail"})
        assert r.status_code == 502 and "could not allocate" in r.json()["error"]["message"]
        assert "[E] could not allocate" in (tmp_path / "logs" / "images.log").read_text()

        r = client.post("/v1/images/generations", json={"model": "xl", "prompt": "x"})
        assert r.status_code == 503 and "missing-vae" in r.json()["error"]["message"]
        r = client.post("/v1/images/generations", json={"model": "nope", "prompt": "x"})
        assert r.status_code == 400 and "turbo" in r.json()["error"]["message"]
        r = client.post("/v1/images/generations", json={"model": "turbo", "prompt": "x", "size": "9x9"})
        assert r.status_code == 400


def test_no_image_models(tmp_path):
    client, _ = app_client(tmp_path, tmp_path / "none.yaml")
    with client:
        assert not [m for m in client.get("/v1/models").json()["data"] if m.get("role") == "image"]
        r = client.post("/v1/images/generations", json={"prompt": "x"})
        assert r.status_code == 400 and "no image models" in r.json()["error"]["message"]


async def test_exclusive_unloads_the_main_model_and_holds_the_slot(tmp_path):
    mgr = ModelManager(make_config(tmp_path), make_registry(tmp_path))
    try:
        lease = await mgr.acquire("general")
        order = []

        async def picture():
            async with mgr.exclusive("image:turbo"):
                order.append(("picture", mgr.main_id, mgr.status()["busy"]))
                await asyncio.sleep(0.3)
                order.append("picture done")

        async def chat():
            async with mgr.use("general"):
                order.append(("chat", mgr.main_id))

        p = asyncio.create_task(picture())
        await asyncio.sleep(0.2)
        c = asyncio.create_task(chat())                 # arrives while the picture waits: queues behind it
        await asyncio.sleep(0.2)
        assert order == [] and mgr.main_id == "general"     # the picture waits for the running request
        await mgr.release(lease)
        await asyncio.wait_for(asyncio.gather(p, c), 60)
        assert order == [("picture", None, "image:turbo"), "picture done", ("chat", "general")]
        assert mgr.status()["busy"] is None and mgr.loads == 2
    finally:
        await mgr.shutdown()


@posix_only
async def test_a_cancelled_picture_stops_sd_cli(tmp_path):
    from hotseat.images import generate
    s = load_images(write_images_yaml(tmp_path, {"fake": str(fake_runner(tmp_path))}))
    task = asyncio.create_task(generate(s, "turbo", ImageRequest(prompt="slow"), out_dir=tmp_path / "out",
                                        work_dir=tmp_path / "work", log_file=tmp_path / "images.log"))
    await asyncio.sleep(1.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert not (tmp_path / "out").exists() and not list((tmp_path / "work").iterdir())


@posix_only
def test_cli_runs_directly_without_a_hotseat(tmp_path):
    from typer.testing import CliRunner

    from hotseat.cli import app
    images = write_images_yaml(tmp_path, {"fake": str(fake_runner(tmp_path))})
    cfg_file = tmp_path / "hotseat.yaml"
    cfg_file.write_text(yaml.safe_dump({
        "images": str(images), "images_dir": str(tmp_path / "pictures"), "models_dir": str(tmp_path / "models"),
        "log_dir": str(tmp_path / "logs"), "temp_dir": str(tmp_path / "temp"), "port": 9,   # nothing listens
        "runners_dir": str(tmp_path / "runners"), "build_dir": str(tmp_path / "build"),
        "cache_dir": str(tmp_path / "cache"), "kv_cache_dir": str(tmp_path / "kv")}), encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models: []\n", encoding="utf-8")
    run = CliRunner().invoke(app, ["images", "-c", str(cfg_file)])
    assert run.exit_code == 0 and "turbo" in run.output and "ready" in run.output
    assert "missing missing-vae.safetensors" in run.output
    out = tmp_path / "copy.png"
    run = CliRunner().invoke(app, ["image", "turbo", "a fox", "--seed", "3", "-o", str(out), "-c", str(cfg_file)])
    assert run.exit_code == 0, run.output
    assert "running sd-cli directly" in run.output and "seed 3" in run.output
    assert out.read_bytes().startswith(b"\x89PNG") and len(list((tmp_path / "pictures").iterdir())) == 1
    run = CliRunner().invoke(app, ["image", "turbo", "a fox", "--guidance", "2.5", "--negative", "trees",
                                   "-o", str(out), "-c", str(cfg_file)])
    args = json.loads(out.read_bytes()[4:])
    assert args[args.index("--cfg-scale") + 1] == "2.5" and args[args.index("-n") + 1] == "trees"
    run = CliRunner().invoke(app, ["image", "turbo", "a fox", "--negative", "trees", "-c", str(cfg_file)])
    assert "note: negative prompt not used" in run.output          # guidance 1
    run = CliRunner().invoke(app, ["image", "turbo", "fail", "-c", str(cfg_file)])
    assert run.exit_code == 1


@posix_only
def test_stopping_a_picture_in_the_client_stops_sd_cli(tmp_path, caplog):
    """PictureJob.cancel asks Hotseat to cancel by id; it kills sd-cli and the request ends."""
    import logging
    import socket
    import threading
    import time

    import uvicorn

    from hotseat.client.agent import Finished
    from hotseat.client.pictures import PictureJob
    images = write_images_yaml(tmp_path, {"fake": str(fake_runner(tmp_path))})
    cfg = make_config(tmp_path, images=images, images_dir=tmp_path / "pictures")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(cfg, make_registry(tmp_path)), port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    try:
        while not server.started:
            time.sleep(0.05)
        events = []
        job = PictureJob(f"http://127.0.0.1:{port}", "turbo", "slow")
        worker = threading.Thread(target=job.run, args=(events.append,))
        with caplog.at_level(logging.INFO, logger="hotseat.api"):
            worker.start()
            time.sleep(2)
            t0 = time.monotonic()
            job.cancel()
            worker.join(10)
            assert not worker.is_alive() and events == [Finished(cancelled=True)]
            end = time.monotonic() + 10
            while "image request for turbo cancelled" not in caplog.text and time.monotonic() < end:
                time.sleep(0.1)
        assert "image request for turbo cancelled" in caplog.text and time.monotonic() - t0 < 10
        assert "1/1 images saved" not in (tmp_path / "logs" / "images.log").read_text()
    finally:
        server.should_exit = True

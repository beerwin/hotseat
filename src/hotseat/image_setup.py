"""`hotseat images install`: get stable-diffusion.cpp and an image model, and list them in images.yaml."""

from __future__ import annotations

import ctypes.util
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import hub
from .client.image_settings import ImageDoc
from .config import PLATFORM, HotseatConfig
from .images import ImageRequest, Result, generate, load_images
from .runner_tools import _OTHER_ARCH, _download, _extract, _gh, config_path

REPO = "leejet/stable-diffusion.cpp"
DRM = Path("/sys/class/drm")
CLI = "sd-cli" + (".exe" if PLATFORM == "windows" else "")

TAESD = ("madebyollin/taesd", "diffusion_pytorch_model.safetensors")
TAESDXL = ("madebyollin/taesdxl", "diffusion_pytorch_model.safetensors")
# The original SDXL VAE overflows in fp16 (black or noisy pictures); this one is fixed for it.
SDXL_VAE = ("madebyollin/sdxl-vae-fp16-fix", "sdxl_vae.safetensors")

# What to run each kind of checkpoint with: common settings, a starting point for fine-tunes.
KINDS = {
    "sd1.5": ({"width": 512, "height": 512, "steps": 20, "cfg_scale": 7.0, "sampler": "euler_a"}, {"tae": TAESD}),
    "sd2": ({"width": 512, "height": 512, "steps": 20, "cfg_scale": 7.0, "sampler": "euler_a"}, {"tae": TAESD}),
    "sdxl": ({"width": 1024, "height": 1024, "steps": 20, "cfg_scale": 6.0, "sampler": "dpm++2m", "scheduler": "karras",
              "args": ["--vae-tiling"]}, {"vae": SDXL_VAE, "tae": TAESDXL}),
}
FEW_STEPS = {"steps": 4, "cfg_scale": 1.5, "sampler": "euler_a", "scheduler": None}     # turbo models
_FEW = re.compile(r"turbo|lightning|hyper|lcm|dmd", re.I)


@dataclass
class Plan:
    """An image model to install: its files on Hugging Face (or here) and its settings."""
    id: str
    model: tuple[str, str] | Path
    settings: dict = field(default_factory=dict)
    extra: dict[str, tuple[str, str]] = field(default_factory=dict)      # vae / tae
    notes: list[str] = field(default_factory=list)


PRESETS = {
    "sd-turbo": Plan("sd-turbo", ("stabilityai/sd-turbo", "sd_turbo.safetensors"),
                     {**KINDS["sd2"][0], **FEW_STEPS, "description": "SD-Turbo (Stability AI): 512x512 in 1-4 steps."},
                     {"tae": TAESD}, ["license: free for personal use; commercial use needs Stability AI's license"]),
    "sdxl-1.0": Plan("sdxl-1.0", ("stabilityai/stable-diffusion-xl-base-1.0", "sd_xl_base_1.0.safetensors"),
                     {**KINDS["sdxl"][0], "description": "SDXL 1.0 base (Stability AI): 1024x1024, slower and more detailed."},
                     KINDS["sdxl"][1], ["license: CreativeML Open RAIL++-M (it lists uses that are not allowed)"]),
}
ALIASES = {"sdxl": "sdxl-1.0", "turbo": "sd-turbo"}


# ---- the program ---------------------------------------------------------------------------------


def builds(release: dict) -> dict[str, dict]:
    """The release's builds for this system: {cpu, vulkan, cuda12, rocm-10.1.0, metal: asset}."""
    word = {"windows": r"win-(.+?)-x64", "linux": r"Linux-.+?-x86_64(?:-(.+))?", "macos": r"Darwin-.+?-(arm64|x86_64)"}[PLATFORM]
    if PLATFORM != "macos" and "x64" in _OTHER_ARCH:       # an ARM machine: only Intel/AMD builds are published
        return {}
    out = {}
    for a in release.get("assets", []):
        m = re.fullmatch(rf"sd-.+?-bin-{word}\.zip", a["name"])
        if m and PLATFORM == "macos":
            if not re.fullmatch(_OTHER_ARCH, m[1]):
                out["metal"] = a
        elif m:
            out[m[1] or "cpu"] = a
    return out


def has_gpu() -> bool:
    """Whether a Vulkan build is worth a try: a Vulkan driver, and on Linux a real GPU behind it, a PCI device (not
    the software one of WSL and many virtual machines, which is slower than the CPU build)."""
    if PLATFORM == "windows":
        return ctypes.util.find_library("vulkan-1") is not None
    return ctypes.util.find_library("vulkan") is not None and any(DRM.glob("renderD*/device/vendor"))


def default_build(names) -> str:
    for n in ("metal", "vulkan" if has_gpu() else "cpu", "cpu"):
        if n in names:
            return n
    return ""


def runner_name(tag: str, build: str) -> str:
    """stable-diffusion.cpp-b1248-vulkan for master-1248-c48ce01."""
    m = re.match(r"master-(\d+)-", tag)
    return f"stable-diffusion.cpp-{'b' + m[1] if m else tag}-{build}"


def _cli_in(folder: Path) -> Path | None:
    hits = sorted((p for p in folder.rglob(CLI) if p.is_file()), key=lambda p: len(p.parts)) if folder.is_dir() else []
    return hits[0] if hits else None


def installed_runner(cfg: HotseatConfig) -> str | None:
    """The first image runner of images.yaml that is present here."""
    s = load_images(cfg.images_path)
    return next((n for n, r in s.runners.items() if r.path and s.resolve(r.path).is_file()), None)


def get_program(cfg: HotseatConfig, tag: str, build: str | None, echo, client: httpx.Client) -> tuple[str, Path, str]:
    """(runner name, sd-cli, build) from an official release (SHA-256 checked), kept in runners_dir."""
    if tag == "latest":
        rel = next((r for r in _gh(f"repos/{REPO}/releases?per_page=15", client) if builds(r)), None)
    else:
        rel = _gh(f"repos/{REPO}/releases/tags/{tag}", client)
    have = builds(rel) if rel else {}
    if not have:
        raise FileNotFoundError(f"{REPO} has no {'' if tag == 'latest' else tag + ' '}build for this system; build it "
                                "from its source and give its sd-cli with --program")
    build = build or default_build(have)
    if build not in have:
        raise ValueError(f"stable-diffusion.cpp {rel['tag_name']} has no build {build!r} for {PLATFORM}; builds: "
                         f"{', '.join(sorted(have))}")
    name = runner_name(rel["tag_name"], build)
    folder = cfg.runners_path / name
    exe = _cli_in(folder)
    if exe:
        echo(f"stable-diffusion.cpp: {name} is already here")
        return name, exe, build
    if folder.exists():
        raise FileExistsError(f"{folder} exists but has no {CLI}; delete it and try again")
    wanted = [have[build]]
    if "cuda" in build:         # the CUDA runtime libraries the build needs
        wanted += [a for a in rel["assets"] if re.fullmatch(rf"cudart-sd-bin-win-cu{build[4:]}-x64\.zip", a["name"])]
    dl = cfg.temp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    echo(f"stable-diffusion.cpp {rel['tag_name']} ({REPO}), build {build} -> {folder}")
    try:
        for a in wanted:
            _download(a, dl / a["name"], client, echo)
        folder.mkdir(parents=True)
        _extract(dl / wanted[0]["name"], folder)
        exe = _cli_in(folder)
        if exe is None:
            raise RuntimeError(f"{wanted[0]['name']} has no {CLI}")
        for a in wanted[1:]:
            _extract(dl / a["name"], exe.parent)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        for a in wanted:
            (dl / a["name"]).unlink(missing_ok=True)
    if PLATFORM != "windows":
        exe.chmod(0o755)
    return name, exe, build


# ---- the model -----------------------------------------------------------------------------------


def kind_of(names: set[str]) -> str | None:
    """What a checkpoint is, by its tensors: sd1.5, sd2 or sdxl; None for anything else."""
    if any(n.startswith("conditioner.embedders.1.") for n in names):
        return "sdxl"
    if any(n.startswith(("cond_stage_model.transformer.", "cond_stage_model.text_model.")) for n in names):
        return "sd1.5"
    if any(n.startswith(("cond_stage_model.model.", "conditioner.embedders.0.model.")) for n in names):
        return "sd2"
    return None


def plan(model: str, like: str | None, client: httpx.Client) -> Plan:
    """What to install for a preset's name, a checkpoint on this computer, or one on Hugging Face. Reads only the
    start of the file, so a model that can't run is refused before it is downloaded."""
    model = ALIASES.get(model, model)
    if model in PRESETS:
        return PRESETS[model]
    local = Path(model).expanduser()
    if local.is_file():
        source, file, read = local.resolve(), local.name, hub.read_local(local)
        about = local.stem
    elif hub.is_local(model):
        raise ValueError(f"{model} does not exist")
    else:
        at = hub.parse_address(model)
        if at is None:
            raise ValueError(f"unknown image model {model!r}; known: {', '.join(PRESETS)}. Or give a file, or a "
                             "checkpoint on Hugging Face (its address, or owner/repo/file)")
        file = at.file
        if not file:
            have = [f for f in hub.files(at.repo) if "/" not in f and f.endswith((".safetensors", ".ckpt", ".gguf"))]
            if len(have) != 1:
                raise ValueError(f"{at.repo} has {'these files: ' + ', '.join(have) + f'. Pick one: {at.repo}/<file>' if have else 'no single-file checkpoint, which stable-diffusion.cpp needs'}")
            file = have[0]
        source, read = (at.repo, file), hub.read_remote(at.repo, file, client)
        about = f"{at.repo} {file}"
    kind = like
    if file.endswith(".safetensors"):
        found = kind_of(hub.safetensors_names(read))
        if found is None and like is None:
            raise ValueError(f"{file} is not a Stable Diffusion 1.x, 2.x or SDXL checkpoint (it may be one part of a model, "
                             "a LoRA, or another kind); if it is one, say which with --like sd1.5, sd2 or sdxl")
        kind = like or found
    elif kind is None:
        raise ValueError(f"say what {file} is with --like sd1.5, sd2 or sdxl (only .safetensors files can be recognized)")
    base, extra = KINDS[kind]
    settings = {**base, **(FEW_STEPS if _FEW.search(about) else {}), "description": f"{Path(file).stem} ({kind})"}
    settings = {k: v for k, v in settings.items() if v is not None}
    return Plan(re.sub(r"[^a-z0-9._+-]+", "-", Path(file).stem.lower()).strip("-._+") or "image-model", source, settings, extra,
                [f"looks like {kind}: {settings['steps']} steps, guidance {settings['cfg_scale']}; the model's page may "
                 "recommend other values (Options › Models › Image models)"])


def get_files(cfg: HotseatConfig, p: Plan, echo) -> dict[str, Path]:
    """{model, vae, tae: file}, downloading what isn't here."""
    out = {}
    for key, source in {"model": p.model, **p.extra}.items():
        if isinstance(source, Path):
            echo(f"{key}: {source}")
            out[key] = source
            continue
        repo, file = source
        folder = cfg.models_path / repo.replace("/", "__")
        if (folder / file).is_file():
            echo(f"{key}: {file} is already here ({folder.name})")
        else:
            echo(f"{key}: {repo}/{file} -> {folder / file}")
            hub.download(repo, file, folder)
        out[key] = folder / file
    return out


# ---- images.yaml ---------------------------------------------------------------------------------

HEADER = """\
# Image models, run by Hotseat with stable-diffusion.cpp's sd-cli (POST /v1/images/generations, `hotseat image`,
# or pick the model in the desktop client). Read for every picture. Relative paths are resolved against this folder.
# `hotseat images install` adds to it, and Options › Models › Image models edits it.
#
# runners: stable-diffusion.cpp builds. models: `runner` is a list tried in order (the first one present on this
#   system is used); `vae` replaces the model's own decoder, and `tae` is a tiny one for fast pictures.

"""


def _save(doc: ImageDoc, runners: dict, models: list[dict]) -> None:
    new = not doc.path.is_file()
    doc.save(runners, models)
    if new:
        doc.path.write_text(HEADER + doc.path.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")


def yaml_path(file: Path, yaml_file: Path) -> str:
    """Relative inside the workspace (which can then be moved), else the whole path."""
    if file.resolve().is_relative_to(yaml_file.parent.parent.resolve()):
        return Path(os.path.relpath(file.resolve(), yaml_file.parent.resolve())).as_posix()
    return file.resolve().as_posix()


def put_runner(path: Path, name: str, exe: Path, description: str, model_id: str | None = None) -> None:
    """List a program in images.yaml, and make it the first choice of `model_id`."""
    doc = ImageDoc.load(path)
    runners, models = doc.runners(), doc.models()
    runners[name] = {**runners.get(name, {"description": description}), "path": config_path(exe)}
    for m in models:
        if m["id"] == model_id:
            m["runner"] = [name] + [r for r in m["runner"] if r != name]
    _save(doc, runners, models)


def put_model(path: Path, p: Plan, files: dict[str, Path], runner: str) -> str:
    """List a model in images.yaml. One that is there already keeps its settings. Returns its id."""
    doc = ImageDoc.load(path)
    runners, models = doc.runners(), doc.models()
    s = load_images(path)
    same = next((k for k, m in s.models.items() if s.resolve(m.model) == files["model"].resolve()), None)
    old = next((m for m in models if m["id"] == same), None)
    if old is None:
        taken, model_id, n = {m["id"] for m in models}, p.id, 2
        while model_id in taken:
            model_id, n = f"{p.id}-{n}", n + 1
        old = {"id": model_id, **p.settings, **{k: yaml_path(f, path) for k, f in files.items()}, "runner": []}
        models.append(old)
    if runner not in old["runner"]:
        old["runner"] = [runner, *old["runner"]]
    _save(doc, runners, models)
    return old["id"]


# ---- trying it -----------------------------------------------------------------------------------


async def try_model(cfg: HotseatConfig, model_id: str) -> Result:
    """Make a small picture, and throw it away."""
    out = cfg.temp_path / f"image-test-{os.getpid()}"
    try:
        s = load_images(cfg.images_path)
        r = await generate(s, model_id, test_request(s.get(model_id).steps), out_dir=out, work_dir=cfg.temp_path,
                           log_file=cfg.log_path / "images.log")
        return r
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_request(steps: int) -> ImageRequest:
    return ImageRequest(prompt="a red fox in fresh snow", width=512, height=512, steps=min(steps, 4), seed=1)


def is_blank(png: bytes) -> bool:
    """A 512x512 picture of one colour packs to almost nothing: what a model gives when its numbers overflow."""
    return len(png) < 8000

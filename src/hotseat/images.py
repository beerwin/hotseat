"""Image models: pictures from a prompt with stable-diffusion.cpp's sd-cli (config/images.yaml).

Each picture is one sd-cli run: the model loads in a second or two (from the disk cache), so nothing
stays in memory between pictures. While it runs it has the machine to itself: Hotseat unloads its
main model first (ModelManager.exclusive), as it would to load another model."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import PLATFORM, for_platform

log = logging.getLogger(__name__)

MAX_SIDE = 2048
MAX_STEPS = 150
MAX_PICTURES = 8


def _str_list(v) -> list[str]:
    v = for_platform(v)
    if v in (None, ""):
        return []
    return [str(x) for x in v] if isinstance(v, list) else [str(v)]


class ImageRunner(BaseModel):
    """A stable-diffusion.cpp build: its sd-cli program."""
    model_config = ConfigDict(extra="forbid")

    path: str | None = None            # may differ per system; not set: not available here
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    description: str = ""

    @field_validator("path", mode="before")
    @classmethod
    def _path(cls, v):
        v = for_platform(v)
        return str(v) if v not in (None, "") else None

    @field_validator("args", mode="before")
    @classmethod
    def _args(cls, v):
        return _str_list(v)

    @field_validator("env", mode="before")
    @classmethod
    def _env(cls, v):
        return {str(k): str(x) for k, x in (for_platform(v) or {}).items()}


class ImageModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = ""
    description: str = ""
    model: str                         # the checkpoint (sd-cli -m)
    vae: str | None = None             # a separate VAE (--vae)
    tae: str | None = None             # a tiny decoder (--tae), used for fast pictures
    runner: list[str] = Field(default_factory=list)   # tried in order: the first present here is used
    width: int = 512
    height: int = 512
    steps: int = 20
    cfg_scale: float = 7.0
    sampler: str | None = None         # --sampling-method
    scheduler: str | None = None
    args: list[str] = Field(default_factory=list)     # any other sd-cli flags
    # What pictures should not show, unless a request gives its own (sd-cli -n). Used only with guidance
    # (cfg_scale) above 1: at 1 sd-cli skips the unconditional pass the negative prompt steers.
    negative_prompt: str = ""
    # Text added to every prompt, such as a style: after it, or around it where {prompt} stands. (Image
    # models take no system prompt: their text encoders match descriptions, they don't follow instructions.)
    prompt_template: str = ""

    def full_prompt(self, prompt: str) -> str:
        """What sd-cli gets for a request's prompt."""
        template = self.prompt_template.strip()
        if "{prompt}" in template:
            return template.replace("{prompt}", prompt)
        return f"{prompt.rstrip().rstrip(',')}, {template}" if template else prompt

    def uses_negative(self, cfg_scale: float | None = None) -> bool:
        """Whether a negative prompt has any effect at this guidance (default: the model's)."""
        return (self.cfg_scale if cfg_scale is None else cfg_scale) > 1

    @field_validator("model", "vae", "tae", mode="before")
    @classmethod
    def _file(cls, v):
        v = for_platform(v)
        return str(v) if v not in (None, "") else None

    @field_validator("runner", "args", mode="before")
    @classmethod
    def _lists(cls, v):
        return _str_list(v)


class ImageSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    runners: dict[str, ImageRunner] = Field(default_factory=dict)
    models: dict[str, ImageModel] = Field(default_factory=dict)
    base_dir: Path = Field(default=Path("."), exclude=True)   # relative paths are resolved against this

    def resolve(self, p: str) -> Path:
        path = Path(os.path.expandvars(os.path.expanduser(p)))
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    def get(self, model_id: str) -> ImageModel:
        try:
            return self.models[model_id]
        except KeyError:
            known = ", ".join(self.models) or "none (see config/images.yaml)"
            raise KeyError(f"unknown image model {model_id!r}; known: {known}") from None

    def runner_for(self, m: ImageModel, name: str | None = None) -> tuple[str, ImageRunner]:
        """The runner a model uses here: `name`, or the first of its runners whose program exists."""
        names = [name] if name else (m.runner or list(self.runners))
        for n in names:
            r = self.runners.get(n)
            if r is None:
                raise KeyError(f"unknown image runner {n!r}; known: {', '.join(self.runners) or 'none'}")
            if r.path and self.resolve(r.path).is_file():
                return n, r
        raise FileNotFoundError(f"no runner for {m.id} on this system ({PLATFORM}): "
                                f"{', '.join(names)} {'is' if len(names) == 1 else 'are'} not here")

    def missing_files(self, m: ImageModel) -> list[str]:
        return [p for p in (m.model, m.vae, m.tae) if p and not self.resolve(p).is_file()]


def load_images(path: Path) -> ImageSettings:
    """The image models; none when the file doesn't exist."""
    if not path.is_file():
        return ImageSettings(base_dir=path.parent)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = {k: dict(v or {}, id=k) for k, v in (data.get("models") or {}).items()}
    return ImageSettings(runners=data.get("runners") or {}, models=models, base_dir=path.parent)


@dataclass
class ImageRequest:
    prompt: str
    negative_prompt: str | None = None   # None: the model's default; "": none
    n: int = 1
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg_scale: float | None = None
    seed: int | None = None            # None: a random one
    fast: bool = False                 # decode with the tiny decoder
    runner: str | None = None

    @classmethod
    def from_openai(cls, body: dict) -> "ImageRequest":
        """From an OpenAI images request (prompt, n, size "WxH") plus Hotseat's extras."""
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt: give the picture's description")
        width = height = None
        size = body.get("size")
        if size not in (None, "", "auto"):
            m = re.fullmatch(r"\s*(\d+)\s*[x×]\s*(\d+)\s*", str(size))
            if not m:
                raise ValueError(f"size {size!r}: use WIDTHxHEIGHT, e.g. 512x512")
            width, height = int(m[1]), int(m[2])

        def num(key, kind, lo, hi):
            v = body.get(key)
            if v is None:
                return None
            try:
                v = kind(v)
            except (TypeError, ValueError):
                raise ValueError(f"{key}: a number") from None
            if not lo <= v <= hi:
                raise ValueError(f"{key}: between {lo} and {hi}")
            return v

        neg = body.get("negative_prompt")
        if neg is not None and not isinstance(neg, str):
            raise ValueError("negative_prompt: text")
        req = cls(prompt=prompt.strip(), negative_prompt=None if neg is None else neg.strip(),
                  n=num("n", int, 1, MAX_PICTURES) or 1, width=width, height=height,
                  steps=num("steps", int, 1, MAX_STEPS), cfg_scale=num("cfg_scale", float, 0, 30),
                  seed=num("seed", int, -1, 2**63 - 1), fast=bool(body.get("fast", False)),
                  runner=body.get("runner") or None)
        for side in (req.width, req.height):
            if side is not None and not (64 <= side <= MAX_SIDE and side % 8 == 0):
                raise ValueError(f"size: each side a multiple of 8 between 64 and {MAX_SIDE}")
        if req.seed == -1:
            req.seed = None
        return req


def negative_for(m: ImageModel, req: ImageRequest) -> str:
    """The negative prompt sd-cli gets: the request's (or else the model's), if the guidance uses one."""
    neg = m.negative_prompt if req.negative_prompt is None else req.negative_prompt
    return neg if neg and m.uses_negative(req.cfg_scale) else ""


def command(settings: ImageSettings, m: ImageModel, req: ImageRequest, out: Path) -> tuple[str, list[str], dict]:
    """(runner name, sd-cli command line, its environment) for a request. `out` may contain %d."""
    name, r = settings.runner_for(m, req.runner)
    missing = settings.missing_files(m)
    if missing:
        raise FileNotFoundError(f"{m.id}: missing file(s): {', '.join(str(settings.resolve(p)) for p in missing)}")
    cmd = [str(settings.resolve(r.path)), *r.args, "-m", str(settings.resolve(m.model))]
    if m.vae:
        cmd += ["--vae", str(settings.resolve(m.vae))]
    if req.fast and m.tae:
        cmd += ["--tae", str(settings.resolve(m.tae))]
    cmd += ["-W", str(req.width or m.width), "-H", str(req.height or m.height),
            "--steps", str(req.steps or m.steps),
            "--cfg-scale", str(req.cfg_scale if req.cfg_scale is not None else m.cfg_scale)]
    if m.sampler:
        cmd += ["--sampling-method", m.sampler]
    if m.scheduler:
        cmd += ["--scheduler", m.scheduler]
    cmd += [*m.args, "-p", m.full_prompt(req.prompt)]
    neg = negative_for(m, req)
    if neg:
        cmd += ["-n", neg]
    cmd += ["--seed", str(req.seed if req.seed is not None else int.from_bytes(os.urandom(4), "little") >> 1)]
    if req.n > 1:
        cmd += ["-b", str(req.n)]
    cmd += ["-o", str(out)]
    return name, cmd, {**os.environ, **r.env}


class ImageError(Exception):
    pass


@dataclass
class Picture:
    path: Path
    data: bytes


@dataclass
class Result:
    model: str
    runner: str
    seed: int
    seconds: float
    pictures: list[Picture]
    negative_prompt: str = ""             # what sd-cli got ("" none)
    notes: list[str] = field(default_factory=list)   # e.g. a negative prompt the model can't use
    full_prompt: str = ""                 # what sd-cli got, when the model's prompt_template changed the prompt


def _tail(log_file: Path, start: int) -> str:
    """The end of this run's output, for an error message: its error lines, else its last lines."""
    try:
        with log_file.open("rb") as f:
            f.seek(start)
            lines = [ln.strip() for ln in f.read().decode("utf-8", "replace").replace("\r", "\n").splitlines()]
    except OSError:
        return ""
    lines = [ln for ln in lines if ln]
    errors = [ln for ln in lines if ln.startswith("[E]") or "error" in ln.lower()]
    return "\n".join((errors or lines)[-6:])


async def generate(settings: ImageSettings, model_id: str, req: ImageRequest, *, out_dir: Path,
                   work_dir: Path, log_file: Path) -> Result:
    """Make the pictures and save them in `out_dir` as <model>-<time>[-<i>].png. sd-cli's output is
    appended to `log_file`. Cancelling stops sd-cli."""
    m = settings.get(model_id)
    work = work_dir / f"image-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True, exist_ok=True)
    try:
        name, cmd, env = command(settings, m, req, work / ("picture-%d.png" if req.n > 1 else "picture.png"))
        seed = int(cmd[cmd.index("--seed") + 1])
        log_file.parent.mkdir(parents=True, exist_ok=True)
        start = log_file.stat().st_size if log_file.exists() else 0
        t0 = time.monotonic()
        with log_file.open("ab") as lf:
            lf.write(f"\n==== {datetime.now():%Y-%m-%d %H:%M:%S} {model_id} on {name}\n".encode())
            lf.write((" ".join(cmd) + "\n").encode("utf-8", "replace"))
            lf.flush()
            log.info("picture with %s on %s (%sx%s, %s steps, seed %d)", model_id, name,
                     cmd[cmd.index("-W") + 1], cmd[cmd.index("-H") + 1], cmd[cmd.index("--steps") + 1], seed)
            proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.DEVNULL, stdout=lf,
                                                        stderr=asyncio.subprocess.STDOUT, env=env, cwd=str(work))
            try:
                code = await proc.wait()
            except BaseException:          # cancelled (the client left): stop sd-cli
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                with contextlib.suppress(Exception):
                    await asyncio.shield(proc.wait())
                raise
        seconds = time.monotonic() - t0
        made = sorted(work.glob("picture*.png"), key=lambda p: [int(x) for x in re.findall(r"\d+", p.name)] or [0])
        if code != 0 or not made:
            detail = _tail(log_file, start)
            raise ImageError(f"{model_id} on {name} failed (exit code {code})" + (f":\n{detail}" if detail else ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        pictures = []
        for i, p in enumerate(made):
            dest = out_dir / f"{model_id}-{stamp}{f'-{i + 1}' if len(made) > 1 else ''}.png"
            k = 2
            while dest.exists():
                dest = dest.with_name(f"{dest.stem}-{k}.png")
                k += 1
            shutil.move(str(p), dest)
            pictures.append(Picture(dest, dest.read_bytes()))
        log.info("%s: %d picture(s) in %.1fs: %s", model_id, len(pictures), seconds, pictures[0].path)
        notes = []
        if req.negative_prompt and not negative_for(m, req):
            notes.append(f"negative prompt not used: {model_id} runs at guidance (cfg_scale) "
                         f"{req.cfg_scale if req.cfg_scale is not None else m.cfg_scale}, which skips it; "
                         f"it needs guidance above 1")
        full = m.full_prompt(req.prompt)
        return Result(model_id, name, seed, seconds, pictures, negative_for(m, req), notes,
                      full if full != req.prompt else "")
    finally:
        shutil.rmtree(work, ignore_errors=True)

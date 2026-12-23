"""`hotseat speech …`: get whisper.cpp, a speech model and ffmpeg, and list them in speech.yaml."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
from pathlib import Path

import httpx
from ruamel.yaml import YAML

from .config import PLATFORM, HotseatConfig, is_per_platform
from .hub import is_local, parse_address
from .runner_tools import _ARCHIVES, _OTHER_ARCH, _download, _extract, _gh, config_path
from .speech import SpeechSettings, Transcript, load_speech, transcribe

REPO = "ggml-org/whisper.cpp"
MODEL_REPO = "ggerganov/whisper.cpp"
DEFAULT_MODEL = "large-v3-turbo"
CLI = "whisper-cli" + (".exe" if PLATFORM == "windows" else "")
NO_BUILD_HINT = {"macos": "install it with `brew install whisper-cpp`"}.get(
    PLATFORM, "build whisper.cpp from its source and give its whisper-cli with --program")

HEADER = """\
# Speech recognition, run by Hotseat with whisper.cpp's whisper-cli (POST /v1/audio/transcriptions, and the
# desktop client's `transcribe` tool). Read for every recording. Relative paths are resolved against this folder.
# `hotseat speech install` adds to it, `hotseat speech check` tries what is in it.
#
# default: the model in use (`hotseat speech use <model>`, or Options › Models ›
# Speech recognition).
# runners: whisper.cpp builds; `gpu: true` makes Hotseat unload the language model while one runs.
# models: `runner` is a list tried in order (the first one present on this system is used); `language` is a code
#   such as hu, or auto; `proofread_with` is the language model that corrects misheard words for the client's
#   tool: a model id, auto:chat (Hotseat's choice among the downloaded ones), or "" for none.
"""


def builds(release: dict) -> dict[str, dict]:
    """The release's builds for this system: {name: asset}, e.g. blas-x64, win-cuda-12.4.0-x64, ubuntu-x64."""
    out = {}
    for a in release.get("assets", []):
        m = re.fullmatch(r"whisper-(blas-)?bin-(.+?)(\.zip|\.tar\.gz)", a["name"])
        if not m or m[3] not in _ARCHIVES or m[2] == "Win32" or re.search(rf"-({_OTHER_ARCH})$", "-" + m[2]):
            continue
        system = "linux" if m[2].startswith("ubuntu") else "windows"
        if system == PLATFORM:
            out[(m[1] or "") + m[2]] = a
    return out


def default_build(names) -> str:
    """The CPU build to take when none is asked for: with OpenBLAS where there is one (a little faster)."""
    cpu = [n for n in names if not is_gpu(n)]
    return next((n for n in cpu if n.startswith("blas-")), cpu[0] if cpu else "")


def is_gpu(build: str) -> bool:
    return bool(re.search(r"cuda|vulkan|opencl|rocm|sycl", build))


def runner_name(tag: str, build: str) -> str:
    variant = re.sub(r"^(win|ubuntu)-|(^|-)(x64|x86_64|arm64|aarch64)$", "", build)
    variant = "" if variant in ("x64", "arm64", "win", "ubuntu") else variant
    return f"whisper.cpp-{tag}-{variant or 'cpu'}"


def find_release(tag: str, client: httpx.Client) -> dict | None:
    """The release `tag`, or the newest that has builds for this system; None when there is none."""
    if tag != "latest":
        rel = _gh(f"repos/{REPO}/releases/tags/{tag}", client)
        return rel if builds(rel) else None
    return next((r for r in _gh(f"repos/{REPO}/releases?per_page=15", client) if builds(r)), None)


def _cli_in(folder: Path) -> Path | None:
    hits = sorted((p for p in folder.rglob(CLI) if p.is_file()), key=lambda p: len(p.parts)) if folder.is_dir() else []
    return hits[0] if hits else None


def get_whisper(cfg: HotseatConfig, tag: str, build: str | None, echo, client: httpx.Client) -> tuple[str, Path, bool]:
    """(runner name, whisper-cli, GPU build) from an official release (SHA-256 checked), kept in runners_dir. Where
    the project publishes no builds (macOS), the whisper-cli on PATH."""
    rel = find_release(tag, client)
    if rel is None:
        found = shutil.which("whisper-cli")
        if found and tag == "latest" and not build:
            echo(f"whisper.cpp: using {found} ({REPO} publishes no builds for {PLATFORM})")
            return f"whisper.cpp-{PLATFORM}", Path(found), False
        raise FileNotFoundError(f"{REPO} has no {'' if tag == 'latest' else tag + ' '}build for {PLATFORM}; {NO_BUILD_HINT}")
    have = builds(rel)
    build = build or default_build(have)
    if build not in have:
        raise ValueError(f"whisper.cpp {rel['tag_name']} has no build {build!r} for {PLATFORM}; builds: {', '.join(sorted(have))}")
    name = runner_name(rel["tag_name"], build)
    folder = cfg.runners_path / name
    exe = _cli_in(folder)
    if exe:
        echo(f"whisper.cpp: {name} is already here")
        return name, exe, is_gpu(build)
    if folder.exists():
        raise FileExistsError(f"{folder} exists but has no {CLI}; delete it and try again")
    asset = have[build]
    dl = cfg.temp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    archive = dl / asset["name"]
    echo(f"whisper.cpp {rel['tag_name']} ({REPO}), build {build} -> {folder}")
    try:
        _download(asset, archive, client, echo)
        folder.mkdir(parents=True)
        _extract(archive, folder)
        exe = _cli_in(folder)
        if exe is None:
            raise RuntimeError(f"{asset['name']} has no {CLI}")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        archive.unlink(missing_ok=True)
    if PLATFORM != "windows":
        exe.chmod(0o755)
    return name, exe, is_gpu(build)


def is_whisper_file(path: Path) -> bool:
    """whisper.cpp's own format (ggml, or gguf), not e.g. a PyTorch file, which is also often called .bin."""
    with path.open("rb") as f:
        return f.read(4) in (b"lmgg", b"GGUF")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-.")


def get_model(cfg: HotseatConfig, model: str, echo) -> tuple[str, Path]:
    """(id for speech.yaml, file) of a Whisper model, downloaded if it isn't here: a name (large-v3-turbo, small,
    medium-q5_0, …), a file on this computer (used where it is), or one on Hugging Face (its address, owner/repo/file,
    or owner/repo when that has one .bin file). Fine-tuned models must be in whisper.cpp's format."""
    local, fetched = Path(model).expanduser(), False
    if local.is_file():
        path = local.resolve()
        echo(f"model: {path}")
        name = _slug(path.stem)
    elif is_local(model):
        raise ValueError(f"{model} does not exist")
    else:
        where = parse_address(model)
        repo, file = (where.repo, where.file) if where else (MODEL_REPO, f"ggml-{model}.bin")
        from huggingface_hub import hf_hub_download, list_repo_files
        from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
        try:
            if not file:
                files = [f for f in list_repo_files(repo) if f.endswith((".bin", ".gguf"))]
                if len(files) != 1:
                    raise ValueError(f"{repo} has {'these model files' if files else 'no .bin file'}"
                                     f"{': ' + ', '.join(files) + f'. Pick one: {repo}/<file>' if files else ''}")
                file = files[0]
            path = cfg.models_path / repo.replace("/", "__") / file
            if path.is_file():
                echo(f"model: {path.name} is already here")
            else:
                echo(f"model: {repo}/{file} -> {path}")
                hf_hub_download(repo_id=repo, filename=file, local_dir=str(cfg.models_path / repo.replace("/", "__")))
                fetched = True
        except RepositoryNotFoundError:
            raise ValueError(f"there is no {repo} on Hugging Face (or it needs a login)") from None
        except EntryNotFoundError:
            raise ValueError(f"there is no {file} in https://huggingface.co/{repo}") from None
        name = _slug(Path(file).stem)
        if where and name in ("ggml-model", "model", "pytorch_model", "ggml"):     # says nothing: use the repository's
            name = _slug(repo.split("/")[1])
    if not is_whisper_file(path):
        if fetched:
            path.unlink()
        raise ValueError(f"{path.name} is not in whisper.cpp's format (a ggml .bin file); look for a ggml version of "
                         "the model, or convert it with whisper.cpp's models/convert-h5-to-ggml.py")
    name = name.removeprefix("ggml-")
    return (name if name.startswith("whisper") else f"whisper-{name}"), path


def threads() -> int:
    """One per physical core, roughly; more than 20 didn't help."""
    return min(20, max(4, (os.cpu_count() or 8) // 2))


def _read_yaml(path: Path) -> tuple[YAML, dict]:
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096              # long paths stay on one line
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml, (yaml.load(path.read_text(encoding="utf-8")) if path.is_file() else None) or {}


def _write_yaml(path: Path, yaml: YAML, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        if not path.is_file():
            f.write(HEADER + "\n")
        yaml.dump(data, f)
    load_speech(tmp)          # still valid, or nothing changes
    os.replace(tmp, path)


def choose(path: Path, default: str | None = None, proofread_with: dict[str, str] | None = None) -> None:
    """Change speech.yaml: the model in use, and the proofreader of some models."""
    yaml, data = _read_yaml(path)
    models = data.get("models") or {}
    if default is not None:
        if default not in models:
            raise KeyError(f"no speech model {default!r}; there are: {', '.join(models) or 'none'}")
        _set_default(data, default)
    for model_id, reader in (proofread_with or {}).items():
        models[model_id]["proofread_with"] = reader
    _write_yaml(path, yaml, data)


def _set_default(data: dict, model_id: str) -> None:
    if "default" not in data and hasattr(data, "insert"):
        data.insert(0, "default", model_id, comment="the model in use")
    else:
        data["default"] = model_id


def add_to_yaml(path: Path, runner: str, exe: Path, gpu: bool, model_id: str, model_file: Path,
                proofread_with: str | None = None) -> str:
    """List the runner and the model in speech.yaml and make it the one in use, keeping the file's comments, other
    entries and the settings of a model that is there already. Returns the model's id."""
    yaml, data = _read_yaml(path)
    for key in ("runners", "models"):
        if not data.get(key):
            data[key] = {}
    program = config_path(exe, path.parent)
    entry = data["runners"].get(runner)
    if entry is None:
        data["runners"][runner] = {"path": {PLATFORM: program}, "args": ["-t", str(threads())]}
        if gpu:
            data["runners"][runner]["gpu"] = True
    elif is_per_platform(entry.get("path")):
        entry["path"][PLATFORM] = program
    else:
        entry["path"] = {PLATFORM: program}
    settings = load_speech(path)
    same = next((k for k, m in settings.models.items() if settings.resolve(m.model) == model_file.resolve()), None)
    if same is None and model_id in settings.models:      # another file of that name
        model_id = next(f"{model_id}-{n}" for n in range(2, 1000) if f"{model_id}-{n}" not in settings.models)
    model_id = same or model_id
    m = data["models"].get(model_id)
    if m is None:
        inside = model_file.resolve().is_relative_to(path.parent.parent.resolve())      # the workspace: can be moved
        rel = Path(os.path.relpath(model_file, path.parent)) if inside else model_file
        m = data["models"][model_id] = {"model": rel.as_posix(), "runner": [runner], "language": "auto",
                                        "proofread_with": proofread_with if proofread_with is not None else "auto:chat"}
    else:
        order = m.get("runner") or []
        order = [order] if isinstance(order, str) else list(order)
        if not order or order[0] != runner:
            m["runner"] = [runner] + [r for r in order if r != runner]
        if proofread_with is not None:
            m["proofread_with"] = proofread_with
    _set_default(data, model_id)
    _write_yaml(path, yaml, data)
    return model_id


def ffmpeg_command() -> list[str]:
    """What installs ffmpeg here, or [] when it can't be run for the user (Linux: it needs root)."""
    if PLATFORM == "windows" and shutil.which("winget"):
        return ["winget", "install", "--id", "Gyan.FFmpeg", "--exact"]
    if PLATFORM == "macos" and shutil.which("brew"):
        return ["brew", "install", "ffmpeg"]
    return []


def install_ffmpeg(command: list[str]) -> bool:
    from .client.media import ffmpeg_path
    subprocess.run(command, check=False)
    return ffmpeg_path() is not None


async def try_model(settings: SpeechSettings, model_id: str, cfg: HotseatConfig) -> Transcript:
    """Run a speech model on two seconds of silence: shows that the program starts and can load the model."""
    work = cfg.temp_path
    work.mkdir(parents=True, exist_ok=True)
    wav = work / f"silence-{os.getpid()}.wav"
    n = 2 * 16000 * 2
    wav.write_bytes(b"RIFF" + struct.pack("<I", 36 + n) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                    + b"data" + struct.pack("<I", n) + b"\0" * n)
    try:
        return await transcribe(settings, settings.models[model_id], wav, work_dir=work,
                                log_file=cfg.log_path / "speech.log")
    finally:
        wav.unlink(missing_ok=True)

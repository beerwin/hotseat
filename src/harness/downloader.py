"""Locating and downloading GGUF files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .registry import ModelSpec


class ModelNotDownloaded(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path | None = None


_SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")


def split_parts(name: str) -> list[str]:
    """All files of a split GGUF named by its first part (model-00001-of-00003.gguf), else [name].
    llama-server is given the first part and opens the rest itself."""
    m = _SPLIT.search(name)
    if not m:
        return [name]
    n = int(m.group(2))
    return [name[: m.start()] + f"-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def local_dir(spec: ModelSpec, models_dir: Path) -> Path:
    return models_dir / spec.repo.replace("/", "__")


def expected_files(spec: ModelSpec, models_dir: Path) -> ModelFiles:
    if spec.path is not None:
        return ModelFiles(spec.path, spec.mmproj_path)
    d = local_dir(spec, models_dir)
    return ModelFiles(d / spec.file, d / spec.mmproj if spec.mmproj else None)


def is_downloaded(spec: ModelSpec, models_dir: Path) -> bool:
    files = expected_files(spec, models_dir)
    parts = [files.model.with_name(n) for n in split_parts(files.model.name)]
    return all(p.is_file() for p in parts) and (files.mmproj is None or files.mmproj.is_file())


def ensure_downloaded(spec: ModelSpec, models_dir: Path, allow_download: bool = True) -> ModelFiles:
    files = expected_files(spec, models_dir)
    wanted = [(files.model.with_name(Path(n).name), n) for n in split_parts(spec.file)] if spec.path is None \
        else [(p, p.name) for p in (files.model.with_name(n) for n in split_parts(files.model.name))]
    if files.mmproj is not None:
        wanted.append((files.mmproj, spec.mmproj))
    missing = [(p, name) for p, name in wanted if not p.is_file()]
    if not missing:
        return files
    if spec.path is not None:
        raise ModelNotDownloaded(f"{spec.id}: file not found: {', '.join(str(p) for p, _ in missing)}")
    if not allow_download:
        raise ModelNotDownloaded(f"{spec.id} is not downloaded; run `harness pull {spec.id}`")

    from huggingface_hub import hf_hub_download

    for _, name in missing:
        hf_hub_download(repo_id=spec.repo, filename=name, local_dir=str(local_dir(spec, models_dir)))
    return files

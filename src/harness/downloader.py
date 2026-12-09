"""Locating and downloading GGUF files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .registry import ModelSpec


class ModelNotDownloaded(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path | None = None


def local_dir(spec: ModelSpec, models_dir: Path) -> Path:
    return models_dir / spec.repo.replace("/", "__")


def expected_files(spec: ModelSpec, models_dir: Path) -> ModelFiles:
    if spec.path is not None:
        return ModelFiles(spec.path, spec.mmproj_path)
    d = local_dir(spec, models_dir)
    return ModelFiles(d / spec.file, d / spec.mmproj if spec.mmproj else None)


def is_downloaded(spec: ModelSpec, models_dir: Path) -> bool:
    files = expected_files(spec, models_dir)
    return files.model.is_file() and (files.mmproj is None or files.mmproj.is_file())


def ensure_downloaded(spec: ModelSpec, models_dir: Path, allow_download: bool = True) -> ModelFiles:
    files = expected_files(spec, models_dir)
    wanted = [(files.model, spec.file)]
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

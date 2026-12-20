"""Files on Hugging Face: addresses, listings, and the first bytes of a model file without downloading it."""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

Read = Callable[[int, int], bytes]       # (offset, size) -> bytes


@dataclass(frozen=True)
class Address:
    repo: str
    file: str = ""                       # "" when only the repository is named


def parse_address(text: str) -> Address | None:
    """A Hugging Face address, owner/repo/file, or owner/repo; None when it is none of these."""
    m = re.fullmatch(r"https?://(?:www\.)?(?:huggingface\.co|hf\.co)/([^/?#]+/[^/?#]+)"
                     r"(?:/(?:resolve|blob|tree)/[^/?#]+(?:/([^?#]+))?)?/?(?:[?#].*)?", text)
    m = m or re.fullmatch(r"([\w.-]+/[\w.-]+)(?:/([\w./+-]+))?", text)
    return Address(m[1], (m[2] or "").strip("/")) if m else None


def is_local(text: str) -> bool:
    """Whether the text can only mean a file on this computer (a path, not owner/repo)."""
    return Path(text).expanduser().is_absolute() or text.startswith(("./", "../", ".\\", "..\\", "~"))


def _explained(e: Exception, repo: str) -> ValueError:
    from huggingface_hub.errors import GatedRepoError
    if isinstance(e, GatedRepoError):
        return ValueError(f"{repo} needs its license accepted: do that on https://huggingface.co/{repo}, then run "
                          "`uv run hf auth login` once")
    return ValueError(f"there is no {repo} on Hugging Face (or it needs a login: `uv run hf auth login`)")


def files(repo: str) -> dict[str, int]:
    """{file: bytes} of a repository."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import RepositoryNotFoundError
    try:
        info = HfApi().model_info(repo, files_metadata=True)
    except RepositoryNotFoundError as e:          # also a gated one
        raise _explained(e, repo) from None
    return {s.rfilename: s.size or 0 for s in info.siblings or []}


def chat_template(repo: str) -> str | None:
    """The chat template of a GGUF repository's model, as Hugging Face read it; None when not known."""
    from huggingface_hub import HfApi
    try:
        info = HfApi().model_info(repo, expand=["gguf"])
        return (getattr(info, "gguf", None) or {}).get("chat_template")
    except Exception:
        return None


def gguf_repos(name: str, limit: int = 4) -> list[str]:
    """The most downloaded GGUF repositories of exactly this model (a search also finds others' fine-tunes of it)."""
    from huggingface_hub import HfApi
    try:
        found = [m.id for m in HfApi().list_models(search=name, filter="gguf", sort="downloads", limit=50)]
    except Exception:
        return []
    return [r for r in found if r.split("/")[1].lower() in (f"{name}-gguf".lower(), name.lower())][:limit]


def download(repo: str, file: str, folder: Path) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
    try:
        hf_hub_download(repo_id=repo, filename=file, local_dir=str(folder))
    except RepositoryNotFoundError as e:
        raise _explained(e, repo) from None
    except EntryNotFoundError:
        raise ValueError(f"there is no {file} in https://huggingface.co/{repo}") from None
    return folder / file


# ---- the start of a file -------------------------------------------------------------------------


def read_local(path: Path) -> Read:
    def read(offset: int, size: int) -> bytes:
        with path.open("rb") as f:
            f.seek(offset)
            return f.read(size)
    return read


def read_remote(repo: str, file: str, client: httpx.Client, chunk: int = 1 << 20) -> Read:
    """Reads parts of a file on Hugging Face, a chunk at a time (kept, as a header is read in small steps)."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    url, kept = hf_hub_url(repo, file), {}

    def part(i: int) -> bytes:
        if i not in kept:
            r = client.get(url, headers={**build_hf_headers(), "Range": f"bytes={i * chunk}-{(i + 1) * chunk - 1}"},
                           follow_redirects=True)
            if r.status_code in (401, 403):
                raise ValueError(f"{repo} needs a login or its license accepted: see https://huggingface.co/{repo}, then "
                                 "run `uv run hf auth login`")
            r.raise_for_status()
            kept[i] = r.content if r.status_code == 206 else r.content[i * chunk:(i + 1) * chunk]
        return kept[i]

    def read(offset: int, size: int) -> bytes:
        out = b""
        while len(out) < size:
            i, at = divmod(offset + len(out), chunk)
            got = part(i)[at:at + size - len(out)]
            if not got:
                break
            out += got
        return out
    return read


_NUMBERS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_metadata(read: Read) -> dict:
    """A GGUF file's metadata up to its tokenizer (which is large and comes after the model's own values)."""
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        b = read(pos, n)
        if len(b) < n:
            raise ValueError("the file ends in its header")
        pos += n
        return b

    def number(fmt: str):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def text() -> str:
        n = number("Q")
        if n > 1 << 24:
            raise ValueError("broken GGUF header")
        return take(n).decode("utf-8", "replace")

    def value(kind: int):
        if kind == 8:
            return text()
        if kind == 9:
            inner, n = number("I"), number("Q")
            if n > 1 << 20:
                raise ValueError("broken GGUF header")
            return [value(inner) for _ in range(n)]
        if kind not in _NUMBERS:
            raise ValueError("broken GGUF header")
        return number(_NUMBERS[kind])

    if take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    number("I")
    number("Q")
    out = {}
    for _ in range(number("Q")):
        key = text()
        if key.startswith("tokenizer."):
            break
        out[key] = value(number("I"))
    return out


def safetensors_names(read: Read) -> set[str]:
    """The tensor names of a .safetensors file."""
    head = read(0, 8)
    n = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
    if not 2 <= n <= 100_000_000:
        raise ValueError("not a safetensors file")
    try:
        return set(json.loads(read(8, n))) - {"__metadata__"}
    except ValueError:
        raise ValueError("not a safetensors file") from None

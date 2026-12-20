"""`hotseat add / use / check`: add a chat, vision or audio model from Hugging Face, choose which one a kind of
task goes to, and try one."""

from __future__ import annotations

import base64
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from . import hub
from .config import HotseatConfig
from .downloader import is_downloaded, split_parts
from .registry import ModelSpec, Registry
from .router.policy import NoSuitableModel, choose

TASKS = ("vision", "audio", "code", "reasoning", "chat")      # what a model can be chosen for
NEEDS_FILE = ("vision", "audio")
NEW_SCORE = 3             # a new model's scores: below the shipped ones, so it takes over nothing unasked
QUANTS = ("Q4_K_M", "Q4_K_S", "Q4_K_XL", "Q4_0", "IQ4_XS", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0")
MMPROJ = ("F16", "Q8_0", "BF16", "F32")
CONTEXTS = (32768, 16384, 8192)
OVERHEAD_MB = 500         # compute buffers
MOE_ON_GPU = 0.15         # what stays on the GPU of an MoE model whose experts are in system RAM
EMBEDDERS = re.compile(r"bert|embed|rerank|t5", re.I)
MB = 1 << 20


# ---- finding the files ---------------------------------------------------------------------------


def _has_quant(file: str, quant: str) -> bool:
    return re.search(rf"(?:^|[-._/]){re.escape(quant)}(?=[-._/]|$)", file, re.I) is not None


def model_files(files: dict[str, int]) -> list[str]:
    """The GGUF files that are models: no vision files, draft heads or later parts of a split file."""
    out = []
    for f in files:
        name = f.rsplit("/", 1)[-1].lower()
        part = re.search(r"-(\d{5})-of-\d{5}\.gguf$", name)
        if name.endswith(".gguf") and not re.search(r"mmproj|imatrix|^mtp-|-mtp-|draft", name) and (not part or part[1] == "00001"):
            out.append(f)
    return sorted(out)


def pick_file(files: dict[str, int], quant: str | None, repo: str) -> str:
    have = model_files(files)
    if not have:
        raise ValueError(f"{repo} has no GGUF model files")
    for q in ([quant] if quant else QUANTS):
        hits = [f for f in have if _has_quant(f, q)]
        if len(hits) > 1:         # plain before dynamic (UD-…) ones
            hits = [f for f in hits if not _has_quant(f, "UD")] or hits
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise ValueError(f"{repo} has several {q} files; pick one: {repo}/<file>\n  " + "\n  ".join(hits))
    if len(have) == 1 and not quant:
        return have[0]
    raise ValueError(f"{repo} has no {quant or 'usual 4-bit'} file; pick one: {repo}/<file>\n  " + "\n  ".join(have))


def pick_mmproj(files: dict[str, int]) -> str | None:
    have = sorted(f for f in files if f.lower().endswith(".gguf") and "mmproj" in f.rsplit("/", 1)[-1].lower())
    return next((f for q in MMPROJ for f in have if _has_quant(f, q)), have[0] if have else None)


# ---- estimating what it needs --------------------------------------------------------------------


def kv_mb(meta: dict, ctx: int) -> float:
    """The KV cache in MB (f16). Upper bound where a model's layout isn't known."""
    arch = meta.get("general.architecture", "")

    def get(key, default=0):
        v = meta.get(f"{arch}.{key}")
        return default if v is None else v
    layers, heads = get("block_count") or 32, get("attention.head_count") or 32
    if isinstance(heads, list):
        heads = max(heads) or 1
    kv_heads = get("attention.head_count_kv") or heads
    size = get("attention.key_length") or (get("embedding_length") or 4096) // heads
    per_layer = kv_heads if isinstance(kv_heads, list) else [kv_heads] * layers
    per_layer = per_layer[:layers - get("attention.shared_kv_layers")]
    every = get("full_attention_interval")           # the other layers keep a small fixed state
    if every:
        per_layer = per_layer[::every]
    window, pattern = get("attention.sliding_window"), get("attention.sliding_window_pattern", None)
    total = 0
    for i, h in enumerate(per_layer):
        near = window and isinstance(pattern, list) and i < len(pattern) and pattern[i]
        total += h * ((get("attention.key_length_swa") or size) * min(ctx, window) if near else size * ctx)
    return total * 2 * 2 / MB                        # keys and values, two bytes each


@dataclass
class Fit:
    ctx: int
    vram_mb: int
    args: list[str]
    how: str


def fit(meta: dict, model_mb: float, mmproj_mb: float, budget_mb: int) -> Fit:
    """How to run a model within the GPU memory budget: all of it on the GPU, an MoE model's experts in system RAM,
    or some layers on the GPU."""
    arch = meta.get("general.architecture", "")
    longest = meta.get(f"{arch}.context_length") or CONTEXTS[0]
    contexts = sorted({min(c, longest) for c in CONTEXTS}, reverse=True)
    moe = (meta.get(f"{arch}.expert_count") or 0) > 1

    def need(weights: float, ctx: int) -> int:
        return int(weights + mmproj_mb + kv_mb(meta, ctx) + OVERHEAD_MB)
    for ctx in contexts[:1] if moe else contexts:
        if need(model_mb, ctx) <= budget_mb:
            return Fit(ctx, need(model_mb, ctx), ["-ngl", "99"], "entirely on the GPU")
    if moe:
        for ctx in contexts:
            if need(model_mb * MOE_ON_GPU, ctx) <= budget_mb:
                return Fit(ctx, need(model_mb * MOE_ON_GPU, ctx), ["-ngl", "99", "--n-cpu-moe", "99", "--no-op-offload"],
                           f"its experts in system RAM (about {model_mb / 1024:.0f} GB)")
    ctx, layers = contexts[-1], meta.get(f"{arch}.block_count") or 32
    room = budget_mb - need(0, ctx)
    ngl = max(0, min(layers, int(room / (model_mb / layers)))) if room > 0 else 0
    if not ngl:
        return Fit(ctx, 0, ["-ngl", "0", "--no-mmproj-offload"] if mmproj_mb else ["-ngl", "0"], "on the CPU (slow)")
    return Fit(ctx, need(model_mb * ngl / layers, ctx), ["-ngl", str(ngl)], f"{ngl} of {layers} layers on the GPU (slow)")


# ---- adding --------------------------------------------------------------------------------------


@dataclass
class Found:
    """A model that can be added: its models.yaml entry, and what to tell about it."""
    entry: dict
    how: str
    size_mb: int
    notes: list[str] = field(default_factory=list)


def model_id(name: str) -> str:
    name = re.sub(r"[-_.]gguf$", "", name, flags=re.I)
    name = re.sub(r"[-_.](it|instruct|chat)(?=$|[-_.])", "", name, flags=re.I)
    return re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-.") or "model"


def find(model: str, cfg: HotseatConfig, client: httpx.Client, *, quant: str | None = None, vision_file: bool = True) -> Found:
    """Look at a GGUF on Hugging Face (owner/repo, owner/repo/file or its address) or on this computer: what it can
    do, by its own header, and how it fits. Downloads nothing but the headers."""
    local = Path(model).expanduser()
    if local.is_file():
        local = local.resolve()
        near = {p.name: p.stat().st_size for p in local.parent.glob("*.gguf")}
        file, mmproj = local.name, pick_mmproj(near) if vision_file else None
        sizes, name = near, local.stem

        def reader(f):
            return hub.read_local(local.parent / f)
        source = {"path": local.as_posix(), **({"mmproj_path": (local.parent / mmproj).as_posix()} if mmproj else {})}
        template = None
    elif hub.is_local(model):
        raise ValueError(f"{model} does not exist")
    else:
        at = hub.parse_address(model)
        if at is None:
            raise ValueError(f"{model!r}: give a Hugging Face repository (owner/name), its address, or a .gguf file")
        sizes = hub.files(at.repo)
        if not model_files(sizes):
            others = hub.gguf_repos(at.repo.split("/")[1])
            raise ValueError(f"{at.repo} has no GGUF files, which llama.cpp needs" + (
                "; these do:\n  " + "\n  ".join(others) if others else ""))
        file = at.file or pick_file(sizes, quant, at.repo)
        if file not in sizes:
            raise ValueError(f"there is no {file} in https://huggingface.co/{at.repo}")
        mmproj = pick_mmproj(sizes) if vision_file else None
        # The repository's name, or the file's when the repository holds several models.
        name = at.repo.split("/")[1]

        def reader(f):
            return hub.read_remote(at.repo, f, client)
        source = {"repo": at.repo, "file": file, **({"mmproj": mmproj} if mmproj else {})}
        template = hub.chat_template(at.repo)
    meta = hub.gguf_metadata(reader(file))
    arch = str(meta.get("general.architecture", ""))
    if EMBEDDERS.search(arch) or meta.get("general.type") in ("mmproj", "adapter", "imatrix"):
        raise ValueError(f"{file} is not a chat model ({meta.get('general.type') or arch}, {arch})")
    can = {"chat": NEW_SCORE, "reasoning": NEW_SCORE, "code": NEW_SCORE}
    notes = []
    if template is None or "tools" in template:
        can["tools"] = NEW_SCORE
    else:
        notes.append("its chat template has no tools: requests that bring tools go to other models")
    if mmproj:
        eyes = hub.gguf_metadata(reader(mmproj))
        for cap in NEEDS_FILE:
            if eyes.get(f"clip.has_{cap}_encoder"):
                can[cap] = NEW_SCORE
    part_names = split_parts(file.rsplit("/", 1)[-1])
    folder = file.rsplit("/", 1)[0] + "/" if "/" in file else ""
    model_mb = sum(sizes.get(folder + n, 0) for n in part_names) / MB
    mmproj_mb = sizes.get(mmproj, 0) / MB if mmproj else 0
    f = fit(meta, model_mb, mmproj_mb, cfg.vram_budget_mb)
    senses = [w for cap, w in (("vision", "sees images"), ("audio", "hears sounds and speech")) if cap in can]
    entry = {"id": model_id(name), "description": f"{name.removesuffix('-GGUF')}, {f.how}" + (f"; {' and '.join(senses)}" if senses else "") + ".",
             **source, "size_mb": int(model_mb + mmproj_mb), "ctx": f.ctx, "vram_mb": f.vram_mb, "capabilities": can, "args": f.args}
    return Found(entry, f.how, int(model_mb + mmproj_mb), notes)


def _settings(cfg: HotseatConfig):
    from .client.settings import Settings
    return Settings.load(cfg._config_file)


def _save_models(s, models: list[dict]) -> None:
    errors = s.validate(s.hotseat_values(), models)
    if errors:
        raise ValueError("\n".join(errors))
    s._apply_models(models)
    s.save_models_doc()


def add(cfg: HotseatConfig, reg: Registry, entry: dict, new_id: str | None = None) -> tuple[str, bool]:
    """List a model in models.yaml, keeping the file's comments. (its id, whether it is new): one with the same files is
    left as it is."""
    for m in reg.models.values():
        if (m.repo and (m.repo, m.file) == (entry.get("repo"), entry.get("file"))) or (
                m.path and entry.get("path") and m.path.resolve() == Path(entry["path"])):
            return m.id, False
    wanted, n = new_id or entry["id"], 2
    if new_id and new_id in reg:
        raise ValueError(f"there already is a model {new_id}")
    mid = wanted
    while mid in reg:
        mid, n = f"{wanted}-{n}", n + 1
    s = _settings(cfg)
    _save_models(s, [*s.models(), {**entry, "id": mid}])
    return mid, True


# ---- choosing ------------------------------------------------------------------------------------


def in_use(cfg: HotseatConfig, reg: Registry) -> dict[str, str | None]:
    """{task: the model `auto` takes for it here}, None where no downloaded model can do it."""
    missing = frozenset(m.id for m in reg.main_models() if not is_downloaded(m, cfg.models_path))
    out = {}
    for task in TASKS:
        try:
            out[task] = choose(reg, task, {task} if task in NEEDS_FILE else set(), 0, cfg.vram_budget_mb,
                               unavailable=missing).model_id
        except NoSuitableModel:
            out[task] = None
    return out


def use(cfg: HotseatConfig, reg: Registry, mid: str, tasks: list[str]) -> list[str]:
    """Make a model the one `auto` takes for these tasks, through the scores in models.yaml. Returns what changed."""
    spec = reg.models.get(mid)
    if spec is None or spec.role == "router":
        raise ValueError(f"unknown model {mid!r}; known: {', '.join(m.id for m in reg.main_models())}")
    for t in tasks:
        if t not in TASKS:
            raise ValueError(f"unknown task {t!r}; use {', '.join(TASKS)}")
        if t in NEEDS_FILE and not spec.has(t):
            raise ValueError(f"{mid} can't {'see images' if t == 'vision' else 'hear'}: it has no {t} score" + (
                "" if spec.mmproj or spec.mmproj_path else " and no vision/audio file (mmproj)"))
    s = _settings(cfg)
    models, changed = s.models(), []
    # A loaded model is kept while it scores within swap_hysteresis of the best one: win by more than that.
    lead = cfg.swap_hysteresis + 1
    for t in tasks:
        others = {m.id: m.score(t) for m in reg.main_models() if m.id != mid}
        top = max(others.values(), default=0)
        want = max(spec.score(t), min(10, top + lead))
        limit = max(0, want - lead)
        for m in models:
            old = int((m.get("capabilities") or {}).get(t, 0))
            new = want if m.get("id") == mid else min(old, limit) if m.get("id") in others else old
            if old and t in NEEDS_FILE:
                new = max(new, 1)                        # 0 would mean that it can't
            if new != old:
                m["capabilities"] = {**(m.get("capabilities") or {}), t: new}
                changed.append(f"{m['id']}: {t} {old} -> {new}")
    if changed:
        _save_models(s, models)
    return changed


# ---- trying --------------------------------------------------------------------------------------


def red_png(side: int = 224) -> bytes:
    """A plain red picture."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = (b"\0" + b"\xdc\x14\x14" * side) * side
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


@dataclass
class Trial:
    runner: str
    answer: str
    ok: bool


async def try_model(cfg: HotseatConfig, reg: Registry, spec: ModelSpec) -> Trial:
    """Start a model as Hotseat would and ask it one question: about a red picture if it sees, else a simple one."""
    from .manager import ModelManager
    sees = spec.has("vision") and bool(spec.mmproj or spec.mmproj_path)
    question = "What colour is this picture? Answer with one word." if sees else "What is the capital of France? Answer with one word."
    content = [{"type": "text", "text": question}]
    if sees:
        content.append({"type": "image_url", "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(red_png()).decode()}})
    mgr = ModelManager(cfg.model_copy(update={"save_kv_cache": False, "auto_download": False}), reg)
    try:
        async with mgr.use(spec.id, vision=sees) as lease:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=600)) as client:
                r = await client.post(lease.base_url + "/v1/chat/completions", json={
                    "messages": [{"role": "user", "content": content if sees else question}], "max_tokens": 400,
                    "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
            if r.status_code != 200:
                raise RuntimeError(f"{r.status_code}: {r.text[:500]}")
            msg = r.json()["choices"][0]["message"]
            answer = (msg.get("content") or msg.get("reasoning_content") or "").strip()
            runner = (mgr.status()["main"] or {}).get("runner", "llama-server")
    finally:
        await mgr.shutdown()
    return Trial(runner, answer, re.search(r"\bred\b" if sees else r"\bparis\b", answer, re.I) is not None)

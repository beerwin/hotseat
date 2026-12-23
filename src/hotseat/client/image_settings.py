"""Read and write images.yaml (image runners and models) for the options dialog, keeping its comments.

Values are this system's: a per-system value in the file ({windows: …, linux: …}) has only this
system's part changed. New runner programs are written as this system's (the file may be shared)."""

from __future__ import annotations

import io
import re
from pathlib import Path

from pydantic import ValidationError
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from ..config import PLATFORM, for_platform, is_per_platform
from ..images import MAX_SIDE, MAX_STEPS, ImageModel, ImageRunner, ImageSettings
from .settings import _plain, _scalar, _write_keeping_newlines, _yaml, arg_token

RUNNER_KEYS = ("path", "args", "env", "description")
MODEL_KEYS = ("description", "model", "vae", "tae", "runner", "width", "height", "steps", "cfg_scale",
              "sampler", "scheduler", "prompt_template", "negative_prompt", "args")
SAMPLERS = ("euler", "euler_a", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "dpm++2mv2", "ipndm", "ipndm_v", "lcm",
            "ddim_trailing", "tcd", "res_multistep", "res_2s", "er_sde", "euler_cfg_pp", "euler_a_cfg_pp",
            "euler_ge", "dpm++2m_sde", "dpm++2m_sde_bt", "lms")
SCHEDULERS = ("discrete", "karras", "exponential", "ays", "gits", "sgm_uniform", "simple", "smoothstep",
              "kl_optimal", "lcm", "bong_tangent", "ltx2", "logit_normal", "flux2", "flux", "beta", "llada_image")
NAME = re.compile(r"[A-Za-z0-9][\w.+-]*")


def _empty(v) -> bool:
    return v in (None, "", [], {})


class ImageDoc:
    def __init__(self, path: Path, doc: CommentedMap):
        self.path, self.doc = path, doc

    @classmethod
    def load(cls, path: Path) -> "ImageDoc":
        doc = _yaml().load(path.read_text(encoding="utf-8")) if path.is_file() else None
        return cls(path, doc if isinstance(doc, CommentedMap) else CommentedMap())

    def _section(self, key: str) -> dict:
        v = self.doc.get(key)
        return v if isinstance(v, dict) else {}

    # ---- values for the dialog (this system's) -----------------------------------------

    def runners(self) -> dict[str, dict]:
        out = {}
        for name, r in self._section("runners").items():
            r = _plain(r) if isinstance(r, dict) else {}
            out[str(name)] = {"path": str(for_platform(r.get("path")) or ""),
                              "args": [str(a) for a in for_platform(r.get("args")) or []],
                              "env": {str(k): str(v) for k, v in (for_platform(r.get("env")) or {}).items()},
                              "description": str(r.get("description") or "")}
        return out

    def models(self) -> list[dict]:
        """Each model as a dict with its id, plus `_key`: its name in the file (None for new ones)."""
        out = []
        for key, m in self._section("models").items():
            m = _plain(m) if isinstance(m, dict) else {}
            d = {k: for_platform(m.get(k)) for k in MODEL_KEYS if not _empty(for_platform(m.get(k)))}
            runner = d.get("runner")
            d["runner"] = [str(x) for x in runner] if isinstance(runner, list) else ([str(runner)] if runner else [])
            d["args"] = [str(a) for a in d.get("args") or []]
            out.append({"id": str(key), "_key": str(key), **d})
        return out

    # ---- checks ----------------------------------------------------------------------

    @staticmethod
    def validate(runners: dict[str, dict], models: list[dict]) -> list[str]:
        errors = []
        for name, r in runners.items():
            if not NAME.fullmatch(name):
                errors.append(f"Image runner {name!r}: use letters, digits, '.', '-', '_' or '+' (no spaces)")
            try:
                ImageRunner(**{k: v for k, v in r.items() if not _empty(v)})
            except ValidationError as e:
                errors += [f"Image runner {name} › {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
        seen = set()
        for m in models:
            mid = m.get("id") or ""
            label = mid or "(new image model)"
            if not NAME.fullmatch(mid):
                errors.append(f"Image model {label}: give it an id of letters, digits, '.', '-', '_' or '+'")
            elif mid in seen:
                errors.append(f"Image model {mid}: two image models have this id")
            seen.add(mid)
            clean = {k: v for k, v in m.items() if k in MODEL_KEYS and not _empty(v)}
            try:
                spec = ImageModel(id=mid, **clean)
            except ValidationError as e:
                errors += [f"Image model {label} › {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
                continue
            for side in ("width", "height"):
                v = getattr(spec, side)
                if not (64 <= v <= MAX_SIDE and v % 8 == 0):
                    errors.append(f"Image model {label} › {side}: a multiple of 8 between 64 and {MAX_SIDE}")
            if not 1 <= spec.steps <= MAX_STEPS:
                errors.append(f"Image model {label} › steps: between 1 and {MAX_STEPS}")
            unknown = [n for n in spec.runner if n not in runners]
            if unknown and len(unknown) == len(spec.runner):    # one known is enough: the rest are fallbacks
                errors.append(f"Image model {label} › runner: no image runner called {', '.join(unknown)} "
                              f"(image runners: {', '.join(runners) or 'none'})")
        return errors

    def state(self, runners: dict[str, dict], m: dict) -> str:
        """'ready', or what is missing on this system (with the dialog's unsaved values)."""
        try:
            s = ImageSettings(runners={n: {k: v for k, v in r.items() if not _empty(v)} for n, r in runners.items()},
                              base_dir=self.path.parent)
            spec = ImageModel(id=m.get("id") or "model", **{k: v for k, v in m.items() if k in MODEL_KEYS and not _empty(v)})
        except (ValidationError, TypeError):
            return "settings incomplete"
        missing = s.missing_files(spec)
        if missing:
            return "missing " + ", ".join(Path(p).name for p in missing)
        try:
            return f"ready, on {s.runner_for(spec)[0]}"
        except (FileNotFoundError, KeyError) as e:
            return str(e.args[0] if e.args else e)

    # ---- saving ----------------------------------------------------------------------

    def save(self, runners: dict[str, dict], models: list[dict]) -> None:
        errors = self.validate(runners, models)
        if errors:
            raise ValueError("\n".join(errors))
        sec = self._ensure_section("runners")
        self._apply(sec, {name: (name, r) for name, r in runners.items()}, RUNNER_KEYS, self._runner_value)
        sec = self._ensure_section("models")
        self._apply(sec, {m["id"]: (m.get("_key"), m) for m in models}, MODEL_KEYS, self._model_value)
        buf = io.StringIO()
        _yaml().dump(self.doc, buf)
        _write_keeping_newlines(self.path, buf.getvalue())

    def _ensure_section(self, key: str) -> CommentedMap:
        if not isinstance(self.doc.get(key), CommentedMap):
            self.doc[key] = CommentedMap()
        return self.doc[key]

    @staticmethod
    def _apply(sec: CommentedMap, wanted: dict[str, tuple], keys: tuple, value_of) -> None:
        """Edit a name -> entry mapping in place: existing entries keep their place and comments,
        renamed ones keep their place, new ones go at the end, removed ones go."""
        kept = {old for old, _ in wanted.values() if old in sec}
        for name in list(sec):
            if name not in kept:
                del sec[name]
        for name, (old, values) in wanted.items():
            if old in sec and old != name:              # renamed: same place, same comments
                pos = list(sec).index(old)
                entry = sec.pop(old)
                sec.insert(pos, name, entry)
            entry = sec.get(name)
            if not isinstance(entry, CommentedMap):
                entry = CommentedMap()
                sec[name] = entry
            for k in keys:
                _put(entry, k, value_of(k, values.get(k), entry.get(k)), keys)

    @staticmethod
    def _runner_value(key: str, v, old):
        if key == "path" and v and not old:
            m = CommentedMap({PLATFORM: _scalar(str(v))})   # a new program is this system's
            m.fa.set_flow_style()
            return m
        return ImageDoc._model_value(key, v, old)

    @staticmethod
    def _model_value(key: str, v, old):
        if _empty(v):
            return None
        if key == "runner" and isinstance(v, list) and len(v) == 1 and isinstance(for_platform(old), str):
            return _scalar(v[0])                     # was one name, still is: keep it a plain name
        if isinstance(v, list):
            seq = CommentedSeq([arg_token(str(x)) if key == "args" else _scalar(str(x)) for x in v])
            seq.fa.set_flow_style()
            return seq
        if isinstance(v, dict):
            m = CommentedMap((str(k), _scalar(str(x))) for k, x in v.items())
            m.fa.set_flow_style()
            return m
        if key in ("width", "height", "steps"):
            return int(v)
        if key == "cfg_scale":
            return float(v)
        return _scalar(str(v))


def _same(a, b) -> bool:
    """Equal as Hotseat reads them ("24" and 24 are the same argument)."""
    a, b = _plain(a), _plain(b)
    if isinstance(a, list) and isinstance(b, list):
        return [str(x) for x in a] == [str(x) for x in b]
    if isinstance(a, dict) and isinstance(b, dict):
        return {str(k): str(v) for k, v in a.items()} == {str(k): str(v) for k, v in b.items()}
    return a == b


def _put(entry: CommentedMap, key: str, value, order: tuple) -> None:
    """Set (or with None remove) one key; a per-system value has only this system's part changed.
    Unchanged values are left alone, so their formatting and comments stay."""
    old = entry.get(key)
    if is_per_platform(old) and not is_per_platform(value):
        if value is None:
            old.pop(PLATFORM, None)
            if not old:
                del entry[key]
        elif not _same(old.get(PLATFORM), value):
            old[PLATFORM] = value
        return
    if value is None:
        entry.pop(key, None)
        return
    if key in entry:
        if not _same(old, value):
            entry[key] = value
        return
    pos = 0
    for i, k in enumerate(entry):
        if k in order and order.index(k) < order.index(key):
            pos = i + 1
    entry.insert(pos, key, value)

"""Read and write harness.yaml and models.yaml for the options dialog, keeping their comments.

Values come out as plain Python (dicts, lists, strings, numbers) for the dialog, are validated
with the harness's own pydantic models, and are written back into the original documents so
comments, key order and flow-style lists survive.
"""

from __future__ import annotations

import io
import re
import typing
from dataclasses import dataclass
from pathlib import Path

import yaml as pyyaml
from pydantic import ValidationError
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import DoubleQuotedScalarString

from ..config import PLATFORM, HarnessConfig, default_config_path, for_platform, is_per_platform
from ..registry import CAPABILITIES, ModelSpec, Registry

# Model keys in the order new entries are written.
MODEL_KEYS = ("id", "role", "description", "repo", "file", "mmproj", "path", "mmproj_path",
              "size_mb", "ctx", "vram_mb", "capabilities", "args", "llama_server")
HARNESS_KEYS = tuple(k for k in HarnessConfig.model_fields if k != "config_dir")


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.indent(mapping=2, sequence=4, offset=2)
    y.width = 4096
    return y


def _plain(v):
    """ruamel's commented containers -> plain dict/list (recursively)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, str):
        return str(v)
    return v


def _scalar(v):
    """A value as the harness (PyYAML, YAML 1.1) will read it back: quote strings such as
    "on" or "1.05" that it would otherwise turn into booleans or numbers."""
    if isinstance(v, str) and v != "" and pyyaml.safe_load(v) != v:
        return DoubleQuotedScalarString(v)
    return v


def arg_token(tok: str):
    """A llama-server argument for models.yaml: numbers stay numbers, everything else a string."""
    if re.fullmatch(r"-?\d+", tok):
        return int(tok)
    if re.fullmatch(r"-?\d+\.\d+", tok):
        return float(tok)
    return _scalar(tok)


def _set_seq(seq: CommentedSeq, items: list) -> None:
    """Replace a list's items in place, only if they changed, keeping the comment (or blank line)
    attached after its last item."""
    if [str(x) for x in seq] == [str(x) for x in items]:
        return
    tail = seq.ca.items.pop(len(seq) - 1, None) if len(seq) else None
    seq[:] = items
    if tail is not None and len(seq):
        seq.ca.items[len(seq) - 1] = tail


def _harness_default(key: str):
    f = HarnessConfig.model_fields[key]
    v = f.get_default(call_default_factory=True)
    return str(v) if isinstance(v, Path) else v


def field_kind(key: str) -> str:
    """bool | int | float | path | optional_path | list | command | str: picks the dialog widget."""
    ann = HarnessConfig.model_fields[key].annotation
    if ann is bool:
        return "bool"
    if ann is int:
        return "int"
    if ann is float:
        return "float"
    if ann is Path:
        return "path"
    args = set(typing.get_args(ann))
    if args == {Path, type(None)}:
        return "optional_path"
    if ann == list[str]:
        return "list"
    if str in args and list[str] in args:
        return "command"
    return "str"


@dataclass
class Settings:
    harness_path: Path
    harness_doc: CommentedMap
    models_path: Path
    models_doc: CommentedMap

    @classmethod
    def load(cls, harness_path: str | Path | None = None) -> "Settings":
        harness_path = Path(harness_path or default_config_path()).resolve()
        y = _yaml()
        hdoc = y.load(harness_path.read_text(encoding="utf-8")) if harness_path.is_file() else None
        hdoc = hdoc if isinstance(hdoc, CommentedMap) else CommentedMap()
        models_path = cls._models_path(harness_path, hdoc.get("registry", "models.yaml"))
        mdoc = y.load(models_path.read_text(encoding="utf-8")) if models_path.is_file() else None
        mdoc = mdoc if isinstance(mdoc, CommentedMap) else CommentedMap()
        if not isinstance(mdoc.get("models"), CommentedSeq):
            mdoc["models"] = CommentedSeq()
        return cls(harness_path, hdoc, models_path, mdoc)

    @staticmethod
    def _models_path(harness_path: Path, registry) -> Path:
        p = Path(str(registry))
        return p if p.is_absolute() else (harness_path.parent / p).resolve()

    # ---- values for the dialog ---------------------------------------------------

    def harness_values(self) -> dict:
        """Every setting: the file's value, or the default when the file doesn't set it."""
        out = {}
        for k in HARNESS_KEYS:
            v = for_platform(_plain(self.harness_doc[k])) if k in self.harness_doc else None
            out[k] = _harness_default(k) if v is None else v
        return out

    def models(self) -> list[dict]:
        """Each model as a dict, plus `_index`: its position in the file (None for new ones)."""
        out = []
        for i, m in enumerate(self.models_doc["models"]):
            d = _plain(m) if isinstance(m, dict) else {}
            d["_index"] = i
            out.append(d)
        return out

    # ---- validation ------------------------------------------------------------------

    @staticmethod
    def _clean_model(m: dict) -> dict:
        d = {k: v for k, v in m.items() if not k.startswith("_") and v not in (None, "", [], {})}
        if "capabilities" in d:
            d["capabilities"] = {k: int(v) for k, v in d["capabilities"].items() if int(v) > 0}
        return d

    def validate(self, harness: dict, models: list[dict]) -> list[str]:
        errors: list[str] = []
        try:
            cfg = HarnessConfig(**{k: v for k, v in harness.items() if k in HARNESS_KEYS})
        except ValidationError as e:
            errors += [f"Harness › {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
            cfg = None
        specs = []
        for m in models:
            name = m.get("id") or "(new model)"
            try:
                specs.append(ModelSpec(**self._clean_model(m)))
            except ValidationError as e:
                errors += [f"Model {name} › {'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()]
        if not errors:
            try:
                Registry(specs)
            except ValueError as e:
                errors.append(f"Models: {e}")
        if cfg and cfg.default_capability not in CAPABILITIES:
            errors.append(f"Harness › default_capability: must be one of {', '.join(CAPABILITIES)}")
        return errors

    # ---- saving ----------------------------------------------------------------------

    def save(self, harness: dict, models: list[dict]) -> None:
        errors = self.validate(harness, models)
        if errors:
            raise ValueError("\n".join(errors))
        self._apply_harness(harness)
        new_models_path = self._models_path(self.harness_path, self.harness_doc.get("registry", "models.yaml"))
        if new_models_path != self.models_path and new_models_path.is_file():
            # Pointed at another registry: edit that one from now on (its own comments kept).
            self.models_path = new_models_path
            self.models_doc = _yaml().load(new_models_path.read_text(encoding="utf-8"))
        self._apply_models(models)
        y = _yaml()
        for path, doc in ((self.harness_path, self.harness_doc), (self.models_path, self.models_doc)):
            buf = io.StringIO()
            y.dump(doc, buf)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(buf.getvalue(), encoding="utf-8")

    def _apply_harness(self, harness: dict) -> None:
        doc = self.harness_doc
        for k in HARNESS_KEYS:
            if k not in harness:
                continue
            v = harness[k]
            if v in ("", None) and field_kind(k) == "optional_path":
                doc.pop(k, None)
                continue
            if k not in doc and v == _harness_default(k):
                continue  # keep the file short: don't write defaults it never mentioned
            if is_per_platform(doc.get(k)):
                # a per-platform setting: change only this system's value
                entry = doc[k]
                current = for_platform(_plain(entry))
                if (current if current is not None else _harness_default(k)) != v:
                    entry[PLATFORM] = [_scalar(x) for x in v] if isinstance(v, list) else _scalar(v)
                continue
            if isinstance(v, list):
                old = doc.get(k)
                seq = old if isinstance(old, CommentedSeq) else CommentedSeq()
                if not isinstance(old, CommentedSeq):
                    seq.fa.set_flow_style()
                _set_seq(seq, [_scalar(x) for x in v])
                doc[k] = seq
            else:
                doc[k] = _scalar(v)

    def _apply_models(self, models: list[dict]) -> None:
        old: CommentedSeq = self.models_doc["models"]
        new: list[CommentedMap] = []
        for m in models:
            idx = m.get("_index")
            entry = old[idx] if isinstance(idx, int) and 0 <= idx < len(old) else CommentedMap()
            clean = self._clean_model(m)
            for k in list(entry.keys()):
                if k in MODEL_KEYS and k not in clean:
                    if is_per_platform(entry[k]):      # cleared here: only this system's value goes
                        entry[k].pop(PLATFORM, None)
                        if not entry[k]:
                            del entry[k]
                        continue
                    del entry[k]
            for k in MODEL_KEYS:
                if k not in clean:
                    continue
                v = clean[k]
                if k == "role" and v == "main" and "role" not in entry:
                    continue
                if k == "capabilities":
                    caps = entry.get(k)
                    if not isinstance(caps, CommentedMap):
                        caps = CommentedMap()
                        caps.fa.set_flow_style()
                    for c in list(caps):
                        if c not in v:
                            del caps[c]
                    for c, score in v.items():
                        caps[c] = score
                    v = caps
                elif k == "args":
                    seq = entry.get(k)
                    if not isinstance(seq, CommentedSeq):
                        seq = CommentedSeq()
                        seq.fa.set_flow_style()
                    _set_seq(seq, [arg_token(str(a)) for a in v])
                    v = seq
                elif is_per_platform(v):
                    continue                               # not edited: the file's per-system value stays
                elif is_per_platform(entry.get(k)):
                    entry[k][PLATFORM] = _scalar(str(v))   # a per-system value: change only this system's
                    continue
                else:
                    v = _scalar(str(v)) if isinstance(v, Path) else _scalar(v)
                if k in entry:
                    entry[k] = v
                else:
                    entry.insert(_insert_at(entry, k), k, v)
            new.append(entry)
        # Edit the list in place, and move the comments (and blank lines) that ruamel keeps per
        # item position along with their entries.
        old_comments = dict(old.ca.items)
        del old[:]
        old.extend(new)
        old.ca.items.clear()
        for new_i, m in enumerate(models):
            idx = m.get("_index")
            if isinstance(idx, int) and idx in old_comments:
                old.ca.items[new_i] = old_comments[idx]


def _insert_at(entry: CommentedMap, key: str) -> int:
    """Position for a new key: after the last existing key that comes before it in MODEL_KEYS."""
    order = MODEL_KEYS.index(key)
    pos = 0
    for i, k in enumerate(entry.keys()):
        if k in MODEL_KEYS and MODEL_KEYS.index(k) < order:
            pos = i + 1
    return pos

"""Make a picture with an image model from config/images.yaml (stable-diffusion.cpp).

  uv run python scripts/sd.py sd-turbo "a red fox in the snow"
  uv run python scripts/sd.py sdxl-1.0 "a lighthouse at dusk" --runner stable-diffusion.cpp-b1248-cpu
  uv run python scripts/sd.py sd-turbo "a cat" --fast -o cat.png -- --seed 7 --steps 4

--fast decodes with the tiny decoder (much faster on the CPU, slightly softer). Flags after -- go to sd-cli
as they are and win over the model's. Runners are tried in order; the first whose program exists is used."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harness.config import for_platform  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "images.yaml"


def resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (CONFIG.parent / path).resolve()


def command(cfg: dict, model: str, prompt: str, runner: str | None, out: Path, fast: bool,
            extra: list[str]) -> tuple[str, list[str]]:
    """The runner's name and the sd-cli command line."""
    if model not in cfg["models"]:
        raise SystemExit(f"unknown model {model!r}; known: {', '.join(cfg['models'])}")
    m = cfg["models"][model]
    names = [runner] if runner else list(m.get("runner") or cfg["runners"])
    for name in names:
        r = cfg["runners"].get(name)
        if r is None:
            raise SystemExit(f"unknown runner {name!r}; known: {', '.join(cfg['runners'])}")
        path = for_platform(r["path"])
        if path and resolve(path).is_file():
            break
    else:
        raise SystemExit(f"none of the runners for {model} is on this system: {', '.join(names)}")
    cmd = [str(resolve(path)), *map(str, for_platform(r.get("args")) or []), "-m", str(resolve(m["model"]))]
    if m.get("vae"):
        cmd += ["--vae", str(resolve(m["vae"]))]
    if fast and m.get("tae"):
        cmd += ["--tae", str(resolve(m["tae"]))]
    cmd += [*map(str, m.get("args") or []), "-p", prompt, "-o", str(out), *extra]
    return name, cmd


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("prompt")
    ap.add_argument("--runner", help="runner name from images.yaml (default: the model's, in order)")
    ap.add_argument("-o", "--output", help="picture file (default: images/<model>-<time>.png)")
    ap.add_argument("--fast", action="store_true", help="decode with the tiny decoder")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = Path(a.output) if a.output else ROOT / "images" / f"{a.model}-{datetime.now():%Y%m%d-%H%M%S}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    name, cmd = command(cfg, a.model, a.prompt, a.runner, out, a.fast, extra)
    print(f"{a.model} on {name}", flush=True)
    t0 = time.monotonic()
    code = subprocess.call(cmd)
    if code == 0 and out.exists():
        print(f"{out}  ({time.monotonic() - t0:.1f} s)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())

"""Benchmark models through a running harness.

    uv run python scripts/bench.py qwen3.5-9b qwen3-coder-30b-a3b [--url http://127.0.0.1:8642]

For each model: load time, generation speed on a short prompt, prompt-processing speed on a
~4k-token prompt, a tool call over the Anthropic API, and (for vision models) an image question.
Speeds come from llama-server's own `timings` in the response.
"""

from __future__ import annotations

import argparse
import base64
import struct
import sys
import time
import zlib
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def red_png(size: int = 64) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\x00" + b"\xd0\x20\x20" * size
    raw = zlib.compress(row * size)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", raw) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def long_prompt(target_chars: int) -> str:
    files = sorted([*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")])
    text = ""
    while len(text) < target_chars:
        for p in files:
            text += f"\n### {p.relative_to(ROOT)}\n{p.read_text(encoding='utf-8')}"
            if len(text) >= target_chars:
                break
    return text[:target_chars] + "\n\nIn three sentences, what does this code do?"


def chat(c: httpx.Client, model: str, content, max_tokens: int) -> tuple[dict, float, str]:
    t = time.monotonic()
    r = c.post("/v1/chat/completions", json={
        "model": model, "max_tokens": max_tokens, "temperature": 0,
        "messages": [{"role": "user", "content": content}], **NO_THINK})
    r.raise_for_status()
    j = r.json()
    return j.get("timings", {}), time.monotonic() - t, j["choices"][0]["message"].get("content") or ""


def tool_call(c: httpx.Client, model: str) -> str:
    r = c.post("/v1/messages", json={
        "model": model, "max_tokens": 256, **NO_THINK,
        "tools": [{"name": "read_file", "description": "Read a file from the project.",
                   "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                                    "required": ["path"]}}],
        "messages": [{"role": "user", "content": "Open src/harness/manager.py and tell me what it does."}]})
    r.raise_for_status()
    j = r.json()
    calls = [b for b in j["content"] if b.get("type") == "tool_use"]
    if calls:
        return f"ok {calls[0]['name']}({calls[0]['input']})"
    return f"NO TOOL CALL (stop_reason={j.get('stop_reason')})"


def bench(c: httpx.Client, model: str, vision: bool, prompt_chars: int) -> None:
    print(f"\n== {model}", flush=True)
    tm, wall, _ = chat(c, model, "Say ok.", 4)
    print(f"  load + first reply: {wall:6.1f} s", flush=True)

    tm, wall, out = chat(c, model, "Write a Python function that returns the n-th prime number.", 256)
    print(f"  generation:   {tm.get('predicted_per_second', 0):6.1f} tok/s "
          f"({tm.get('predicted_n')} tokens, {wall:.1f} s)", flush=True)

    tm, wall, out = chat(c, model, long_prompt(prompt_chars), 96)
    print(f"  prompt:       {tm.get('prompt_per_second', 0):6.1f} tok/s "
          f"({tm.get('prompt_n')} tokens, {wall:.1f} s)", flush=True)
    print(f"    answer: {out.strip()[:160]!r}", flush=True)

    print(f"  tool call:    {tool_call(c, model)}", flush=True)

    if vision:
        tm, wall, out = chat(c, model, [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_png()}"}},
            {"type": "text", "text": "What colour is this image? One word."}], 16)
        print(f"  vision:       {out.strip()[:40]!r} ({wall:.1f} s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--url", default="http://127.0.0.1:8642")
    ap.add_argument("--prompt-chars", type=int, default=12000, help="size of the long prompt (~3 chars/token)")
    args = ap.parse_args()
    with httpx.Client(base_url=args.url, timeout=httpx.Timeout(10, read=None)) as c:
        registry = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
        for model in args.models:
            caps = registry.get(model, {}).get("capabilities", {})
            try:
                bench(c, model, vision=bool(caps.get("vision")), prompt_chars=args.prompt_chars)
            except httpx.HTTPError as e:
                body = getattr(getattr(e, "response", None), "text", "")
                print(f"  FAILED: {e} {body[:400]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

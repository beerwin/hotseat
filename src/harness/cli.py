"""`harness` command line."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Optional

import httpx
import typer

from .config import load_config
from .downloader import ensure_downloaded, expected_files, is_downloaded
from .registry import load_registry

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to harness.yaml (default: config/harness.yaml).")


def _load(config: Optional[Path]):
    cfg = load_config(config)
    return cfg, load_registry(cfg.registry_path)


@app.command()
def serve(
    config: Optional[Path] = ConfigOpt,
    host: Optional[str] = typer.Option(None, help="Override the listen host."),
    port: Optional[int] = typer.Option(None, help="Override the listen port."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    dump_requests: Optional[Path] = typer.Option(None, help="Write every request body to this folder."),
):
    """Run the proxy."""
    import uvicorn

    from .api.app import create_app

    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)  # health polls are noise
    cfg, reg = _load(config)
    if dump_requests:
        cfg.dump_dir = dump_requests.resolve()
    typer.echo(f"llama-server: {cfg.llama_server_command()[0]}")
    typer.echo(f"models dir:   {cfg.models_path}")
    api = create_app(cfg, reg)
    server = uvicorn.Server(uvicorn.Config(api, host=host or cfg.host, port=port or cfg.port, log_level="warning"))
    api.state.uvicorn_server = server  # lets POST /harness/shutdown stop it cleanly
    server.run()


@app.command("models")
def list_models(config: Optional[Path] = ConfigOpt):
    """List registered models and whether they are downloaded."""
    cfg, reg = _load(config)
    for m in reg.models.values():
        state = "downloaded" if is_downloaded(m, cfg.models_path) else "missing"
        caps = " ".join(f"{k}:{v}" for k, v in sorted(m.capabilities.items(), key=lambda kv: -kv[1]))
        size = f"{m.size_mb / 1024:.1f}GB" if m.size_mb else "?"
        typer.echo(f"{m.id:<24} {m.role:<6} {state:<10} ctx {m.ctx:<6} vram {m.vram_mb:>5}MB  {size:>6}  {caps}")
        if m.description:
            typer.echo(f"{'':<24} {m.description}")


@app.command()
def pull(
    ids: list[str] = typer.Argument(None, help="Model ids to download."),
    all_: bool = typer.Option(False, "--all", help="Download every registered model."),
    config: Optional[Path] = ConfigOpt,
):
    """Download model files from Hugging Face."""
    cfg, reg = _load(config)
    targets = list(reg.models) if all_ else (ids or [])
    if not targets:
        raise typer.BadParameter("give model ids or --all")
    for mid in targets:
        spec = reg.get(mid)
        typer.echo(f"{mid}: {spec.repo}/{spec.file}" + (f" + {spec.mmproj}" if spec.mmproj else ""))
        ensure_downloaded(spec, cfg.models_path, allow_download=True)
        typer.echo(f"  -> {expected_files(spec, cfg.models_path).model}")


@app.command()
def route(
    text: str = typer.Argument(..., help="The task to route."),
    model: str = typer.Option("auto", help="Requested model name (auto, auto:code, a registry id, ...)."),
    tools: bool = typer.Option(False, help="Pretend the request carries tools."),
    image: bool = typer.Option(False, help="Pretend the request carries an image."),
    audio: bool = typer.Option(False, help="Pretend the request carries audio."),
    classify: bool = typer.Option(True, help="Use the router model when the rules can't decide."),
    config: Optional[Path] = ConfigOpt,
):
    """Show which model a task would go to, without running it."""
    from .manager import ModelManager
    from .router import Router, features_from_openai
    from .router.classifier import Classifier

    cfg, reg = _load(config)
    content: list[dict] = [{"type": "text", "text": text}]
    if image:
        content.append({"type": "image_url", "image_url": {"url": "data:,"}})
    if audio:
        content.append({"type": "input_audio", "input_audio": {"data": "", "format": "wav"}})
    body: dict = {"model": model, "messages": [{"role": "user", "content": content}]}
    if tools:
        body["tools"] = [{"type": "function", "function": {"name": "noop", "parameters": {"type": "object"}}}]

    async def run():
        mgr = ModelManager(cfg, reg)
        async with httpx.AsyncClient() as http:
            clf = Classifier(mgr, http, cfg.classifier_timeout_s) if classify and cfg.classifier else None
            try:
                return await Router(cfg, reg, mgr, clf).decide(features_from_openai(body))
            finally:
                await mgr.shutdown()

    d = asyncio.run(run())
    typer.echo(f"model:      {d.model_id}\ncapability: {d.capability or '-'}\nsource:     {d.source}\nreason:     {d.reason}")


@app.command()
def status(config: Optional[Path] = ConfigOpt):
    """Show what the running proxy has loaded."""
    cfg = load_config(config)
    try:
        r = httpx.get(f"http://{cfg.host}:{cfg.port}/harness/status", timeout=5)
    except httpx.HTTPError as e:
        typer.echo(f"harness not reachable on {cfg.host}:{cfg.port}: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(r.json(), indent=2))


if __name__ == "__main__":
    app()


@app.command()
def gui(
    workspace: Optional[Path] = typer.Argument(None, help="Folder the model may read and change."),
    url: Optional[str] = typer.Option(None, help="Harness URL (default: $HARNESS_URL, else host/port from harness.yaml)."),
    no_start: bool = typer.Option(False, "--no-start", help="Don't start the harness if it isn't running."),
):
    """Open the desktop client."""
    try:
        from .client.gui import main
    except ImportError as e:
        typer.echo(f"The desktop client needs PySide6: uv sync --extra gui ({e})", err=True)
        raise typer.Exit(1)
    args = [str(workspace)] if workspace else []
    if url:
        args += ["--url", url]
    if no_start:
        args.append("--no-start")
    raise typer.Exit(main(args))

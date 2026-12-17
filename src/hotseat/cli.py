"""`hotseat` command line."""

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

ConfigOpt = typer.Option(None, "--config", "-c", help="Path to hotseat.yaml (default: config/hotseat.yaml).")


def _config(config: Optional[Path]):
    """The settings; a new workspace (settings, model list, folders) is set up where none exists yet."""
    cfg = load_config(config)
    cfg.ensure_workspace()
    return cfg


def _load(config: Optional[Path]):
    cfg = _config(config)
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
    try:
        default = cfg.default_runner_obj()
        typer.echo(f"runner:       {default.name} ({default.program})" + (
            f"; {len(cfg.runners)} runners defined" if cfg.runners else ""))
    except FileNotFoundError as e:          # models can still name a runner; requests say what's missing
        typer.echo(f"runner:       none ({e})")
    typer.echo(f"settings:     {cfg._config_file}")
    typer.echo(f"models dir:   {cfg.models_path}")
    api = create_app(cfg, reg)
    server = uvicorn.Server(uvicorn.Config(api, host=host or cfg.host, port=port or cfg.port, log_level="warning"))
    api.state.uvicorn_server = server  # lets POST /hotseat/shutdown stop it cleanly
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


@app.command("images")
def list_images(config: Optional[Path] = ConfigOpt):
    """List image models (images.yaml): the runner each uses here and whether its files are present."""
    from .images import load_images
    cfg = _config(config)
    s = load_images(cfg.images_path)
    if not s.models:
        typer.echo(f"no image models ({cfg.images_path})")
    for m in s.models.values():
        try:
            runner = s.runner_for(m)[0]
        except (FileNotFoundError, KeyError) as e:
            runner = f"no runner: {e}"
        missing = s.missing_files(m)
        state = "missing " + ", ".join(Path(p).name for p in missing) if missing else "ready"
        typer.echo(f"{m.id:<16} {m.width}x{m.height} {m.steps:>3} steps  {state}  on {runner}")
        if m.description:
            typer.echo(f"{'':<16} {m.description}")


@app.command("image")
def make_image(
    model: str = typer.Argument(..., help="Image model (see `hotseat images`)."),
    prompt: str = typer.Argument(..., help="What the picture shows."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Also copy the picture here."),
    size: Optional[str] = typer.Option(None, help="WIDTHxHEIGHT (default: the model's)."),
    steps: Optional[int] = typer.Option(None, help="Sampling steps (default: the model's)."),
    seed: Optional[int] = typer.Option(None, help="Seed (default: random; printed)."),
    guidance: Optional[float] = typer.Option(None, help="Guidance, cfg scale (default: the model's). Above 1 "
                                             "follows the prompt more closely and uses negative prompts; ~2x slower."),
    n: int = typer.Option(1, "-n", help="Number of pictures."),
    negative: Optional[str] = typer.Option(None, help="What the picture should not show (default: the model's "
                                           "own; \"\" for none). Only models run with guidance above 1 use it."),
    fast: bool = typer.Option(False, help="Decode with the tiny decoder (faster, slightly softer)."),
    runner: Optional[str] = typer.Option(None, help="Image runner to use (default: the model's first one here)."),
    url: Optional[str] = typer.Option(None, help="Hotseat URL (default: from the settings)."),
    config: Optional[Path] = ConfigOpt,
):
    """Make a picture with an image model, through the running hotseat (which unloads its language model
    meanwhile), or directly when no hotseat is running. Pictures are saved in the images folder."""
    import shutil

    from .images import ImageError, ImageRequest, generate, load_images
    cfg = _config(config)
    body = {"model": model, "prompt": prompt, "n": n, "fast": fast, **({"negative_prompt": negative} if negative is not None else {}),
            "response_format": "url", **({"size": size} if size else {}), **({"steps": steps} if steps else {}),
            **({"seed": seed} if seed is not None else {}), **({"runner": runner} if runner else {}),
            **({"cfg_scale": guidance} if guidance is not None else {})}
    base = url or f"http://{cfg.host}:{cfg.port}"
    try:
        r = httpx.post(base + "/v1/images/generations", json=body, timeout=httpx.Timeout(10, read=None))
    except httpx.ConnectError:
        typer.echo(f"no Hotseat server at {base}; running sd-cli directly")
        try:
            s = load_images(cfg.images_path)
            req = ImageRequest.from_openai(body)
            res = asyncio.run(generate(s, model, req, out_dir=cfg.images_out_path, work_dir=cfg.temp_path,
                                       log_file=cfg.log_path / "images.log"))
        except (ValueError, KeyError, FileNotFoundError, ImageError) as e:
            raise typer.Exit(_fail(e.args[0] if isinstance(e, KeyError) and e.args else str(e)))
        paths, info, notes = [p.path for p in res.pictures], (res.runner, res.seed, res.seconds), res.notes
    else:
        if r.status_code != 200:
            try:
                msg = r.json()["error"]["message"]
            except Exception:
                msg = r.text
            raise typer.Exit(_fail(f"{r.status_code}: {msg}"))
        d = r.json()
        paths, info, notes = [Path(x["path"]) for x in d["data"]], (d["runner"], d["seed"], d["seconds"]), d.get("notes") or []
    typer.echo(f"{model} on {info[0]}, seed {info[1]}, {info[2]:.1f} s")
    for note in notes:
        typer.echo(f"note: {note}")
    for i, p in enumerate(paths):
        typer.echo(str(p))
        if output:
            dest = output if len(paths) == 1 else output.with_name(f"{output.stem}-{i + 1}{output.suffix}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            typer.echo(f"  -> {dest}")


def _fail(msg: str) -> int:
    typer.echo(msg, err=True)
    return 1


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
        if spec.path is not None:
            typer.echo(f"{mid}: a file on disk, nothing to download")
        else:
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
    cfg = _config(config)
    try:
        r = httpx.get(f"http://{cfg.host}:{cfg.port}/hotseat/status", timeout=5)
    except httpx.HTTPError as e:
        typer.echo(f"Hotseat not reachable on {cfg.host}:{cfg.port}: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(r.json(), indent=2))


runners_app = typer.Typer(no_args_is_help=True, add_completion=False,
                          help="llama-server builds (runners): list, check, install, rebuild, tidy, rename, benchmark.")
app.add_typer(runners_app, name="runners")


def _probe(cfg):
    from .runners import RunnerProbe
    return RunnerProbe(cfg.runner_info_file)


@runners_app.command("list")
def runners_list(config: Optional[Path] = ConfigOpt,
                 refresh: bool = typer.Option(False, help="Ask each program for its version again.")):
    """Runners, their version and backend, and the models that start on them."""
    from .runner_tools import in_runners_dir, runner_rows
    cfg, reg = _load(config)
    default = cfg.default_runner or "default"
    rows = runner_rows(cfg, reg, _probe(cfg), refresh)
    w = max([20, *(len(r.name) for r in rows)])
    for r in rows:
        mark = "*" if r.name == default else " "
        state = f"{r.version or '?'} {r.backend}".strip() if r.available == "yes" else f"unavailable: {r.available}"
        typer.echo(f"{mark} {r.name:<{w}} {r.kind:<13} {state}")
        if r.program:
            away = "" if r.name not in cfg.runners or in_runners_dir(cfg, r.program) \
                else "   (outside the runners folder: hotseat runners tidy)"
            typer.echo(f"  {'':<{w}} {r.program}{away}")
        if r.models:
            typer.echo(f"  {'':<{w}} models: {', '.join(r.models)}")
    typer.echo(f"(* the default runner; runners folder: {cfg.runners_path})")


@runners_app.command("check")
def runners_check(config: Optional[Path] = ConfigOpt):
    """Which runner each model starts on, and flags of its args that runner doesn't know."""
    from .runner_tools import check_models
    cfg, reg = _load(config)
    bad = False
    rows = check_models(cfg, reg, _probe(cfg))
    wm, wr = max([24, *(len(r[0]) for r in rows)]), max([20, *(len(r[1]) for r in rows)])
    for model, runner, dropped, problem in rows:
        line = f"{model:<{wm}} {runner:<{wr}}"
        if problem:
            bad = True
            line += f" PROBLEM: {problem}"
        elif dropped:
            line += f" left out: {' '.join(dropped)}"
        typer.echo(line)
    raise typer.Exit(1 if bad else 0)


@runners_app.command("install")
def runners_install(
    kind: str = typer.Argument(..., help="llama.cpp, ik_llama.cpp or llamafile"),
    tag: str = typer.Option("latest", help="A release tag (e.g. b13171) for projects that publish builds; "
                                           "a branch, tag or commit for ones built from source."),
    build: Optional[str] = typer.Option(None, help="Which build: a release's (e.g. win-cuda-12.4-x64, win-vulkan-x64) "
                                                    "or, from source, cpu / cuda / vulkan. Leave out to list them."),
    name: Optional[str] = typer.Option(None, help="Runner name (default e.g. llama.cpp-b13171-cuda-12.4)."),
    patch: list[Path] = typer.Option(None, "--patch", help="A local patch (unified diff) to apply to the source "
                                                            "before building; repeat for several. Builds only."),
    config: Optional[Path] = ConfigOpt,
):
    """Get a runner and add it to hotseat.yaml: an official release build when the project publishes
    them for this system (SHA-256 checked), otherwise built here from the project's source."""
    from .config import default_config_path
    from .runner_tools import SOURCES, get_runner, plan, register
    if kind not in SOURCES:
        raise typer.BadParameter(f"kind: one of {', '.join(SOURCES)}")
    cfg = _config(config)
    try:
        with httpx.Client(timeout=30) as c:
            p = plan(cfg, kind, tag, c)
    except (ValueError, RuntimeError, httpx.HTTPError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if build is None:
        typer.echo(f"{kind}: {p.note}")
        typer.echo(f"{'download' if p.method == 'download' else 'build'} {p.version}, one of:")
        for b in p.variants:
            typer.echo(f"  {b}")
        typer.echo("Get one with --build <name>.")
        return
    try:
        runner_name, exe, desc = get_runner(cfg, kind, tag, build, name, echo=typer.echo, patches=patch or [])
    except (ValueError, FileExistsError, FileNotFoundError, RuntimeError, httpx.HTTPError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    hotseat_yaml = Path(config) if config else default_config_path()
    register(hotseat_yaml, runner_name, exe, kind, desc)
    typer.echo(f"added runner {runner_name!r} to {hotseat_yaml}. Use it with `runner: {runner_name}` on a model, "
               f"or compare: hotseat runners bench <model> --runner {runner_name}")


@runners_app.command("rebuild")
def runners_rebuild(
    runner: str = typer.Argument(..., help="A runner built here from source (see `hotseat runners list`)."),
    latest: bool = typer.Option(False, "--latest", help="Build the newest source as a new runner, instead of "
                                                        "the same commit again in place."),
    ref: Optional[str] = typer.Option(None, help="Build this branch, tag or commit as a new runner."),
    name: Optional[str] = typer.Option(None, help="Name for the new runner (default: this one's, with the new "
                                                  "build number)."),
    switch: bool = typer.Option(True, help="With --latest/--ref: move the models that use this runner to the "
                                           "new one."),
    config: Optional[Path] = ConfigOpt,
):
    """Build a runner again from its recipe (source, build type and local patches): the same commit with
    today's build tools, or a newer commit as a new runner that keeps this one's args and environment."""
    from .config import default_config_path
    from .runner_build import PatchError, rebuild
    from .runner_tools import register, switch_models
    cfg = _config(config)
    try:
        r = cfg.runner(runner)
    except (KeyError, FileNotFoundError) as e:
        raise typer.BadParameter(str(e))
    if r is None:
        raise typer.BadParameter(f"runner {runner!r} has no program on this system")
    old_kind = cfg.runners[runner].kind
    try:
        with httpx.Client(timeout=httpx.Timeout(30, read=300)) as c:
            got, exe, desc = rebuild(cfg, runner, Path(r.program).parent, ref or ("latest" if latest else ""), name,
                                     echo=typer.echo, client=c)
    except (ValueError, PatchError, FileExistsError, FileNotFoundError, RuntimeError, httpx.HTTPError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if got == runner:
        typer.echo(f"rebuilt {runner} in place")
        return
    hotseat_yaml = Path(config) if config else default_config_path()
    register(hotseat_yaml, got, exe, old_kind, desc, like=runner)
    typer.echo(f"added runner {got!r} (with {runner}'s args and environment) to {hotseat_yaml}")
    if switch:
        moved = switch_models(hotseat_yaml, runner, got)
        typer.echo(f"models now on {got}: {', '.join(moved)}" if moved else f"no model used {runner}")


@runners_app.command("tidy")
def runners_tidy(config: Optional[Path] = ConfigOpt):
    """Put this system's runners in the runners folder, each in its own folder, with absolute paths: a
    runner that lives elsewhere (e.g. one installed by winget) is copied in; the original stays."""
    from .config import default_config_path
    from .runner_tools import tidy
    cfg = _config(config)
    try:
        done = tidy(cfg, Path(config) if config else default_config_path(), echo=typer.echo)
    except (ValueError, FileExistsError, OSError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    for line in done:
        typer.echo(line)
    typer.echo("nothing to change" if not done else f"runners folder: {cfg.runners_path}")


@runners_app.command("rename")
def runners_rename(old: str = typer.Argument(..., help="The runner's name."),
                   new: str = typer.Argument(..., help="Its new name."),
                   config: Optional[Path] = ConfigOpt):
    """Rename a runner everywhere: hotseat.yaml, the models that use it (runner, vision_runner,
    runner_args) and its folder in the runners folder."""
    from .config import default_config_path
    from .runner_tools import rename_runner
    cfg = _config(config)
    try:
        done = rename_runner(cfg, Path(config) if config else default_config_path(), old, new)
    except (KeyError, ValueError, FileExistsError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    for line in done:
        typer.echo(line)


@runners_app.command("bench")
def runners_bench(
    model: str = typer.Argument(..., help="Model id to measure."),
    runner: list[str] = typer.Option(None, "--runner", "-r", help="Runner name (repeat to compare); default: the model's."),
    prompt_chars: int = typer.Option(12000, help="Prompt size in characters (~4 per token)."),
    rounds: int = typer.Option(1, help="Run every runner this many times."),
    out: Optional[Path] = typer.Option(None, help="Also append the results (JSON lines) to this file."),
    force: bool = typer.Option(False, help="Run even if Hotseat is serving (the two would share the GPU)."),
    config: Optional[Path] = ConfigOpt,
):
    """Start the model on each runner in turn and measure load time, prompt and generation speed."""
    from .config import PROJECT_ROOT
    from .runner_tools import bench, bench_prompt
    cfg, reg = _load(config)
    if not force:
        try:
            st = httpx.get(f"http://{cfg.host}:{cfg.port}/hotseat/status", timeout=3).json()
            if st.get("main") or st.get("router"):
                typer.echo("Hotseat is serving models on this machine; stop it first (or pass --force).", err=True)
                raise typer.Exit(1)
        except httpx.HTTPError:
            pass
    spec = reg.get(model)
    files = ensure_downloaded(spec, cfg.models_path, allow_download=False)
    from .downloader import ModelFiles
    files = ModelFiles(files.model, None)            # text only, as most requests are
    runners = [cfg.runner(n) for n in runner] if runner else cfg.runners_for(spec)[:1]
    if any(r is None for r in runners):
        raise typer.BadParameter("a runner has no program for this system")
    results = asyncio.run(bench(cfg, spec, files, runners, _probe(cfg), bench_prompt(PROJECT_ROOT, prompt_chars), rounds,
                                echo=lambda line: None))
    w = max([20, *(len(r["runner"]) for r in results)])
    typer.echo(f"{'runner':<{w}} {'version':<20} {'backend':<7} {'load':>6} {'prompt t/s':>10} {'gen t/s':>8}  notes")
    for r in results:
        notes = r.get("error") or (f"left out: {' '.join(r['left_out'])}" if r["left_out"] else "")
        typer.echo(f"{r['runner']:<{w}} {r['version'] or '?':<20} {r['backend']:<7} {r.get('load_s', '-'):>6} "
                   f"{r.get('prompt_tps', '-'):>10} {r.get('gen_tps', '-'):>8}  {notes}")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    app()


@app.command()
def gui(
    workspace: Optional[Path] = typer.Argument(None, help="Folder the model may read and change."),
    url: Optional[str] = typer.Option(None, help="Hotseat URL (default: $HOTSEAT_URL, else host/port from hotseat.yaml)."),
    no_start: bool = typer.Option(False, "--no-start", help="Don't start Hotseat if it isn't running."),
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

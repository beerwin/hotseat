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


def _running(cfg) -> Optional[dict]:
    """The status of a Hotseat running at this workspace's address; None when there is none."""
    host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::", "") else cfg.host
    try:
        st = httpx.get(f"http://{host}:{cfg.port}/hotseat/status", timeout=2).json()
    except (httpx.HTTPError, ValueError):
        return None
    if not isinstance(st, dict):
        return None
    try:
        ours = bool(st.get("settings")) and Path(st["settings"]).samefile(cfg._config_file)
    except OSError:
        ours = False
    return {**st, "url": f"http://{host}:{cfg.port}", "ours": ours}


TaskOpt = typer.Option(None, "--for", help="What `auto` should take the model for: vision, audio, code, reasoning or chat "
                                           "(can be repeated).")


@app.command("add")
def add_model(
    model: str = typer.Argument(..., help="A GGUF model on Hugging Face (owner/repo, owner/repo/file.gguf or its "
                                          "address), or a .gguf file here."),
    tasks: Optional[list[str]] = TaskOpt,
    quant: Optional[str] = typer.Option(None, help="The quantization, e.g. Q5_K_M (default: a 4-bit one, Q4_K_M first)."),
    id_: Optional[str] = typer.Option(None, "--id", help="Its name in Hotseat (default: from the repository's)."),
    senses: bool = typer.Option(True, help="Also get the file it sees (or hears) with, if it has one."),
    download: bool = typer.Option(True, help="Download it now."),
    test: bool = typer.Option(True, help="Start it once and ask it a question (with a picture, if it sees)."),
    config: Optional[Path] = ConfigOpt,
):
    """Add a chat, vision or audio model to models.yaml and download it. Its own header says what it can do and how much
    memory it needs; its scores start low, so `auto` takes it only where nothing else fits, or for the tasks given
    with --for."""
    from . import model_setup as setup
    cfg, reg = _load(config)
    try:
        for t in tasks or []:
            if t not in setup.TASKS:
                raise ValueError(f"--for {t}: use {', '.join(setup.TASKS)}")
        with httpx.Client(timeout=httpx.Timeout(30, read=120)) as client:
            found = setup.find(model, cfg, client, quant=quant, vision_file=senses)
        e = found.entry
        for t in tasks or []:
            if t in setup.NEEDS_FILE and t not in e["capabilities"]:
                raise ValueError(f"{model} can't {'see images' if t == 'vision' else 'hear'}")
        typer.echo(f"{e.get('repo') or Path(e['path']).parent}: {e.get('file') or Path(e['path']).name}"
                   + (f" + {Path(m).name}" if (m := e.get("mmproj") or e.get("mmproj_path")) else "") + f", {found.size_mb / 1024:.1f} GB")
        mid, new = setup.add(cfg, reg, e, id_)
        reg = load_registry(cfg.registry_path)
        spec = reg.get(mid)
        if new:
            typer.echo(f"{cfg.registry_path}: added {mid}; runs {found.how}, context {spec.ctx}, about {spec.vram_mb} MB of "
                       f"GPU memory (an estimate)")
            typer.echo("  can do: " + " ".join(f"{k}:{v}" for k, v in spec.capabilities.items()))
        else:
            typer.echo(f"{mid} is already in {cfg.registry_path}; its settings are kept")
        for note in found.notes:
            typer.echo(f"  note: {note}")
        if download:
            ensure_downloaded(spec, cfg.models_path, allow_download=True)
            typer.echo(f"  -> {expected_files(spec, cfg.models_path).model}")
        if tasks:
            for line in setup.use(cfg, reg, mid, tasks):
                typer.echo(f"  {line}")
    except Exception as e:      # no network, no such model, a broken models.yaml
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    ok = not (download and test) or _try_models(cfg, [mid])
    typer.echo(f"Use it by name ({mid})" + ("" if tasks else f", or let `auto` take it: `hotseat use {mid} --for "
               f"{'vision' if spec.has('vision') else 'chat'}`") + ". Restart Hotseat if it is running.")
    if not ok:
        raise typer.Exit(1)


@app.command("use")
def use_model(
    model: Optional[str] = typer.Argument(None, help="A model of models.yaml; leave it out to see which is used for what."),
    tasks: Optional[list[str]] = TaskOpt,
    config: Optional[Path] = ConfigOpt,
):
    """Choose which model `auto` takes for images, audio, code, reasoning or chat (through the scores in models.yaml)."""
    from . import model_setup as setup
    cfg, reg = _load(config)
    if model is None:
        for task, mid in setup.in_use(cfg, reg).items():
            others = [m.id for m in reg.main_models() if m.id != mid and is_downloaded(m, cfg.models_path)
                      and (m.has(task) or task not in setup.NEEDS_FILE)]
            typer.echo(f"{task:<10} {mid or 'no downloaded model can'}" + (f"   (also: {', '.join(others)})" if others else ""))
        return
    if not tasks:
        raise typer.BadParameter(f"say what for: --for {', '.join(setup.TASKS)}")
    try:
        spec = reg.models.get(model)
        if spec is not None and not is_downloaded(spec, cfg.models_path):
            raise ValueError(f"{model} is not downloaded; first run `hotseat pull {model}`")
        if spec is not None and spec.vram_mb > cfg.vram_budget_mb:
            raise ValueError(f"{model} needs {spec.vram_mb} MB of GPU memory, more than vram_budget_mb ({cfg.vram_budget_mb}), "
                             "so `auto` never takes it")
        changed = setup.use(cfg, reg, model, tasks)
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    reg = load_registry(cfg.registry_path)
    for line in changed:
        typer.echo(line)
    spec = reg.get(model)
    if not spec.has("tools"):
        typer.echo("note: it can't use tools, so requests that bring tools (the client's chats) go to another model")
    typer.echo(f"{model} is used for {', '.join(tasks)}." + (" Restart Hotseat if it is running." if changed else " Nothing to change."))


def _try_models(cfg, ids: list[str]) -> bool:
    """Start each model and ask it something; False if one failed. Not next to a running Hotseat (one GPU)."""
    from .model_setup import try_model
    if _running(cfg):
        typer.echo("  not tried: Hotseat is running and has the GPU; stop it and run `hotseat check " + " ".join(ids) + "`")
        return True
    reg, good = load_registry(cfg.registry_path), True
    for mid in ids:
        try:
            t = asyncio.run(try_model(cfg, reg, reg.get(mid)))
        except Exception as e:      # it doesn't start here, crashed, isn't downloaded
            typer.echo(f"  {mid}: test failed: {e}", err=True)
            good = False
            continue
        what = "shown a red picture, " if reg.get(mid).has("vision") else ""
        answer = " ".join(t.answer.split())[:80]
        typer.echo(f"  {mid}: {'works' if t.ok else 'runs, but the answer looks wrong'} on {t.runner} ({what}it says {answer!r})")
        good = good and t.ok
    return good


@app.command("check")
def check_models(ids: Optional[list[str]] = typer.Argument(None, help="Model ids (default: every downloaded one)."),
                 config: Optional[Path] = ConfigOpt):
    """Start models one by one and ask each a question, with a picture if it sees."""
    cfg, reg = _load(config)
    for mid in ids or []:
        if mid not in reg:
            raise typer.BadParameter(f"unknown model {mid!r}; known: {', '.join(reg.models)}")
    ids = ids or [m.id for m in reg.main_models() if is_downloaded(m, cfg.models_path)]
    if not ids:
        raise typer.Exit(_fail("no downloaded models; get one with `hotseat pull` or `hotseat add`"))
    if not _try_models(cfg, ids):
        raise typer.Exit(1)


images_app = typer.Typer(invoke_without_command=True, help="Image models (images.yaml): list them, install one.")
app.add_typer(images_app, name="images")


@images_app.callback()
def list_images(ctx: typer.Context, config: Optional[Path] = ConfigOpt):
    """List image models (images.yaml): the runner each uses here and whether its files are present. `images install`
    adds one."""
    from .images import load_images
    if ctx.invoked_subcommand:
        return
    cfg = _config(config)
    s = load_images(cfg.images_path)
    if not s.models:
        typer.echo(f"no image models ({cfg.images_path}); get one with `hotseat images install`")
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


def _try_image(cfg, model_id: str) -> Optional[str]:
    """Make a small picture: None when it works, else what went wrong. Through the running Hotseat, which frees the
    GPU for it, when that is this workspace's."""
    from .image_setup import is_blank, test_request, try_model
    from .images import load_images
    live = _running(cfg)
    try:
        if live and live["ours"]:
            req = test_request(load_images(cfg.images_path).get(model_id).steps)
            r = httpx.post(live["url"] + "/v1/images/generations", timeout=httpx.Timeout(10, read=None), json={
                "model": model_id, "prompt": req.prompt, "size": f"{req.width}x{req.height}", "steps": req.steps,
                "seed": req.seed, "response_format": "url"})
            if r.status_code != 200:
                return r.json()["error"]["message"]
            d = r.json()
            made = Path(d["data"][0]["path"])
            data, runner, seconds = made.read_bytes(), d["runner"], d["seconds"]
            made.unlink()
        else:
            res = asyncio.run(try_model(cfg, model_id))
            data, runner, seconds = res.pictures[0].data, res.runner, res.seconds
    except Exception as e:
        return str(e) or type(e).__name__
    if is_blank(data):
        return f"{runner} made a blank picture"
    typer.echo(f"  test picture: works ({runner}, 512x512, {seconds:.1f} s)")
    return None


@images_app.command("install")
def images_install(
    ctx: typer.Context,
    model: str = typer.Argument("sd-turbo", help="sd-turbo (5.2 GB, fast), sdxl (7.3 GB, better and slower), or a Stable "
                                                 "Diffusion 1.x / 2.x / SDXL checkpoint: a file here, or one on Hugging Face "
                                                 "(its address or owner/repo/file)."),
    build: Optional[str] = typer.Option(None, help="The stable-diffusion.cpp build: vulkan, cpu, cuda12, … (default: "
                                                   "vulkan with a GPU, else cpu). An unknown name lists them."),
    tag: Optional[str] = typer.Option(None, help="A stable-diffusion.cpp release, or latest (default: the program that is "
                                                 "here, else the latest)."),
    program: Optional[Path] = typer.Option(None, help="Use this sd-cli instead of downloading one."),
    like: Optional[str] = typer.Option(None, help="What a checkpoint is, if it isn't recognized: sd1.5, sd2 or sdxl."),
    test: bool = typer.Option(True, help="Make a small picture at the end."),
    config: Optional[Path] = ConfigOpt,
):
    """Set up an image model: stable-diffusion.cpp (an official release build, SHA-256 checked) and the model's files,
    listed in images.yaml and tried once. What is already here is kept, so it can be run again, also to add another
    model."""
    from . import image_setup as setup
    cfg = _config(config or (ctx.parent.params.get("config") if ctx.parent else None))
    if like and like not in setup.KINDS:
        raise typer.BadParameter(f"--like: {', '.join(setup.KINDS)}")
    try:
        with httpx.Client(timeout=httpx.Timeout(30, read=300)) as client:
            p = setup.plan(model, like, client)            # first: refuses what can't run before downloading
            for note in p.notes:
                typer.echo(f"{p.id}: {note}")
            runner, used = None, build or ""
            if program is not None:
                exe = program.expanduser().resolve()
                if not exe.is_file():
                    raise FileNotFoundError(f"{exe} does not exist")
                runner = "stable-diffusion.cpp-own"
                setup.put_runner(cfg.images_path, runner, exe, "a build of your own")
            elif not (build or tag) and (runner := setup.installed_runner(cfg)):
                typer.echo(f"stable-diffusion.cpp: using {runner} (--tag latest gets the newest)")
            else:
                runner, exe, used = setup.get_program(cfg, tag or "latest", build, typer.echo, client)
                setup.put_runner(cfg.images_path, runner, exe, f"{used} build (official release)")
            files = setup.get_files(cfg, p, typer.echo)
            model_id = setup.put_model(cfg.images_path, p, files, runner)
            if build or tag or program:                    # asked for: the first choice, also of a model that was there
                setup.put_runner(cfg.images_path, runner, exe, "", model_id)
            typer.echo(f"{cfg.images_path}: {model_id} on {runner}")
            problem = _try_image(cfg, model_id) if test else None
            if problem and used == "vulkan" and not build:         # no build was asked for: the CPU one always runs
                typer.echo(f"  it doesn't work on the GPU here ({problem.splitlines()[-1]}); getting the CPU build")
                runner, exe, _ = setup.get_program(cfg, tag or "latest", "cpu", typer.echo, client)
                setup.put_runner(cfg.images_path, runner, exe, "cpu build (official release)", model_id)
                problem = _try_image(cfg, model_id)
    except Exception as e:      # no network, no such build or model, a broken images.yaml
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if problem:
        typer.echo(f"  test picture failed: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo(f"Make a picture: hotseat image {model_id} \"a red fox in fresh snow\", or pick {model_id} in the client's model "
               "box (restart the client if it is open).")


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
        full = res.full_prompt
    else:
        if r.status_code != 200:
            try:
                msg = r.json()["error"]["message"]
            except Exception:
                msg = r.text
            raise typer.Exit(_fail(f"{r.status_code}: {msg}"))
        d = r.json()
        paths, info, notes = [Path(x["path"]) for x in d["data"]], (d["runner"], d["seed"], d["seconds"]), d.get("notes") or []
        full = d["data"][0].get("revised_prompt") if d["data"] else ""
    typer.echo(f"{model} on {info[0]}, seed {info[1]}, {info[2]:.1f} s")
    if full:
        typer.echo(f"full prompt: {full}")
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


speech_app = typer.Typer(no_args_is_help=True, help="Speech recognition (whisper.cpp): install it, check it.")
app.add_typer(speech_app, name="speech")


def _try_speech(cfg, settings, model_id: str) -> bool:
    from .speech import SpeechError
    from .speech_setup import try_model
    try:
        t = asyncio.run(try_model(settings, model_id, cfg))
    except (SpeechError, OSError) as e:
        typer.echo(f"  test run failed: {e}", err=True)
        return False
    typer.echo(f"  test run: works ({t.runner}, {t.seconds:.1f} s)")
    return True


def _proofreader(reg, name: Optional[str]) -> Optional[str]:
    if name == "none":
        return ""
    known = [m.id for m in reg.main_models()]
    if name and name not in known and name != "auto" and not name.startswith("auto:"):
        raise typer.BadParameter(f"--proofread-with: unknown model {name!r}; known: {', '.join(known)}")
    return name


@speech_app.command("use")
def speech_use(
    model: Optional[str] = typer.Argument(None, help="A speech model of speech.yaml; leave it out to list them."),
    proofread_with: Optional[str] = typer.Option(None, help="Also set the language model that corrects its misheard "
                                                            "words: a model id, auto:chat or none."),
    config: Optional[Path] = ConfigOpt,
):
    """Choose the speech model in use among the installed ones."""
    from .speech import load_speech
    from .speech_setup import choose
    cfg, reg = _load(config)
    settings = load_speech(cfg.speech_path)
    if model is None:
        if not settings.models:
            typer.echo("no speech models; get one with `hotseat speech install`")
            raise typer.Exit(1)
        used = settings.pick(None).id
        for m in settings.models.values():
            typer.echo(f"{'*' if m.id == used else ' '} {m.id}  corrected by {m.proofread_with or 'nothing'}"
                       + (f"  ({p})" if (p := settings.problem(m)) else ""))
        typer.echo("(* in use)")
        return
    model = model if model in settings.models or f"whisper-{model}" not in settings.models else f"whisper-{model}"
    reader = _proofreader(reg, proofread_with)
    try:
        choose(cfg.speech_path, model, {model: reader} if reader is not None else None)
    except KeyError as e:
        typer.echo(f"error: {e.args[0]}. Get more with `hotseat speech install --model …`", err=True)
        raise typer.Exit(1)
    settings = load_speech(cfg.speech_path)
    typer.echo(f"using {model}, corrected by {settings.models[model].proofread_with or 'nothing'}")
    if problem := settings.problem(settings.models[model]):
        typer.echo(f"but it can't run here: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo("Restart the desktop client if it is open.")


@speech_app.command("install")
def speech_install(
    model: str = typer.Option("large-v3-turbo", help="The Whisper model: large-v3-turbo (1.6 GB), large-v3, medium, "
                                                     "small, base, … (the ggml files of ggerganov/whisper.cpp). Or a "
                                                     "file here, or one on Hugging Face (its address or "
                                                     "owner/repo/file), in whisper.cpp's format."),
    build: Optional[str] = typer.Option(None, help="The whisper.cpp build, e.g. win-cuda-12.4.0-x64 (default: the CPU "
                                                   "build). An unknown name lists them."),
    tag: str = typer.Option("latest", help="A whisper.cpp release, e.g. b5907."),
    program: Optional[Path] = typer.Option(None, help="Use this whisper-cli instead of downloading one."),
    proofread_with: Optional[str] = typer.Option(None, help="The language model that corrects misheard words: a model "
                                                            "id, auto:chat (default: Hotseat's choice) or none."),
    ffmpeg: bool = typer.Option(True, help="Offer to install ffmpeg when it is missing (winget, Homebrew)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Install ffmpeg without asking."),
    config: Optional[Path] = ConfigOpt,
):
    """Set up speech recognition: whisper.cpp (an official release build, SHA-256 checked), a Whisper model and
    ffmpeg, listed in speech.yaml and tried once. The model becomes the one in use. What is already here is kept,
    so it can be run again, also to add another model."""
    import sys

    from .client.media import INSTALL_HINT, ffmpeg_path
    from .speech import load_speech
    from .speech_setup import add_to_yaml, ffmpeg_command, get_model, get_whisper, install_ffmpeg, is_gpu
    cfg, reg = _load(config)
    proofread_with = _proofreader(reg, proofread_with)
    try:
        if program is not None:
            exe = program.expanduser().resolve()
            if not exe.is_file():
                raise FileNotFoundError(f"{exe} does not exist")
            runner, gpu = "whisper.cpp-own", is_gpu(build or "")
        else:
            with httpx.Client(timeout=httpx.Timeout(30, read=300)) as client:
                runner, exe, gpu = get_whisper(cfg, tag, build, typer.echo, client)
        model_id, model_file = get_model(cfg, model, typer.echo)
        model_id = add_to_yaml(cfg.speech_path, runner, exe, gpu, model_id, model_file, proofread_with)
        settings = load_speech(cfg.speech_path)
    except Exception as e:      # no network, no such build or model, a broken speech.yaml
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{cfg.speech_path}: {model_id} on {runner}, corrected by "
               f"{settings.models[model_id].proofread_with or 'nothing'}")
    ok = _try_speech(cfg, settings, model_id)
    if ffmpeg_path():
        typer.echo("ffmpeg: found")
    else:
        command = ffmpeg_command() if ffmpeg else []
        if command and (yes or (sys.stdin.isatty() and typer.confirm(
                f"ffmpeg is missing; the client needs it for audio and video. Run `{' '.join(command)}`?", default=True))) \
                and install_ffmpeg(command):
            typer.echo("ffmpeg: installed")
        else:
            typer.echo(f"ffmpeg: missing, and the client needs it for audio and video; {INSTALL_HINT}")
    if not ok:
        raise typer.Exit(1)
    typer.echo("Restart the desktop client to get the transcribe tool.")


@speech_app.command("check")
def speech_check(config: Optional[Path] = ConfigOpt):
    """Say which speech models can run here, try each on two seconds of silence, and look for ffmpeg."""
    from .client.media import INSTALL_HINT, ffmpeg_path
    from .speech import load_speech
    cfg = _config(config)
    try:
        settings = load_speech(cfg.speech_path)
    except Exception as e:
        typer.echo(f"error: {cfg.speech_path}: {e}", err=True)
        raise typer.Exit(1)
    if not settings.models:
        typer.echo("no speech models; get one with `hotseat speech install`")
        raise typer.Exit(1)
    good = 0
    for m in settings.models.values():
        problem = settings.problem(m)
        typer.echo(f"{m.id}: {problem or settings.runner_for(m)[0]}; corrected by {m.proofread_with or 'nothing'}")
        good += not problem and _try_speech(cfg, settings, m.id)
    typer.echo("ffmpeg: " + ("found" if ffmpeg_path() else f"missing (the client needs it); {INSTALL_HINT}"))
    raise typer.Exit(0 if good and ffmpeg_path() else 1)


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

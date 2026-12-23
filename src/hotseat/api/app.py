"""FastAPI proxy: OpenAI- and Anthropic-compatible endpoints in front of the model manager."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import itertools
import json
import logging
import time
import uuid
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from ..config import HotseatConfig
from ..downloader import ModelNotDownloaded
from ..images import ImageError, ImageRequest, ImageSettings, generate, load_images
from ..manager import Lease, ModelManager
from ..speech import FORMATS, SpeechError, check_language, load_speech, to_srt, to_vtt, transcribe
from ..prompts import PromptFile, add_system_anthropic, add_system_openai
from ..registry import CAPABILITIES, Registry
from ..router import (
    BadRoute,
    NoSuitableModel,
    Router,
    features_from_anthropic,
    features_from_openai,
)
from ..router.classifier import Classifier
from .normalize import normalize_anthropic, normalize_openai

log = logging.getLogger("hotseat.api")


def error_response(fmt: str, status: int, message: str, etype: str = "api_error") -> JSONResponse:
    if fmt == "anthropic":
        body = {"type": "error", "error": {"type": etype, "message": message}}
    else:
        body = {"error": {"message": message, "type": etype}}
    return JSONResponse(body, status_code=status)


class UpstreamError(Exception):
    def __init__(self, status: int, message: str, etype: str = "api_error"):
        super().__init__(message)
        self.status, self.message, self.etype = status, message, etype


# SSE keepalives: Anthropic clients skip `ping` events; OpenAI clients ignore comment lines.
_PING = {
    "anthropic": b'event: ping\ndata: {"type": "ping"}\n\n',
    "openai": b": keepalive\n\n",
}


def _sse_error(fmt: str, message: str, etype: str = "api_error") -> bytes:
    if fmt == "anthropic":
        data = {"type": "error", "error": {"type": etype, "message": message}}
        return f"event: error\ndata: {json.dumps(data)}\n\n".encode()
    return f"data: {json.dumps({'error': {'message': message, 'type': etype}})}\n\n".encode()


async def keepalive_stream(
    fmt: str,
    open_upstream: Callable[[], Awaitable[tuple[Lease, httpx.Response]]],
    mgr: ModelManager,
    interval: float,
) -> AsyncIterator[bytes]:
    """Relay a backend SSE stream, sending a keepalive whenever it has been silent for `interval`
    seconds, including before it starts (model load, prompt processing). Keepalives only go
    between events, never inside one. Errors after the 200 is sent become SSE error events."""
    ping = _PING[fmt]
    start = asyncio.ensure_future(open_upstream())
    lease: Lease | None = None
    resp: httpx.Response | None = None
    nxt: asyncio.Future | None = None
    try:
        while not (await asyncio.wait({start}, timeout=interval))[0]:
            yield ping
        try:
            lease, resp = start.result()
        except UpstreamError as e:
            yield _sse_error(fmt, e.message, e.etype)
            return
        if resp.status_code != 200:
            text = (await resp.aread()).decode("utf-8", "replace")
            try:
                err = json.loads(text).get("error", {})
                message = err.get("message", text) if isinstance(err, dict) else str(err)
            except (ValueError, AttributeError):
                message = text
            yield _sse_error(fmt, f"backend returned {resp.status_code}: {message}"[:2000])
            return
        chunks = resp.aiter_raw().__aiter__()
        tail = b"\n\n"
        while True:
            nxt = nxt or asyncio.ensure_future(chunks.__anext__())
            if not (await asyncio.wait({nxt}, timeout=interval))[0]:
                if tail.endswith(b"\n\n"):
                    yield ping
                continue
            try:
                chunk = nxt.result()
            except StopAsyncIteration:
                break
            except httpx.HTTPError as e:  # the backend died mid-answer: say why, from its log
                detail = await mgr.failure_detail(lease.model_id, e)
                log.error("%s backend error: %s", lease.model_id, detail)
                yield _sse_error(fmt, f"{lease.model_id} backend error: {detail}")
                return
            nxt = None
            if chunk:
                tail = (tail + chunk)[-2:]
                yield chunk
    finally:
        if nxt is not None:
            if not nxt.done():
                nxt.cancel()
            elif not nxt.cancelled():
                nxt.exception()  # mark it retrieved (e.g. StopAsyncIteration when the client left at the end)
        if start.done():
            if lease is None and not start.cancelled() and start.exception() is None:
                lease, resp = start.result()
            # Shielded: if the client disconnected, this task is being cancelled, but the backend
            # response must still be closed and the lease released.
            await asyncio.shield(asyncio.ensure_future(_close(mgr, lease, resp)))
        else:
            # Client left while the model was loading: let the load finish, then free the lease.
            start.add_done_callback(_release_when_done(mgr))


async def _close(mgr: ModelManager, lease: Lease | None, resp: httpx.Response | None) -> None:
    if resp is not None:
        await resp.aclose()
    if lease is not None:
        await mgr.release(lease)


def _release_when_done(mgr: ModelManager):
    def callback(task: asyncio.Future) -> None:
        if not task.cancelled() and task.exception() is None:
            asyncio.ensure_future(_close(mgr, *task.result()))
    return callback


def _quiet_connection_resets(loop: asyncio.AbstractEventLoop, context: dict) -> None:
    """Windows' proactor loop logs a traceback whenever a client resets its socket (curl health
    checks do). Nothing is wrong when that happens, so don't log it."""
    if isinstance(context.get("exception"), ConnectionResetError):
        return
    loop.default_exception_handler(context)


def create_app(cfg: HotseatConfig, registry: Registry, *, manager: ModelManager | None = None,
               images: Callable[[], ImageSettings] | None = None) -> FastAPI:
    # Image models are read from images.yaml for every request, so edits apply without a restart.
    image_settings = images or (lambda: load_images(cfg.images_path))
    # System prompts (prompts.yaml) are read again when the file changes, so edits apply at once too.
    prompt_file = PromptFile(cfg.prompts_path)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        asyncio.get_running_loop().set_exception_handler(_quiet_connection_resets)
        http = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=60, pool=None))
        cfg.ensure_dirs()
        mgr = manager or ModelManager(cfg, registry)
        classifier = Classifier(mgr, http, cfg.classifier_timeout_s) if cfg.classifier else None
        app.state.http = http
        app.state.manager = mgr
        app.state.router = Router(cfg, registry, mgr, classifier)
        await mgr.start()
        try:
            yield
        finally:
            await mgr.shutdown()
            await http.aclose()

    app = FastAPI(title="hotseat", lifespan=lifespan)

    @app.middleware("http")
    async def old_paths(request: Request, call_next):
        """/harness/... (the project's old name) still works: scripts and clients written for it."""
        if request.scope["path"].startswith("/harness/"):
            request.scope["path"] = "/hotseat/" + request.scope["path"][len("/harness/"):]
        return await call_next(request)
    dump_seq = itertools.count(1)

    def dump(path: str, body: dict) -> None:
        if cfg.dump_dir is None:
            return
        d = cfg.resolve(cfg.dump_dir)
        d.mkdir(parents=True, exist_ok=True)
        name = f"{time.strftime('%H%M%S')}-{next(dump_seq):04d}-{path.strip('/').replace('/', '_')}.json"
        (d / name).write_text(json.dumps(body, indent=1, ensure_ascii=False), encoding="utf-8")

    async def proxy(request: Request, path: str, fmt: str) -> Response:
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except ValueError as e:
            return error_response(fmt, 400, f"invalid JSON body: {e}", "invalid_request_error")
        dump(path, body)

        features = (features_from_anthropic if fmt == "anthropic" else features_from_openai)(body)
        router: Router = request.app.state.router
        mgr: ModelManager = request.app.state.manager
        http: httpx.AsyncClient = request.app.state.http
        t0 = time.monotonic()
        try:
            decision = await router.decide(features)
        except (BadRoute, NoSuitableModel) as e:
            return error_response(fmt, 400, str(e), "invalid_request_error")
        log.info(
            "%s %s -> %s [%s:%s] %s (~%d tok)",
            path, features.requested_model, decision.model_id, decision.source,
            decision.capability or "-", decision.reason, features.approx_tokens,
        )
        headers = {
            "X-Hotseat-Model": decision.model_id,
            "X-Hotseat-Route": f"{decision.source}:{decision.capability or '-'}",
            # Why this model (shown in the desktop client's details); headers must be plain ASCII.
            "X-Hotseat-Reason": decision.reason.encode("ascii", "replace").decode()[:300],
        }

        normalize = normalize_anthropic if fmt == "anthropic" else normalize_openai
        upstream = dict(normalize(body), model=decision.model_id)
        # The user's system prompt for this model (or the default), after the caller's own.
        spec = registry.models.get(decision.model_id)
        extra, source = prompt_file.get().for_model(decision.model_id) if spec and spec.role == "main" else ("", "")
        if extra:
            upstream = (add_system_anthropic if fmt == "anthropic" else add_system_openai)(upstream, extra)
        headers["X-Hotseat-System-Prompt"] = source or "none"

        async def open_upstream() -> tuple[Lease, httpx.Response]:
            """Load the model and send the request. Raises UpstreamError with a status and message."""
            try:
                lease = await mgr.acquire(decision.model_id, vision=features.has_media)
            except Exception as e:
                if isinstance(e, (ModelNotDownloaded, FileNotFoundError)):   # what's missing is in the message
                    log.warning("could not load %s: %s", decision.model_id, e)
                else:
                    log.exception("could not load %s", decision.model_id)
                raise UpstreamError(503, f"could not load {decision.model_id}: {e}", "overloaded_error") from e
            wait_s = time.monotonic() - t0
            if wait_s > 1:
                log.info("%s ready after %.1fs", decision.model_id, wait_s)
            try:
                req = http.build_request("POST", lease.base_url + path, json=upstream)
                return lease, await http.send(req, stream=True)
            except httpx.HTTPError as e:
                await mgr.release(lease)
                detail = await mgr.failure_detail(decision.model_id, e)
                log.error("%s backend error: %s", decision.model_id, detail)
                raise UpstreamError(502, f"{decision.model_id} backend error: {detail}") from e

        if not body.get("stream"):
            try:
                lease, resp = await open_upstream()
            except UpstreamError as e:
                return error_response(fmt, e.status, e.message, e.etype)
            try:
                content = await resp.aread()
            finally:
                await resp.aclose()
                await mgr.release(lease)
            return Response(content, status_code=resp.status_code,
                            media_type=resp.headers.get("content-type"), headers=headers)

        # Streaming: answer at once and keep the client alive until the backend speaks.
        return StreamingResponse(
            keepalive_stream(fmt, open_upstream, mgr, cfg.stream_keepalive_s),
            media_type="text/event-stream",
            headers=headers,
        )

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await proxy(request, "/v1/chat/completions", "openai")

    @app.post("/v1/messages")
    async def messages(request: Request):
        return await proxy(request, "/v1/messages", "anthropic")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return error_response("anthropic", 400, "invalid JSON body", "invalid_request_error")
        return {"input_tokens": features_from_anthropic(body).approx_tokens}

    @app.get("/v1/models")
    async def models():
        data = [{"id": i, "object": "model", "owned_by": "hotseat"}
                for i in ["auto", *(f"auto:{c}" for c in CAPABILITIES)]]
        data += [{"id": m.id, "object": "model", "owned_by": "hotseat", "role": m.role,
                  "ctx": m.ctx, "capabilities": m.capabilities} for m in registry.models.values()]
        try:
            imgs = image_settings()
        except Exception as e:      # a broken images.yaml must not hide the language models
            log.warning("image models unavailable: %s", e)
        else:
            data += [{"id": m.id, "object": "model", "owned_by": "hotseat", "role": "image",
                      "description": m.description, "size": f"{m.width}x{m.height}", "steps": m.steps,
                      "cfg_scale": m.cfg_scale, "negative_prompt": m.uses_negative(),
                      "default_negative_prompt": m.negative_prompt, "prompt_template": m.prompt_template}
                     for m in imgs.models.values() if m.id not in registry]
        try:
            speech = load_speech(cfg.speech_path)
        except Exception as e:
            log.warning("speech models unavailable: %s", e)
        else:
            for m in speech.ordered():        # the client uses the first that is ready
                problem = speech.problem(m)
                data.append({"id": m.id, "object": "model", "owned_by": "hotseat", "role": "speech",
                             "description": m.description, "ready": not problem, "problem": problem or None,
                             "proofread_with": m.proofread_with})
        return {"object": "list", "data": data}

    jobs: dict[str, asyncio.Future] = {}      # pictures and transcripts being made (or waiting), by request id
    speech_lock = asyncio.Lock()              # one recording at a time

    async def run_job(request: Request, work, job_id, what: str):
        """Run `work`, which can take minutes: it stops when the client leaves or cancels (the program is
        killed). Returns the finished task, or the response when it was stopped."""
        task = asyncio.ensure_future(work)
        job_id = str(job_id or id(task))
        jobs[job_id] = task
        try:
            while not (await asyncio.wait({task}, timeout=1))[0]:
                if await request.is_disconnected():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await task
                    log.info("%s cancelled: the client left", what)
                    return Response(status_code=499)
        finally:
            jobs.pop(job_id, None)
        if task.cancelled():
            log.info("%s cancelled", what)
            return error_response("openai", 499, "cancelled", "cancelled")
        return task

    @app.post("/hotseat/jobs/cancel")
    @app.post("/hotseat/images/cancel")
    async def cancel_job(request: Request):
        """Stop making a picture or a transcript: {"id": the id sent with it}. Its program is killed."""
        try:
            job_id = str((await request.json())["id"])
        except (ValueError, KeyError, TypeError):
            return error_response("openai", 400, 'give {"id": ...}', "invalid_request_error")
        task = jobs.get(job_id)
        if task is None or task.done():
            return {"cancelled": False}
        task.cancel()
        return {"cancelled": True}

    @app.post("/v1/images/generations")
    async def images_generations(request: Request):
        """OpenAI's image API (prompt, n, size, response_format b64_json or url) with Hotseat's
        extras: negative_prompt, steps, cfg_scale, seed, fast (tiny decoder), runner, and id (to cancel
        it with POST /hotseat/images/cancel). Each picture is also saved in images_dir; `url` answers
        give its file:// URL, and `revised_prompt` is the full prompt when the model's prompt_template
        added to it."""
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            settings = image_settings()
            model_id = body.get("model") or next(iter(settings.models), None)
            if model_id is None:
                raise ValueError(f"no image models; add them to {cfg.images_path}")
            settings.get(model_id)
            req = ImageRequest.from_openai(body)
            fmt = body.get("response_format") or "b64_json"
            if fmt not in ("b64_json", "url"):
                raise ValueError("response_format: b64_json or url")
        except (ValueError, KeyError) as e:
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            return error_response("openai", 400, msg, "invalid_request_error")
        mgr: ModelManager = request.app.state.manager

        async def make():
            async with mgr.exclusive(f"image:{model_id}"):
                return await generate(settings, model_id, req, out_dir=cfg.images_out_path,
                                      work_dir=cfg.temp_path, log_file=cfg.log_path / "images.log")

        task = await run_job(request, make(), body.get("id"), f"image request for {model_id}")
        if isinstance(task, Response):
            return task
        try:
            result = task.result()
        except (FileNotFoundError, KeyError) as e:      # no runner here, a model file missing
            msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
            log.warning("could not make a picture with %s: %s", model_id, msg)
            return error_response("openai", 503, msg, "overloaded_error")
        except ImageError as e:
            log.error("%s", e)
            return error_response("openai", 502, str(e))
        data = []
        for p in result.pictures:
            item = {"path": str(p.path)}
            if result.full_prompt:
                item["revised_prompt"] = result.full_prompt
            if fmt == "url":
                item["url"] = p.path.resolve().as_uri()
            else:
                item["b64_json"] = base64.b64encode(p.data).decode()
            data.append(item)
        return JSONResponse({"created": int(time.time()), "data": data, "model": result.model,
                             "runner": result.runner, "seed": result.seed, "seconds": round(result.seconds, 1),
                             "negative_prompt": result.negative_prompt or None, "notes": result.notes},
                            headers={"X-Hotseat-Model": result.model, "X-Hotseat-Route": f"image:{result.runner}"})

    @app.post("/v1/audio/transcriptions")
    async def audio_transcriptions(request: Request):
        """OpenAI's transcription API (multipart form: file, model, language, prompt, temperature,
        response_format json, text, verbose_json, srt or vtt), plus id (to cancel it with
        POST /hotseat/jobs/cancel). speech.yaml is read for every request."""
        async with request.form() as form:
            try:
                upload = form.get("file")
                if upload is None or isinstance(upload, str):
                    raise ValueError("file: send the recording as a file (multipart/form-data)")
                fmt = form.get("response_format") or "json"
                if fmt not in FORMATS:
                    raise ValueError(f"response_format: one of {', '.join(FORMATS)}")
                language = check_language(form["language"]) if form.get("language") else None
                temperature = float(form["temperature"]) if form.get("temperature") else None
                settings = load_speech(cfg.speech_path)
                model = settings.pick(form.get("model"))
            except (ValueError, KeyError) as e:
                msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
                return error_response("openai", 400, msg, "invalid_request_error")
            problem = settings.problem(model)
            if problem:
                return error_response("openai", 503, problem, "overloaded_error")
            cfg.temp_path.mkdir(parents=True, exist_ok=True)
            suffix = Path(upload.filename or "").suffix.lower()
            audio = cfg.temp_path / f"upload-{uuid.uuid4().hex}{suffix if suffix[1:].isalnum() else '.wav'}"
            mgr: ModelManager = request.app.state.manager

            async def make():
                alone = mgr.exclusive(f"speech:{model.id}") if settings.runner_for(model)[1].gpu else speech_lock
                async with alone:
                    return await transcribe(settings, model, audio, work_dir=cfg.temp_path, language=language,
                                            prompt=form.get("prompt") or "", temperature=temperature,
                                            log_file=cfg.log_path / "speech.log")
            try:
                with audio.open("wb") as f:
                    while chunk := await upload.read(1 << 20):
                        f.write(chunk)
                task = await run_job(request, make(), form.get("id"), f"transcription with {model.id}")
            finally:
                audio.unlink(missing_ok=True)
        if isinstance(task, Response):
            return task
        try:
            t = task.result()
        except SpeechError as e:
            log.error("%s", e)
            return error_response("openai", 502, str(e))
        headers = {"X-Hotseat-Model": t.model, "X-Hotseat-Route": f"speech:{t.runner}"}
        if fmt in ("text", "srt", "vtt"):
            body = t.text + "\n" if fmt == "text" else to_srt(t.segments) if fmt == "srt" else to_vtt(t.segments)
            return Response(body, media_type="text/plain; charset=utf-8", headers=headers)
        out = {"text": t.text}
        if fmt == "verbose_json":
            out |= {"task": "transcribe", "language": t.language, "duration": t.duration, "model": t.model,
                    "runner": t.runner, "seconds": round(t.seconds, 1),
                    "segments": [{"id": i, "start": s.start, "end": s.end, "text": s.text}
                                 for i, s in enumerate(t.segments)]}
        return JSONResponse(out, headers=headers)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/hotseat/shutdown")
    async def shutdown(request: Request):
        """Stop Hotseat (and its models). Only from this machine; used by the desktop client
        to restart a hotseat it didn't start, after settings change."""
        client = request.client.host if request.client else ""
        if client not in ("127.0.0.1", "::1", "localhost", "testclient"):
            return error_response("openai", 403, "shutdown is only allowed from this machine", "permission_error")
        server = getattr(request.app.state, "uvicorn_server", None)
        if server is None:
            return error_response("openai", 501, "not running under `hotseat serve`")
        server.should_exit = True
        return {"status": "shutting down"}

    @app.get("/hotseat/status")
    async def status(request: Request):
        return {
            **request.app.state.manager.status(),
            "sessions": len(request.app.state.router.sessions),
            "settings": str(cfg._config_file) if cfg._config_file else None,    # which workspace this is
        }

    return app

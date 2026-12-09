"""FastAPI proxy: OpenAI- and Anthropic-compatible endpoints in front of the model manager."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from ..config import HarnessConfig
from ..manager import ModelManager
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

log = logging.getLogger("harness.api")


def error_response(fmt: str, status: int, message: str, etype: str = "api_error") -> JSONResponse:
    if fmt == "anthropic":
        body = {"type": "error", "error": {"type": etype, "message": message}}
    else:
        body = {"error": {"message": message, "type": etype}}
    return JSONResponse(body, status_code=status)


def create_app(cfg: HarnessConfig, registry: Registry, *, manager: ModelManager | None = None) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        http = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=60, pool=None))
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

    app = FastAPI(title="local-model-harness", lifespan=lifespan)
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
            "X-Harness-Model": decision.model_id,
            "X-Harness-Route": f"{decision.source}:{decision.capability or '-'}",
        }

        try:
            lease = await mgr.acquire(decision.model_id)
        except Exception as e:
            log.exception("could not load %s", decision.model_id)
            return error_response(fmt, 503, f"could not load {decision.model_id}: {e}", "overloaded_error")
        wait_s = time.monotonic() - t0
        if wait_s > 1:
            log.info("%s ready after %.1fs", decision.model_id, wait_s)

        normalize = normalize_anthropic if fmt == "anthropic" else normalize_openai
        upstream = dict(normalize(body), model=decision.model_id)
        try:
            resp = await http.send(http.build_request("POST", lease.base_url + path, json=upstream), stream=True)
        except httpx.HTTPError as e:
            await mgr.release(lease)
            await asyncio.sleep(0.5)  # let a crashing process finish exiting
            detail = mgr.crash_report(decision.model_id) or f"{type(e).__name__}: {e}"
            log.error("%s backend error: %s", decision.model_id, detail)
            return error_response(fmt, 502, f"{decision.model_id} backend error: {detail}")

        async def cleanup() -> None:
            await resp.aclose()
            await mgr.release(lease)

        media_type = resp.headers.get("content-type")
        if not body.get("stream"):
            try:
                content = await resp.aread()
            finally:
                await cleanup()
            return Response(content, status_code=resp.status_code, media_type=media_type, headers=headers)

        async def relay():
            try:
                async for chunk in resp.aiter_raw():
                    yield chunk
            finally:
                await cleanup()

        return StreamingResponse(
            relay(),
            status_code=resp.status_code,
            media_type=media_type or "text/event-stream",
            headers=headers,
            background=BackgroundTask(cleanup),  # in case the stream never starts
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
        ids = ["auto", *(f"auto:{c}" for c in CAPABILITIES), *registry.models]
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "harness"} for i in ids]}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/harness/status")
    async def status(request: Request):
        return {
            **request.app.state.manager.status(),
            "sessions": len(request.app.state.router.sessions),
        }

    return app

"""Stand-in for llama-server in tests: same CLI flags, minimal OpenAI/Anthropic endpoints.

Extra flags: --fake-fail (exit at once), --fake-startup-delay S (report "loading" for S seconds),
--fake-crash-on-request (die on the first chat request, like a GPU reset).
Request field "fake_delay" makes a completion take that many seconds (before any response bytes, as
llama-server does while it processes a prompt); "fake_status" makes it fail with that HTTP status.
The classifier request (system prompt "You route tasks...") answers with the capability named by "[cap:x]" in the prompt.
Slots: two; each request's last user text becomes slot 0's "cache". GET /slots and POST
/slots/{id}?action=save|restore work like llama-server's when --slot-save-path is given
(--fake-no-slot-save: refuse them, as llama-server does for multimodal models).
"""

import sys

# Answer the harness's runner probe at once (before the slow imports below), like llama-server does.
FAKE_FLAGS = ["-m", "--host", "--port", "-c", "-ngl", "--alias", "--jinja", "--mmproj", "--slot-save-path", "-ub", "-t",
              "--fake-fail", "--fake-startup-delay", "--fake-crash-on-request", "--fake-crash-mid-stream",
              "--fake-slow-exit", "--fake-no-slot-save", "--fake-known"]
if "--version" in sys.argv:
    print("version: 4242 (fa4e0001)\nbuilt with fake-cc for testing")
    sys.exit(0)
if "--help" in sys.argv:
    print("----- common params -----\n\n" + "\n".join(f"{f:<30} a flag" for f in FAKE_FLAGS))
    sys.exit(0)

import argparse
import asyncio
import json
import os
import re
import sys
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

p = argparse.ArgumentParser()
p.add_argument("-m")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, required=True)
p.add_argument("--alias", default="fake")
p.add_argument("--fake-fail", action="store_true")
p.add_argument("--fake-startup-delay", type=float, default=0)
p.add_argument("--fake-crash-on-request", action="store_true")
p.add_argument("--fake-crash-mid-stream", action="store_true")
# with --fake-crash-mid-stream: drop the connection first and exit this many seconds later (as a
# process does on Windows while error reporting writes its crash dump)
p.add_argument("--fake-slow-exit", type=float, default=0)
p.add_argument("--slot-save-path")
p.add_argument("--fake-no-slot-save", action="store_true")
p.add_argument("--mmproj")
args, _ = p.parse_known_args()

if args.fake_fail:
    print("fake failure: model file is broken", flush=True)
    sys.exit(3)

app = FastAPI()
started = time.monotonic()
slots = [{"id": i, "text": ""} for i in range(2)]


def remember(text: str) -> None:
    slots[0]["text"] = text


@app.get("/slots")
async def get_slots():
    return [{"id": s["id"], "n_ctx": 4096, "is_processing": False, "n_tokens": len(s["text"]),
             "fake_text": s["text"]} for s in slots]


@app.post("/slots/{slot_id}")
async def slot_action(slot_id: int, action: str, request: Request):
    if not args.slot_save_path or args.fake_no_slot_save or args.mmproj:
        return JSONResponse({"error": {"code": 501, "message": "This feature is not supported by multimodal", "type": "not_supported_error"}},
                            status_code=501)
    name = (await request.json())["filename"]
    path = os.path.join(args.slot_save_path, name)
    if action == "save":
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"text": slots[slot_id]["text"]}, f)
        n = len(slots[slot_id]["text"])
        return {"id_slot": slot_id, "filename": name, "n_saved": n, "n_written": n}
    if action == "restore":
        if not os.path.exists(path):
            return JSONResponse({"error": {"code": 400, "message": "failed to restore slot"}}, status_code=400)
        with open(path, encoding="utf-8") as f:
            slots[slot_id]["text"] = json.load(f)["text"]
        return {"id_slot": slot_id, "filename": name, "n_restored": len(slots[slot_id]["text"])}
    return JSONResponse({"error": {"code": 400, "message": "bad action"}}, status_code=400)


def last_user_text(messages) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            return " ".join(x.get("text", "") for x in c if isinstance(x, dict))
    return ""


@app.get("/health")
async def health():
    if time.monotonic() - started < args.fake_startup_delay:
        return JSONResponse({"status": "loading model"}, status_code=503)
    return {"status": "ok"}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    if args.fake_crash_on_request:
        print("ggml_vulkan: device lost", flush=True)
        os._exit(1)
    body = await request.json()
    await asyncio.sleep(float(body.get("fake_delay", 0)))
    text = last_user_text(body.get("messages", []))
    remember(text)
    first = body.get("messages", [{}])[0].get("content", "")
    if isinstance(first, str) and first.startswith("You route tasks"):  # the classifier
        m = re.search(r"\[cap:(\w+)\]", text)
        content = m.group(1) if m else "chat"
    elif text == "[echo-system]":           # what system prompt arrived, as the content
        content = json.dumps(first if body.get("messages", [{}])[0].get("role") == "system" else None)
    else:
        content = f"{args.alias}: {text}"
    if body.get("stream"):
        async def gen():
            for piece in (content[: len(content) // 2], content[len(content) // 2 :]):
                chunk = {"object": "chat.completion.chunk", "model": args.alias,
                         "choices": [{"index": 0, "delta": {"content": piece}}]}
                yield f"data: {json.dumps(chunk)}\n\n"
                if args.fake_crash_mid_stream:
                    await asyncio.sleep(0.2)
                    print("encoding image slice...", flush=True)
                    if args.fake_slow_exit:
                        import threading
                        threading.Timer(args.fake_slow_exit, os._exit, [1]).start()
                        raise RuntimeError("the GPU went away")   # uvicorn drops the connection
                    os._exit(1)
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return {
        "object": "chat.completion",
        "model": args.alias,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@app.post("/v1/messages")
async def messages(request: Request):
    body = await request.json()
    await asyncio.sleep(float(body.get("fake_delay", 0)))
    if body.get("fake_status"):
        return JSONResponse({"error": {"code": body["fake_status"], "message": "the request exceeds the available context size"}},
                            status_code=int(body["fake_status"]))
    remember(last_user_text(body.get("messages", [])))
    content = f"{args.alias}: {last_user_text(body.get('messages', []))}"
    if last_user_text(body.get("messages", [])) == "[echo-system]":
        content = json.dumps(body.get("system"))
    msg = {"id": "msg_fake", "type": "message", "role": "assistant", "model": args.alias,
           "content": [{"type": "text", "text": content}], "stop_reason": "end_turn",
           "usage": {"input_tokens": 1, "output_tokens": 1}}
    if body.get("stream"):
        async def gen():
            start = dict(msg, content=[])
            yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': start})}\n\n"
            delta = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": content}}
            yield f"event: content_block_delta\ndata: {json.dumps(delta)}\n\n"
            yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return msg


uvicorn.run(app, host=args.host, port=args.port, log_level="warning")

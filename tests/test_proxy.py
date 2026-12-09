"""End-to-end through the FastAPI app with fake backends."""

import json

from fastapi.testclient import TestClient

from harness.api.app import create_app

from conftest import make_config


def client(tmp_path, registry, **cfg_overrides):
    return TestClient(create_app(make_config(tmp_path, **cfg_overrides), registry))


def test_openai_non_stream_and_headers(tmp_path, registry):
    with client(tmp_path, registry) as c:
        r = c.post("/v1/chat/completions", json={
            "model": "auto", "messages": [{"role": "user", "content": "fix the bug in src/app.py function"}]})
        assert r.status_code == 200
        assert r.headers["x-harness-model"] == "coder"
        assert r.headers["x-harness-route"] == "rule:code"
        assert r.json()["choices"][0]["message"]["content"].startswith("coder:")


def test_openai_stream_passthrough(tmp_path, registry):
    with client(tmp_path, registry) as c:
        with c.stream("POST", "/v1/chat/completions", json={
                "model": "general", "stream": True, "messages": [{"role": "user", "content": "hello"}]}) as r:
            assert r.status_code == 200
            body = "".join(r.iter_text())
        assert body.rstrip().endswith("data: [DONE]")
        pieces = [json.loads(line[6:])["choices"][0]["delta"]["content"]
                  for line in body.splitlines() if line.startswith("data: {")]
        assert "".join(pieces) == "general: hello"
        assert c.get("/harness/status").json()["inflight"] == 0


def test_anthropic_messages_and_stream(tmp_path, registry):
    with client(tmp_path, registry) as c:
        body = {"model": "claude-sonnet-4-5", "max_tokens": 100,
                "messages": [{"role": "user", "content": "hi there"}]}
        r = c.post("/v1/messages", json=body)
        assert r.status_code == 200 and r.json()["content"][0]["text"] == "general: hi there"
        with c.stream("POST", "/v1/messages", json=dict(body, stream=True)) as s:
            text = "".join(s.iter_text())
        assert "event: message_stop" in text


def test_background_call_does_not_touch_main_slot(tmp_path, registry):
    with client(tmp_path, registry) as c:
        r = c.post("/v1/messages", json={"model": "claude-haiku-4-5", "max_tokens": 50,
                                         "messages": [{"role": "user", "content": "title?"}]})
        assert r.headers["x-harness-model"] == "router"
        st = c.get("/harness/status").json()
        assert st["main"] is None and st["router"]["model"] == "router"


def test_classifier_through_router_model(tmp_path, registry):
    with client(tmp_path, registry, classifier=True) as c:
        r = c.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "[cap:reasoning] how many weighings find the fake coin?"}]})
        assert r.headers["x-harness-model"] == "thinker"
        assert r.headers["x-harness-route"] == "classifier:reasoning"


def test_errors_use_client_format(tmp_path, registry):
    with client(tmp_path, registry) as c:
        r = c.post("/v1/messages", json={"model": "auto:magic", "messages": []})
        assert r.status_code == 400 and r.json()["type"] == "error"
        r = c.post("/v1/chat/completions", content=b"not json")
        assert r.status_code == 400 and "error" in r.json()


def test_models_and_count_tokens(tmp_path, registry):
    with client(tmp_path, registry) as c:
        ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
        assert {"auto", "auto:code", "general", "router"} <= set(ids)
        n = c.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "x" * 300}]})
        assert n.json()["input_tokens"] == 100


def test_backend_crash_is_reported(tmp_path):
    from harness.registry import ModelSpec

    from conftest import make_registry

    reg = make_registry(tmp_path, [ModelSpec(id="crashy", path=tmp_path / "dummy.gguf",
                                             capabilities={"chat": 1}, args=["--fake-crash-on-request"])])
    with client(tmp_path, reg) as c:
        r = c.post("/v1/chat/completions", json={"model": "crashy", "messages": [{"role": "user", "content": "x"}]})
        assert r.status_code == 502
        msg = r.json()["error"]["message"]
        assert "exited with code" in msg and "device lost" in msg

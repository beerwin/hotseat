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
        assert "best for code" in r.headers["x-harness-reason"]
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
        data = {m["id"]: m for m in c.get("/v1/models").json()["data"]}
        assert {"auto", "auto:code", "general", "router"} <= set(data)
        assert data["coder"]["capabilities"]["code"] == 9 and data["router"]["role"] == "router"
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


def test_connection_resets_are_not_logged():
    from harness.api.app import _quiet_connection_resets

    class Loop:
        seen = []

        def default_exception_handler(self, context):
            self.seen.append(context)

    loop = Loop()
    _quiet_connection_resets(loop, {"exception": ConnectionResetError(10054, "reset")})
    assert loop.seen == []
    _quiet_connection_resets(loop, {"exception": ValueError("real")})
    assert len(loop.seen) == 1


def test_slow_stream_gets_keepalives(tmp_path, registry):
    """llama-server sends nothing while it reads a long prompt; clients must still see bytes."""
    with client(tmp_path, registry, stream_keepalive_s=0.2) as c:
        body = {"model": "general", "max_tokens": 50, "stream": True, "fake_delay": 1.2,
                "messages": [{"role": "user", "content": "hi"}]}
        with c.stream("POST", "/v1/messages", json=body) as r:
            assert r.status_code == 200 and r.headers["x-harness-model"] == "general"
            text = "".join(r.iter_text())
        events = [line[7:] for line in text.splitlines() if line.startswith("event: ")]
        assert events[0] == "ping" and events.count("ping") >= 3
        assert events[events.index("message_start") - 1] == "ping" and events[-1] == "message_stop"
        assert c.get("/harness/status").json()["inflight"] == 0

        with c.stream("POST", "/v1/chat/completions", json={
                "model": "general", "stream": True, "fake_delay": 0.7,
                "messages": [{"role": "user", "content": "hi"}]}) as r:
            text = "".join(r.iter_text())
        assert text.startswith(": keepalive\n\n") and text.rstrip().endswith("data: [DONE]")


def test_stream_errors_become_events(tmp_path, registry):
    with client(tmp_path, registry, stream_keepalive_s=0.2) as c:
        with c.stream("POST", "/v1/messages", json={
                "model": "general", "max_tokens": 50, "stream": True, "fake_status": 400,
                "messages": [{"role": "user", "content": "hi"}]}) as r:
            text = "".join(r.iter_text())
        assert "event: error" in text and "backend returned 400" in text and "context size" in text
        assert c.get("/harness/status").json()["inflight"] == 0


def test_stream_crash_becomes_error_event(tmp_path):
    from harness.registry import ModelSpec

    from conftest import make_registry

    reg = make_registry(tmp_path, [ModelSpec(id="crashy", path=tmp_path / "dummy.gguf",
                                             capabilities={"chat": 1}, args=["--fake-crash-on-request"])])
    with client(tmp_path, reg) as c:
        with c.stream("POST", "/v1/chat/completions", json={
                "model": "crashy", "stream": True, "messages": [{"role": "user", "content": "x"}]}) as r:
            text = "".join(r.iter_text())
        assert '"error"' in text and "device lost" in text


def test_client_leaving_mid_wait_frees_the_model(tmp_path, registry):
    import time

    with client(tmp_path, registry, stream_keepalive_s=0.2) as c:
        with c.stream("POST", "/v1/messages", json={
                "model": "general", "max_tokens": 50, "stream": True, "fake_delay": 1.5,
                "messages": [{"role": "user", "content": "hi"}]}) as r:
            first = next(r.iter_bytes())
            assert first.startswith(b"event: ping")
        deadline = time.monotonic() + 5
        while c.get("/harness/status").json()["inflight"] and time.monotonic() < deadline:
            time.sleep(0.1)
        assert c.get("/harness/status").json()["inflight"] == 0
        # and the model still serves the next request
        r = c.post("/v1/messages", json={"model": "general", "max_tokens": 5,
                                         "messages": [{"role": "user", "content": "again"}]})
        assert r.status_code == 200


def test_shutdown_endpoint(tmp_path, registry):
    with client(tmp_path, registry) as c:
        assert c.post("/harness/shutdown").status_code == 501  # not under `harness serve`

        class FakeServer:
            should_exit = False

        c.app.state.uvicorn_server = FakeServer()
        assert c.post("/harness/shutdown").json() == {"status": "shutting down"}
        assert c.app.state.uvicorn_server.should_exit


def test_crash_mid_stream_is_reported(tmp_path):
    from harness.registry import ModelSpec

    from conftest import make_registry

    reg = make_registry(tmp_path, [ModelSpec(id="crashy", path=tmp_path / "dummy.gguf",
                                             capabilities={"chat": 1}, args=["--fake-crash-mid-stream"])])
    with client(tmp_path, reg) as c:
        with c.stream("POST", "/v1/chat/completions", json={
                "model": "crashy", "stream": True, "messages": [{"role": "user", "content": "describe"}]}) as r:
            text = "".join(r.iter_text())
        assert '"content": "cra' in text                      # the part that arrived
        assert "crashy backend error: llama-server for crashy exited with code 1." in text
        assert "encoding image slice" in text                  # the end of its log
        assert c.get("/harness/status").json()["inflight"] == 0


def test_a_slowly_exiting_crash_is_still_reported(tmp_path):
    from harness.registry import ModelSpec

    from conftest import make_registry

    reg = make_registry(tmp_path, [ModelSpec(id="crashy", path=tmp_path / "dummy.gguf", capabilities={"chat": 1},
                                             args=["--fake-crash-mid-stream", "--fake-slow-exit", "3"])])
    with client(tmp_path, reg) as c:
        with c.stream("POST", "/v1/chat/completions", json={
                "model": "crashy", "stream": True, "messages": [{"role": "user", "content": "describe"}]}) as r:
            text = "".join(r.iter_text())
        assert "crashy backend error: llama-server for crashy exited with code 1." in text   # waited for the exit
        assert "the GPU went away" in text                                                # the end of its log

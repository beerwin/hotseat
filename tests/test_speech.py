"""Speech recognition: speech.yaml, whisper-cli runs, the endpoint, and the client's transcribe tool."""

import json
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from hotseat.api.app import create_app
from hotseat.client.agent import Agent, AgentError, Finished, ToolFinished
from hotseat.client.media import WAV_BYTES_PER_S, Prepared
from hotseat.client.workspace import Workspace, WorkspaceError
from hotseat.config import PLATFORM
from hotseat.speech import Segment, check_language, load_speech, to_srt, to_vtt

from conftest import make_config, make_registry
from test_client_core import sse, text_chunk, tool_chunks
from test_gui import qapp  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).parent / "fake_whisper_cli.py"
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="the fake whisper-cli is a shell script")
WAV = b"RIFF" + b"\0" * 40 + b"\0" * WAV_BYTES_PER_S


def write_speech_yaml(tmp_path: Path, gpu=False) -> Path:
    cli = tmp_path / "whisper-cli"
    cli.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    cli.chmod(0o755)
    (tmp_path / "turbo.bin").write_bytes(b"x")
    p = tmp_path / "speech.yaml"
    p.write_text(yaml.safe_dump({
        "runners": {"elsewhere": {"path": {"none": "x"}}, "fake": {"path": {PLATFORM: str(cli)}, "args": ["-t", 4], "gpu": gpu}},
        "models": {"gone": {"model": "gone.bin"}, "turbo": {"model": "turbo.bin", "runner": ["elsewhere", "fake"]}}}))
    return p


def app(tmp_path, **kw):
    cfg = make_config(tmp_path, speech=write_speech_yaml(tmp_path, **kw))
    return create_app(cfg, make_registry(tmp_path)), cfg


def test_the_example_speech_yaml_reads():
    s = load_speech(ROOT / "examples" / "m4000-workstation" / "speech.yaml")
    for m in s.models.values():
        assert m.runner and all(r in s.runners for r in m.runner) and m.language == "auto"
    assert not load_speech(ROOT / "nothing.yaml").models


def test_formats_and_languages():
    segs = [Segment(0, 2.5, "One."), Segment(3661.04, 3662, "Two.")]
    assert to_srt(segs) == "1\n00:00:00,000 --> 00:00:02,500\nOne.\n\n2\n01:01:01,040 --> 01:01:02,000\nTwo.\n"
    assert to_srt(segs[:1], offset=60).startswith("1\n00:01:00,000 --> 00:01:02,500")
    assert to_vtt(segs[:1]) == "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nOne.\n"
    assert check_language("HU") == "hu"
    for bad in ("-m", "hu en", "x"):
        with pytest.raises(ValueError):
            check_language(bad)


@posix_only
def test_endpoint(tmp_path):
    a, cfg = app(tmp_path)
    with TestClient(a) as c:
        def post(name="talk.wav", **form):
            return c.post("/v1/audio/transcriptions", data=form, files={"file": (name, WAV)})
        models = {m["id"]: m for m in c.get("/v1/models").json()["data"] if m.get("role") == "speech"}
        assert models["turbo"]["ready"] and not models["gone"]["ready"] and "missing file" in models["gone"]["problem"]
        r = post(model="whisper-1", language="hu", prompt="Gyökér", response_format="verbose_json")
        assert r.status_code == 200, r.text
        d = r.json()
        args = json.loads(d["segments"][0]["text"])
        assert args[:2] == ["-t", "4"] and args[args.index("-l") + 1] == "hu" and args[args.index("--prompt") + 1] == "Gyökér"
        assert (d["model"], d["runner"], d["language"], d["duration"]) == ("turbo", "fake", "hu", 61.04)
        assert post().json().keys() == {"text"} and "Második mondat." in post().json()["text"]
        assert "-l" in post(response_format="text").text and "00:01:01,040" in post(response_format="srt").text
        assert post(response_format="vtt").text.startswith("WEBVTT")
        assert post(prompt="quiet").json() == {"text": ""}
        for form, says in (({"model": "nope"}, "known: gone, turbo"), ({"language": "--x"}, "language"),
                           ({"response_format": "xml"}, "response_format")):
            r = post(**form)
            assert r.status_code == 400 and says in r.json()["error"]["message"]
        assert c.post("/v1/audio/transcriptions", data={"file": "x"}).status_code == 400
        r = post(model="gone")
        assert r.status_code == 503 and "gone.bin" in r.json()["error"]["message"]
        r = post(prompt="fail")
        assert r.status_code == 502 and "failed to initialize" in r.json()["error"]["message"]
        assert not [p for p in cfg.temp_path.iterdir() if p.name.startswith(("upload-", "speech-"))]
        assert "Második" not in (cfg.log_path / "speech.log").read_text()        # what was said isn't logged


@posix_only
def test_only_a_gpu_runner_takes_the_machine(tmp_path, monkeypatch):
    from hotseat.manager import ModelManager
    taken = []
    real = ModelManager.exclusive
    monkeypatch.setattr(ModelManager, "exclusive", lambda self, label: taken.append(label) or real(self, label))
    for gpu in (False, True):
        a, _ = app(tmp_path, gpu=gpu)
        with TestClient(a) as c:
            assert c.post("/v1/audio/transcriptions", files={"file": ("a.wav", WAV)}).status_code == 200
        assert taken == (["speech:turbo"] if gpu else [])


# ---- the client's tool ------------------------------------------------------------------------------

class Hotseat:
    """Scripted chat answers; transcriptions give two segments."""

    def __init__(self, *bodies, segments=((0, 2, "Kedves halgatók!"), (2, 4, "Jó napot."))):
        self.bodies, self.chats, self.uploads = list(bodies), [], []
        self.segments = [{"start": s, "end": e, "text": t} for s, e, t in segments]

    def __call__(self, request):
        if request.url.path == "/v1/audio/transcriptions":
            self.uploads.append(request.read())
            return httpx.Response(200, json={"text": "", "language": "hu", "model": "turbo", "segments": self.segments})
        self.chats.append(json.loads(request.content))
        return httpx.Response(200, content=self.bodies.pop(0), headers={"x-hotseat-model": "coder"})


@pytest.fixture
def talk(tmp_path, monkeypatch):
    import hotseat.client.media as media
    folder = tmp_path / "ws"
    (folder / "video").mkdir(parents=True)
    (folder / "video" / "talk.mp4").write_bytes(b"x")
    asked = []

    def prepare(path, limits, clip=None):
        asked.append(clip)
        return Prepared(100.0, WAV, start=clip.start, end=clip.end or 100.0)
    monkeypatch.setattr(media, "prepare_audio", prepare)
    return Workspace(folder), asked


def agent_for(ws, hotseat, approve=lambda ch: (True, ""), proofreader="reader"):
    a = Agent("http://hotseat", ws, approve, http=httpx.Client(transport=httpx.MockTransport(hotseat)))
    a.speech_models = {"turbo": proofreader}
    return a


def test_transcript_is_corrected_and_both_versions_saved(talk):
    ws, _ = talk
    h = Hotseat(sse(*tool_chunks("c1", "transcribe", {"path": "video/talk.mp4", "save": True})),
                sse(text_chunk("Kedves hallgatók!\nJó napot.")),
                sse(text_chunk("It is in video/talk.txt.")))
    reviewed, events = [], []
    a = agent_for(ws, h, lambda ch: (reviewed.append(ch.path) or True, ""))
    a.send("transcribe talk.mp4 into a file", events.append)
    assert reviewed == ["video/talk.txt", "video/talk.raw.txt"]           # both are reviewed
    assert (ws.root / "video/talk.raw.txt").read_text(encoding="utf-8") == "Kedves halgatók!\nJó napot.\n"
    assert (ws.root / "video/talk.txt").read_text(encoding="utf-8") == "Kedves hallgatók!\nJó napot.\n"
    proof = h.chats[1]
    assert proof["model"] == "reader" and "tools" not in proof and proof["messages"][1]["content"] == "Kedves halgatók!\nJó napot."
    result = h.chats[2]["messages"][-1]["content"]
    assert "Kedves hallgatók!" in result and "halgatók! → hallgatók!" in result and "Saving the transcript as video/talk.txt" in result
    assert b'name="model"\r\n\r\nturbo' in h.uploads[0] and b'name="language"' not in h.uploads[0]
    assert "transcribe" in [t["function"]["name"] for t in h.chats[0]["tools"]]
    assert "call transcribe" in h.chats[0]["messages"][0]["content"]
    done = next(e for e in events if isinstance(e, ToolFinished))
    assert done.ok and done.summary.startswith("0:00 to 1:40, hu, 1 correction; created video/talk.txt (+2 -0); created")
    assert any(r.startswith("transcribed video/talk.mp4") for r in events[-1].record)


def test_a_correction_that_changes_the_text_is_not_used(talk):
    ws, _ = talk
    for answer, fmt, used in (("This is a greeting to the congregation.", "text", False),
                              ("Kedves hallgatók! Jó napot.", "text", True),
                              ("Kedves hallgatók! Jó napot.", "srt", False),        # lines lost: no times for them
                              ("Kedves hallgatók!\nJó napot.", "srt", True)):
        for f in (ws.root / "video").glob("*.srt"):
            f.unlink()
        a = agent_for(ws, Hotseat(sse(text_chunk(answer))))
        _, _, result = a._transcribe({"path": "video/talk.mp4", "format": fmt})
        assert ("hallgatók!" in result) is used and ("stayed as heard" in result) is not used
    a = agent_for(ws, Hotseat())                                  # the proofreader fails: the raw text is kept
    a._complete = lambda *x, **k: (_ for _ in ()).throw(AgentError("no model"))
    assert "Kedves halgatók!" in (r := a._transcribe({"path": "video/talk.mp4"})[2]) and "Not all of it was corrected" in r
    h = Hotseat()
    agent_for(ws, h)._transcribe({"path": "video/talk.mp4", "proofread": False})
    assert not h.chats


def test_only_corrections_that_sound_alike_are_taken():
    from hotseat.client.agent import only_sound_alikes
    heard = ["kertben száraz hetekben a virágg", "megöntözése kora hűvös este,", "a kutyája ki a házz előtt."]
    fixed = ["a kertben tíz nap óta a virág", "megöntözésekor a hűvös este,", "a kutyájáé a ház előtt."]
    assert only_sound_alikes(heard, fixed) == ["a kertben száraz hetekben [?] a virág", "megöntözésekor a hűvös este,",
                                               "a kutyájáé a ház előtt."]
    assert only_sound_alikes(["one two"], ["one two and something more"]) == ["one two"]             # nothing added
    assert only_sound_alikes(["one two three", "four"], ["one", "four"]) == ["one two three [?]", "four"]   # or lost
    assert only_sound_alikes(["a", "b"], ["a", "b"]) == ["a", "b"]


def test_transcribe_parts_subtitles_and_existing_files(talk):
    ws, asked = talk
    a = agent_for(ws, Hotseat(), proofreader="")
    ok, _, _ = a._transcribe({"path": "video/talk.mp4", "start": "1:00", "end": 0, "format": "srt"})
    assert ok and asked[0].start == 60 and asked[0].end is None and not asked[0].frames
    assert (ws.root / "video/talk.srt").read_text(encoding="utf-8").startswith("1\n00:01:00,000 --> 00:01:02,000\nKedves")
    mine = ws.root / "video/talk.txt"
    mine.write_text("mine", encoding="utf-8")
    a._transcribe({"path": "video/talk.mp4", "save": True})
    a._transcribe({"path": "video/talk.mp4", "save": True})               # the same again: nothing new
    assert mine.read_text() == "mine" and sorted(p.name for p in mine.parent.glob("*.txt")) == ["talk-2.txt", "talk.txt"]


def test_a_long_transcript_is_saved_and_handed_over_in_part(talk):
    ws, _ = talk
    a = agent_for(ws, Hotseat(segments=[(i, i + 1, "szó " * 20) for i in range(1000)]), proofreader="")
    _, _, result = a._transcribe({"path": "video/talk.mp4"})
    assert len(result) < 26_000 and "read the rest with read_file" in result
    assert len((ws.root / "video/talk.txt").read_text(encoding="utf-8").splitlines()) == 1000


def test_transcribe_says_why_it_cannot(talk):
    ws, _ = talk
    (ws.root / "n.txt").write_text("x")
    a = agent_for(ws, Hotseat(segments=()))
    for args, says in (({"path": "n.txt"}, "not an audio or video"), ({"path": "gone.mp3"}, "does not exist"),
                       ({"path": "../x.mp3"}, "outside the workspace"), ({"path": "video/talk.mp4", "start": "x"}, "not a time"),
                       ({"path": "video/talk.mp4", "format": "pdf"}, "text or srt")):
        with pytest.raises(WorkspaceError, match=says):
            a._transcribe(args)
    assert a._transcribe({"path": "video/talk.mp4"})[1] == "no speech found"
    a.http = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(502, json={"error": {"message": "whisper broke"}})))
    with pytest.raises(WorkspaceError, match="502: whisper broke"):
        a._transcribe({"path": "video/talk.mp4"})


def test_an_attachment_from_outside_the_folder(talk):
    from hotseat.client.media import audio_part
    ws, asked = talk
    h = Hotseat()
    a = agent_for(ws, h, proofreader="")
    a.messages = [{"role": "user", "content": [{"type": "text", "text": "listen"}, {"type": "text", "text": "[voice.m4a]"},
                                               audio_part(WAV)]}]
    ok, summary, _ = a._transcribe({"path": "voice.m4a"})
    assert ok and summary == "0:00 to 0:01, hu" and WAV in h.uploads[0] and not asked


def test_offered_only_with_a_speech_model(talk):
    a = agent_for(talk[0], Hotseat())
    names = lambda: [t["function"]["name"] for t in a.all_tools()]
    assert "transcribe" in names() and "what is heard or shown" in a.system()
    a.disabled_tools = {"transcribe"}
    assert "transcribe" not in names()
    a.disabled_tools, a.speech_models = set(), {}
    assert "transcribe" not in names() and "call transcribe" not in a.system() and "a transcript, subtitles" in a.system()


def test_the_window_offers_speech_models_as_a_tool_only(tmp_path, qapp):
    from test_gui import FakeHotseat, window
    win, _ = window(tmp_path, FakeHotseat(), qapp)
    win._on_models([{"id": "auto"}, {"id": "turbo", "role": "speech", "ready": True, "proofread_with": "reader"},
                    {"id": "gone", "role": "speech", "ready": False}])
    assert [win.model_box.itemText(i) for i in range(win.model_box.count())] == ["auto"]
    win._configure_agent()
    assert win.agent.speech_models == {"turbo": "reader"}
    win.close()


@posix_only
def test_stop_ends_a_transcription(talk, tmp_path, monkeypatch):
    import socket

    import uvicorn

    import hotseat.client.media as media
    monkeypatch.setattr(media, "prepare_audio", lambda p, limits, clip: Prepared(9.0, b"x" * 99, end=9.0))   # 99 bytes: slow
    a, cfg = app(tmp_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(a, port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    try:
        while not server.started:
            time.sleep(0.05)
        agent = Agent(f"http://127.0.0.1:{port}", talk[0], lambda ch: (True, ""))
        agent.speech_models = {"turbo": ""}
        chat = sse(*tool_chunks("c1", "transcribe", {"path": "video/talk.mp4"}))
        monkeypatch.setattr(agent, "_complete", _scripted(chat))
        events = []
        worker = threading.Thread(target=agent.send, args=("go", events.append))
        worker.start()
        time.sleep(2)
        t0 = time.monotonic()
        agent.cancel()
        worker.join(10)
        assert not worker.is_alive() and time.monotonic() - t0 < 8
        assert isinstance(events[-1], Finished) and events[-1].cancelled
        assert [m["role"] for m in agent.messages] == ["user", "assistant", "tool"]
    finally:
        server.should_exit = True


def _scripted(body):
    """_complete without a chat model: parses one scripted answer."""
    from hotseat.client.agent import _Turn

    def complete(step, on_event, **kw):
        turn = _Turn()
        for line in body.decode().splitlines():
            if line.startswith("data: {"):
                Agent._absorb(json.loads(line[6:]), turn, on_event)
        return turn
    return complete


# ---- hotseat speech install / check -----------------------------------------------------------------

ASSETS = ["whisper-b1-xcframework.zip", "whisper-bin-ubuntu-arm64.tar.gz", "whisper-bin-ubuntu-x64.tar.gz",
          "whisper-bin-win-cpu-arm64.zip", "whisper-bin-win-cuda-12.4.0-x64.zip", "whisper-bin-Win32.zip",
          "whisper-bin-x64.zip", "whisper-blas-bin-Win32.zip", "whisper-blas-bin-x64.zip"]


def test_builds_for_this_system(monkeypatch):
    from hotseat import speech_setup as setup
    rel = {"tag_name": "b1", "assets": [{"name": n} for n in ASSETS]}
    for system, arch, names, default, runner in (
            ("windows", "arm64|aarch64|s390x", ["blas-x64", "win-cuda-12.4.0-x64", "x64"], "blas-x64", "whisper.cpp-b1-blas"),
            ("windows", "x64|x86_64|amd64", ["win-cpu-arm64"], "win-cpu-arm64", "whisper.cpp-b1-cpu"),
            ("linux", "arm64|aarch64|s390x", ["ubuntu-x64"], "ubuntu-x64", "whisper.cpp-b1-cpu"),
            ("macos", "x64|x86_64|amd64", [], "", "")):
        monkeypatch.setattr(setup, "PLATFORM", system)
        monkeypatch.setattr(setup, "_OTHER_ARCH", arch)
        got = setup.builds(rel)
        assert sorted(got) == names and setup.default_build(got) == default
        assert not default or setup.runner_name("b1", default) == runner
    assert setup.runner_name("b1", "win-cuda-12.4.0-x64") == "whisper.cpp-b1-cuda-12.4.0" and setup.is_gpu("win-cuda-12.4.0-x64")


def test_adding_to_speech_yaml_keeps_what_is_there(tmp_path, monkeypatch):
    from hotseat import speech_setup as setup
    path, model = tmp_path / "config" / "speech.yaml", tmp_path / "models" / "ggml-small.bin"
    exe = tmp_path / "bin" / setup.CLI
    for f in (model, exe):
        f.parent.mkdir()
        f.write_bytes(b"x")
    assert setup.add_to_yaml(path, "one", exe, False, "whisper-small", model) == "whisper-small"
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Speech recognition") and "default: whisper-small" in text and "model: ../models/ggml-small.bin" in text
    path.write_text(text.replace("language: auto", "language: hu   # mine"), encoding="utf-8")
    assert setup.add_to_yaml(path, "two", exe, True, "whisper-small", model, "reader") == "whisper-small"
    s = load_speech(path)
    m = s.models["whisper-small"]
    assert m.runner == ["two", "one"] and m.language == "hu" and m.proofread_with == "reader" and not s.problem(m)
    assert s.runners["two"].gpu and not s.runners["one"].gpu and "# mine" in path.read_text(encoding="utf-8")
    # The same file on another system: its program is added, this one's stays.
    other = "linux" if PLATFORM != "linux" else "windows"
    monkeypatch.setattr(setup, "PLATFORM", other)
    setup.add_to_yaml(path, "one", exe, False, "whisper-small", model)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert set(data["runners"]["one"]["path"]) == {PLATFORM, other} and data["models"]["whisper-small"]["runner"] == ["one", "two"]
    assert data["models"]["whisper-small"]["proofread_with"] == "reader"


@posix_only
def test_install_and_check_commands(tmp_path, monkeypatch):
    import hashlib
    import io
    import tarfile

    from typer.testing import CliRunner

    from hotseat import speech_setup as setup
    from hotseat.cli import app as cli
    script = f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n'.encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        info = tarfile.TarInfo("whisper-bin-ubuntu-x64/whisper-cli")
        info.size = len(script)
        t.addfile(info, io.BytesIO(script))
    digest = "sha256:" + hashlib.sha256(buf.getvalue()).hexdigest()
    release = {"tag_name": "b1", "assets": [{"name": "whisper-bin-ubuntu-x64.tar.gz", "digest": digest,
                                             "browser_download_url": "https://example/w.tar.gz"}]}
    real = httpx.Client
    downloads = []
    monkeypatch.setattr(setup, "_gh", lambda path, client: [release])
    monkeypatch.setattr(setup, "_OTHER_ARCH", "arm64")
    monkeypatch.setattr(setup, "PLATFORM", "linux")
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(
        lambda r: downloads.append(r.url) or httpx.Response(200, content=buf.getvalue()))))

    def hub(repo_id, filename, local_dir):
        assert repo_id == "ggerganov/whisper.cpp"
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / filename).write_bytes(b"lmgg")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", hub)
    ffmpeg = []
    monkeypatch.setattr("hotseat.client.media.ffmpeg_path", lambda: ffmpeg[0] if ffmpeg else None)
    monkeypatch.setattr(setup, "ffmpeg_command", lambda: ["brew", "install", "ffmpeg"])
    monkeypatch.setattr(setup, "install_ffmpeg", lambda command: ffmpeg.append(command) or True)
    conf = tmp_path / "config" / "hotseat.yaml"

    def run(*args):
        return CliRunner().invoke(cli, ["speech", *args, "-c", str(conf)])
    r = run("check")
    assert r.exit_code == 1 and "hotseat speech install" in r.output
    r = run("install")
    assert r.exit_code == 0, r.output
    assert "test run: works" in r.output and "ffmpeg: missing" in r.output and not ffmpeg     # not asked: not a terminal
    s = load_speech(conf.parent / "speech.yaml")
    assert list(s.models) == ["whisper-large-v3-turbo"] and not s.problem(s.models["whisper-large-v3-turbo"])
    assert s.models["whisper-large-v3-turbo"].proofread_with == "auto:chat"
    r = run("install", "--yes", "--proofread-with", "none")
    assert r.exit_code == 0 and r.output.count("already here") == 2 and "ffmpeg: installed" in r.output and len(downloads) == 1
    assert load_speech(conf.parent / "speech.yaml").models["whisper-large-v3-turbo"].proofread_with == ""
    assert run("check").exit_code == 0
    r = run("install", "--build", "win-cuda")
    assert r.exit_code == 1 and "builds: ubuntu-x64" in r.output
    assert run("install", "--proofread-with", "nobody").exit_code == 2
    r = run("install", "--model", "small")                        # a second model: it becomes the one in use
    assert r.exit_code == 0 and load_speech(conf.parent / "speech.yaml").pick(None).id == "whisper-small"
    r = run("use")
    assert "* whisper-small" in r.output and "  whisper-large-v3-turbo  corrected by nothing" in r.output
    r = run("use", "large-v3-turbo", "--proofread-with", "auto:chat")
    s = load_speech(conf.parent / "speech.yaml")
    assert r.exit_code == 0 and s.pick(None).id == "whisper-large-v3-turbo" == s.ordered()[0].id
    assert s.models["whisper-large-v3-turbo"].proofread_with == s.models["whisper-small"].proofread_with == "auto:chat"
    r = run("use", "nope")
    assert r.exit_code == 1 and "there are: whisper-large-v3-turbo, whisper-small" in r.output
    release["assets"][0]["digest"] = "sha256:" + "0" * 64                                       # a tampered download
    release["tag_name"] = "b2"
    r = run("install")
    assert r.exit_code == 1 and "SHA-256" in r.output and not (tmp_path / "runners" / "whisper.cpp-b2-cpu").exists()


def test_without_published_builds_the_one_on_path_is_used(tmp_path, monkeypatch):
    from hotseat import speech_setup as setup
    monkeypatch.setattr(setup, "_gh", lambda path, client: [])
    monkeypatch.setattr(setup.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="has no build for"):
        setup.get_whisper(None, "latest", None, print, None)
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/opt/homebrew/bin/whisper-cli")
    name, exe, gpu = setup.get_whisper(None, "latest", None, lambda t: None, None)
    assert name.startswith("whisper.cpp-") and exe == Path("/opt/homebrew/bin/whisper-cli") and not gpu


def test_models_from_elsewhere(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hotseat import speech_setup as setup
    cfg = SimpleNamespace(models_path=tmp_path / "models")
    files, got = {"me/whisper-hu": ["ggml-model.bin", "README.md"], "me/two": ["a.bin", "b.bin"], "me/none": ["x.safetensors"]}, []

    def hub(repo_id, filename, local_dir):
        got.append((repo_id, filename))
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PK\3\4" if "pytorch" in filename else b"lmgg....")
    monkeypatch.setattr("huggingface_hub.hf_hub_download", hub)
    monkeypatch.setattr("huggingface_hub.list_repo_files", lambda repo: files[repo])

    def get(model):
        return setup.get_model(cfg, model, lambda t: None)
    assert get("medium-q5_0")[0] == "whisper-medium-q5_0" and got[-1] == ("ggerganov/whisper.cpp", "ggml-medium-q5_0.bin")
    assert get("me/whisper-hu") == ("whisper-hu", tmp_path / "models" / "me__whisper-hu" / "ggml-model.bin")
    assert get("https://huggingface.co/me/x/resolve/main/sub/ggml-hu.bin?download=true")[0] == "whisper-hu"
    assert got[-1] == ("me/x", "sub/ggml-hu.bin") and get("me/x/ggml-other.bin")[0] == "whisper-other"
    n = len(got)
    get("me/x/ggml-other.bin")
    assert len(got) == n                                          # already here
    mine = tmp_path / "Saját modell.bin"
    mine.write_bytes(b"lmgg")
    assert get(str(mine)) == ("whisper-saj-t-modell", mine)        # used where it is
    for model, says in (("me/two", "Pick one: me/two/<file>"), ("me/none", "no .bin file"),
                        ("me/x/pytorch_model.bin", "not in whisper.cpp's format"), (str(tmp_path / "gone.bin"), "does not exist")):
        with pytest.raises(ValueError, match=says):
            get(model)
    assert not (tmp_path / "models" / "me__x" / "pytorch_model.bin").exists()       # of no use: not kept
    # Two different files that would get the same id; one outside the workspace keeps its whole path.
    path, exe = tmp_path / "ws" / "config" / "speech.yaml", tmp_path / setup.CLI
    exe.write_bytes(b"x")
    other = tmp_path / "models" / "me__x" / "sub" / "ggml-hu.bin"
    assert setup.add_to_yaml(path, "r", exe, False, "whisper-hu", mine) == "whisper-hu"
    assert setup.add_to_yaml(path, "r", exe, False, "whisper-hu", other) == "whisper-hu-2"
    assert setup.add_to_yaml(path, "r", exe, False, "whisper-hu", mine) == "whisper-hu"
    s = load_speech(path)
    assert s.default == "whisper-hu" and Path(s.models["whisper-hu"].model) == mine and not s.problem(s.models["whisper-hu"])


def test_the_default_model_is_used_if_it_can_run(tmp_path):
    p = write_speech_yaml(tmp_path)
    p.write_text("default: gone\n" + p.read_text())
    s = load_speech(p)
    (tmp_path / "gone.bin").write_bytes(b"x")
    assert s.ordered()[0].id == "gone"
    (tmp_path / "gone.bin").unlink()
    assert s.pick(None).id == ("turbo" if not s.problem(s.models["turbo"]) else "gone")


def test_options_choose_the_speech_model_and_its_proofreader(tmp_path, qapp):
    import shutil

    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QLabel

    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    for name in ("hotseat.yaml", "models.yaml"):
        shutil.copy(ROOT / "examples" / "m4000-workstation" / name, tmp_path / name)
    client = QSettings(str(tmp_path / "c.ini"), QSettings.IniFormat)

    def dialog():
        return OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), client=client)
    dlg = dialog()
    assert dlg.s_model is None and any("hotseat speech install" in x.text() for x in dlg.findChildren(QLabel))
    dlg._save()                                                   # nothing set up: nothing to save
    path = write_speech_yaml(tmp_path)
    path.write_text("# mine\n" + path.read_text())
    before = path.read_text()
    dlg = dialog()
    dlg._save()
    assert not dlg.speech_changed and path.read_text() == before   # untouched when nothing changed
    dlg = dialog()
    ids = [dlg.s_model.itemData(i) for i in range(dlg.s_model.count())]
    assert ids == ["gone", "turbo"] and "can't run here" in dlg.s_model.itemText(0)
    readers = [dlg.s_reader.itemData(i) for i in range(dlg.s_reader.count())]
    assert readers[:2] == ["auto:chat", ""] and "qwen4-35b-a3b" in readers and "router" not in readers

    def read_with(reader):
        dlg.s_reader.setCurrentIndex(dlg.s_reader.findData(reader))
        dlg.s_reader.activated.emit(dlg.s_reader.currentIndex())
    dlg.s_model.setCurrentIndex(ids.index("turbo"))
    read_with("qwen4-35b-a3b")
    dlg.s_model.setCurrentIndex(ids.index("gone"))
    assert dlg.s_reader.currentData() == "auto:chat"              # each speech model has its own
    read_with("")
    dlg._save()
    s = load_speech(path)
    assert dlg.speech_changed and s.default == "gone" and path.read_text().startswith("# mine")
    assert s.models["gone"].proofread_with == "" and s.models["turbo"].proofread_with == "qwen4-35b-a3b"

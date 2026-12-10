"""Attachments: files and images added to a message."""

import base64
import json
import os

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")
from PySide6.QtGui import QColor, QImage  # noqa: E402

from harness.client.agent import Agent, estimate_tokens  # noqa: E402
from harness.client.attachments import (  # noqa: E402
    AttachError, build_content, from_file, from_image, has_images, text_of,
)
from harness.client.workspace import Workspace  # noqa: E402

from test_client_core import Script, sse, text_chunk  # noqa: E402
from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    return Workspace(tmp_path)


def make_png(path, w=40, h=20, color="#3b82f6"):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(QColor(color))
    img.save(str(path))
    return path


def test_text_files_go_in_as_fenced_code(ws, tmp_path):
    a = from_file(tmp_path / "src" / "app.py", ws)
    assert (a.kind, a.rel, a.name) == ("text", "src/app.py", "app.py")
    content = build_content("what does it do?", [a])
    assert content.startswith("what does it do?\n\nAttached file `src/app.py`:\n```python\ndef add(a, b):")
    assert content.endswith("return a + b\n```")
    outside = tmp_path.parent / "notes-outside.md"
    outside.write_text("has ``` inside", encoding="utf-8")
    b = from_file(outside, ws)
    assert b.rel == "" and "````" in build_content("", [b])  # longer fence; default request text
    assert build_content("", [b]).startswith("Please look at the attached file.")


def test_what_cannot_be_attached(ws, tmp_path):
    with pytest.raises(AttachError, match="is a folder"):
        from_file(tmp_path / "src", ws)
    (tmp_path / "x.bin").write_bytes(b"\x00\x01\x02" * 10)
    with pytest.raises(AttachError, match="only text files and images"):
        from_file(tmp_path / "x.bin", ws)
    (tmp_path / "big.txt").write_text("x" * 300_000)
    with pytest.raises(AttachError, match="read it with its tools instead"):
        from_file(tmp_path / "big.txt", ws)


def test_images_are_scaled_and_sent_as_parts(ws, tmp_path):
    big = make_png(tmp_path / "shot.png", 3000, 1500)
    a = from_file(big, ws)
    assert a.kind == "image" and a.data_url.startswith("data:image/jpeg;base64,")
    sent = QImage.fromData(base64.b64decode(a.data_url.split(",", 1)[1]))
    assert (sent.width(), sent.height()) == (1568, 784)
    assert QImage.fromData(base64.b64decode(a.thumb)).width() == 160
    assert "data_url" not in a.meta() and a.meta()["thumb"] == a.thumb

    pasted = from_image(QImage(str(big)), "pasted-image-1.png")
    content = build_content("what colour?", [pasted, from_file(tmp_path / "src" / "app.py", ws)])
    assert isinstance(content, list) and has_images(content)
    assert content[0]["type"] == "text" and "Attached file `src/app.py`" in content[0]["text"]
    assert "(Attached image: pasted-image-1.png)" in content[0]["text"]
    assert content[1]["image_url"]["url"] == pasted.data_url
    assert text_of(content).startswith("what colour?") and text_of("plain") == "plain"


def test_agent_sends_parts_and_lets_the_harness_keep_vision(ws, tmp_path):
    script = Script(sse(text_chunk("Blue.")), sse(text_chunk("Yes.")))
    agent = Agent("http://h", ws, lambda ch: (True, ""), http=httpx.Client(transport=httpx.MockTransport(script)))
    img = from_file(make_png(tmp_path / "c.png"), ws)
    agent.send("what colour?", lambda e: None, content=build_content("what colour?", [img]))
    sent = script.requests[0]["messages"][-1]["content"]
    assert sent[1]["type"] == "image_url"
    agent.send("sure?", lambda e: None)
    assert script.requests[1]["model"] == "auto"  # not pinned to a model that may not see images
    # A big image counts as an image, not as its base64 length.
    assert estimate_tokens(agent.messages) < 1500


def test_window_attach_paste_drop_and_send(tmp_path, qapp):
    from PySide6.QtCore import QMimeData, QUrl

    from test_gui import FakeHarness, settle, wait_for, window

    fake = FakeHarness(sse(text_chunk("Got them.")))
    win, wsp = window(tmp_path, fake, qapp)
    (wsp / "notes.txt").write_text("remember the milk", encoding="utf-8")

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(wsp / "notes.txt")), QUrl.fromLocalFile(str(wsp / "hello.py"))])
    win.input.insertFromMimeData(mime)              # dropped or pasted files
    img = QImage(30, 30, QImage.Format_RGB32)
    img.fill(QColor("#22c55e"))
    pic = QMimeData()
    pic.setImageData(img)
    win.input.insertFromMimeData(pic)               # a pasted screenshot
    settle(qapp, 0.1)
    assert [a.name for a in win.attachments] == ["notes.txt", "hello.py", "pasted-image-1.png"]
    assert win.attach_strip.isVisible()
    win.remove_attachment(1)                        # the chip's ✕
    assert [a.name for a in win.attachments] == ["notes.txt", "pasted-image-1.png"]

    win.input.setPlainText("check these")
    win.send()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Got them." in win.transcript.toPlainText())
    sent = fake.chat_requests[0]["messages"][-1]["content"]
    assert "remember the milk" in sent[0]["text"] and sent[1]["type"] == "image_url"
    assert not win.attachments and not win.attach_strip.isVisible()
    assert "Attached: notes.txt" in win.transcript.toPlainText()
    assert json.dumps(win.entries[-3].to_dict()).count("data:image") == 0  # the transcript keeps no image data
    win.close()

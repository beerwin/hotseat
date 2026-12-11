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
    with pytest.raises(AttachError, match="only text, images, audio and video"):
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


# ---- audio and video ----------------------------------------------------------------

import subprocess as _sp
import sys

from harness.client import media as _media

needs_ffmpeg = pytest.mark.skipif(_media.ffmpeg_path() is None, reason="ffmpeg is not installed")


def _make(tmp_path, name, *lavfi_and_opts):
    out = tmp_path / name
    _sp.run([_media.ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", *lavfi_and_opts, str(out)],
            check=True, capture_output=True, **({"creationflags": 0x08000000} if sys.platform == "win32" else {}))
    return out


@needs_ffmpeg
def test_audio_is_sent_as_16k_wav(tmp_path, qapp):
    from harness.client.attachments import build_content, from_file
    from harness.client.media import MediaLimits, audio_seconds
    tone = _make(tmp_path, "tone.mp3", "-f", "lavfi", "-i", "sine=frequency=440:duration=6")
    a = from_file(tone)
    assert a.kind == "audio" and 5.5 < a.duration < 6.5 and a.note == "audio, 0:06"
    content = build_content("what note is this?", [a])
    audio = [p for p in content if p.get("type") == "input_audio"][0]
    raw = base64.b64decode(audio["input_audio"]["data"])
    assert audio["input_audio"]["format"] == "wav" and raw[:4] == b"RIFF" and raw[22:24] == b"\x01\x00"   # mono
    assert int.from_bytes(raw[24:28], "little") == 16000 and 5.5 < audio_seconds(audio) < 6.5
    assert ("(Attached tone.mp3: audio, 0:06. Its sound is in this message, so there is no need to open the file.)"
            in content[0]["text"])
    cut = from_file(tone, limits=MediaLimits(max_audio_s=2))
    assert "the first 0:02" in cut.note and audio_seconds(cut.parts[1]) < 2.2
    assert "parts" not in a.meta() and a.meta()["note"] == "audio, 0:06"


@needs_ffmpeg
def test_video_becomes_frames_and_its_sound(tmp_path, qapp):
    from harness.client.attachments import build_content, from_file
    from harness.client.media import MediaLimits
    clip = _make(tmp_path, "clip.mp4", "-f", "lavfi", "-i", "testsrc2=size=800x450:rate=10:duration=7",
                 "-f", "lavfi", "-i", "sine=frequency=880:duration=7", "-shortest", "-pix_fmt", "yuv420p")
    v = from_file(clip)
    assert v.kind == "video" and v.thumb and v.note == "video, 0:07: 4 frames, one every 2 s, and its sound"
    content = build_content("describe it", [v])
    assert "Its frames and sound are in this message" in content[0]["text"]
    labels = [p["text"] for p in content[1:] if p["type"] == "text"]
    assert labels == ["[clip.mp4: its sound track, 0:00 to 0:07; the frames below are from the same time span, "
                      "labelled with their times]",
                      "[clip.mp4 at 0:00]", "[clip.mp4 at 0:02]", "[clip.mp4 at 0:04]", "[clip.mp4 at 0:06]"]
    frames = [p for p in content if p["type"] == "image_url"]
    from PySide6.QtGui import QImage
    img = QImage.fromData(base64.b64decode(frames[0]["image_url"]["url"].split(",", 1)[1]))
    assert len(frames) == 4 and max(img.width(), img.height()) == 448
    assert content[2]["type"] == "input_audio"
    few = from_file(clip, limits=MediaLimits(max_frames=2, max_audio_s=3))   # long videos: the interval grows
    assert few.note == "video, 0:07: 2 frames, one every 3.5 s, and its sound (the first 0:03)"
    assert few.parts[0]["text"].startswith("[clip.mp4: its sound track, only 0:00 to 0:03 (cut); the frames below "
                                           "cover the whole video, 0:00 to 0:07")
    silent = from_file(_make(tmp_path, "silent.mp4", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=5:duration=3",
                             "-pix_fmt", "yuv420p"))
    assert silent.note.endswith("no sound") and not any(p["type"] == "input_audio" for p in silent.parts)


def test_media_without_ffmpeg_says_how_to_get_it(tmp_path, monkeypatch):
    from harness.client.attachments import AttachError, from_file
    monkeypatch.setattr(_media, "ffmpeg_path", lambda: None)
    f = tmp_path / "x.mp3"
    f.write_bytes(b"ID3")
    with pytest.raises(AttachError, match="need ffmpeg"):
        from_file(f)


def test_token_estimate_counts_audio_by_length():
    from harness.client.agent import AUDIO_TOKENS_PER_S, estimate_tokens
    from harness.client.media import WAV_BYTES_PER_S, audio_part
    wav = b"RIFF" + b"\0" * 40 + b"\0" * (WAV_BYTES_PER_S * 10)
    n = estimate_tokens([{"role": "user", "content": [{"type": "text", "text": "hi"}, audio_part(wav)]}])
    assert 10 * AUDIO_TOKENS_PER_S <= n < 10 * AUDIO_TOKENS_PER_S + 50


@needs_ffmpeg
def test_window_sends_audio_and_keeps_only_its_description(tmp_path, qapp):
    from PySide6.QtWidgets import QLabel

    from test_gui import FakeHarness, wait_for, window

    fake = FakeHarness(sse(text_chunk("A 440 Hz tone.")))
    win, wsp = window(tmp_path, fake, qapp)
    _make(wsp, "tone.wav", "-f", "lavfi", "-i", "sine=frequency=440:duration=3")
    win.add_attachments([str(wsp / "tone.wav")])
    assert [a.kind for a in win.attachments] == ["audio"]
    assert any(lb.text() == "tone.wav  ·  0:03" for lb in win.attach_strip.findChildren(QLabel))
    win.input.setPlainText("what is this?")
    win.send()
    wait_for(qapp, lambda: not win.busy)
    sent = fake.chat_requests[0]["messages"][-1]["content"]
    assert [p["type"] for p in sent] == ["text", "text", "input_audio"]
    assert "Attached: tone.wav audio, 0:03" in win.transcript.toPlainText()
    assert "input_audio" not in json.dumps([e.to_dict() for e in win.entries])   # no sound kept in the chat file
    win.close()


def test_reading_a_media_file_points_to_the_attachment(tmp_path):
    from harness.client.workspace import Workspace, WorkspaceError
    ws = Workspace(tmp_path)
    (tmp_path / "clip.mp4").write_bytes(b"\0" * 100)
    for name, says in (("clip.mp4", "its frames and sound are already in the conversation"),
                       ("gone.mp3", "its sound is already in the conversation"),
                       ("shot.png", "it is already in the conversation")):
        with pytest.raises(WorkspaceError, match=says):
            ws.read_file(name)

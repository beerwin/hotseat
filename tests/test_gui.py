"""The desktop client, driven offscreen against a scripted harness."""

import json
import os
import shutil
import time

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # the offscreen platform has no font database of its own
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
QtCore = pytest.importorskip("PySide6.QtCore")
from PySide6.QtWidgets import QApplication  # noqa: E402

from harness.client.gui import MainWindow  # noqa: E402

from test_client_core import sse, text_chunk, tool_chunks  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    if os.name == "nt":
        from PySide6.QtGui import QFont
        app.setFont(QFont("Segoe UI", 9))  # what the real Windows platform uses
    return app


class FakeHarness:
    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.chat_requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/harness/status":
            return httpx.Response(200, json={"main": {"model": "coder"}, "swapping_to": None})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "auto"}, {"id": "auto:code"}, {"id": "coder", "role": "main"},
                {"id": "router", "role": "router"}]})
        self.chat_requests.append(json.loads(request.content))
        time.sleep(0.05)
        return httpx.Response(200, content=self.bodies.pop(0), headers={
            "content-type": "text/event-stream", "x-harness-model": "coder", "x-harness-route": "rule:code"})


def window(tmp_path, fake, qapp):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    win = MainWindow("http://harness", str(ws), http=httpx.Client(transport=httpx.MockTransport(fake)),
                     settings=settings, poll_ms=100)
    win.show()
    return win, ws


def wait_for(qapp, cond, timeout=10):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def settle(qapp, seconds=0.3):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)


def ask(win, text):
    win.input.setPlainText(text)
    win.send()


def test_chat_with_tool_call_and_model_list(tmp_path, qapp):
    fake = FakeHarness(sse(*tool_chunks("c1", "read_file", {"path": "hello.py"})),
                       sse(text_chunk("It prints **hi**.")))
    win, _ = window(tmp_path, fake, qapp)
    wait_for(qapp, lambda: win.model_box.count() > 1)
    assert [win.model_box.itemText(i) for i in range(win.model_box.count())] == ["auto", "auto:code", "coder"]
    wait_for(qapp, lambda: "coder loaded" in win.harness_label.text())

    ask(win, "what does hello.py do?")
    wait_for(qapp, lambda: not win.busy and win.send_btn.isEnabled())
    wait_for(qapp, lambda: "It prints hi." in win.transcript.toPlainText())
    text = win.transcript.toPlainText()
    assert "coder" in text and "rule:code" in text
    assert "read_file hello.py" in text and "1 lines" in text
    assert fake.chat_requests[0]["model"] == "auto"
    win.close()


def test_change_is_reviewed_before_it_is_written(tmp_path, qapp):
    fake = FakeHarness(
        sse(*tool_chunks("c1", "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "hello"})),
        sse(text_chunk("Changed the greeting.")))
    win, ws = window(tmp_path, fake, qapp)
    win.open_file(ws / "hello.py")
    ask(win, "greet with hello")
    wait_for(qapp, lambda: win.review.isVisible())
    assert win.review_title.text() == "The model wants to edit hello.py (+1 -1)"
    assert "+print('hello')" in win.diff_view.toPlainText()
    assert (ws / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"
    settle(qapp)
    print("review panel size:", win.review.size().toTuple())
    win.grab().save(str(tmp_path / "review.png"))

    win.apply_btn.click()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Changed the greeting." in win.transcript.toPlainText())
    assert (ws / "hello.py").read_text(encoding="utf-8") == "print('hello')\n"
    assert win.tabs.currentWidget().toPlainText() == "print('hello')\n"  # open tab reloaded
    assert not win.review.isVisible()
    settle(qapp)
    win.grab().save(str(tmp_path / "done.png"))
    if os.environ.get("HARNESS_GUI_SHOTS"):
        out = os.environ["HARNESS_GUI_SHOTS"]
        os.makedirs(out, exist_ok=True)
        for name in ("review.png", "done.png"):
            shutil.copy(tmp_path / name, os.path.join(out, name))
    win.close()


def test_reject_with_reason_and_editor_save(tmp_path, qapp):
    fake = FakeHarness(
        sse(*tool_chunks("c1", "write_file", {"path": "new.txt", "content": "x"})),
        sse(text_chunk("OK.")))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "make new.txt")
    wait_for(qapp, lambda: win.review.isVisible())
    win.reason_edit.setText("call it notes.txt")
    win.reject_btn.click()
    wait_for(qapp, lambda: not win.busy)
    assert not (ws / "new.txt").exists()
    assert fake.chat_requests[1]["messages"][-1]["content"].endswith("Their reason: call it notes.txt")
    assert "rejected" in win.transcript.toPlainText()

    win.open_file(ws / "hello.py")
    ed = win.tabs.currentWidget()
    ed.selectAll()
    ed.insertPlainText("print('edited')\n")  # like typing: marks the document modified
    assert win.tabs.tabText(win.tabs.currentIndex()).endswith("●")
    win.save_current()
    assert (ws / "hello.py").read_text(encoding="utf-8") == "print('edited')\n"
    win.close()


def test_stop_while_waiting_for_review(tmp_path, qapp):
    fake = FakeHarness(sse(*tool_chunks("c1", "write_file", {"path": "x.txt", "content": "x"})))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "write x")
    wait_for(qapp, lambda: win.review.isVisible())
    win.stop()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Stopped." in win.transcript.toPlainText())
    assert not (ws / "x.txt").exists() and not win.review.isVisible()
    win.close()


def test_markup_in_replies_is_shown_as_text(tmp_path, qapp):
    fake = FakeHarness(sse(text_chunk("Wrap it in <div> and close with </div>; `<b>` stays code.")),
                       sse(text_chunk("Second reply.")))
    win, _ = window(tmp_path, fake, qapp)
    ask(win, "html?")
    wait_for(qapp, lambda: not win.busy)
    ask(win, "again")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Second reply." in win.transcript.toPlainText())
    text = win.transcript.toPlainText()
    assert "Wrap it in <div> and close with </div>;" in text and "<b> stays code." in text
    win.close()


def test_reasoning_is_plain_and_collapses():
    from harness.client.gui import Entry, render_markdown

    thinking = "# calc\n1. first\n- point\nthe *real* plan"
    entries = [Entry("assistant", text="Answer.", reasoning=thinking)]
    live = render_markdown(entries, live=True)
    assert "> \\# calc" in live and "> 1\\. first" in live and "> \\- point" in live
    done = render_markdown(entries, live=False)
    assert done.startswith("> *Thought (9 words): \\# calc 1. first - point the \\*real\\* plan") and done.endswith("Answer.")

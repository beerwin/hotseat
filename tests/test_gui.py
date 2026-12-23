"""The desktop client, driven offscreen against a scripted hotseat."""

import json
import os
import shutil
import time
from pathlib import Path

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":  # the offscreen platform has no font database of its own
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
QtCore = pytest.importorskip("PySide6.QtCore")
from PySide6 import QtGui, QtTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QToolBar  # noqa: E402

from hotseat.client.gui import MainWindow  # noqa: E402
from hotseat.client.history import ChatStore  # noqa: E402

from test_client_core import sse, text_chunk, tool_chunks  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    QApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)  # before the app: QtWebEngine
    app = QApplication.instance() or QApplication([])
    if os.name == "nt":
        from PySide6.QtGui import QFont
        app.setFont(QFont("Segoe UI", 9))  # what the real Windows platform uses
    return app


class FakeHotseat:
    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.chat_requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/hotseat/status":
            return httpx.Response(200, json={"main": {"model": "coder"}, "swapping_to": None})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [
                {"id": "auto"}, {"id": "auto:code"}, {"id": "coder", "role": "main"},
                {"id": "router", "role": "router"}]})
        self.chat_requests.append(json.loads(request.content))
        time.sleep(0.05)
        return httpx.Response(200, content=self.bodies.pop(0), headers={
            "content-type": "text/event-stream", "x-hotseat-model": "coder", "x-hotseat-route": "rule:code"})


def window(tmp_path, fake, qapp, review=False):
    """`review`: start with "Apply file changes without asking" off, so changes show the review panel."""
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "hello.py").write_text("print('hi')\n", encoding="utf-8")
    settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    if review:
        settings.setValue("review/auto_apply", False)
    win = MainWindow("http://hotseat", str(ws), http=httpx.Client(transport=httpx.MockTransport(fake)),
                     settings=settings, poll_ms=100, chat_store=ChatStore(tmp_path / "chats"))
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
    fake = FakeHotseat(sse(*tool_chunks("c1", "read_file", {"path": "hello.py"})),
                       sse(text_chunk("It prints **hi**.")))
    win, _ = window(tmp_path, fake, qapp)
    wait_for(qapp, lambda: win.model_box.count() > 1)
    assert [win.model_box.itemText(i) for i in range(win.model_box.count())] == ["auto", "auto:code", "coder"]
    wait_for(qapp, lambda: "coder loaded" in win.hotseat_label.text())

    ask(win, "what does hello.py do?")
    wait_for(qapp, lambda: not win.busy and win.send_btn.isEnabled())
    wait_for(qapp, lambda: "It prints hi." in win.transcript.toPlainText())
    text = win.transcript.toPlainText()
    assert "coder" in text and "rule:code" in text
    assert "read_file hello.py" in text and "1 lines" in text
    assert fake.chat_requests[0]["model"] == "auto"
    win.close()


def test_change_is_reviewed_before_it_is_written(tmp_path, qapp):
    fake = FakeHotseat(
        sse(*tool_chunks("c1", "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "hello"})),
        sse(text_chunk("Changed the greeting.")))
    win, ws = window(tmp_path, fake, qapp, review=True)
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
    assert win.tabs.currentWidget().editor.toPlainText() == "print('hello')\n"  # open tab reloaded
    assert not win.review.isVisible()
    settle(qapp)
    win.grab().save(str(tmp_path / "done.png"))
    if os.environ.get("HOTSEAT_GUI_SHOTS"):
        out = os.environ["HOTSEAT_GUI_SHOTS"]
        os.makedirs(out, exist_ok=True)
        for name in ("review.png", "done.png"):
            shutil.copy(tmp_path / name, os.path.join(out, name))
    win.close()


def test_the_file_pane_is_there_only_while_a_file_is_open(tmp_path, qapp):
    win, ws = window(tmp_path, FakeHotseat(), qapp)
    least = win.split.widget(1).minimumSizeHint().width()      # the chat's: depends on the system's fonts
    win.resize(260 + least + 300, 860)
    settle(qapp)
    assert not win.tabs.isVisible()
    left, chat, _ = win.split.sizes()
    assert left + chat > win.width() - 20                                  # the chat has all the room
    (ws / "b.py").write_text("b = 1\n")
    win.open_file(ws / "hello.py")
    win.open_file(ws / "b.py")
    settle(qapp)
    assert win.tabs.isVisible() and 250 < win.tabs.width() < 350 and abs(win.split.sizes()[0] - left) < 5     # what the chat spares
    win.close_current_tab()
    win.close_current_tab()
    win.resize(1600, 860)
    settle(qapp)
    win.open_file(ws / "hello.py")
    win.open_file(ws / "b.py")
    settle(qapp)
    assert abs(win.tabs.width() - 500) < 15                    # room for all of it: the squeeze wasn't remembered
    win.split.setSizes([left, win.split.width() - left - 420, 420])                # made narrower by hand
    win.close_current_tab()
    assert win.tabs.isVisible()                                # one is still open
    win.close_current_tab()
    win.resize(1500, 860)
    settle(qapp)
    assert not win.tabs.isVisible() and abs(win.split.sizes()[0] - left) < 5
    win.open_file(ws / "hello.py")
    settle(qapp)
    assert abs(win.tabs.width() - 420) < 15                    # as wide as it was left
    # View › File pane hides it while a file is open; opening one brings it back. Also with the sidebar hidden.
    win.act_sidebar.trigger()
    win.act_filepane.trigger()
    settle(qapp)
    assert not win.tabs.isVisible() and win.tabs.count() == 1 and win.act_filepane.isEnabled()
    win.open_file(ws / "hello.py")
    settle(qapp)
    assert win.tabs.isVisible() and win.act_filepane.isChecked() and abs(win.tabs.width() - 420) < 15
    win.act_sidebar.trigger()
    settle(qapp)
    assert abs(win.split.sizes()[0] - left) < 30, win.split.sizes()
    win.open_file(ws / "gone.py")                              # can't be opened: nothing changes
    win.close_current_tab()
    win.open_file(ws / "gone.py")
    assert not win.tabs.isVisible() and not win.act_filepane.isEnabled()
    if os.environ.get("HOTSEAT_GUI_SHOTS"):
        out = os.environ["HOTSEAT_GUI_SHOTS"]
        os.makedirs(out, exist_ok=True)
        win.resize(1400, 860)
        settle(qapp)
        win.grab().save(os.path.join(out, "no-file.png"))
        win.open_file(ws / "hello.py")
        settle(qapp)
        win.grab().save(os.path.join(out, "file.png"))
    win.close()


def test_reject_with_reason_and_editor_save(tmp_path, qapp):
    fake = FakeHotseat(
        sse(*tool_chunks("c1", "write_file", {"path": "new.txt", "content": "x"})),
        sse(text_chunk("OK.")))
    win, ws = window(tmp_path, fake, qapp, review=True)
    ask(win, "make new.txt")
    wait_for(qapp, lambda: win.review.isVisible())
    win.reason_edit.setText("call it notes.txt")
    win.reject_btn.click()
    wait_for(qapp, lambda: not win.busy)
    assert not (ws / "new.txt").exists()
    assert fake.chat_requests[1]["messages"][-1]["content"].endswith("Their reason: call it notes.txt")
    wait_for(qapp, lambda: "rejected" in win.transcript.toPlainText())  # redrawn on the UI thread

    win.open_file(ws / "hello.py")
    ed = win.tabs.currentWidget().editor
    ed.selectAll()
    ed.insertPlainText("print('edited')\n")  # like typing: marks the document modified
    assert win.tabs.tabText(win.tabs.currentIndex()).endswith("●")
    win.save_current()
    assert (ws / "hello.py").read_text(encoding="utf-8") == "print('edited')\n"
    win.close()


def test_stop_while_waiting_for_review(tmp_path, qapp):
    fake = FakeHotseat(sse(*tool_chunks("c1", "write_file", {"path": "x.txt", "content": "x"})))
    win, ws = window(tmp_path, fake, qapp, review=True)
    ask(win, "write x")
    wait_for(qapp, lambda: win.review.isVisible())
    win.stop()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Stopped." in win.transcript.toPlainText())
    assert not (ws / "x.txt").exists() and not win.review.isVisible()
    win.close()


def test_markup_in_replies_is_shown_as_text(tmp_path, qapp):
    fake = FakeHotseat(sse(text_chunk("Wrap it in <div> and close with </div>; `<b>` stays code.")),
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


def test_lines_show_status_time_and_speed(qapp):
    from hotseat.client.transcript import DONE, FAILED, WORKING, Entry, render

    now = 1000.0
    entries = [
        Entry("user", "hi", started=900),
        Entry("assistant", "Hel", model="coder", route="rule:code", status=WORKING, started=now - 100,
              first_token=now - 10, tokens=74),
        Entry("assistant", "done", model="coder", status=DONE, started=now - 50, ended=now - 20, tps=7.25),
        Entry("tool", tool={"name": "read_file", "args": {"path": "a.py"}, "summary": "3 lines"}, status=FAILED,
              started=now - 5, ended=now - 3),
        Entry("assistant", "", model="coder", status=WORKING, started=now - 42),
        Entry("assistant", "", model="coder", status=WORKING, started=now - 700, first_token=now - 600, tokens=4648,
              writing="write_file → ANALYSIS.md"),
        Entry("assistant", "x", model="35b", status=DONE, reasoning="# plan\n1. one <b>two</b>", started=1, ended=2),
    ]
    html = render(entries, now)
    assert html.count('src="status:busy"') == 3 and 'src="status:done"' in html and 'src="status:failed"' in html
    assert "1:40 · 7.4 tok/s" in html            # live: elapsed and measured speed
    assert "30 s · 7.2 tok/s" in html            # finished: llama-server's own speed
    assert "waiting for the model" in html       # no token yet
    assert "writing <code>write_file → ANALYSIS.md</code>" in html and "4,648 tokens" in html
    assert "▸ Thinking · 5 words" in html and "# plan" not in html          # collapsed by default
    entries[-1].expanded.append("thinking")
    html = render(entries, now)
    assert "▾ Thinking · 5 words" in html and "# plan<br>1. one &lt;b&gt;two&lt;/b&gt;" in html  # plain text


def test_busy_dot_animates(qapp):
    from PySide6.QtGui import QTextDocument

    from hotseat.client.transcript import BUSY_URL, Transcript

    t = Transcript()
    t.setHtml(f'<img src="{BUSY_URL.toString()}">')
    frames = set()
    for _ in range(4):
        t.advance()
        frames.add(t.document().resource(QTextDocument.ImageResource, BUSY_URL).cacheKey())
    assert len(frames) == 4


def test_chats_are_saved_and_reopened(tmp_path, qapp):
    fake = FakeHotseat(sse(text_chunk("First answer.")), sse(text_chunk("Second answer.")))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "first question")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: win.chat_list.count() == 1)
    first_chat = win.chat_id
    win.new_chat()
    ask(win, "another topic")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: win.chat_list.count() == 2)
    assert win.chat_list.item(0).text().startswith("another topic")  # newest first
    win.close()

    # A new window (a restart) reopens the last chat; the other one is a click away.
    win2, _ = window(tmp_path, FakeHotseat(sse(text_chunk("Third."))), qapp)
    settle(qapp)
    assert "another topic" in win2.transcript.toPlainText() and "Second answer." in win2.transcript.toPlainText()
    assert win2.agent.messages[-1] == {"role": "assistant", "content": "Second answer."}
    win2.open_chat(first_chat)
    settle(qapp)
    assert win2.act_rename.isEnabled() and win2.act_export.isEnabled() and win2.act_copy_answer.isEnabled()
    assert "First answer." in win2.transcript.toPlainText()
    assert [m["content"] for m in win2.agent.messages] == ["first question", "First answer."]
    ask(win2, "follow-up")
    wait_for(qapp, lambda: not win2.busy)
    store = ChatStore(tmp_path / "chats")
    wait_for(qapp, lambda: [m["content"] for m in store.load(first_chat)["messages"]][-2:] == ["follow-up", "Third."])
    win2.close()


def test_compact_button(tmp_path, qapp):
    from test_client_core import long_history

    fake = FakeHotseat(sse(text_chunk("- the summary")))
    win, _ = window(tmp_path, fake, qapp)
    win.agent.messages = long_history()
    win.compact_btn.click()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Compacted:" in win.transcript.toPlainText())
    assert "3 messages summarised, 1 old tool outputs removed" in win.transcript.toPlainText()
    assert win.agent.messages[0]["content"].startswith("[Summary of the earlier part")
    assert fake.chat_requests[0]["messages"][0]["content"].startswith("You compact a conversation")
    win.close()


# ---- starting / connecting / options ----------------------------------------------

def test_starts_the_hotseat_when_none_is_running(tmp_path, qapp, monkeypatch):
    def down(request):
        raise httpx.ConnectError("refused")

    started = []
    monkeypatch.setattr(MainWindow, "start_hotseat", lambda self: started.append(self.base_url))
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat)
    win = MainWindow("http://127.0.0.1:1", None, http=httpx.Client(transport=httpx.MockTransport(down)),
                     settings=settings, poll_ms=50, chat_store=ChatStore(tmp_path / "chats"))
    wait_for(qapp, lambda: started)
    settle(qapp, 0.3)
    assert started == ["http://127.0.0.1:1"]  # once, not on every poll
    win.close()

    # A remote hotseat is never started from here; a running one is just used.
    started.clear()
    win = MainWindow("http://gpu-box:8642", None, http=httpx.Client(transport=httpx.MockTransport(down)),
                     settings=settings, poll_ms=50, chat_store=ChatStore(tmp_path / "chats"))
    settle(qapp, 0.4)
    assert not started and "not running" in win.hotseat_label.text()
    win.close()


def test_restart_stops_a_foreign_hotseat_then_starts_one(tmp_path, qapp, monkeypatch):
    state = {"up": True, "shutdown": 0}

    def hotseat(request):
        if request.url.path == "/hotseat/shutdown":
            state["shutdown"] += 1
            state["up"] = False
            return httpx.Response(200, json={"status": "shutting down"})
        if not state["up"]:
            raise httpx.ConnectError("refused")
        return FakeHotseat()(request)

    started = []
    monkeypatch.setattr(MainWindow, "start_hotseat", lambda self: started.append(self.base_url))
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.IniFormat)
    win = MainWindow("http://127.0.0.1:8642", None, http=httpx.Client(transport=httpx.MockTransport(hotseat)),
                     settings=settings, poll_ms=10_000, chat_store=ChatStore(tmp_path / "chats"))
    wait_for(qapp, lambda: "started elsewhere" in win.hotseat_label.text())
    win.restart_hotseat()
    wait_for(qapp, lambda: started)
    assert state["shutdown"] == 1 and started == ["http://127.0.0.1:8642"]
    win.close()


def test_options_dialog_edits_settings_and_models(tmp_path, qapp, monkeypatch):
    import shutil as sh

    from PySide6.QtWidgets import QMessageBox

    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    from hotseat.config import PROJECT_ROOT, load_config
    from hotseat.registry import load_registry

    for name in ("hotseat.yaml", "models.yaml"):
        sh.copy(PROJECT_ROOT / "examples" / "m4000-workstation" / name, tmp_path / name)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    client = QtCore.QSettings(str(tmp_path / "client.ini"), QtCore.QSettings.IniFormat)
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), client=client)
    dlg.show()
    if os.environ.get("HOTSEAT_GUI_SHOTS"):
        settle(qapp, 0.2)
        dlg.grab().save(os.path.join(os.environ["HOTSEAT_GUI_SHOTS"], "options-hotseat.png"))
    dlg.widgets["port"].setValue(9100)
    dlg.widgets["auto_download"].setChecked(True)
    dlg.widgets["background_model_patterns"].setText("haiku, mini")

    dlg.show_page("Models › Language models")
    ids = [m["id"] for m in dlg.models]
    dlg.model_list.setCurrentRow(ids.index("qwen3-coder-30b-a3b"))
    assert dlg.m_id.text() == "qwen3-coder-30b-a3b" and dlg.m_caps["code"].value() == 9
    assert "--no-op-offload" in dlg.m_args.text()
    dlg.m_caps["code"].setValue(10)
    dlg.m_args.setText("-ngl 99 --n-cpu-moe 99")

    dlg._add_model()
    dlg.m_id.setText("tiny")
    dlg.src_local.setChecked(True)
    dlg.m_path.setText("D:/m/tiny.gguf")
    assert not dlg.m_repo.isVisible() and dlg.m_path.isVisible()
    if os.environ.get("HOTSEAT_GUI_SHOTS"):
        dlg.model_list.setCurrentRow(ids.index("qwen3-coder-30b-a3b"))
        settle(qapp, 0.2)
        dlg.grab().save(os.path.join(os.environ["HOTSEAT_GUI_SHOTS"], "options-models.png"))
        dlg.model_list.setCurrentRow(len(dlg.models) - 1)

    # A second router is refused with a readable message, and nothing is written.
    dlg.m_role.setCurrentText("router")
    dlg._save()
    assert warnings and "router" in warnings[-1] and not dlg.saved
    dlg.m_role.setCurrentText("main")
    dlg.c_compact.setValue(60)
    dlg.c_max_tokens.setValue(2048)
    dlg._save()
    assert dlg.saved and dlg.hotseat_changed
    assert int(client.value("client/compact_percent")) == 60 and int(client.value("client/max_tokens")) == 2048

    # Only client settings changed: Hotseat files are left alone (no restart needed).
    dlg2 = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), client=client)
    before = (tmp_path / "hotseat.yaml").stat().st_mtime_ns
    dlg2.c_compact.setValue(0)
    dlg2._save()
    assert dlg2.saved and not dlg2.hotseat_changed
    assert (tmp_path / "hotseat.yaml").stat().st_mtime_ns == before
    assert int(client.value("client/compact_percent")) == 0

    cfg = load_config(tmp_path / "hotseat.yaml")
    assert cfg.port == 9100 and cfg.auto_download and cfg.background_model_patterns == ["haiku", "mini"]
    reg = load_registry(tmp_path / "models.yaml")
    assert reg.get("qwen3-coder-30b-a3b").capabilities["code"] == 10
    assert reg.get("qwen3-coder-30b-a3b").args == ["-ngl", "99", "--n-cpu-moe", "99"]
    assert reg.get("tiny").path == Path("D:/m/tiny.gguf")
    assert "# Model registry." in (tmp_path / "models.yaml").read_text(encoding="utf-8")
    text = (tmp_path / "hotseat.yaml").read_text(encoding="utf-8")
    assert "idle_ttl_s: 0\n" in text and "startup_timeout_s: 600\n" in text  # not rewritten as 900.0


# ---- menus ---------------------------------------------------------------------

def test_menus_and_synced_controls(tmp_path, qapp, monkeypatch):
    fake = FakeHotseat(sse(text_chunk("Answer with **bold**.")))
    win, ws = window(tmp_path, fake, qapp)
    titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert titles == ["File", "Edit", "View", "Conversation", "Harness", "Help"]

    def texts(menu):
        for a in menu.actions():
            yield a.text() + a.toolTip()
            if a.menu():
                yield from texts(a.menu())
    assert not [t for t in texts(win.menuBar()) if "Hotseat" in t]      # the app's name: About only
    about = []
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "about", lambda _parent, *a: about.extend(a))
    win.act_about.trigger()
    assert about[0] == "About Hotseat" and "<h3>Hotseat " in about[1]
    wait_for(qapp, lambda: win.model_box.count() > 1)
    names = [a.text() for a in win.model_group.actions()]
    assert names == ["auto", "auto:code", "coder"]
    win.model_group.actions()[2].trigger()            # Conversation › Model › coder
    assert win.model_box.currentText() == "coder" and win.agent.model == "coder"
    assert win.auto_box.isChecked() and win._auto_approve  # on by default
    win.act_auto_apply.trigger()                      # the toolbar toggle and the menu item are one action
    assert not win.auto_box.isChecked() and not win._auto_approve
    win.auto_box.setChecked(True)
    assert win.act_auto_apply.isChecked() and win._auto_approve
    tb = win.findChild(QToolBar)
    assert all(not a.text() or a.isSeparator() or tb.widgetForAction(a) is None
               or tb.toolButtonStyle() == QtCore.Qt.ToolButtonIconOnly for a in tb.actions())
    assert win.act_open.toolTip() == "Open a folder to work in (Ctrl+O)"
    light = next(a for a in win.appearance_group.actions() if a.data() == "light")
    light.trigger()                                   # View › Appearance › Light: saved and applied
    from hotseat.client import theme
    assert win.settings.value("client/appearance") == "light" and not theme.current().dark
    assert win._recent_folders()[0] == str(ws.resolve())
    assert not win.act_stop.isEnabled() and win.act_send.isEnabled() and not win.act_rename.isEnabled()
    win.close()


def test_rename_export_and_copy_answer(tmp_path, qapp, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog

    fake = FakeHotseat(sse(text_chunk("Answer with **bold**.")))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "a question")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: win.chat_id and win.act_rename.isEnabled())
    before = ChatStore(tmp_path / "chats").list()[0].updated
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("My chat", True))
    win.act_rename.trigger()
    info = ChatStore(tmp_path / "chats").list()[0]
    assert info.title == "My chat" and info.updated == before  # renaming doesn't reorder
    assert win.chat_list.item(0).text().startswith("My chat")

    out = tmp_path / "export.md"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), "Markdown (*.md)"))
    win.act_export.trigger()
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# My chat\n") and "## You\n\na question" in text and "Answer with **bold**." in text

    copied = []

    class Clip:  # the offscreen platform has no working clipboard
        def setText(self, text):
            copied.append(text)

    monkeypatch.setattr(QApplication, "clipboard", staticmethod(lambda: Clip()))
    win.act_copy_answer.trigger()
    assert copied == ["Answer with **bold**."]
    win.close()


def test_details_sections_toggle(tmp_path, qapp):
    final = {"choices": [{"index": 0, "delta": {}}],
             "timings": {"cache_n": 900, "prompt_n": 100, "prompt_per_second": 70.5, "predicted_n": 20,
                         "predicted_per_second": 7.5}}
    think = {"choices": [{"index": 0, "delta": {"reasoning_content": "Let me look at hello.py first."}}]}
    fake = FakeHotseat(sse(think, *tool_chunks("c1", "read_file", {"path": "hello.py"})),
                       sse(text_chunk("It prints hi."), final))
    win, _ = window(tmp_path, fake, qapp)
    ask(win, "what does hello.py do?")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "It prints hi." in win.transcript.toPlainText())
    text = win.transcript.toPlainText()
    assert "▸ Thinking · 6 words" in text and "Let me look" not in text
    assert "print('hi')" not in text  # the tool result is collapsed too

    steps = [i for i, e in enumerate(win.entries) if e.kind == "assistant"]
    tool = next(i for i, e in enumerate(win.entries) if e.kind == "tool")
    for i, section in ((steps[0], "thinking"), (tool, "details"), (steps[-1], "details")):
        win._link_clicked(QtCore.QUrl(f"toggle:{i}:{section}"))
    settle(qapp, 0.2)
    text = win.transcript.toPlainText()
    assert "Let me look at hello.py first." in text
    assert "path: hello.py" in text and "print('hi')" in text           # arguments and result
    assert "Read 100 new prompt tokens (900 more came from the cache) at 70.5 tok/s" in text
    assert "Wrote 20 tokens at 7.5 tok/s" in text and "Context in use: 1,020 tokens" in text
    win._link_clicked(QtCore.QUrl(f"toggle:{tool}:details"))           # and closed again
    settle(qapp, 0.2)
    assert "print('hi')" not in win.transcript.toPlainText()
    win.close()


def test_context_summary_wording():
    from hotseat.client.widgets import context_summary

    text, level, tip, fill = context_summary(3260, 65536, 75, "coder")
    assert text == "Context 3,260 / 65,536 (5%) · compacts at 75%" and level == "ok" and 0.04 < fill < 0.06
    assert "about 45,892 tokens from now" in tip
    assert context_summary(46000, 65536, 75)[0].endswith("compacting soon")          # within 10 points
    assert context_summary(50000, 65536, 75)[1:2] == ("due",)
    assert context_summary(62000, 65536, 0)[0].endswith("almost full: compact or start a new chat")
    assert context_summary(1200, None, 75)[1] == "unknown"
    assert context_summary(9000, 65536, 75, compacting=True)[0] == "Context · compacting…"


def test_context_meter_in_status_bar(tmp_path, qapp):
    class WithCtx(FakeHotseat):
        def __call__(self, request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": "auto"}, {"id": "coder", "role": "main", "ctx": 2000}]})
            return super().__call__(request)

    final = {"choices": [{"index": 0, "delta": {}}], "timings": {"cache_n": 0, "prompt_n": 1300, "predicted_n": 10}}
    fake = WithCtx(sse(text_chunk("Hi."), final))
    win, _ = window(tmp_path, fake, qapp)
    wait_for(qapp, lambda: win.model_ctx.get("coder") == 2000)
    ask(win, "hello")
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "/ 2,000" in win.context_label.text())
    assert win.context_label.text().startswith("Context 1,3") and win.context_label.text().endswith("compacting soon")
    assert win.context_meter.bar.isVisible() and win.context_meter.bar.value() > 600
    win.close()


# ---- composer: history, search, send/stop ------------------------------------------------

def test_message_history_up_down_and_draft(tmp_path, qapp):
    from PySide6.QtTest import QTest

    fake = FakeHotseat(sse(text_chunk("a")), sse(text_chunk("b")))
    win, _ = window(tmp_path, fake, qapp)
    for text in ("first question", "second question"):
        ask(win, text)
        wait_for(qapp, lambda: not win.busy)
    box = win.input
    box.setFocus()
    box.setPlainText("half-typed draft")
    box.moveCursor(QtGui.QTextCursor.Start)
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == "second question"
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == "first question"
    QTest.keyClick(box, QtCore.Qt.Key_Up)              # oldest: stays
    assert box.toPlainText() == "first question"
    QTest.keyClick(box, QtCore.Qt.Key_Down)
    QTest.keyClick(box, QtCore.Qt.Key_Down)            # past the newest: the draft is back
    assert box.toPlainText() == "half-typed draft"

    box.setPlainText("line one\nline two")             # Up only from the first line
    box.moveCursor(QtGui.QTextCursor.End)
    QTest.keyClick(box, QtCore.Qt.Key_Up)              # cursor was on line two: just moves up
    assert box.toPlainText() == "line one\nline two"

    # One long paragraph wraps onto several lines: Up and Down move through them first.
    long = " ".join(f"word{i}" for i in range(80))
    box.setPlainText(long)
    qapp.processEvents()
    assert box.document().firstBlock().layout().lineCount() > 2
    box.moveCursor(QtGui.QTextCursor.End)
    QTest.keyClick(box, QtCore.Qt.Key_Up)              # last shown line -> the one above, same text
    assert box.toPlainText() == long and box.textCursor().position() < len(long)
    while box._on_edge_line(top=True) is False:
        QTest.keyClick(box, QtCore.Qt.Key_Up)
        assert box.toPlainText() == long
    QTest.keyClick(box, QtCore.Qt.Key_Up)              # now on the first shown line: history
    assert box.toPlainText() == "second question"
    QTest.keyClick(box, QtCore.Qt.Key_Down)            # back to the draft (the long text), cursor at its end
    assert box.toPlainText() == long
    QTest.keyClick(box, QtCore.Qt.Key_Up)              # history again only from the first shown line
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == long

    box.setPlainText("")                               # browsing: Down inside a wrapped entry moves first
    box.history.append(long)
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == long
    box.moveCursor(QtGui.QTextCursor.Start)
    QTest.keyClick(box, QtCore.Qt.Key_Down)            # first shown line -> the next one, same text
    assert box.toPlainText() == long
    box.moveCursor(QtGui.QTextCursor.End)
    QTest.keyClick(box, QtCore.Qt.Key_Down)            # last shown line: on to the draft
    assert box.toPlainText() == ""
    box.history.pop()
    win.close()



def test_each_chat_has_its_own_message_history(tmp_path, qapp):
    from PySide6.QtTest import QTest

    fake = FakeHotseat(*(sse(text_chunk(x)) for x in "abc"))
    win, _ = window(tmp_path, fake, qapp)
    for text in ("first question", "second question"):
        ask(win, text)
        wait_for(qapp, lambda: not win.busy)
    first_chat = win.chat_id
    box = win.input
    win.new_chat()                                      # a new chat starts with none
    assert box.history == []
    box.setFocus()
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == ""
    ask(win, "other chat question")
    wait_for(qapp, lambda: not win.busy)
    assert box.history == ["other chat question"]
    second_chat = win.chat_id

    win.open_chat(first_chat)                           # back: its own messages
    assert box.history == ["first question", "second question"]
    QTest.keyClick(box, QtCore.Qt.Key_Up)
    assert box.toPlainText() == "second question"
    box.clear()
    win.open_chat(second_chat)
    assert box.history == ["other chat question"]
    win.close()

    # Saved with the chat: a new window reopening it has its messages again.
    win2, _ = window(tmp_path, FakeHotseat(), qapp)
    win2.open_chat(first_chat)
    assert win2.input.history == ["first question", "second question"]
    win2.close()


def test_reverse_history_search(tmp_path, qapp):
    from PySide6.QtTest import QTest

    win, _ = window(tmp_path, FakeHotseat(), qapp)
    win.input.history[:] = ["fix the login bug", "write tests", "explain the login flow", "deploy"]
    win.input.setPlainText("draft")
    win.input.setFocus()
    QTest.keyClick(win.input, QtCore.Qt.Key_R, QtCore.Qt.ControlModifier)
    assert win.search_row.isVisible()  # (offscreen windows never get keyboard focus to check)
    QTest.keyClicks(win.search_edit, "login")
    assert win.input.toPlainText() == "explain the login flow" and win.search_info.text() == "1 of 2"
    QTest.keyClick(win.search_edit, QtCore.Qt.Key_R, QtCore.Qt.ControlModifier)  # older match
    assert win.input.toPlainText() == "fix the login bug" and win.search_info.text() == "2 of 2"
    QTest.keyClick(win.search_edit, QtCore.Qt.Key_Return)                         # use it
    assert not win.search_row.isVisible() and win.input.toPlainText() == "fix the login bug"

    QTest.keyClick(win.input, QtCore.Qt.Key_R, QtCore.Qt.ControlModifier)
    QTest.keyClicks(win.search_edit, "nothing like this")
    assert win.search_info.text() == "no match"
    QTest.keyClick(win.search_edit, QtCore.Qt.Key_Escape)                         # cancel: text restored
    assert win.input.toPlainText() == "fix the login bug" and not win.search_row.isVisible()
    win.close()


def test_send_button_turns_into_stop(tmp_path, qapp):
    fake = FakeHotseat(sse(*tool_chunks("c1", "write_file", {"path": "x.txt", "content": "x"})))
    win, _ = window(tmp_path, fake, qapp, review=True)
    assert win.send_btn.property("mode") == "send"
    ask(win, "write x")
    wait_for(qapp, lambda: win.review.isVisible())
    assert win.send_btn.property("mode") == "stop" and win.send_btn.toolTip().startswith("Stop")
    win.send_btn.click()                                # stops the reply
    wait_for(qapp, lambda: not win.busy)
    settle(qapp, 0.2)
    assert win.send_btn.property("mode") == "send"
    win.close()


def test_transcript_doesnt_jump_while_something_runs(tmp_path, qapp):
    """Re-rendering every second (elapsed times) must keep the view still, at the bottom and in the middle."""
    from hotseat.client.transcript import DONE, WORKING, Entry

    win, _ = window(tmp_path, FakeHotseat(), qapp)
    win.resize(1100, 700)
    now = time.time()
    body = "Text with a list:\n\n" + "\n".join(f"- item {i}" for i in range(6)) + "\n\n```python\n" + \
        "\n".join(f"def f{i}(x):\n    return x * {i}" for i in range(8)) + "\n```\n"
    for i in range(25):
        win.entries.append(Entry(kind="user", text=f"question {i}", status=DONE, started=now - 900 + i))
        win.entries.append(Entry(kind="assistant", text=body, model="m", status=DONE, started=now - 900 + i,
                                 ended=now - 899 + i))
    win.entries.append(Entry(kind="tool", tool={"name": "run_command", "args": {"command": "make"}}, status=WORKING,
                             started=now))
    win._dirty = True
    settle(qapp, 0.5)
    bar = win.transcript.verticalScrollBar()
    for start in (bar.maximum(), bar.maximum() // 2):
        bar.setValue(start)
        settle(qapp, 0.1)
        seen = set()
        for _ in range(50):                                   # 2.5 s: at least two re-renders
            settle(qapp, 0.05)
            seen.add(bar.value())
        assert seen == {start}, (start, sorted(seen))
    win.close()


def test_file_changes_apply_without_asking_by_default_and_the_choice_is_remembered(tmp_path, qapp):
    fake = FakeHotseat(
        sse(*tool_chunks("c1", "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "hello"})),
        sse(text_chunk("Changed the greeting.")))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "greet with hello")
    wait_for(qapp, lambda: not win.busy)
    assert (ws / "hello.py").read_text(encoding="utf-8") == "print('hello')\n" and not win.review.isVisible()
    win.act_auto_apply.setChecked(False)
    win.close()
    again, _ = window(tmp_path, FakeHotseat(), qapp)       # same settings file
    assert not again.act_auto_apply.isChecked() and not again._auto_approve
    again.close()


def test_the_record_and_the_check_show_in_the_transcript(tmp_path, qapp):
    from hotseat.client.transcript import render

    fake = FakeHotseat(
        sse(*tool_chunks("c1", "edit_file", {"path": "hello.py", "old_text": "hi", "new_text": "hello"})),
        sse(text_chunk("I've changed the greeting to hello.")),
        sse(text_chunk("Verified")))
    win, ws = window(tmp_path, fake, qapp)
    ask(win, "greet with hello")
    wait_for(qapp, lambda: not win.busy)
    settle(qapp)        # the worker has ended; its last events (the record) are still queued
    kinds = [e.kind for e in win.entries]
    assert kinds[-3:] == ["assistant", "check", "record"], kinds
    assert not any(e.kind == "assistant" and "Verified" in e.text for e in win.entries)
    assert win.entries[-2].text == "Checked: the answer matches what was done"
    assert win.entries[-1].text == "Done in this task: edited hello.py (+1 -1)"
    html = render(win.entries)
    assert "Done in this task: edited hello.py (+1 -1)" in html and "matches what was done" in html
    win.close()


def test_save_a_made_picture_to_the_selected_folder(tmp_path, qapp, monkeypatch):
    import re
    from urllib.parse import unquote

    from hotseat.client import gui as gui_mod
    from hotseat.client.transcript import Entry
    win, ws = window(tmp_path, FakeHotseat(), qapp)
    made = tmp_path / "hotseat images" / "sdxl-1.0-1.png"     # in Hotseat's folder, outside the project
    made.parent.mkdir()
    made.write_bytes(b"\x89PNG fake")
    win.entries.append(Entry("assistant", "Seed `1`.", model="sdxl-1.0", route="image",
                             attachments=[{"name": made.name, "kind": "image", "path": str(made), "show": 256}]))
    win._dirty = True
    wait_for(qapp, lambda: "Save to…" in win.transcript.toPlainText())
    href = re.search(r'href="(savepicture:[^"]+)"', win.transcript.toHtml()).group(1)
    assert Path(unquote(href.split(":", 1)[1])) == made

    art = ws / "art" / "ships"
    art.mkdir(parents=True)
    (art / "old.png").write_bytes(b"x")
    starts = []
    answer = {"folder": str(art)}
    monkeypatch.setattr(gui_mod.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda parent, title, start: (starts.append(start), answer["folder"])[1]))
    assert win.selected_folder() == ws                       # nothing selected: the project folder
    win.tree.setCurrentIndex(win.fs_model.index(str(art / "old.png")))   # a file: its folder
    assert win.selected_folder() == art
    win._link_clicked(QtCore.QUrl(href))
    assert Path(starts[-1]) == art and (art / made.name).read_bytes() == made.read_bytes()
    assert "Saved art/ships/sdxl-1.0-1.png" in win.status.currentMessage().replace("\\", "/")

    asked = []                                               # already there: asks before replacing
    monkeypatch.setattr(gui_mod.QMessageBox, "question",
                        staticmethod(lambda *a, **k: (asked.append(a[2]), gui_mod.QMessageBox.No)[1]))
    (art / made.name).write_bytes(b"mine")
    win.save_picture(made)
    assert asked and (art / made.name).read_bytes() == b"mine"
    answer["folder"] = ""                                    # dialog cancelled: nothing happens
    win.save_picture(made)
    made.unlink()                                            # Hotseat's copy is gone
    win.save_picture(made)
    assert "isn't on this computer" in win.status.currentMessage()
    win.close()

def test_an_image_model_turns_the_message_into_a_picture(tmp_path, qapp, monkeypatch):
    import base64

    from hotseat.client.pictures import PictureJob
    img = QtGui.QImage(64, 48, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor("orange"))
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    png = bytes(buf.data())
    saved = tmp_path / "pictures" / "sd-turbo-1.png"
    asked = []
    import threading
    cancelled = threading.Event()

    class Hotseat(FakeHotseat):
        def __call__(self, request):
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [
                    {"id": "auto"}, {"id": "coder", "role": "main"},
                    {"id": "sd-turbo", "role": "image", "size": "512x512", "steps": 1, "description": "fast",
                     "negative_prompt": False},
                    {"id": "sdxl", "role": "image", "size": "1024x1024", "steps": 20, "negative_prompt": True,
                     "default_negative_prompt": "blurry"}]})
            if request.url.path == "/v1/images/generations":
                asked.append(json.loads(request.content))
                if asked[-1]["prompt"] == "slow":
                    cancelled.wait(10)
                    return httpx.Response(499, json={"error": {"message": "cancelled"}})
                if asked[-1]["prompt"] == "broken":
                    return httpx.Response(503, json={"error": {"message": "no runner for sd-turbo"}})
                body = asked[-1]
                return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode(),
                                                           "path": str(saved),
                                                           **({"revised_prompt": body["prompt"] + ", watercolour"}
                                                              if body["model"] == "sdxl" else {})}],
                                                 "model": body["model"], "runner": "sd-vulkan",
                                                 "seed": body.get("seed", 77), "seconds": 8.9,
                                                 "negative_prompt": body.get("negative_prompt", "blurry")
                                                 if body["model"] == "sdxl" else None, "notes": []})
            if request.url.path == "/hotseat/images/cancel":
                assert json.loads(request.content)["id"] == asked[-1]["id"]
                cancelled.set()
                return httpx.Response(200, json={"cancelled": True})
            return super().__call__(request)

    fake = Hotseat()
    monkeypatch.setattr(PictureJob, "transport", httpx.MockTransport(fake))
    win, _ = window(tmp_path, fake, qapp)
    wait_for(qapp, lambda: win.model_box.count() > 2)
    assert win.image_models.keys() == {"sd-turbo", "sdxl"}
    win.model_box.setCurrentText("sd-turbo")
    assert win.negative_row.isHidden()                    # guidance 1: a negative prompt would do nothing
    assert not win.image_row.isHidden() and win.seed_edit.text() == ""    # Seed: for every image model
    assert win.input.placeholderText() == "Describe the picture"
    assert win.agent.model == "auto"                      # the conversation keeps its language model
    assert "makes a picture" in win.status.currentMessage()

    ask(win, "a red fox in the snow")
    wait_for(qapp, lambda: not win.busy and win._picture_job is None and "Seed 77" in win.transcript.toPlainText())
    assert asked[0].pop("id")
    assert asked[0] == {"model": "sd-turbo", "prompt": "a red fox in the snow", "response_format": "b64_json"}
    assert win.seed_edit.text() == "77"                   # empty: Hotseat picked it; filled in after
    answer = win.entries[-1]
    assert answer.kind == "assistant" and answer.model == "sd-turbo" and answer.status == "done"
    assert answer.attachments[0]["path"] == str(saved) and answer.attachments[0]["thumb"]
    assert saved.as_uri() in win.transcript.toHtml() or "sd-turbo-1.png" in win.transcript.toPlainText()
    assert fake.chat_requests == [] and win.agent.messages == []   # not sent to a language model

    win.model_box.setCurrentText("sdxl")                 # this one uses one: the Avoid field shows
    assert not win.negative_row.isHidden() and "blurry" in win.negative_edit.placeholderText()
    win.seed_edit.clear()
    ask(win, "a lighthouse")                            # empty field: the model's default, shown with the picture
    wait_for(qapp, lambda: not win.busy and win._picture_job is None and len(asked) == 2)
    assert "negative_prompt" not in asked[1] and "seed" not in asked[1]
    wait_for(qapp, lambda: "Avoided (the model's default): blurry" in win.transcript.toPlainText())
    assert "a lighthouse, watercolour" in win.entries[-1].text and "Full prompt" not in answer.text
    win.negative_edit.setText("text, watermark")
    win.negative_edit.textEdited.emit("text, watermark")
    ask(win, "a harbour")
    wait_for(qapp, lambda: not win.busy and win._picture_job is None and len(asked) == 3)
    assert asked[2]["negative_prompt"] == "text, watermark"
    assert asked[2]["seed"] == 77                         # the seed left in the field is used again
    assert win.entries[-2].note == "avoid: text, watermark · seed 77"
    win.seed_edit.setText("12345")
    ask(win, "a harbour at night")
    wait_for(qapp, lambda: not win.busy and win._picture_job is None and len(asked) == 4)
    assert asked[3]["seed"] == 12345
    wait_for(qapp, lambda: "Seed 12345" in win.transcript.toPlainText())
    win.seed_edit.clear()
    QtTest.QTest.keyClicks(win.seed_edit, "4a2b")
    assert win.seed_edit.text() == "42"                   # digits only
    win.seed_edit.setText("x1")                           # (only possible from code)
    ask(win, "a boat")
    assert len(asked) == 4 and "whole number" in win.status.currentMessage()
    assert win.input.toPlainText() == "a boat"            # kept, to send once the seed is fixed
    win.seed_edit.clear()
    win.model_box.setCurrentText("sd-turbo")
    win.model_box.setCurrentText("sdxl")
    assert win.negative_edit.text() == "text, watermark"       # kept for the model
    win.model_box.setCurrentText("auto")
    assert win.negative_row.isHidden() and win.image_row.isHidden() and "Ask about your files" in win.input.placeholderText()
    win.model_box.setCurrentText("sd-turbo")

    ask(win, "broken")
    wait_for(qapp, lambda: not win.busy and win._picture_job is None
             and "no runner for sd-turbo" in win.transcript.toPlainText())

    ask(win, "slow")                                    # Stop asks Hotseat to cancel the picture
    wait_for(qapp, lambda: win.busy and len(asked) == 6)
    assert win.send_btn.property("mode") == "stop"
    win.send_btn.click()
    wait_for(qapp, lambda: not win.busy and win._picture_job is None and cancelled.is_set())
    settle(qapp, 0.2)
    assert win.entries[-1].text == "Stopped." and win.send_btn.property("mode") == "send"
    win.close()


def _contrast(a: "QtGui.QColor", b: "QtGui.QColor") -> float:
    def lum(c):
        ch = [x / 255 for x in (c.red(), c.green(), c.blue())]
        ch = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in ch]
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_a_selected_two_line_row_is_readable(qapp, mode):
    """The lists in Options (models, image models, system prompts): a selected row's words stand out from
    its highlight in both themes (white on the light theme's pale blue was unreadable)."""
    from collections import Counter
    from PySide6.QtWidgets import QListWidget, QListWidgetItem
    from hotseat.client import theme
    from hotseat.client.widgets import TwoLineDelegate
    before = "dark" if theme.current().dark else "light"
    theme.apply(mode)
    try:
        lw = QListWidget()
        lw.setItemDelegate(TwoLineDelegate(lw))
        lw.resize(300, 200)
        for title, detail in (("qwen3.5-9b", "uses the default"), ("qwen3-coder-30b-a3b", "own: Prefer small changes")):
            item = QListWidgetItem()
            item.setData(TwoLineDelegate.TITLE, title)
            item.setData(TwoLineDelegate.DETAIL, detail)
            lw.addItem(item)
        lw.show()
        lw.setCurrentRow(1)
        qapp.processEvents()
        img = lw.viewport().grab().toImage()
        rect = lw.visualItemRect(lw.item(1))
        px = [img.pixelColor(x, y) for x in range(rect.left() + 2, rect.right() - 2)
              for y in range(rect.top() + 2, rect.bottom() - 2)]
        bg = Counter(c.rgb() for c in px).most_common(1)[0][0]
        bg_c = QtGui.QColor.fromRgb(bg)
        assert bg_c != QtGui.QColor(theme.current().base), "the row isn't drawn as selected"
        best = max(_contrast(c, bg_c) for c in px)
        assert best >= 4.5, f"{mode}: selected text contrast {best:.1f} on {bg_c.name()}"
    finally:
        lw.close()
        theme.apply(before)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_a_selected_table_row_is_readable(qapp, mode):
    """Options' tables (runners, image runners): a selected row as readable as a selected list row."""
    from collections import Counter
    from PySide6.QtWidgets import QAbstractItemView, QTableWidget, QTableWidgetItem
    from hotseat.client import theme
    before = "dark" if theme.current().dark else "light"
    theme.apply(mode)
    try:
        t = QTableWidget(2, 2)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        for r in range(2):
            for c in range(2):
                t.setItem(r, c, QTableWidgetItem(f"llama.cpp-b857{r}{c}-vulkan"))
        t.resize(400, 200)
        t.show()
        t.selectRow(1)
        qapp.processEvents()
        img = t.viewport().grab().toImage()
        rect = t.visualItemRect(t.item(1, 0)).intersected(img.rect())
        px = [img.pixelColor(x, y) for x in range(rect.left() + 1, rect.right() - 1)
              for y in range(rect.top() + 1, rect.bottom() - 1)]
        bg = QtGui.QColor.fromRgb(Counter(c.rgb() for c in px).most_common(1)[0][0])
        assert bg != QtGui.QColor(theme.current().base), "the row isn't drawn as selected"
        best = max(_contrast(c, bg) for c in px)
        assert best >= 4.5, f"{mode}: selected cell contrast {best:.1f} on {bg.name()}"
    finally:
        t.close()
        theme.apply(before)

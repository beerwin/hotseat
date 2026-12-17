"""MCP servers: config file, connecting, listing and calling tools (against tests/fake_mcp_server.py)."""

import json
import sys
import time
from pathlib import Path

import pytest

from hotseat.client.mcp_client import (
    McpManager, ServerConfig, load_servers, parse_import, probe, qualified_name, save_servers,
)

FAKE = str(Path(__file__).with_name("fake_mcp_server.py"))


def fake(name="fake", **kw) -> ServerConfig:
    return ServerConfig(name=name, command=sys.executable, args=[FAKE], **kw)


def wait(cond, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def test_config_file_round_trip_and_import(tmp_path):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps({"mcpServers": {}, "otherKey": 1}))
    servers = [fake(), ServerConfig("web", transport="http", url="http://localhost:9000/mcp",
                                    headers={"Authorization": "Bearer x"}, enabled=False, ask=False)]
    save_servers(path, servers)
    data = json.loads(path.read_text())
    assert data["otherKey"] == 1                                  # other keys kept
    assert data["mcpServers"]["web"] == {"type": "http", "url": "http://localhost:9000/mcp",
                                         "headers": {"Authorization": "Bearer x"}, "disabled": True,
                                         "askBeforeCall": False}
    assert load_servers(path) == servers

    pasted = parse_import('{"mcpServers": {"time": {"command": "uvx", "args": ["mcp-server-time"]},'
                          ' "remote": {"type": "streamable-http", "url": "https://x/mcp"}}}')
    assert [(s.name, s.transport, s.command or s.url) for s in pasted] == [
        ("time", "stdio", "uvx"), ("remote", "http", "https://x/mcp")]
    with pytest.raises(ValueError):
        parse_import("{}")


def test_names_fit_the_tool_name_rules():
    assert qualified_name("my server", "get.time") == "mcp__my_server__get_time"
    long = qualified_name("s" * 40, "t" * 40)
    assert len(long) == 64 and long.startswith("mcp__sss")


def test_connect_list_and_call(tmp_path):
    changes = []
    m = McpManager(on_change=lambda: changes.append(1), log_dir=tmp_path / "logs")
    try:
        m.start([fake(), fake("off", enabled=False)], workspace=str(tmp_path))
        assert wait(lambda: m.servers["fake"].status in ("connected", "error"))
        assert m.servers["fake"].status == "connected", m.servers["fake"].error
        assert m.servers["off"].status == "disabled"
        names = sorted(t.name for t in m.tools())
        assert names == ["add", "broken", "shout"]
        spec = next(t for t in m.openai_tools() if t["function"]["name"] == "mcp__fake__add")
        assert spec["function"]["parameters"]["properties"].keys() == {"a", "b"}
        assert spec["function"]["description"].startswith("[fake (MCP)] Add two whole numbers")

        assert m.call("mcp__fake__add", {"a": 2, "b": 3}) == (True, "5")
        ok, text = m.call("mcp__fake__shout", {"text": "hi"})
        assert ok and text == f"HI (from {tmp_path.name})"       # cwd defaults to the workspace
        ok, text = m.call("mcp__fake__broken", {})
        assert not ok and "broken" in text                        # the server's own error text
        assert m.call("mcp__nope__x", {})[0] is False
        text, tip, failed = m.status_text()
        assert text == "MCP · 1/1 servers · 3 tools" and not failed and "fake: connected, 3 tools" in tip
        assert changes
    finally:
        m.close()


def test_a_server_that_fails_to_start(tmp_path):
    m = McpManager(log_dir=tmp_path / "logs")
    try:
        m.start([ServerConfig("bad", command=sys.executable, args=[FAKE, "--crash"])])
        assert wait(lambda: m.servers["bad"].status == "error")
        assert "refusing to start" in m.servers["bad"].error   # the end of its stderr log
        assert m.status_text()[2] is True
    finally:
        m.close()


def test_workspace_placeholder_and_probe(tmp_path):
    ws = tmp_path / "proj"
    ws.mkdir()
    tools, err = probe(fake(cwd="${workspace}"), workspace=str(ws), log_dir=tmp_path)
    assert not err and sorted(t.name for t in tools) == ["add", "broken", "shout"]
    tools, err = probe(ServerConfig("none", command="definitely-not-a-command-xyz"))
    assert not tools and err


# ---- in the desktop client -------------------------------------------------------------------

from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)


def test_model_calls_an_mcp_tool_with_approval(tmp_path, qapp):
    from test_client_core import sse, text_chunk, tool_chunks
    from test_gui import FakeHotseat, settle, wait_for, window

    save_servers(tmp_path / "mcp.json", [fake()])
    fake_hotseat = FakeHotseat(sse(*tool_chunks("c1", "mcp__fake__add", {"a": 2, "b": 3})), sse(text_chunk("It is 5.")),
                               sse(*tool_chunks("c2", "mcp__fake__shout", {"text": "no"})), sse(text_chunk("OK, I won't.")))
    win, _ = window(tmp_path, fake_hotseat, qapp)
    wait_for(qapp, lambda: "3 tools" in win.mcp_label.text())
    assert win.mcp_label.isVisible()
    from test_gui import ask
    ask(win, "add 2 and 3")
    wait_for(qapp, lambda: fake_hotseat.chat_requests)
    tools = [t["function"]["name"] for t in fake_hotseat.chat_requests[0]["tools"]]
    assert "read_file" in tools and "mcp__fake__add" in tools          # offered next to the file tools
    wait_for(qapp, lambda: win.review.isVisible())
    assert win.review_title.text() == "The model wants to call fake › add (MCP)"
    assert '"a": 2' in win.diff_view.toPlainText() and win.apply_btn.text() == "Allow"
    win.apply_btn.click()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "It is 5." in win.transcript.toPlainText())
    assert fake_hotseat.chat_requests[1]["messages"][-1]["content"] == "5"   # the result went back
    assert "fake › add — 5" in win.transcript.toPlainText()

    ask(win, "shout no")
    wait_for(qapp, lambda: win.review.isVisible())
    win.reason_edit.setText("not now")
    win.reject_btn.click()                                              # Deny
    wait_for(qapp, lambda: not win.busy)
    assert fake_hotseat.chat_requests[3]["messages"][-1]["content"] == \
        "The user denied this call to fake › shout. Their reason: not now"
    settle(qapp, 0.2)
    win.close()


def test_options_mcp_tab(tmp_path, qapp, monkeypatch):
    import shutil as sh

    from PySide6.QtWidgets import QInputDialog

    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    from hotseat.config import PROJECT_ROOT
    from test_gui import wait_for

    for name in ("hotseat.yaml", "models.yaml"):
        sh.copy(PROJECT_ROOT / "examples" / "m4000-workstation" / name, tmp_path / name)
    mcp_path = tmp_path / "client" / "mcp.json"
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), mcp_path=mcp_path, workspace=str(tmp_path))
    dlg.show()
    dlg.tabs.setCurrentIndex(dlg.tabs.count() - 1)
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "MCP" and not dlg._mcp_right.isEnabled()

    dlg._mcp_add()
    dlg.s_name.setText("calc")
    dlg.s_command.setText(sys.executable)
    dlg.s_args.setText(f'"{FAKE}"')
    dlg.s_env.setPlainText("MODE=test\n# a comment\n")
    dlg.s_ask.setChecked(False)
    dlg._mcp_test()
    wait_for(qapp, lambda: dlg.s_result.text().startswith(("Connected", "Failed")), 30)
    assert dlg.s_result.text() == "Connected: 3 tools: add, shout, broken"  # in the server's order

    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *a, **k: (
        '{"mcpServers": {"calc": {"type": "http", "url": "http://localhost:9/mcp"}}}', True))
    dlg._mcp_import()                                                   # same name: kept as calc-2
    assert [c.name for c in dlg.mcp_servers] == ["calc", "calc-2"]
    assert not dlg.s_command.isVisible() and dlg.s_url.isVisible()     # HTTP fields for an HTTP server
    dlg._save()
    assert dlg.saved and dlg.mcp_changed
    saved = {c.name: c for c in load_servers(mcp_path)}
    assert saved["calc"].env == {"MODE": "test"} and saved["calc"].ask is False and saved["calc"].args == [FAKE]
    assert saved["calc-2"].url == "http://localhost:9/mcp"


def test_auto_apply_doesnt_skip_asking_servers_or_flagged_calls(tmp_path, qapp):
    from test_client_core import sse, text_chunk, tool_chunks
    from test_gui import FakeHotseat, ask, settle, wait_for, window

    quiet = fake()
    quiet.ask = False
    save_servers(tmp_path / "mcp.json", [fake(), ServerConfig(**{**quiet.__dict__, "name": "quiet"})])
    fh = FakeHotseat(sse(*tool_chunks("c1", "mcp__fake__add", {"a": 2, "b": 3})), sse(text_chunk("5.")),
                     sse(*tool_chunks("c2", "mcp__quiet__add", {"a": 1, "b": 1})), sse(text_chunk("2.")),
                     sse(*tool_chunks("c3", "mcp__quiet__shout", {"text": "x", "path": "D:\\elsewhere\\x.txt"})),
                     sse(text_chunk("Skipped.")))
    win, _ = window(tmp_path, fh, qapp)
    wait_for(qapp, lambda: "6 tools" in win.mcp_label.text())
    win.act_auto_apply.setChecked(True)
    ask(win, "add")
    wait_for(qapp, lambda: win.review.isVisible())                       # the server asks: the toggle doesn't skip it
    assert not win.review_warn.isVisible()
    win.apply_btn.click()
    wait_for(qapp, lambda: not win.busy)
    ask(win, "add quietly")
    wait_for(qapp, lambda: not win.busy)                                 # quiet server, nothing flagged: no review
    assert fh.chat_requests[3]["messages"][-1]["content"] == "2"
    ask(win, "shout")
    wait_for(qapp, lambda: win.review.isVisible())                       # quiet server, but flagged
    assert "works outside the open folder (D:\\elsewhere\\x.txt)" in win.review_warn.text()
    win.reject_btn.click()
    wait_for(qapp, lambda: not win.busy)
    settle(qapp, 0.2)
    win.close()

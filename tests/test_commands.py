"""The run_command tool: running, approval, limits, and its settings."""

import os
import sys
import threading
import time

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtCore")

from hotseat.client.agent import Agent, ToolOutput  # noqa: E402
from hotseat.client.commands import CommandRequest, CommandSettings, run  # noqa: E402
from hotseat.client.workspace import Workspace  # noqa: E402

from test_client_core import Script, sse, text_chunk, tool_chunks  # noqa: E402
from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)

WIN = sys.platform == "win32"
SHELLS = ["powershell", "cmd"] if WIN else ["bash"]
SLEEP = {"powershell": "Start-Sleep 30", "cmd": "ping -n 30 127.0.0.1 >nul", "bash": "sleep 30"}


@pytest.mark.parametrize("shell", SHELLS)
def test_output_and_exit_codes(tmp_path, shell):
    s = CommandSettings(shell=shell)
    seen = []
    r = run("echo hello", str(tmp_path), s, on_output=seen.append)
    assert r.exit_code == 0 and r.output.strip().strip('"') == "hello" and "".join(seen).strip().strip('"') == "hello"
    r = run("exit 3", str(tmp_path), s)
    assert r.exit_code == 3 and r.summary().startswith("exit 3")
    r = run("echo árvíztűrő", str(tmp_path), s)                  # non-ASCII survives
    assert "árvíztűrő" in r.output


def test_timeout_and_cancel_kill_the_command(tmp_path):
    shell = SHELLS[0]
    s = CommandSettings(shell=shell, timeout_s=2)
    t = time.monotonic()
    r = run(SLEEP[shell], str(tmp_path), s)
    assert r.timed_out and r.exit_code is None and time.monotonic() - t < 15
    assert "timed out after" in r.for_model()
    cancel = threading.Event()
    threading.Timer(1.0, cancel.set).start()
    r = run(SLEEP[shell], str(tmp_path), CommandSettings(shell=shell), cancel=cancel)
    assert r.cancelled and r.summary() == "stopped"


def test_long_output_is_cut(tmp_path):
    s = CommandSettings(shell=SHELLS[0], max_output_kb=4)
    cmd = "1..3000 | ForEach-Object { \"line $_\" }" if SHELLS[0] == "powershell" else "seq 1 3000 | sed 's/^/line /'"
    r = run(cmd, str(tmp_path), s)
    assert "characters left out" in r.output and r.output.startswith("line 1") and r.output.rstrip().endswith("line 3000")
    assert len(r.output) < 5000


def test_allowlist_rules():
    s = CommandSettings(approval="allowlist", allowlist=["git status", "uv run pytest"])
    assert s.allowed_without_asking("git status") and s.allowed_without_asking("git  status --short")
    assert s.allowed_without_asking("uv run pytest -q tests")
    assert not s.allowed_without_asking("git statusx")                       # whole words only
    assert not s.allowed_without_asking("git status; rm -rf x")              # no chains
    assert not s.allowed_without_asking("git status | Out-File x")
    assert not s.allowed_without_asking("git push")
    assert CommandSettings(approval="never").allowed_without_asking("anything")
    assert not CommandSettings(approval="always", allowlist=["git status"]).allowed_without_asking("git status")
    assert CommandRequest("git status --short", ".", "cmd").suggested_prefix() == "git status"
    assert CommandRequest("python -m pytest", ".", "cmd").suggested_prefix() == "python"
    assert CommandRequest("npm run build", ".", "cmd").suggested_prefix() == "npm run"


def make_agent(tmp_path, script, approve=lambda req: (True, ""), **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    (ws / "sub").mkdir(exist_ok=True)
    return Agent("http://h", Workspace(ws), approve, http=httpx.Client(transport=httpx.MockTransport(script)), **kw)


def test_agent_runs_commands_with_approval(tmp_path):
    shell = SHELLS[0]
    asked = []
    script = Script(sse(*tool_chunks("c1", "run_command", {"command": "echo built", "cwd": "sub"})),
                    sse(*tool_chunks("c2", "run_command", {"command": "echo nope"})),
                    sse(*tool_chunks("c3", "run_command", {"command": "echo x", "cwd": "../.."})),
                    sse(text_chunk("Done.")))
    answers = iter([(True, ""), (False, "not now")])
    agent = make_agent(tmp_path, script, approve=lambda req: (asked.append(req) or next(answers)),
                       commands=CommandSettings(shell=shell, approval="always"))
    events = []
    agent.send("build it", events.append)
    assert [r.command for r in asked] == ["echo built", "echo nope"] and asked[0].cwd.endswith("sub")
    assert script.requests[1]["messages"][-1]["content"].startswith("Exit code 0")
    assert "built" in script.requests[1]["messages"][-1]["content"]
    assert script.requests[2]["messages"][-1]["content"] == "The user didn't let this command run. Their reason: not now"
    assert "outside the workspace" in script.requests[3]["messages"][-1]["content"]
    assert any(isinstance(e, ToolOutput) and "built" in e.text for e in events)   # streamed
    assert "run_command runs in" in script.requests[0]["messages"][0]["content"]


def test_allowlist_never_and_turning_tools_off(tmp_path):
    shell = SHELLS[0]
    script = Script(sse(*tool_chunks("c1", "run_command", {"command": "echo ok"})), sse(text_chunk("Fine.")))
    agent = make_agent(tmp_path, script, approve=lambda req: pytest.fail("should not ask"),
                       commands=CommandSettings(shell=shell, approval="allowlist", allowlist=["echo"]))
    agent.send("go", lambda e: None)
    assert "ok" in script.requests[1]["messages"][-1]["content"]

    off = make_agent(tmp_path, Script(), disabled_tools={"run_command", "write_file"})
    names = {t["function"]["name"] for t in off.all_tools()}
    assert "run_command" not in names and "write_file" not in names and "read_file" in names
    assert "run_command runs in" not in off.system()
    script = Script(sse(*tool_chunks("c1", "run_command", {"command": "echo x"})), sse(text_chunk("OK.")))
    off = make_agent(tmp_path, script, disabled_tools={"run_command"})
    off.send("go", lambda e: None)
    assert "turned off" in script.requests[1]["messages"][-1]["content"]


def test_review_panel_and_dont_ask_again(tmp_path, qapp):
    from test_gui import FakeHotseat, ask, settle, wait_for, window

    fake = FakeHotseat(sse(*tool_chunks("c1", "run_command", {"command": "echo from-the-model"})), sse(text_chunk("Ran it.")))
    win, _ = window(tmp_path, fake, qapp)
    win.settings.setValue("commands/shell", SHELLS[0])
    win.settings.setValue("commands/approval", "always")
    win.settings.setValue("commands/allowlist", [])
    win._configure_agent()
    win.act_auto_apply.setChecked(True)                         # doesn't cover commands
    ask(win, "run it")
    wait_for(qapp, lambda: win.review.isVisible())
    assert win.review_title.text() == "The model wants to run a command" and win.apply_btn.text() == "Run"
    assert "echo from-the-model" in win.diff_view.toPlainText()
    assert win.allow_prefix_box.isVisible() and "“echo from-the-model”" in win.allow_prefix_box.text()
    win.allow_prefix_box.setChecked(True)
    win.apply_btn.click()
    wait_for(qapp, lambda: not win.busy)
    wait_for(qapp, lambda: "Ran it." in win.transcript.toPlainText())
    assert "$ echo from-the-model — exit 0" in win.transcript.toPlainText()
    assert win.settings.value("commands/approval") == "allowlist"
    allow = win.settings.value("commands/allowlist")
    assert (allow if isinstance(allow, list) else [allow]) == ["echo from-the-model"]
    assert win.agent.commands.allowed_without_asking("echo from-the-model --again")
    assert not win.agent.commands.allowed_without_asking("echo something-else")
    tool = next(e for e in win.entries if e.kind == "tool")
    assert "from-the-model" in tool.tool["result"]
    settle(qapp, 0.1)
    win.close()


def test_options_tools_tab(tmp_path, qapp):
    import shutil

    from PySide6.QtCore import QSettings

    from hotseat.client.gui import command_settings, disabled_tools
    from hotseat.client.options import OptionsDialog
    from hotseat.client.settings import Settings
    from hotseat.config import PROJECT_ROOT

    for name in ("hotseat.yaml", "models.yaml"):
        shutil.copy(PROJECT_ROOT / "examples" / "m4000-workstation" / name, tmp_path / name)
    client = QSettings(str(tmp_path / "c.ini"), QSettings.IniFormat)
    fresh = command_settings(client)
    assert fresh.approval == "allowlist" and "git status" in fresh.allowlist and fresh.guard
    dlg = OptionsDialog(Settings.load(tmp_path / "hotseat.yaml"), client=client)
    dlg.show_tab("Tools")
    assert "uv run pytest" in dlg.t_allow.toPlainText() and dlg.t_guard.isChecked()
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Tools" and all(b.isChecked() for b in dlg.t_boxes.values())
    dlg.t_boxes["run_command"].setChecked(False)
    dlg.t_approval.setCurrentIndex(dlg.t_approval.findData("allowlist"))
    dlg.t_allow.setPlainText("git status\n\nuv run pytest\n")
    dlg.t_timeout.setValue(60)
    dlg.t_guard.setChecked(False)
    assert dlg.t_check.isChecked()                          # checking answers: on by default
    dlg.t_check.setChecked(False)
    dlg._save()
    assert str(client.value("tools/check_answers")).lower() == "false"
    assert disabled_tools(client) == {"run_command"}
    cmd = command_settings(client)
    assert cmd.approval == "allowlist" and cmd.allowlist == ["git status", "uv run pytest"] and cmd.timeout_s == 60
    assert not cmd.guard
    dlg.t_allow.setPlainText("my-tool run")
    dlg.t_common.click()
    lines = dlg.t_allow.toPlainText().splitlines()
    assert lines[0] == "my-tool run" and "git status" in lines and len(lines) == len(set(lines))


def test_safety_check_blocks_and_asks(tmp_path):
    shell = SHELLS[0]
    asked = []
    script = Script(sse(*tool_chunks("c1", "run_command", {"command": "git status; Remove-Item C:\\Users -Recurse"})),
                    sse(*tool_chunks("c2", "run_command", {"command": "rd /s /q sub"})),
                    sse(text_chunk("Done.")))
    agent = make_agent(tmp_path, script, approve=lambda req: (asked.append(req) or (False, "")),
                       commands=CommandSettings(shell=shell, approval="never"))
    events = []
    agent.send("clean up", events.append)
    refused = script.requests[1]["messages"][-1]["content"]
    assert refused.startswith("The client's safety check refused this command") and "deletes system or home folders" in refused
    assert [r.command for r in asked] == ["rd /s /q sub"]                 # "never ask" still asks for this one
    assert asked[0].warnings == ["deletes a folder and everything in it"]
    assert (tmp_path / "ws" / "sub").exists()
    done = [e for e in events if type(e).__name__ == "ToolFinished"]
    assert done[0].summary == "blocked: deletes system or home folders" and not done[0].ok

    # with the check off, the blocked command asks instead of being refused
    script = Script(sse(*tool_chunks("c1", "run_command", {"command": "shutdown /s /t 0"})), sse(text_chunk("OK.")))
    asked.clear()
    agent = make_agent(tmp_path, script, approve=lambda req: (asked.append(req) or (False, "no")),
                       commands=CommandSettings(shell=shell, approval="never", guard=False))
    agent.send("go", lambda e: None)
    assert asked and asked[0].warnings == ["shuts down or restarts the computer"]


def test_review_panel_shows_warnings(tmp_path, qapp):
    from test_gui import FakeHotseat, ask, settle, wait_for, window

    fake = FakeHotseat(sse(*tool_chunks("c1", "run_command", {"command": "rm -rf sub"})), sse(text_chunk("Left it.")))
    win, _ = window(tmp_path, fake, qapp)
    ask(win, "clean")
    wait_for(qapp, lambda: win.review.isVisible())
    assert win.review_warn.isVisible()
    assert win.review_warn.text() == "⚠ Safety check: this command deletes a folder and everything in it."
    assert not win.allow_prefix_box.isVisible()                         # no "don't ask again" for flagged commands
    win.reject_btn.click()
    wait_for(qapp, lambda: not win.busy)
    settle(qapp, 0.1)
    win.close()


def test_auto_apply_still_asks_for_flagged_changes(tmp_path, qapp):
    from test_gui import FakeHotseat, ask, settle, wait_for, window

    fake = FakeHotseat(sse(*tool_chunks("c1", "write_file", {"path": "notes.md", "content": "# Notes\n"})),
                       sse(*tool_chunks("c2", "write_file", {"path": ".git/hooks/pre-commit", "content": "#!/bin/sh\npytest\n"})),
                       sse(*tool_chunks("c3", "write_file", {"path": "clean.ps1", "content": "Remove-Item C:\\Users -Recurse\n"})),
                       sse(text_chunk("Done.")))
    win, _ = window(tmp_path, fake, qapp)
    assert win.act_auto_apply.text() == "Apply file changes without asking"
    win.act_auto_apply.setChecked(True)
    ask(win, "set up")
    wait_for(qapp, lambda: win.review.isVisible())                       # the hook asks; notes.md didn't
    assert (tmp_path / "ws" / "notes.md").exists()
    assert "git hook" in win.review_warn.text() and win.review_warn.text().startswith("⚠ Safety check: this change")
    win.reject_btn.click()
    wait_for(qapp, lambda: not win.busy)
    assert not (tmp_path / "ws" / ".git").exists() and not (tmp_path / "ws" / "clean.ps1").exists()
    blocked = fake.chat_requests[3]["messages"][-1]["content"]
    assert blocked.startswith("The client's safety check refused this change to clean.ps1") and "system or home" in blocked
    settle(qapp, 0.1)
    win.close()


def test_a_failed_command_asks_the_model_to_debug_it_first():
    from hotseat.client.commands import CommandResult

    failed = CommandResult(1, "Start-Process: A positional parameter cannot be found", 0.9, shell="powershell")
    text = failed.for_model()
    assert text.startswith("Exit code 1 (0.9 s).\nStart-Process:")
    assert "Debug it before trying a different approach" in text and "PowerShell" in text and "Start-Process" in text
    assert "Start-Process there" not in CommandResult(2, "x", 0.1, shell="bash").for_model()
    assert "bash" in CommandResult(2, "x", 0.1, shell="bash").for_model()
    assert "Debug" not in CommandResult(0, "ok", 0.1, shell="bash").for_model()
    assert "Debug" not in CommandResult(None, "", 5, timed_out=True).for_model()

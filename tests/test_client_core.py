"""Workspace file tools and the client's agent loop (no GUI, no real model)."""

import json

import httpx
import pytest

from harness.client.agent import (
    Agent, Finished, Routed, TextDelta, ToolFinished, ToolStarted,
)
from harness.client.workspace import Workspace, WorkspaceError


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_bytes(b"line one\r\nline two\r\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    return Workspace(tmp_path)


# ---- workspace -------------------------------------------------------------

def test_paths_cannot_leave_the_workspace(ws, tmp_path):
    for bad in ["../x.txt", str(tmp_path.parent / "x.txt"), "src/../../x"]:
        with pytest.raises(WorkspaceError, match="outside the workspace"):
            ws.resolve(bad)
    assert ws.resolve("src/app.py") == tmp_path / "src" / "app.py"


def test_list_read_search(ws):
    assert ws.list_files().splitlines() == [".git/", "src/", "notes.txt"]
    rec = ws.list_files(recursive=True).splitlines()
    assert "src/app.py" in rec and not any(r.startswith(".git") for r in rec)
    assert ws.read_file("notes.txt") == "line one\nline two"
    assert ws.read_file("src/app.py", offset=2, limit=1) == "[lines 2-2 of 2]\n    return a + b"
    assert ws.search(r"return") == "src/app.py:2: return a + b"
    with pytest.raises(WorkspaceError, match="does not exist"):
        ws.read_file("missing.py")


def test_binary_files_are_refused(ws, tmp_path):
    (tmp_path / "img.bin").write_bytes(b"\x89PNG\0\0\0")
    with pytest.raises(WorkspaceError, match="binary"):
        ws.read_file("img.bin")


def test_edit_keeps_crlf_and_shows_a_diff(ws, tmp_path):
    ch = ws.prepare_edit("notes.txt", "line two", "line 2")
    assert ch.summary == "edit notes.txt (+1 -1)"
    assert "-line two\n+line 2\n" in ch.diff
    assert ws.apply(ch) == "edited notes.txt (+1 -1)"
    assert (tmp_path / "notes.txt").read_bytes() == b"line one\r\nline 2\r\n"


def test_edit_needs_a_unique_match(ws):
    with pytest.raises(WorkspaceError, match="not found"):
        ws.prepare_edit("src/app.py", "nope", "x")
    ws.apply(ws.prepare_write("dup.txt", "a\na\n"))
    with pytest.raises(WorkspaceError, match="occurs 2 times"):
        ws.prepare_edit("dup.txt", "a", "b")
    assert ws.prepare_edit("dup.txt", "a", "b", replace_all=True).new == "b\nb\n"


def test_write_creates_folders_and_refuses_stale_changes(ws, tmp_path):
    ch = ws.prepare_write("docs/new/readme.md", "# Hi\n")
    assert ch.created and ch.diff.startswith("--- /dev/null")
    ws.apply(ch)
    assert (tmp_path / "docs" / "new" / "readme.md").read_text(encoding="utf-8") == "# Hi\n"

    stale = ws.prepare_edit("src/app.py", "a + b", "b + a")
    (tmp_path / "src" / "app.py").write_text("changed meanwhile\n", encoding="utf-8")
    with pytest.raises(WorkspaceError, match="changed on disk"):
        ws.apply(stale)


# ---- agent loop with a scripted backend -----------------------------------------

def sse(*chunks) -> bytes:
    out = b": keepalive\n\n"
    for c in chunks:
        out += b"data: " + json.dumps(c).encode() + b"\n\n"
    return out + b"data: [DONE]\n\n"


def text_chunk(t):
    return {"choices": [{"index": 0, "delta": {"content": t}}]}


def tool_chunks(call_id, name, args):
    s = json.dumps(args)
    half = len(s) // 2
    return [
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": s[:half]}}]}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": s[half:]}}]}}]},
    ]


class Script:
    """Answers each /v1/chat/completions with the next scripted SSE body; records requests."""

    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(200, content=self.bodies.pop(0), headers={
            "content-type": "text/event-stream", "x-harness-model": "coder", "x-harness-route": "rule:code"})


def make_agent(ws, script, approve=lambda ch: (True, "")):
    return Agent("http://harness", ws, approve, http=httpx.Client(transport=httpx.MockTransport(script)))


def test_agent_reads_then_edits_with_approval(ws, tmp_path):
    script = Script(
        sse(*tool_chunks("c1", "read_file", {"path": "src/app.py"})),
        sse(*tool_chunks("c2", "edit_file", {"path": "src/app.py", "old_text": "a + b", "new_text": "b + a"})),
        sse(text_chunk("Swapped "), text_chunk("the operands.")),
    )
    seen_changes = []
    agent = make_agent(ws, script, approve=lambda ch: (seen_changes.append(ch.summary) or True, ""))
    events = []
    agent.send("swap the operands in add", events.append)

    assert (tmp_path / "src" / "app.py").read_text(encoding="utf-8") == "def add(a, b):\n    return b + a\n"
    assert seen_changes == ["edit src/app.py (+1 -1)"]
    assert Routed("coder", "rule:code") in events
    assert [e.name for e in events if isinstance(e, ToolStarted)] == ["read_file", "edit_file"]
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "Swapped the operands."
    assert events[-1] == Finished()
    # The model saw the file content and the edit result.
    second = script.requests[1]["messages"]
    assert second[0]["role"] == "system" and "def add" in second[-1]["content"]
    assert script.requests[2]["messages"][-1]["content"].startswith("Done: edited src/app.py")
    assert agent.messages[-1] == {"role": "assistant", "content": "Swapped the operands."}


def test_rejected_change_is_reported_to_the_model(ws, tmp_path):
    script = Script(
        sse(*tool_chunks("c1", "write_file", {"path": "x.txt", "content": "hi"})),
        sse(text_chunk("OK, I left it.")),
    )
    agent = make_agent(ws, script, approve=lambda ch: (False, "wrong file"))
    events = []
    agent.send("write x", events.append)
    assert not (tmp_path / "x.txt").exists()
    assert ToolFinished("c1", "write_file", False, "rejected") in events
    assert script.requests[1]["messages"][-1]["content"] == "The user rejected this change to x.txt. Their reason: wrong file"


def test_cut_off_tool_call_is_explained_and_never_sent_back(ws, tmp_path):
    # The reply reached max_tokens inside write_file's content: the arguments end mid-string.
    cut = {"choices": [{"index": 0, "finish_reason": "length", "delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function",
         "function": {"name": "write_file", "arguments": '{"path": "speech.txt", "content": "first lines'}}]}}]}
    script = Script(
        sse(cut),
        sse(*tool_chunks("c2", "write_file", {"path": "speech.txt", "content": "part one\n"})),
        sse(*tool_chunks("c3", "write_file", {"path": "speech.txt", "content": "part two\n", "append": True})),
        sse(text_chunk("Saved.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("save the speech", events.append)
    assert ToolFinished("c1", "write_file", False, "cut off: the reply reached the output limit") in events
    second = script.requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["arguments"] == "{}"      # llama-server would refuse it
    assert "output limit (4096 tokens)" in second[-1]["content"] and "append" in second[-1]["content"]
    assert (tmp_path / "speech.txt").read_text(encoding="utf-8") == "part one\npart two\n"
    assert events[-1] == Finished()


def test_saved_chats_with_broken_tool_arguments_still_send(ws):
    # A chat saved before calls were checked: the history holds a cut-off call.
    script = Script(sse(text_chunk("Here it is.")))
    agent = make_agent(ws, script)
    agent.messages = [
        {"role": "user", "content": "save it"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path": "a.txt", "con'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Error: the arguments were not valid JSON"},
    ]
    events = []
    agent.send("output the text here", events.append)
    sent = script.requests[0]["messages"]
    assert sent[2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert agent.messages[1]["tool_calls"][0]["function"]["arguments"].startswith('{"path"')   # saved as it was
    assert events[-1] == Finished()


def test_tool_errors_go_back_to_the_model(ws):
    script = Script(
        sse(*tool_chunks("c1", "read_file", {"path": "../../etc/passwd"})),
        sse(text_chunk("I can't read that.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("read passwd", events.append)
    assert script.requests[1]["messages"][-1]["content"].startswith("Error: ../../etc/passwd is outside the workspace")
    assert events[-1] == Finished()


def test_harness_errors_end_the_turn(ws):
    def fail(request):
        return httpx.Response(503, json={"error": {"message": "could not load coder"}})

    agent = Agent("http://h", ws, lambda ch: (True, ""), http=httpx.Client(transport=httpx.MockTransport(fail)))
    events = []
    agent.send("hi", events.append)
    assert events[-1] == Finished(error="harness returned 503: could not load coder")

    script = Script(b'data: {"error": {"message": "context too long"}}\n\n')
    events = []
    make_agent(ws, script).send("hi", events.append)
    assert events[-1] == Finished(error="context too long")


def test_cancel_during_approval_leaves_valid_history(ws, tmp_path):
    script = Script(sse(*tool_chunks("c1", "write_file", {"path": "x.txt", "content": "hi"})))
    holder = {}

    def approve(ch):
        holder["agent"].cancel()
        return True, ""

    agent = holder["agent"] = make_agent(ws, script, approve)
    events = []
    agent.send("write x", events.append)
    assert events[-1] == Finished(cancelled=True)
    assert not (tmp_path / "x.txt").exists()
    assert agent.messages[-1] == {"role": "tool", "tool_call_id": "c1",
                                  "content": "Interrupted by the user before this ran."}


# ---- tool calls that arrive as text -------------------------------------------

def test_parse_qwen_coder_xml_calls():
    from harness.client.agent import parse_text_tool_calls

    text = ("Let me look first.\n<function=list_files>\n</function>\n</tool_call>")
    assert parse_text_tool_calls(text) == ("Let me look first.", [("list_files", {})])

    text = ("<tool_call>\n<function=edit_file>\n<parameter=path>\ncalc.py\n</parameter>\n"
            "<parameter=old_text>\n    return a\n</parameter>\n<parameter=new_text>\n    return b\n</parameter>\n"
            "<parameter=replace_all>\nfalse\n</parameter>\n</function>\n</tool_call>")
    assert parse_text_tool_calls(text) == ("", [("edit_file", {
        "path": "calc.py", "old_text": "    return a", "new_text": "    return b", "replace_all": False})])

    # Unknown tool names and prose about markup are left alone.
    assert parse_text_tool_calls("use <function=rm_rf> to ...")[1] == []


def test_parse_hermes_json_calls():
    from harness.client.agent import parse_text_tool_calls

    text = 'Reading it.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py", "limit": 5}}\n</tool_call>'
    assert parse_text_tool_calls(text) == ("Reading it.", [("read_file", {"path": "a.py", "limit": 5})])


def test_agent_runs_tool_calls_written_as_text(ws):
    from harness.client.agent import ContentReplaced

    script = Script(
        sse(text_chunk("Checking.\n<function=read_file>\n<parameter=path>\nsrc/app.py\n</parameter>\n"),
            text_chunk("</function>\n</tool_call>")),
        sse(text_chunk("It adds two numbers.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("what is in app.py", events.append)
    assert ContentReplaced("Checking.") in events
    assert ToolFinished("call_text_1_0", "read_file", True, "2 lines") in events
    assert agent.messages[1]["content"] == "Checking."
    assert "def add" in script.requests[1]["messages"][-1]["content"]
    assert events[-1] == Finished()


def test_trailing_tool_calls_in_thinking():
    from harness.client.agent import trailing_tool_calls

    call = "<tool_call>\n<function=read_file>\n<parameter=path>\na.html\n</parameter>\n" \
           "<parameter=limit>\n100\n</parameter>\n</function>\n</tool_call>"
    assert trailing_tool_calls("Let me read the CSS.\n\n" + call + "\n") == \
        [("read_file", {"path": "a.html", "limit": 100})]
    two = call + "\n" + call.replace("a.html", "b.html")
    assert [a["path"] for _, a in trailing_tool_calls("Both:\n" + two)] == ["a.html", "b.html"]
    # a call drafted mid-thought, followed by more thinking, is not run
    assert trailing_tool_calls("Maybe " + call + " no, I have enough. Answering now.") == []
    assert trailing_tool_calls("Done.\n" + call.replace("read_file", "rm_rf")) == []
    json_call = '<tool_call>\n{"name": "list_files", "arguments": {}}\n</tool_call>'
    assert trailing_tool_calls("Look first.\n" + json_call) == [("list_files", {})]


def reasoning_chunk(t):
    return {"choices": [{"index": 0, "delta": {"reasoning_content": t}}]}


def test_agent_runs_a_tool_call_left_in_the_thinking(ws):
    script = Script(
        sse(reasoning_chunk("I should look at the file.\n\n<tool_call>\n<function=read_file>\n"),
            reasoning_chunk("<parameter=path>\nsrc/app.py\n</parameter>\n</function>\n</tool_call>")),
        sse(text_chunk("It adds two numbers.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("what is in app.py", events.append)
    assert ToolFinished("call_think_1_0", "read_file", True, "2 lines") in events
    assert "def add" in script.requests[1]["messages"][-1]["content"]
    assert events[-1] == Finished()


def test_a_call_drafted_mid_thought_is_not_run(ws):
    script = Script(sse(reasoning_chunk("Could use <function=read_file><parameter=path>a</parameter></function>"
                                        " but no need."), text_chunk("It adds numbers.")))
    agent = make_agent(ws, script)
    events = []
    agent.send("what is in app.py", events.append)
    assert len(script.requests) == 1 and events[-1] == Finished()


# ---- progress, context size and compaction --------------------------------------

def test_tool_call_progress_and_context_measurement(ws):
    from harness.client.agent import Stats, ToolCallDelta

    final = {"choices": [{"index": 0, "delta": {}}],
             "timings": {"cache_n": 900, "prompt_n": 100, "predicted_n": 20, "predicted_per_second": 7.5}}
    script = Script(
        sse(*tool_chunks("c1", "write_file", {"path": "notes/a.md", "content": "x" * 50})),
        sse(text_chunk("Done."), final),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("write a note", events.append)
    deltas = [e for e in events if isinstance(e, ToolCallDelta)]
    assert deltas[0].name == "write_file" and deltas[-1].target == "notes/a.md"
    assert deltas[-1].chars == len(json.dumps({"path": "notes/a.md", "content": "x" * 50}))
    assert Stats(100, 20, 7.5, 1020) in events
    assert agent.last_model == "coder"
    assert 1020 < agent.context_used < 1040  # measured, plus an estimate of the final reply


def long_history():
    big = "line of file content\n" * 300
    return [
        {"role": "user", "content": "Analyse the project."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/one.py"}'}}]},
        {"role": "tool", "tool_call_id": "a", "content": big},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "src/two.py"}'}}]},
        {"role": "tool", "tool_call_id": "b", "content": big},
        {"role": "assistant", "content": "one.py loads data; two.py renders it."},
        {"role": "user", "content": "Now look at the tests."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "tests/t.py"}'}}]},
        {"role": "tool", "tool_call_id": "c", "content": big},
        {"role": "assistant", "content": "The tests cover loading only."},
    ]


def test_manual_compaction(ws):
    from harness.client.agent import SUMMARY_PROMPT, Compacted, CompactProgress, Compacting

    script = Script(sse(text_chunk("- Goal: analyse.\n"), text_chunk("- one.py loads, two.py renders.")))
    agent = make_agent(ws, script)
    agent.messages = long_history()
    events = []
    agent.compact(events.append)
    req = script.requests[0]
    assert req["messages"][0]["content"] == SUMMARY_PROMPT and "tools" not in req
    assert "USER: Analyse the project." in req["messages"][1]["content"]
    assert Compacting("manual") in events and CompactProgress(2) in events
    done = next(e for e in events if isinstance(e, Compacted))
    # The tail starts at the read of two.py (a tool result never loses its call).
    assert done.summarized == 3 and done.pruned == 1 and done.after < done.before and not done.error
    m = agent.messages
    assert m[0]["role"] == "user" and m[0]["content"].startswith("[Summary of the earlier part")
    assert "one.py loads, two.py renders." in m[0]["content"]
    assert "The user's current request" not in m[0]["content"]  # it is in the kept tail
    assert m[1]["role"] == "assistant" and m[1]["tool_calls"][0]["id"] == "b"
    assert m[-1]["content"] == "The tests cover loading only." and len(m) == 8
    assert events[-1] == Finished()


def test_auto_compaction_before_a_request(ws):
    script = Script(sse(text_chunk("- summary")), sse(text_chunk("Answer.")))
    agent = make_agent(ws, script)
    agent.model_ctx = {"auto": 2000}
    agent.compact_threshold = 0.5
    agent.messages = long_history()
    events = []
    agent.send("and the docs?", events.append)
    assert script.requests[0]["messages"][0]["content"].startswith("You compact a conversation")
    assert script.requests[1]["messages"][1]["content"].startswith("[Summary of the earlier part")
    assert events[-1] == Finished() and agent.messages[-1]["content"] == "Answer."


def test_context_overflow_compacts_and_retries(ws):
    bodies = [httpx.Response(400, json={"error": {"message": "the request exceeds the available context size"}}),
              httpx.Response(200, content=sse(text_chunk("- summary")), headers={"content-type": "text/event-stream"}),
              httpx.Response(200, content=sse(text_chunk("Answer.")), headers={"content-type": "text/event-stream"})]
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return bodies.pop(0)

    agent = Agent("http://h", ws, lambda ch: (True, ""), http=httpx.Client(transport=httpx.MockTransport(handler)))
    agent.messages = long_history()
    events = []
    agent.send("continue", events.append)
    assert len(seen) == 3 and events[-1] == Finished()
    assert seen[2]["messages"][1]["content"].startswith("[Summary of the earlier part")


def test_a_chat_stays_on_its_model(ws):
    script = Script(sse(text_chunk("One.")), sse(text_chunk("Two.")))
    agent = make_agent(ws, script)
    agent.send("first", lambda e: None)
    agent.send("second", lambda e: None)
    assert [r["model"] for r in script.requests] == ["auto", "coder"]
    agent.reset()
    assert agent.request_model == "auto"
    agent.model = "qwen3.5-9b"  # chosen by hand: always that one
    agent.last_model = "coder"
    assert agent.request_model == "qwen3.5-9b"


# ---- the record of what a task did, and checking answers against it ---------------

def test_claims_work_detection():
    from harness.client.agent import claims_work

    assert claims_work("**Fixes Applied:**\n1. **Reduced Entry Matching diagram size**")
    assert claims_work("I've updated the legend and fixed the overflow.")
    assert claims_work("- Fixed the typo in README")
    assert not claims_work("The function adds two numbers.")
    assert not claims_work("You could fix this by changing the viewBox.")
    assert not claims_work("Swapped the operands.")  # plain answers stay unchecked unless they list fixes
    assert claims_work("I've swapped the operands.") and claims_work("We have rewritten the intro.")
    assert claims_work("I made the boxes smaller.") and claims_work("I then swapped them.")
    assert not claims_work("I've analyzed the HTML and found three issues.")
    assert not claims_work("I have checked the file; it looks fine.")


def test_record_and_the_running_change_list(ws, tmp_path):
    script = Script(
        sse(*tool_chunks("c1", "edit_file", {"path": "src/app.py", "old_text": "a + b", "new_text": "b + a"})),
        sse(*tool_chunks("c2", "write_file", {"path": "notes.md", "content": "hi\n"})),
        sse(text_chunk("Swapped the operands and wrote notes.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("swap and note", events.append)
    third = script.requests[2]["messages"][-1]["content"]
    assert third.endswith("Changes made so far in this task: edited src/app.py (+1 -1); created notes.md (+1 -0).")
    assert events[-1].record == ["edited src/app.py (+1 -1)", "created notes.md (+1 -0)"]


def test_an_overstated_answer_is_sent_back_and_the_missing_change_made(ws, tmp_path):
    from harness.client.agent import Checked, Checking

    script = Script(
        sse(*tool_chunks("c1", "edit_file", {"path": "src/app.py", "old_text": "a + b", "new_text": "b + a"})),
        sse(text_chunk("**Fixes Applied:**\n1. Swapped the operands\n2. Added notes.md")),
        sse(*tool_chunks("c2", "write_file", {"path": "notes.md", "content": "hi\n"})),
        sse(text_chunk("Swapped the operands in add and created notes.md.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("swap and note", events.append)
    assert Checking(["edited src/app.py (+1 -1)"]) in events
    check = script.requests[2]["messages"][-1]
    assert check["role"] == "user" and "- edited src/app.py (+1 -1)" in check["content"]
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == "hi\n"
    assert Checked(False, changed=True) in events
    assert events[-1].record == ["edited src/app.py (+1 -1)", "created notes.md (+1 -0)"]


def test_a_matching_answer_is_verified_and_the_check_leaves_no_trace(ws):
    from harness.client.agent import Checked

    script = Script(
        sse(*tool_chunks("c1", "edit_file", {"path": "src/app.py", "old_text": "a + b", "new_text": "b + a"})),
        sse(text_chunk("I've swapped the operands in add.")),
        sse(text_chunk("Verified.")),
    )
    agent = make_agent(ws, script)
    events = []
    agent.send("swap", events.append)
    assert Checked(True) in events and events[-1] == Finished()
    assert agent.messages[-1] == {"role": "assistant", "content": "I've swapped the operands in add."}
    assert len(script.requests) == 3


def test_answers_are_checked_once_and_not_when_turned_off(ws):
    script = Script(sse(text_chunk("I've fixed it.")), sse(text_chunk("I've fixed it, really.")))
    agent = make_agent(ws, script)
    events = []
    agent.send("fix it", events.append)
    assert len(script.requests) == 2 and "no files were changed" in script.requests[1]["messages"][-1]["content"]
    off = Script(sse(text_chunk("I've fixed it.")))
    agent = make_agent(ws, off)
    agent.check_answers = False
    agent.send("fix it", events.append)
    assert len(off.requests) == 1



# ---- the scratch folder -------------------------------------------------------------

def test_scratch_scripts_are_temporary_and_kept_ones_are_listed(ws, tmp_path):
    from harness.client.agent import system_prompt

    (tmp_path / ".harness" / "scripts").mkdir(parents=True)
    (tmp_path / ".harness" / "scripts" / "screenshot.py").write_text("print(1)\n", encoding="utf-8")
    (tmp_path / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (tmp_path / ".git" / "info" / "exclude").write_text("# git ls-files --others --exclude-from=.git/info/exclude", encoding="utf-8")
    prompt = system_prompt(ws)
    assert ".harness/tmp/" in prompt and "Helpers already in .harness/scripts/: screenshot.py." in prompt

    seen = {}
    script = Script(
        sse(*tool_chunks("c1", "write_file", {"path": ".harness/tmp/check.ps1", "content": "Get-Date\n"})),
        sse(text_chunk("Checked.")),
    )
    asked = []
    agent = make_agent(ws, script, approve=lambda ch: (asked.append(ch) or True, ""))
    events = []
    agent.send("check something", lambda e: (events.append(e), seen.setdefault("during", (tmp_path / ".harness/tmp/check.ps1").exists())))
    assert asked[0].warnings == []                         # so it applies without a review (auto-apply)
    assert events[-1].record == ["created .harness/tmp/check.ps1 (+1 -0) (temporary, deleted when the task ends)"]
    assert not (tmp_path / ".harness" / "tmp").exists()    # deleted when the task ended
    assert (tmp_path / ".harness" / "scripts" / "screenshot.py").exists()
    exclude = (tmp_path / ".git" / "info" / "exclude").read_text(encoding="utf-8")
    assert exclude.endswith("\n/.harness/\n") and exclude.count("/.harness/") == 1
    ws.prepare_scratch()
    assert (tmp_path / ".git" / "info" / "exclude").read_text(encoding="utf-8").count("/.harness/") == 1
    assert ".harness" not in ws.list_files(".", recursive=True)


def test_scratch_is_cleared_when_a_task_fails(ws, tmp_path):
    script = Script(sse(*tool_chunks("c1", "write_file", {"path": ".harness/tmp/a.txt", "content": "x"})))
    agent = make_agent(ws, script)                         # the second request finds no scripted answer
    events = []
    agent.send("go", events.append)
    assert events[-1].error and not (tmp_path / ".harness" / "tmp").exists()

"""The client's chat loop: stream a reply from the harness, run the file tools the model asks for,
send the results back, and repeat until the model answers without a tool call.

GUI-free so it can be tested and reused; the GUI runs `Agent.send` on a worker thread and gets
progress through the `on_event` callback.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import httpx

from .workspace import Change, Workspace, WorkspaceError

TOOLS = [
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List the files and folders in a folder of the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Folder relative to the workspace root. Default: the root."},
            "recursive": {"type": "boolean", "description": "Also list everything below it (skips .git, node_modules and similar)."},
        }},
    }},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file. Long files can be read in parts with offset and limit (1-based line numbers).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "description": "First line to read. Default 1."},
            "limit": {"type": "integer", "description": "Number of lines. Default 2000."},
        }, "required": ["path"]},
    }},
    {"type": "function", "function": {
        "name": "search_files",
        "description": "Search the workspace's text files for a regular expression. Returns path:line: text for each match.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string", "description": "Python regular expression."},
            "path": {"type": "string", "description": "Folder or file to search. Default: the root."},
            "glob": {"type": "string", "description": "Only files whose name matches, e.g. *.py"},
        }, "required": ["pattern"]},
    }},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create a file, or replace a file's whole content. Folders are created as needed. "
                       "The user reviews the change before it is written.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "content": {"type": "string", "description": "The complete new content of the file."},
        }, "required": ["path", "content"]},
    }},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace exact text in an existing file. old_text must match the file exactly, including "
                       "indentation, and occur once (or set replace_all). The user reviews the change first.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "old_text": {"type": "string"},
            "new_text": {"type": "string"},
            "replace_all": {"type": "boolean"},
        }, "required": ["path", "old_text", "new_text"]},
    }},
]

WRITE_TOOLS = {"write_file", "edit_file"}
_TOOL_PARAMS = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in TOOLS}

# Tool calls written as text. llama-server turns these into structured tool calls, but when a model
# drifts from its template (Qwen3-Coder sometimes drops the <tool_call> wrapper) they arrive as
# plain content. Recognised only for this client's own tool names.
_XML_CALL = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|\Z)", re.S)
_XML_PARAM = re.compile(r"<parameter=([\w.-]+)>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|\Z)", re.S)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def _coerce(tool: str, param: str, value: str):
    kind = _TOOL_PARAMS.get(tool, {}).get(param, {}).get("type", "string")
    if kind == "boolean":
        return value.strip().lower() == "true"
    if kind == "integer":
        try:
            return int(value.strip())
        except ValueError:
            return value
    return value


def parse_text_tool_calls(text: str) -> tuple[str, list[tuple[str, dict]]]:
    """Find tool calls written as text. Returns (text before them, [(name, args)])."""
    calls: list[tuple[str, dict]] = []
    start: int | None = None
    for m in _XML_CALL.finditer(text):
        if m.group(1) not in _TOOL_PARAMS:
            continue
        args = {p.group(1): _coerce(m.group(1), p.group(1), p.group(2)) for p in _XML_PARAM.finditer(m.group(2))}
        calls.append((m.group(1), args))
        start = m.start() if start is None else start
    if not calls:
        for m in _JSON_CALL.finditer(text):
            try:
                obj = json.loads(m.group(1))
                args = obj.get("arguments") or {}
                args = json.loads(args) if isinstance(args, str) else args
            except (ValueError, AttributeError):
                continue
            if isinstance(obj, dict) and obj.get("name") in _TOOL_PARAMS and isinstance(args, dict):
                calls.append((obj["name"], args))
                start = m.start() if start is None else start
    if not calls:
        return text, []
    before = text[:start].rstrip()
    if before.endswith("<tool_call>"):
        before = before[: -len("<tool_call>")].rstrip()
    return before, calls


def system_prompt(ws: Workspace) -> str:
    return (
        "You are a helpful assistant working with the user's files in the folder "
        f"{ws.root}. Use the tools to look at files before you answer questions about them, "
        "and to create or change files when the user asks. Paths are relative to that folder; "
        "nothing outside it can be reached. Read a file before editing it. Use edit_file for small "
        "changes and write_file for new files or full rewrites. The user approves every change, and "
        "may reject one with a reason; then adjust and try again or ask. Keep answers short and "
        "say what you changed."
    )


# ---- events sent to the UI ---------------------------------------------------

@dataclass
class RequestStarted:
    step: int


@dataclass
class Routed:
    model: str
    route: str


@dataclass
class TextDelta:
    text: str


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class ContentReplaced:
    """The streamed text of the current step turned out to contain tool calls; this is what remains."""
    text: str


@dataclass
class ToolStarted:
    call_id: str
    name: str
    args: dict


@dataclass
class ToolFinished:
    call_id: str
    name: str
    ok: bool
    summary: str


@dataclass
class Stats:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    tokens_per_s: float | None = None


@dataclass
class Finished:
    cancelled: bool = False
    error: str | None = None


Event = (RequestStarted | Routed | TextDelta | ReasoningDelta | ContentReplaced | ToolStarted | ToolFinished
         | Stats | Finished)

# approve(change) -> (approved, reason). Called on the worker thread; may block.
Approver = Callable[[Change], tuple[bool, str]]


class Cancelled(Exception):
    pass


class AgentError(Exception):
    pass


@dataclass
class _Turn:
    content: str = ""
    reasoning: str = ""
    tool_calls: dict[int, dict] = field(default_factory=dict)


class Agent:
    def __init__(
        self,
        base_url: str,
        workspace: Workspace,
        approve: Approver,
        *,
        model: str = "auto",
        http: httpx.Client | None = None,
        max_steps: int = 30,
        max_tokens: int = 8192,
    ):
        self.base_url = base_url.rstrip("/")
        self.workspace = workspace
        self.approve = approve
        self.model = model
        self.http = http or httpx.Client(timeout=httpx.Timeout(10, read=None))
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.messages: list[dict] = []
        self._cancel = threading.Event()
        self._resp: httpx.Response | None = None

    def reset(self) -> None:
        self.messages = []

    def cancel(self) -> None:
        """Stop the running `send` as soon as possible (callable from any thread)."""
        self._cancel.set()
        resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass

    # ---- the loop ----------------------------------------------------------

    def send(self, text: str, on_event: Callable[[Event], None]) -> None:
        self._cancel.clear()
        self.messages.append({"role": "user", "content": text})
        try:
            for step in range(1, self.max_steps + 1):
                turn = self._complete(step, on_event)
                calls = [turn.tool_calls[i] for i in sorted(turn.tool_calls)]
                msg: dict = {"role": "assistant", "content": turn.content or None}
                if calls:
                    msg["tool_calls"] = calls
                self.messages.append(msg)
                if not calls:
                    on_event(Finished())
                    return
                for call in calls:
                    self._check_cancel()
                    result = self._run_tool(call, on_event)
                    self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            on_event(Finished(error=f"stopped after {self.max_steps} steps"))
        except Cancelled:
            self._drop_dangling_tool_calls()
            on_event(Finished(cancelled=True))
        except Exception as e:  # network errors, harness errors
            self._drop_dangling_tool_calls()
            if self._cancel.is_set():
                on_event(Finished(cancelled=True))
            else:
                on_event(Finished(error=str(e) or type(e).__name__))

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def _drop_dangling_tool_calls(self) -> None:
        """After an interruption, make the history valid again: every tool call needs a result."""
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        for m in self.messages:
            for call in m.get("tool_calls") or []:
                if call["id"] not in answered:
                    self.messages.append({"role": "tool", "tool_call_id": call["id"],
                                          "content": "Interrupted by the user before this ran."})
                    answered.add(call["id"])

    # ---- one model call --------------------------------------------------

    def _complete(self, step: int, on_event: Callable[[Event], None]) -> _Turn:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt(self.workspace)}, *self.messages],
            "tools": TOOLS,
            "stream": True,
            "max_tokens": self.max_tokens,
        }
        on_event(RequestStarted(step))
        turn = _Turn()
        req = self.http.build_request("POST", self.base_url + "/v1/chat/completions", json=body)
        resp = self.http.send(req, stream=True)
        self._resp = resp
        try:
            self._check_cancel()
            if resp.status_code != 200:
                resp.read()
                raise AgentError(_error_message(resp))
            on_event(Routed(resp.headers.get("x-harness-model", self.model),
                            resp.headers.get("x-harness-route", "")))
            started = time.monotonic()
            for line in resp.iter_lines():
                self._check_cancel()
                if not line.startswith("data:"):
                    continue  # blank lines and ": keepalive" comments
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    err = chunk["error"]
                    raise AgentError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                self._absorb(chunk, turn, on_event)
                if chunk.get("timings") or chunk.get("usage"):
                    on_event(_stats(chunk, time.monotonic() - started))
        finally:
            self._resp = None
            resp.close()
        self._check_cancel()
        if not turn.tool_calls and ("<function=" in turn.content or "<tool_call>" in turn.content):
            turn.content, calls = parse_text_tool_calls(turn.content)
            for i, (name, args) in enumerate(calls):
                turn.tool_calls[i] = {"id": f"call_text_{step}_{i}", "type": "function",
                                      "function": {"name": name, "arguments": json.dumps(args)}}
            if calls:
                on_event(ContentReplaced(turn.content))
        return turn

    @staticmethod
    def _absorb(chunk: dict, turn: _Turn, on_event: Callable[[Event], None]) -> None:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                turn.reasoning += delta["reasoning_content"]
                on_event(ReasoningDelta(delta["reasoning_content"]))
            if delta.get("content"):
                turn.content += delta["content"]
                on_event(TextDelta(delta["content"]))
            for tc in delta.get("tool_calls") or []:
                slot = turn.tool_calls.setdefault(
                    tc.get("index", len(turn.tool_calls)),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
        for i, slot in turn.tool_calls.items():
            if not slot["id"]:
                slot["id"] = f"call_{i}"

    # ---- tools -----------------------------------------------------------

    def _run_tool(self, call: dict, on_event: Callable[[Event], None]) -> str:
        name = call["function"]["name"]
        raw = call["function"]["arguments"] or "{}"
        try:
            args = json.loads(raw)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            on_event(ToolStarted(call["id"], name, {}))
            on_event(ToolFinished(call["id"], name, False, "invalid arguments"))
            return f"Error: the arguments were not valid JSON ({e}). Call the tool again."
        on_event(ToolStarted(call["id"], name, args))
        try:
            ok, summary, result = self._dispatch(name, args)
        except WorkspaceError as e:
            ok, summary, result = False, str(e), f"Error: {e}"
        except TypeError as e:
            ok, summary, result = False, "bad arguments", f"Error: bad arguments for {name}: {e}"
        on_event(ToolFinished(call["id"], name, ok, summary))
        return result

    def _dispatch(self, name: str, args: dict) -> tuple[bool, str, str]:
        ws = self.workspace
        if name == "list_files":
            out = ws.list_files(args.get("path", "."), bool(args.get("recursive")))
            return True, f"{len(out.splitlines())} entries", out
        if name == "read_file":
            out = ws.read_file(args["path"], args.get("offset") or 1, args.get("limit") or 2000)
            return True, f"{len(out.splitlines())} lines", out
        if name == "search_files":
            out = ws.search(args["pattern"], args.get("path", "."), args.get("glob"))
            n = 0 if out == "no matches" else len(out.splitlines())
            return True, f"{n} matches", out
        if name in WRITE_TOOLS:
            if name == "write_file":
                change = ws.prepare_write(args["path"], args["content"])
            else:
                change = ws.prepare_edit(args["path"], args["old_text"], args["new_text"],
                                         bool(args.get("replace_all")))
            if change.old == change.new:
                return True, "no change", f"{change.path} already has that content; nothing was written."
            self._check_cancel()
            approved, reason = self.approve(change)
            self._check_cancel()
            if not approved:
                note = f" Their reason: {reason}" if reason else ""
                return False, "rejected", f"The user rejected this change to {change.path}.{note}"
            done = ws.apply(change)
            return True, done, f"Done: {done}."
        raise WorkspaceError(f"unknown tool {name}")


def _error_message(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else err
    except ValueError:
        msg = resp.text
    return f"harness returned {resp.status_code}: {msg or resp.reason_phrase}"


def _stats(chunk: dict, elapsed: float) -> Stats:
    t = chunk.get("timings") or {}
    u = chunk.get("usage") or {}
    return Stats(
        prompt_tokens=t.get("prompt_n") or u.get("prompt_tokens"),
        completion_tokens=t.get("predicted_n") or u.get("completion_tokens"),
        tokens_per_s=t.get("predicted_per_second"),
    )

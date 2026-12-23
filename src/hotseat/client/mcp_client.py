"""MCP (Model Context Protocol) servers for the desktop client.

Servers are configured in mcp.json, in the same `mcpServers` format Claude Desktop and Claude Code
use: a command to start (stdio) or a URL (streamable HTTP). The client keeps one connection per
enabled server on a background asyncio loop; their tools are offered to the model as
`mcp__<server>__<tool>` next to the built-in file tools, and calls are run from the agent's thread.
`${workspace}` in a command, argument, environment value, folder or URL is the open folder.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

TRANSPORTS = ("stdio", "http")
CONNECT_TIMEOUT = 60.0


@dataclass
class ServerConfig:
    name: str
    enabled: bool = True
    transport: str = "stdio"                 # stdio | http
    command: str = ""
    args: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    cwd: str = ""
    url: str = ""
    headers: dict = field(default_factory=dict)
    ask: bool = True                         # ask the user before each call
    timeout_s: float = 120.0

    def summary(self) -> str:
        if self.transport == "http":
            return self.url or "(no URL)"
        return " ".join([self.command, *map(str, self.args)]).strip() or "(no command)"


@dataclass
class McpCall:
    """A tool call waiting for the user's OK (shown in the review panel)."""
    server: str
    tool: str
    args: dict
    ask: bool = False                                   # the server is set to ask before each call
    warnings: list = field(default_factory=list)        # safety check: why it must be reviewed


@dataclass
class McpTool:
    server: str
    name: str            # the server's own tool name
    qualified: str       # what the model sees
    description: str
    schema: dict


@dataclass
class ServerState:
    config: ServerConfig
    status: str = "stopped"                  # stopped | connecting | connected | error | disabled
    error: str = ""
    tools: list = field(default_factory=list)
    session: object = None
    stop: object = None                      # asyncio.Event, on the manager's loop
    future: object = None


# ---- config file ------------------------------------------------------------------------------

def _server_from_json(name: str, d: dict) -> ServerConfig:
    kind = (d.get("type") or d.get("transport") or ("http" if d.get("url") else "stdio")).lower()
    if kind in ("streamable-http", "streamable_http", "streamablehttp", "sse"):
        kind = "http"
    return ServerConfig(
        name=name, enabled=not d.get("disabled", False), transport=kind if kind in TRANSPORTS else "stdio",
        command=str(d.get("command", "")), args=[str(a) for a in d.get("args", [])],
        env={str(k): str(v) for k, v in (d.get("env") or {}).items()}, cwd=str(d.get("cwd", "")),
        url=str(d.get("url", "")), headers={str(k): str(v) for k, v in (d.get("headers") or {}).items()},
        ask=bool(d.get("askBeforeCall", True)), timeout_s=float(d.get("timeout", 120)),
    )


def _server_to_json(c: ServerConfig) -> dict:
    d: dict = {}
    if c.transport == "http":
        d.update(type="http", url=c.url)
        if c.headers:
            d["headers"] = c.headers
    else:
        d["command"] = c.command
        if c.args:
            d["args"] = c.args
        if c.env:
            d["env"] = c.env
        if c.cwd:
            d["cwd"] = c.cwd
    if not c.enabled:
        d["disabled"] = True
    if not c.ask:
        d["askBeforeCall"] = False
    if c.timeout_s != 120:
        d["timeout"] = c.timeout_s
    return d


def load_servers(path: Path) -> list[ServerConfig]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [_server_from_json(n, d) for n, d in (data.get("mcpServers") or {}).items() if isinstance(d, dict)]


def save_servers(path: Path, servers: list[ServerConfig]) -> None:
    """Write the servers, keeping any other keys the file has."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data["mcpServers"] = {c.name: _server_to_json(c) for c in servers}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_import(text: str) -> list[ServerConfig]:
    """Servers from pasted JSON: {"mcpServers": {...}}, or the inner {name: {...}} mapping."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    servers = data.get("mcpServers", data)
    out = [_server_from_json(n, d) for n, d in servers.items() if isinstance(d, dict)]
    if not out:
        raise ValueError('no servers found (expected {"mcpServers": {"name": {"command": ...}}})')
    return out


# ---- tool names and results -------------------------------------------------------------------

def qualified_name(server: str, tool: str) -> str:
    def safe(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]", "_", s)
    name = f"mcp__{safe(server)}__{safe(tool)}"
    if len(name) > 64:  # the OpenAI tool-name limit
        name = name[:55] + "_" + hashlib.sha1(name.encode()).hexdigest()[:8]
    return name


def format_result(result) -> tuple[bool, str]:
    """(ok, text) from a CallToolResult."""
    parts = []
    for c in getattr(result, "content", None) or []:
        kind = getattr(c, "type", "")
        if kind == "text":
            parts.append(c.text)
        elif kind == "image":
            parts.append(f"[image: {getattr(c, 'mime_type', '') or 'image'}, not shown to the model]")
        elif kind == "audio":
            parts.append("[audio, not shown to the model]")
        elif kind == "resource":
            res = c.resource
            parts.append(getattr(res, "text", None) or f"[binary resource {getattr(res, 'uri', '')}]")
        elif kind == "resource_link":
            parts.append(f"[resource {getattr(c, 'uri', '')}]")
        else:
            parts.append(str(c))
    structured = getattr(result, "structured_content", None)
    if not parts and structured is not None:
        parts.append(json.dumps(structured, ensure_ascii=False, indent=1))
    text = "\n".join(p for p in parts if p) or "(no output)"
    is_error = bool(getattr(result, "is_error", False))
    if not hasattr(result, "content"):  # e.g. an input-required result
        return False, "The MCP server asked for more input, which this client doesn't support."
    return not is_error, text


def describe(e: BaseException) -> str:
    """The useful message from an exception, unwrapping exception groups."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    if isinstance(e, asyncio.TimeoutError | TimeoutError):
        return "timed out"
    msg = str(e).strip()
    return f"{type(e).__name__}: {msg}" if msg else type(e).__name__


# ---- connections ------------------------------------------------------------------------------

def _substitute(value: str, workspace: str) -> str:
    return value.replace("${workspace}", workspace)


class _Connector:
    """Opens one server's transport and session (inside an AsyncExitStack)."""

    def __init__(self, log_dir: Path | None, workspace: str):
        self.log_dir, self.workspace = log_dir, workspace

    async def open(self, stack: AsyncExitStack, c: ServerConfig):
        from mcp import ClientSession

        w = self.workspace
        if c.transport == "http":
            from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
            if not c.url:
                raise ValueError("no URL set")
            client = await stack.enter_async_context(create_mcp_http_client(
                headers={k: _substitute(v, w) for k, v in c.headers.items()} or None))
            read, write = await stack.enter_async_context(
                streamable_http_client(_substitute(c.url, w), http_client=client))
        else:
            from mcp.client.stdio import StdioServerParameters, stdio_client
            if not c.command:
                raise ValueError("no command set")
            params = StdioServerParameters(
                command=_substitute(c.command, w), args=[_substitute(str(a), w) for a in c.args],
                env={k: _substitute(v, w) for k, v in c.env.items()} or None,
                cwd=_substitute(c.cwd, w) or (w or None))
            log = stack.enter_context(open(self.log_path(c), "a", encoding="utf-8", errors="replace")) \
                if self.log_dir else stack.enter_context(open(__import__("os").devnull, "w"))
            read, write = await stack.enter_async_context(stdio_client(params, errlog=log))
        session = await stack.enter_async_context(ClientSession(read, write, read_timeout_seconds=c.timeout_s))
        await asyncio.wait_for(session.initialize(), CONNECT_TIMEOUT)
        return session

    def log_path(self, c: ServerConfig) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        return self.log_dir / f"mcp-{re.sub(r'[^A-Za-z0-9_.-]', '_', c.name)}.log"

    def log_tail(self, c: ServerConfig, lines: int = 6) -> str:
        if not self.log_dir or c.transport != "stdio":
            return ""
        try:
            text = self.log_path(c).read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return ""
        return "\n".join(text[-lines:])


async def _list_tools(session, server: str) -> list[McpTool]:
    from mcp import types
    tools, cursor = [], None
    while True:
        res = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor) if cursor else None)
        for t in res.tools:
            tools.append(McpTool(server, t.name, qualified_name(server, t.name),
                                 (t.description or t.title or "").strip(),
                                 dict(t.input_schema or {"type": "object", "properties": {}})))
        cursor = res.next_cursor
        if not cursor:
            return tools


class McpManager:
    """All configured servers, connected on a background asyncio loop."""

    def __init__(self, on_change: Callable[[], None] | None = None, log_dir: Path | None = None):
        self.on_change = on_change
        self.log_dir = log_dir
        self.workspace = ""
        self.servers: dict[str, ServerState] = {}
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp", daemon=True)
        self._thread.start()

    # ---- lifecycle -------------------------------------------------------------------------

    def start(self, configs: list[ServerConfig], workspace: str = "") -> None:
        """(Re)connect: stops the current servers, then starts every enabled one."""
        self.stop_all()
        self.workspace = workspace
        self.servers = {c.name: ServerState(c, status="connecting" if c.enabled else "disabled") for c in configs}
        for st in self.servers.values():
            if st.config.enabled:
                st.future = asyncio.run_coroutine_threadsafe(self._run(st), self._loop)
        self._changed()

    def stop_all(self, wait: float = 5.0) -> None:
        for st in self.servers.values():
            if st.stop is not None:
                self._loop.call_soon_threadsafe(st.stop.set)
        for st in self.servers.values():
            if st.future is not None:
                try:
                    st.future.result(wait)
                except Exception:
                    st.future.cancel()
        self.servers = {}

    def close(self) -> None:
        self.stop_all()
        self._loop.call_soon_threadsafe(self._loop.stop)

    async def _run(self, st: ServerState) -> None:
        st.stop = asyncio.Event()
        connector = _Connector(self.log_dir, self.workspace)
        try:
            async with AsyncExitStack() as stack:
                session = await connector.open(stack, st.config)
                st.tools = await _list_tools(session, st.config.name)
                st.session, st.status, st.error = session, "connected", ""
                self._changed()
                await st.stop.wait()
        except Exception as e:
            if st.status != "stopped":
                tail = connector.log_tail(st.config)
                st.status, st.error = "error", describe(e) + (f"\n{tail}" if tail else "")
        finally:
            st.session = None
            if st.status == "connected":
                st.status = "stopped"
            self._changed()

    def _changed(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    # ---- tools ---------------------------------------------------------------------------------

    def tools(self) -> list[McpTool]:
        return [t for st in self.servers.values() if st.status == "connected" for t in st.tools]

    def find(self, qualified: str) -> McpTool | None:
        return next((t for t in self.tools() if t.qualified == qualified), None)

    def openai_tools(self) -> list[dict]:
        return [{"type": "function", "function": {
            "name": t.qualified,
            "description": f"[{t.server} (MCP)] {t.description}"[:1024],
            "parameters": t.schema if t.schema.get("type") == "object" else {"type": "object", "properties": {}},
        }} for t in self.tools()]

    def needs_approval(self, qualified: str) -> bool:
        t = self.find(qualified)
        return True if t is None else self.servers[t.server].config.ask

    def call(self, qualified: str, args: dict) -> tuple[bool, str]:
        """Run a tool (blocking; from the agent's thread)."""
        t = self.find(qualified)
        if t is None:
            return False, f"{qualified} is not available (its MCP server is not connected)"
        st = self.servers[t.server]
        session = st.session
        if session is None:
            return False, f"MCP server {t.server} is not connected ({st.error or st.status})"
        fut = asyncio.run_coroutine_threadsafe(
            session.call_tool(t.name, args, read_timeout_seconds=st.config.timeout_s), self._loop)
        try:
            return format_result(fut.result(st.config.timeout_s + 5))
        except Exception as e:
            fut.cancel()
            return False, f"the call failed: {describe(e)}"

    def status_text(self) -> tuple[str, str, bool]:
        """(short text, tooltip, any errors) for the status bar."""
        if not self.servers:
            return "", "", False
        on = [s for s in self.servers.values() if s.config.enabled]
        connected = [s for s in on if s.status == "connected"]
        failed = [s for s in on if s.status == "error"]
        n_tools = sum(len(s.tools) for s in connected)
        text = f"MCP · {len(connected)}/{len(on)} servers · {n_tools} tools"
        lines = []
        for s in self.servers.values():
            state = {"connected": f"connected, {len(s.tools)} tools", "error": f"failed: {s.error}"}.get(s.status, s.status)
            lines.append(f"{s.config.name}: {state}")
        return text, "\n".join(lines), bool(failed)


def probe(config: ServerConfig, workspace: str = "", log_dir: Path | None = None) -> tuple[list[McpTool], str]:
    """Connect once, list the tools, disconnect (Options › Tools › MCP servers › Test). (tools, error)."""
    async def run():
        connector = _Connector(log_dir, workspace)
        try:
            async with AsyncExitStack() as stack:
                session = await connector.open(stack, config)
                return await _list_tools(session, config.name), ""
        except Exception as e:
            tail = connector.log_tail(config)
            return [], describe(e) + (f"\n{tail}" if tail else "")
    return asyncio.run(run())

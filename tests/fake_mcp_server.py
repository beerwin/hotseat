"""A tiny MCP server (stdio) for tests: add, shout, and a tool that always fails."""

import os
import sys

from mcp.server.mcpserver import MCPServer

app = MCPServer("fake")


@app.tool()
def add(a: int, b: int) -> int:
    """Add two whole numbers."""
    return a + b


@app.tool()
def shout(text: str) -> str:
    """Return the text in capitals, plus the server's working folder name."""
    return f"{text.upper()} (from {os.path.basename(os.getcwd())})"


@app.tool()
def broken() -> str:
    """Always fails."""
    raise ValueError("this tool always fails")


if __name__ == "__main__":
    if "--crash" in sys.argv:
        sys.exit("fake MCP server: refusing to start")
    app.run()

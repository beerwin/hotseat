"""Running shell commands for the model (the run_command tool).

Commands run in a real shell (PowerShell or Command Prompt on Windows, bash or sh elsewhere) in the
open folder, with the user's own permissions; the client asks before each one unless the Tools
settings say otherwise. Output (stdout and stderr together) streams to a callback while it runs, and
is cut to a head and tail when long. A timeout or a cancel kills the whole process tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from .guard import COMMON_PREFIXES

SHELLS_WINDOWS = {"powershell": "PowerShell", "cmd": "Command Prompt"}
SHELLS_POSIX = {"bash": "bash", "zsh": "zsh", "sh": "sh"}
SHELLS = SHELLS_WINDOWS if sys.platform == "win32" else {k: v for k, v in SHELLS_POSIX.items()
                                                         if k == "sh" or shutil.which(k)}


def default_shell() -> str:
    """PowerShell on Windows; elsewhere the user's login shell when it's one we know (zsh on macOS)."""
    if sys.platform == "win32":
        return "powershell"
    mine = os.path.basename(os.environ.get("SHELL", ""))
    if mine in SHELLS:
        return mine
    return "zsh" if sys.platform == "darwin" and "zsh" in SHELLS else ("bash" if "bash" in SHELLS else "sh")
APPROVAL_MODES = {"allowlist": "Ask unless the command starts with an allowed prefix",
                  "always": "Ask before every command",
                  "never": "Never ask (except for commands the safety check flags)"}


@dataclass
class CommandSettings:
    shell: str = field(default_factory=default_shell)
    timeout_s: int = 300
    max_output_kb: int = 64
    approval: str = "allowlist"                    # always | allowlist | never
    allowlist: list = field(default_factory=lambda: list(COMMON_PREFIXES))  # run without asking
    guard: bool = True                             # refuse what the safety check blocks

    def allowed_without_asking(self, command: str, distrust: bool = False) -> bool:
        """`distrust`: the chat holds untrusted content (web pages), so only the allowlist skips asking."""
        if self.approval == "never" and not distrust:
            return True
        if self.approval == "always":
            return False
        return self.on_allowlist(command)

    def on_allowlist(self, command: str) -> bool:
        cmd = " ".join(command.split())
        # a prefix allows the command only as whole words, and never a chain of commands
        if any(sep in cmd for sep in (";", "&&", "||", "|", "`", "$(", ">", "<", "\n")):
            return False
        return any(cmd == p or cmd.startswith(p + " ") for p in (" ".join(x.split()) for x in self.allowlist) if p)


@dataclass
class CommandRequest:
    """A command waiting for the user's OK (shown in the review panel)."""
    command: str
    cwd: str
    shell: str
    warnings: list = field(default_factory=list)   # what the safety check found (it must ask)

    def suggested_prefix(self) -> str:
        """What "don't ask again for commands starting with …" would allow: the first two words
        (or one, when the second is an option or a path)."""
        words = self.command.split()
        if len(words) >= 2 and not words[1].startswith(("-", "/", ".", "\\")) and "=" not in words[1]:
            return " ".join(words[:2])
        return words[0] if words else ""


@dataclass
class CommandResult:
    exit_code: int | None      # None: killed (timeout or stop)
    output: str
    seconds: float
    timed_out: bool = False
    cancelled: bool = False
    shell: str = ""            # the SHELLS key it ran in, for the debugging hint

    def for_model(self) -> str:
        if self.cancelled:
            head = "The user stopped the command."
        elif self.timed_out:
            head = f"The command timed out after {self.seconds:.0f} s and was stopped."
        else:
            head = f"Exit code {self.exit_code} ({self.seconds:.1f} s)."
        body = f"{head}\n{self.output}" if self.output else f"{head}\n(no output)"
        if self.exit_code and not (self.cancelled or self.timed_out):
            name = {**SHELLS_WINDOWS, **SHELLS_POSIX}.get(self.shell, "this shell")
            tip = (" (`start` is Start-Process there and passes no program flags; run a program with "
                   "`& \"C:\\path\\app.exe\" --flag`)") if self.shell == "powershell" else ""
            body += ("\n\nThe command failed. Debug it before trying a different approach: what does the "
                     f"error say? Is the syntax right for {name}{tip}? Are the paths and quoting right, and "
                     "does the program exist? Fix the command and run it again; switch approach only if "
                     "the cause can't be fixed.")
        return body

    def summary(self) -> str:
        if self.cancelled:
            return "stopped"
        if self.timed_out:
            return f"timed out after {self.seconds:.0f} s"
        lines = len(self.output.splitlines())
        return f"exit {self.exit_code} · {lines} line{'s' if lines != 1 else ''}"


def shell_argv(shell: str, command: str) -> list[str]:
    if shell == "powershell":
        exe = shutil.which("pwsh") or "powershell.exe"
        # UTF-8 out, so non-ASCII text survives; no profile, no prompts
        return [exe, "-NoProfile", "-NonInteractive", "-Command",
                "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; " + command]
    if shell == "cmd":
        return ["cmd.exe", "/d", "/s", "/c", command]
    return [shutil.which(shell) or "/bin/sh", "-c", command]


# Apps started from the Finder or Dock on macOS get a bare PATH (/usr/bin:/bin:/usr/sbin:/sbin), without
# Homebrew or the user's tools; add the usual places so `uv`, `node`, `git` from Homebrew are found.
EXTRA_PATH = {"darwin": ["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin", "~/.local/bin", "~/.cargo/bin"],
              "linux": ["~/.local/bin", "~/.cargo/bin", "/home/linuxbrew/.linuxbrew/bin"]}


def command_env() -> dict:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", NO_COLOR="1", TERM="dumb")
    key = "darwin" if sys.platform == "darwin" else "linux" if sys.platform.startswith("linux") else ""
    if key:
        parts = env.get("PATH", "").split(os.pathsep)
        extra = [os.path.expanduser(p) for p in EXTRA_PATH[key]]
        env["PATH"] = os.pathsep.join(parts + [p for p in extra if p not in parts and os.path.isdir(p)])
        env.setdefault("LANG", "en_US.UTF-8")
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGTERM)    # the whole group: the shell and what it started
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()


def _decode(raw: bytes) -> str:
    """UTF-8, or, for programs that ignore it (cmd.exe's own commands write to a pipe in the console's
    OEM code page, e.g. 852), the Windows code page."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        if sys.platform == "win32":
            return raw.decode("oem", errors="replace")
        import locale
        return raw.decode(locale.getpreferredencoding(False) or "latin-1", errors="replace")


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 2 // 3], text[-limit // 3:]
    return f"{head}\n… ({len(text) - len(head) - len(tail):,} characters left out) …\n{tail}"


def run(command: str, cwd: str, settings: CommandSettings, timeout_s: float | None = None,
        on_output: Callable[[str], None] | None = None, cancel: threading.Event | None = None) -> CommandResult:
    """Run `command`; stream output to on_output; stop on timeout or cancel."""
    timeout = min(float(timeout_s or settings.timeout_s), float(settings.timeout_s))
    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    env = command_env()
    t0 = time.monotonic()
    proc = subprocess.Popen(shell_argv(settings.shell, command), cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, **kwargs)
    chunks: list[str] = []

    def reader():
        for raw in iter(proc.stdout.readline, b""):
            text = _decode(raw).replace("\r\n", "\n")
            chunks.append(text)
            if on_output:
                on_output(text)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    timed_out = cancelled = False
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            cancelled = True
            break
        if time.monotonic() - t0 > timeout:
            timed_out = True
            break
        time.sleep(0.05)
    if timed_out or cancelled:
        _kill_tree(proc)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.kill()
    t.join(2)
    output = _clip("".join(chunks).rstrip("\n"), settings.max_output_kb * 1024)
    return CommandResult(None if (timed_out or cancelled) else proc.returncode, output,
                         time.monotonic() - t0, timed_out, cancelled, settings.shell)

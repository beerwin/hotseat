"""The command safety check: finds destructive or otherwise dangerous operations anywhere in a
command line, including ones hidden in chains, pipelines, nested shells (powershell -c, cmd /c,
bash -c, wsl, sudo, Start-Process), -EncodedCommand payloads, $(...) and `...` substitutions,
PowerShell backtick and cmd caret escapes, string concatenation, and inline python -c / node -e code.

check() sorts what it finds in two: `block` (refused without asking: the model is told why) and
`ask` (never runs on its own, even with an allowed prefix or with "never ask"; the user decides).

It is a guard rail against a model's mistakes, not a sandbox: it matches known patterns.
"""

from __future__ import annotations

import base64
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Command prefixes that are normally safe to run without asking (read-only, or tests and builds,
# which run the project's own code). The safety check still applies to every command.
_COMMON_ANY = [
    # looking around (ls, cat, pwd and tree are PowerShell aliases too)
    "ls", "cat", "pwd", "tree", "rg", "grep", "echo", "head", "tail", "wc",
    # git, reading
    "git status", "git diff", "git log", "git show", "git branch --list", "git branch -a", "git remote -v",
    "git rev-parse", "git ls-files", "git blame", "git grep", "git stash list", "git tag -l", "git describe",
    # versions
    "python --version", "python -V", "python3 --version", "node --version", "npm --version", "uv --version",
    "git --version", "dotnet --version", "cargo --version", "rustc --version", "go version", "java -version",
    # tests, linters, builds
    "uv run pytest", "pytest", "python -m pytest", "python3 -m pytest", "uv run ruff check", "ruff check",
    "uv run mypy", "mypy", "npm test", "npm run test", "npm run lint", "npm run build", "npx tsc --noEmit",
    "cargo test", "cargo check", "cargo build", "cargo clippy", "go test", "go build", "go vet",
    "dotnet build", "dotnet test", "mvn test", "gradle test",
]
_COMMON_WINDOWS = [
    "dir", "Get-ChildItem", "gci", "Get-Location", "type", "Get-Content", "Select-String", "findstr", "where.exe",
    "Get-Command", "Write-Output", "Get-Date", "Get-FileHash", "Test-Path", "Resolve-Path", "Measure-Object",
    "py --version", "py -m pytest",
]
_COMMON_POSIX = ["which", "file", "stat", "du -sh", "df -h", "uname", "make test", "make check"]
_COMMON_MACOS = ["sw_vers", "swift build", "swift test", "xcodebuild -list"]

# Command prefixes that are normally safe to run without asking (read-only, or tests and builds,
# which run the project's own code), for this system. The safety check still applies to every command.
COMMON_PREFIXES = _COMMON_ANY + (_COMMON_WINDOWS if sys.platform == "win32" else
                                 _COMMON_POSIX + (_COMMON_MACOS if sys.platform == "darwin" else []))


@dataclass
class Verdict:
    block: list[str] = field(default_factory=list)  # refused without asking
    ask: list[str] = field(default_factory=list)    # always asks the user

    def __bool__(self) -> bool:
        return bool(self.block or self.ask)


_ASK = "\0"  # marks a reason that asks instead of blocking (internal)

_SHELLS = {"powershell", "pwsh", "cmd", "bash", "sh", "zsh", "dash"}
_ELEVATE = {"sudo", "runas", "gsudo", "doas", "pkexec", "su", "run0"}
_WRAPPERS = _ELEVATE | {"env", "nohup", "time", "nice", "xargs", "call", "start", "wsl", "busybox", "exec",
                        "command", "timeout", "start-process", "saps", "invoke-command", "icm", "stdbuf",
                        "caffeinate", "arch", "ionice", "chrt", "taskset", "watch", "unbuffer", "setsid", "flock"}
_VALUE_OPTS = {"-u", "--user", "-d", "--distribution", "--cd", "-n", "-g", "-i", "-verb", "-windowstyle",
               "-workingdirectory", "-wait", "-computername", "-filepath", "-l", "-s", "-o", "-e"}
_INTERPRETERS = _SHELLS | {"iex", "invoke-expression", "python", "python3", "py", "node", "perl", "ruby", "php"}
_DOWNLOADERS = {"curl", "wget", "iwr", "irm", "invoke-webrequest", "invoke-restmethod", "start-bitstransfer"}
_DELETERS = {"rm", "del", "erase", "rd", "rmdir", "remove-item", "ri", "unlink", "shred"}
_MOVERS = {"move", "mv", "move-item", "mi", "ren", "rename", "rename-item"}
_SYSTEM_PATH = re.compile(
    r"^([a-z]:\\?$|[a-z]:[\\/](windows|program files|programdata|users[\\/]?$|boot)|[\\/]$|"
    r"/(etc|usr|bin|sbin|boot|var|lib|lib32|lib64|libx32|opt|srv|snap|nix|sys|dev|proc|run|root|"
    r"system|library|applications|private|volumes|cores)(/|$)|"           # Linux and macOS
    r"/(home|users)(/[^/]+)?/?$|/mnt/[a-z]/?$|~[\\/]?$|"
    r"(\$env:|%)(systemroot|windir|programfiles|programdata|userprofile|homepath|homedrive|appdata|localappdata)\b|"
    r"\$home[\\/]?$)")
_SECRET_PATH = re.compile(
    r"(\.ssh[\\/](id_|.*key|authorized_keys|config)|\.aws[\\/]credentials|\.azure[\\/]|\.git-credentials|"
    r"\.netrc|\.npmrc|\.pypirc|\.docker[\\/]config|login data|cookies\.sqlite|[\\/]cookies\b|key4\.db|"
    r"\.kube[\\/]config|\bwallet\.dat|\bhklm\\(sam|security|system)\b|[\\/]config[\\/]sam\b|"
    r"\.gnupg[\\/]|/etc/(shadow|gshadow|sudoers)|library[\\/]keychains|keyrings[\\/]|\.config[\\/]gcloud|"
    r"logins\.json|\.password-store|\.vault-token|tcc\.db|\.config[\\/]gh[\\/]hosts\.yml)")
# Files that run at login or on a schedule: writing to them makes a change outlive the session.
_PERSIST = re.compile(
    r"(\.bashrc|\.bash_profile|\.bash_login|(^|[\s'\"/~])\.profile\b|\.zshrc|\.zprofile|\.zshenv|\.zlogin|"
    r"config[\\/]fish[\\/]config\.fish|\.config[\\/]autostart|library[\\/]launch(agents|daemons)|"
    r"/etc/(profile|rc\.local|cron|systemd|init\.d|sudoers|environment|ld\.so\.preload|pam\.d)|"
    r"\.config[\\/]systemd[\\/]user|start menu[\\/]programs[\\/]startup|\$profile\b|"
    r"microsoft\.powershell_profile\.ps1|currentversion[\\/]run(once)?\b)")
_WRITES = re.compile(r">|\b(tee|cp|mv|copy|move|copy-item|move-item|set-content|add-content|ac|out-file|ln|"
                     r"new-item|ni|install|truncate|rm|del|remove-item|ri)\b|\bsed\s+(-\w*i|--in-place)")
_PROCESS_SYSTEM = re.compile(r"\b(svchost|csrss|lsass|winlogon|wininit|services|smss|explorer|dwm|systemd|init|"
                             r"launchd|kernel_task|windowserver|loginwindow|xorg|gnome-shell|plasmashell|sshd)\b")


# ---------------------------------------------------------------------------------------- parsing

def _encoded_payloads(cmd: str) -> list[str]:
    """Payloads of `powershell -EncodedCommand <base64>` (UTF-16LE)."""
    out = []
    for m in re.finditer(r"(?i)\b(?:powershell|pwsh)(?:\.exe)?\b[^|;&\n]*?\s[-/]e(?:c|n|nc\w*)?\s+['\"]?([A-Za-z0-9+/=]{8,})",
                         cmd):
        try:
            out.append(base64.b64decode(m.group(1) + "=" * (-len(m.group(1)) % 4)).decode("utf-16-le"))
        except Exception:
            out.append("")
    return out


def normalize(cmd: str) -> str:
    """Undo what hides a command from a plain look: escapes, concatenation, case, $env:ComSpec."""
    s = cmd.replace("`\r\n", " ").replace("`\n", " ").replace("`", "").replace("^", "")
    for _ in range(20):  # 'Rem'+'ove-Item' -> 'Remove-Item'
        s2 = re.sub(r"(['\"])([^'\"]*?)\1\s*\+\s*(['\"])([^'\"]*?)\3", lambda m: f"'{m.group(2)}{m.group(4)}'", s)
        if s2 == s:
            break
        s = s2
    s = s.lower()
    s = re.sub(r"\$\{env:(\w+)\}", r"$env:\1", s)
    s = re.sub(r"\$\{(\w+)\}", r"$\1", s)                                   # ${HOME} -> $home
    return re.sub(r"\$env:comspec|%comspec%", "cmd", s)


def _split(s: str) -> list[list[str]]:
    """Pipelines (lists of stages) of a normalized command line; separators inside quotes don't count."""
    pipelines: list[list[str]] = []
    stages: list[str] = []
    buf: list[str] = []
    quote = None

    def end_stage():
        text = "".join(buf).strip()
        if text:
            stages.append(text)
        buf.clear()

    def end_pipeline():
        end_stage()
        if stages:
            pipelines.append(stages[:])
        stages.clear()

    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if quote:
            buf.append(c)
            if c == quote:
                quote = None
            i += 1
            continue
        two = s[i:i + 2]
        if c in "'\"":
            quote = c
            buf.append(c)
        elif two in ("&&", "||", "$(", "<(", ">("):
            end_pipeline()
            i += 1
        elif c in ";\n\r" or (c == "{" and s[i + 1:i + 2] != "}") or (c == "}" and s[i - 1:i] != "{"):
            end_pipeline()
        elif c == "&" and "".join(buf).strip() and s[i - 1:i] != ">" and s[i + 1:i + 2] != ">":
            end_pipeline()           # cmd's "a & b" (a leading & is PowerShell's call operator)
        elif c == "|":
            end_stage()
        else:
            buf.append(c)
        i += 1
    end_pipeline()
    return pipelines


def _words(stage: str) -> list[str]:
    out = []
    for w in re.findall(r"\"[^\"]*\"|'[^']*'|\S+", stage):
        if not (w[:1] in "'\"" and w[-1:] == w[:1]):
            w = w.lstrip("(").rstrip(")")              # (grouping) and the end of $(...)
        if len(w) > 1 and w[0] == w[-1] and w[0] in "'\"":
            w = w[1:-1]
        out.append(w)
    return out


def _name(word: str) -> str:
    w = word.strip("&()'\" ")
    w = re.split(r"[\\/]", w)[-1] if not w.startswith("-") else w
    return re.sub(r"\.(exe|cmd|bat|com|ps1)$", "", w)


def _unwrap(words: list[str]) -> tuple[list[str], bool]:
    """The command inside sudo/env/xargs/wsl/start/Start-Process/...; and whether it's elevated."""
    elevated = False
    for _ in range(10):
        if not words or _name(words[0]) not in _WRAPPERS:
            break
        name = _name(words[0])
        rest = words[1:]
        if name in _ELEVATE or re.search(r"-verb\s+'?runas", " ".join(rest)):
            elevated = True
        if name == "su" and "-c" in rest:                    # su [user] -c "command"
            words = ["sh", "-c"] + rest[rest.index("-c") + 1:]
            continue
        i = 0
        while i < len(rest) and (rest[i].startswith(("-", "/")) or "=" in rest[i] or not rest[i]
                                 or rest[i].isdigit() or rest[i] in ("{}", "%%")):
            if rest[i] in _VALUE_OPTS and not (name in ("start-process", "saps") and rest[i] == "-filepath"):
                i += 1
            i += 1
        words = rest[i:]
    return words, elevated


def _inside(path: str, base: Path) -> Path | None:
    if re.match(r"^(~|\$|%)", path.strip("'\"")):
        return None          # ~, $HOME, $env:X, %VAR%: the shell expands them to somewhere else
    if os.sep == "/":        # Linux/macOS checking a Windows-style path: C:\x is elsewhere, \ separates
        if re.match(r"^[a-z]:[\\/]?", path, re.I):
            return None
        path = path.replace("\\", "/")
    try:
        p = Path(path)
        target = (p if p.is_absolute() or re.match(r"^[a-z]:", path) else base / p).resolve()
    except (OSError, ValueError):
        return None
    t, b = str(target).lower().rstrip("\\/"), str(base).lower().rstrip("\\/")
    if t == b:
        return base
    return target if t.startswith(b + "/") or t.startswith(b + "\\") else None


def _system(path: str, base: Path | None) -> bool:
    """A system or home folder, and not inside the open folder (which may be under /home or /Users)."""
    return bool(_SYSTEM_PATH.search(path)) and not (base is not None and _inside(path, base) is not None)


# ---------------------------------------------------------------------------------------- rules

def _delete_rules(name: str, args: list[str], workspace: Path | None) -> list[str]:
    rest = args[1:] if name == "git" else args
    flags = [a for a in rest if a.startswith("-") or re.fullmatch(r"/[a-z](:\S*)?", a)]
    paths = [a for a in rest if a not in flags and a]
    recursive = name == "shred" or any(
        a in ("/s", "--recursive") or re.fullmatch(r"-rec\S*", a) or (re.fullmatch(r"-[a-z]{1,3}", a) and "r" in a)
        for a in flags)
    base = workspace.resolve() if workspace else None
    wild = any("*" in a or "?" in a for a in paths)
    piped = any(re.search(r"\$_|\$psitem|%%|\{\}|%~", a) for a in paths)
    if name == "shred":
        return ["destroys files (shred)"]
    if any(_system(a, base) for a in paths):
        return ["deletes system or home folders"]
    if piped:
        return ["deletes whatever the previous command lists"]
    outside = [a for a in paths if base is None and re.match(r"^([a-z]:|[\\/~]|\$env:|%|\$home)", a)
               or base is not None and (re.match(r"^(\$env:|%|~|\$home)", a) or _inside(a, base) is None)]
    if outside:
        return ["deletes files outside the open folder"]
    whole = base is not None and any(_inside(a, base) == base for a in paths)
    if (recursive or wild) and (whole or (recursive and wild)):
        return ["deletes the whole open folder, or everything matching a wildcard, recursively"]
    if recursive:
        return [_ASK + "deletes a folder and everything in it"]
    if wild:
        return [_ASK + "deletes files by wildcard"]
    return []


def _shell_payload(name: str, args: list[str]) -> str | None:
    """The command a nested shell runs (powershell -c ..., cmd /c ..., bash -c ...)."""
    if name in ("powershell", "pwsh"):
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("-c", "-command") or a.startswith("-command"):
                return " ".join(args[i + 1:])
            if a in ("-file", "-f", "-encodedcommand", "-enc", "-ec", "-e"):
                return None
            if a.startswith("-"):
                i += 2 if a in ("-executionpolicy", "-ep", "-windowstyle", "-w", "-version", "-inputformat",
                                "-outputformat", "-configurationname") else 1
                continue
            return " ".join(args[i:])   # powershell <command>: the rest is the command
        return None
    if name == "cmd":
        for i, a in enumerate(args):
            if a in ("/c", "/k", "/r"):
                return " ".join(args[i + 1:])
        return None
    for i, a in enumerate(args):         # bash -c / -lc / -ec ...
        if re.fullmatch(r"-[a-z]*c", a):
            return " ".join(args[i + 1:])
    return None


_FIND_FILTERS = {"-name", "-iname", "-path", "-ipath", "-wholename", "-regex", "-iregex", "-newer", "-mtime",
                 "-mmin", "-atime", "-ctime", "-size", "-empty", "-user", "-perm"}


def _find_rules(args: list[str], workspace: Path | None, depth: int) -> list[str]:
    """find ... -delete, find ... -exec rm {} +, and other -exec commands."""
    base = workspace.resolve() if workspace else None
    starts = []
    for a in args:
        if a.startswith(("-", "(", "!")):
            break
        starts.append(a)
    starts = starts or ["."]
    reasons: list[str] = []
    deletes = "-delete" in args
    for flag in ("-exec", "-execdir", "-ok", "-okdir"):
        if flag in args:
            i = args.index(flag) + 1
            inner = []
            while i < len(args) and args[i] not in ("\\", "+", ";", "\\;"):
                inner.append(args[i])
                i += 1
            if inner and _name(inner[0]) in _DELETERS | {"shred", "srm"}:
                deletes = True
            elif inner:
                reasons += _stage([w for w in inner if w != "{}"], workspace, depth + 1)
    if deletes:
        if any(_system(p, base) for p in starts):
            reasons.append("deletes system or home folders")
        elif any(base is None and re.match(r"^([\\/~]|\$)", p) or base is not None and _inside(p, base) is None
                 for p in starts):
            reasons.append("deletes files outside the open folder")
        elif not _FIND_FILTERS & set(args):
            reasons.append("deletes everything under the folder (find without a name or age filter)")
        else:
            reasons.append(_ASK + "deletes the files it finds")
    return reasons


def _posix_rules(name: str, args: list[str], joined: str, workspace: Path | None) -> list[str]:
    """Linux and macOS: disks, boot, kernel and security settings, accounts, network, keychain, remote."""
    r: list[str] = []
    if name in {"blkdiscard", "sfdisk", "gdisk", "sgdisk", "cfdisk", "swapoff", "badblocks", "srm"}:
        r.append("changes or destroys disks, partitions or files")
    if name == "diskutil" and re.search(r"\b(erase\w*|reformat|partitiondisk|zerodisk|randomdisk|secureerase|"
                                        r"apfs\s+(delete\w*|erase\w*|resizecontainer)|resizevolume|splitpartition|"
                                        r"mergepartitions|eject)\b", joined):
        r.append("erases or repartitions a disk")
    if name == "hdparm" and re.search(r"--security-erase|--trim-sector|--write-sector|--make-bad-sector|--dco", joined):
        r.append("erases or damages a disk")
    if name == "nvme" and args[:1] and args[0] in ("format", "sanitize", "delete-ns"):
        r.append("erases a disk")
    if name == "cryptsetup" and re.search(r"\b(luksformat|erase|lukskillslot|luksremovekey|reencrypt)\b", joined) or \
            name == "fdesetup" and re.search(r"\b(disable|enable|removeuser|changerecovery)\b", joined):
        r.append("changes disk encryption")
    if name in {"lvremove", "vgremove", "pvremove", "lvreduce"} or \
            (name == "mdadm" and re.search(r"--zero-superblock|--stop|--remove|--fail", joined)):
        r.append("removes or shrinks volumes")
    if name in ("mount", "umount", "hdiutil") and args and not (name == "hdiutil" and args[0] in ("info", "imageinfo")):
        r.append(_ASK + "mounts or unmounts a file system")
    if name in {"update-grub", "grub-install", "grub-mkconfig", "efibootmgr", "bless", "nvram", "kextload",
                "kextunload", "kmutil", "insmod", "rmmod"} or (name == "modprobe" and re.search(r"(^|\s)(-r|--remove)\b", joined)):
        r.append("changes the boot setup or the kernel")
    if name == "sysctl" and re.search(r"(^|\s)-w\b|=", joined):
        r.append("changes kernel settings")
    if name == "setenforce" or (name.startswith("aa-") and name not in ("aa-status", "aa-enabled")) or \
            (name == "apparmor_parser" and re.search(r"(^|\s)(-r|--remove)\b", joined)):
        r.append("turns off or changes SELinux or AppArmor")
    if name == "csrutil" and re.search(r"\b(disable|clear|authenticated-root)\b", joined):
        r.append("turns off macOS System Integrity Protection")
    if name == "spctl" and re.search(r"--master-disable|--global-disable|--disable|--add", joined):
        r.append("turns off or bypasses Gatekeeper")
    if name == "xattr" and re.search(r"(^|\s)-\w*[cd]", joined):
        r.append(_ASK + "removes extended attributes (such as macOS's download quarantine)")
    if name == "chattr":
        r.append("changes file attributes (immutable, append-only)")
    if name == "setfacl":
        r.append("changes file ownership or permissions")
    if name == "chmod" and re.search(r"[ugoa]*\+[rwxt]*s|(^|\s)[2467][0-7]{3}\b", joined):
        r.append("makes a program run as its owner (setuid/setgid)")
    if name == "systemd-run":
        r.append(_ASK + "starts a background service")
    if name in {"groupadd", "groupdel", "groupmod", "gpasswd", "visudo", "vipw", "chsh", "sysadminctl", "dseditgroup",
                "adduser", "deluser", "addgroup", "delgroup"} or \
            (name == "dscl" and re.search(r"(^|\s)-(create|delete|passwd|append|change|merge)\b", joined)):
        r.append("changes user accounts")
    if (name == "nft" and re.search(r"\b(add|delete|flush|insert|replace)\b", joined)) or \
            (name == "firewall-cmd" and re.search(r"--(add|remove|set|reload|panic|zone)", joined)) or \
            (name == "pfctl" and re.search(r"(^|\s)-\w*[edff]", joined)) or name == "socketfilterfw":
        r.append("changes the firewall or network setup")
    if (name == "ip" and re.search(r"\b(link\s+(set|del\w*)|route\s+(del|add|flush|replace|change)|addr\s+(del|flush|add)|"
                                   r"rule\s+(del|add))\b", joined)) or \
            (name == "ifconfig" and re.search(r"\b(down|delete|-alias|alias)\b", joined)) or \
            (name == "nmcli" and re.search(r"\b(down|delete|off|modify)\b", joined)) or \
            (name == "networksetup" and re.search(r"-(set|remove|delete|create|add)", joined)) or \
            (name == "scutil" and "--set" in joined) or (name == "route" and re.search(r"\b(add|del|delete|flush)\b", joined)):
        r.append("changes the firewall or network setup")
    if name in ("pmset", "systemsetup") and re.search(r"(^|\s)-\w|\b(sleep|disablesleep|autorestart|hibernatemode)\b", joined) \
            and not re.search(r"(^|\s)-g\b", joined):
        r.append("changes power or system settings")
    if name == "defaults" and args[:1] and args[0] in ("write", "delete", "import", "rename"):
        r.append(_ASK + "changes macOS settings (defaults)")
    if name == "tmutil" and re.search(r"\b(delete\w*|disable\w*|thinlocalsnapshots|removedestination|"
                                      r"addexclusion|removeexclusion)\b", joined):
        r.append("deletes or turns off Time Machine backups")
    if name == "security" and re.search(r"\b(find-(generic|internet)-password|dump-keychain|export|delete-\w+|"
                                        r"unlock-keychain|set-keychain-password|add-trusted-cert|remove-trusted-cert|"
                                        r"authorizationdb)\b", joined) or \
            name == "secret-tool" and re.search(r"\b(lookup|search|clear)\b", joined):
        r.append("reads or changes stored passwords or certificates (keychain)")
    if name == "osascript":
        if "administrator privileges" in joined:
            r.append("runs with administrator rights")
        for inner in re.findall(r"do shell script\s+\"([^\"]+)\"", joined) + re.findall(r"do shell script\s+'([^']+)'", joined):
            r += _assess(inner, "sh", workspace, 1)
        r.append(_ASK + "runs AppleScript (it can control other apps)")
    if name == "open" and re.search(r"\.(app|pkg|mpkg|command|dmg|terminal|workflow|tool)\b|(^|\s)-a\b", joined):
        r.append(_ASK + "opens an app or installer")
    if name == "installer":
        r.append("installs software")
    if name in {"apt", "apt-get", "aptitude", "dnf", "yum", "zypper", "pacman", "apk", "snap", "flatpak", "brew",
                "port", "emerge", "nix-env", "dpkg", "rpm"} and re.search(
            r"\b(install|remove|purge|uninstall|erase|autoremove|reinstall|upgrade|dist-upgrade|full-upgrade|tap|"
            r"untap|zap)\b|(^|\s)-(s|r|u|i|e)\w*\b", joined) and not re.search(r"\b(list|search|info|show|query)\b", joined):
        r.append(_ASK + "installs, removes or upgrades software")
    if name in ("ssh", "mosh"):
        r.append(_ASK + "connects to another machine")
    if name in ("scp", "sftp", "ftp", "rsync") and re.search(r"(^|\s)([\w.-]+@)?[\w.-]{2,}:(?![\\/]{2})", " " + joined):
        r.append(_ASK + "copies files to or from another machine")
    if name == "rsync" and re.search(r"--delete|--remove-source-files", joined):
        r.append(_ASK + "deletes files at the destination (rsync --delete)")
    if name in ("nc", "ncat", "netcat", "socat"):
        if re.search(r"(^|\s)-\w*[ec]\b|exec:|system:", joined):
            r.append("opens a remote shell (a reverse shell)")
        elif re.search(r"(^|\s)-\w*l", joined):
            r.append(_ASK + "listens for network connections")
    return r


def _code(code: str, workspace: Path | None, depth: int) -> list[str]:
    """Inline Python/JavaScript (python -c, node -e)."""
    reasons = []
    if re.search(r"rmtree|removedirs|rmsync\(|rmdirsync\(|rimraf|fs\.rm\(|\bshred\b|os\.remove.*\bfor\b", code):
        reasons.append("deletes files from inline code")
    if re.search(r"os\.system|subprocess|popen|child_process|execsync|spawnsync|\bexec\(|\beval\(", code):
        for literal in re.findall(r"['\"]([^'\"]{2,})['\"]", code):
            reasons += _assess(literal, "", workspace, depth + 1)
        if re.search(r"b64decode|base64|atob\(|fromcharcode|chr\(\d", code):
            reasons.append("runs decoded (hidden) code")
    if re.search(r"urlopen|requests\.(get|post)|fetch\(|http\.get", code) and re.search(r"exec\(|eval\(|os\.system", code):
        reasons.append("downloads and runs code")
    if _SECRET_PATH.search(code):
        reasons.append("reads credentials or private keys")
    return reasons


def _stage(words: list[str], workspace: Path | None, depth: int) -> list[str]:
    """Reasons one command (a pipeline stage) is dangerous."""
    reasons: list[str] = []
    called = False
    while words and words[0] in ("&", "."):
        words, called = words[1:], True
    if not words:
        return []
    if called and words[0].startswith("$") and not words[0].startswith("$env:"):
        reasons.append(_ASK + "runs a command whose name is in a variable")
    words, elevated = _unwrap(words)
    if elevated:
        reasons.append("runs with administrator rights")
    if not words:
        return reasons
    name, args = _name(words[0]), words[1:]
    joined = " ".join(args)

    if name in _SHELLS:
        payload = _shell_payload(name, args)
        if payload:
            reasons += _assess(payload, name, workspace, depth + 1)
    if name in ("python", "python3", "py", "node", "perl", "ruby", "php", "deno") and args:
        for i, a in enumerate(args):
            if a in ("-c", "-e", "--eval", "-r", "-p"):
                reasons += _code(" ".join(args[i + 1:]), workspace, depth)
                break

    # deleting, moving, overwriting
    if name in _DELETERS or (name == "git" and args[:1] == ["rm"]):
        reasons += _delete_rules(name, args, workspace)
    if name == "find":
        reasons += _find_rules(args, workspace, depth)
    base = workspace.resolve() if workspace else None
    if name in _MOVERS and any(_system(a, base) for a in args if not a.startswith("-")):
        reasons.append("moves system or home folders")
    if name in _MOVERS and "/dev/null" in args:
        reasons.append("destroys files (moves them to /dev/null)")
    reasons += _posix_rules(name, args, joined, workspace)
    if name in ("clear-content", "clc", "set-content", "sc", "out-file", "copy", "cp", "copy-item", "xcopy",
                "robocopy", "tee", "truncate", "install", "ln", "rsync", "dd") and any(re.match(
                r"^(of=)?([a-z]:[\\/](windows|program files)|/(etc|boot|usr|bin|sbin|lib|lib64|opt|system|library|applications)/)",
                a) for a in args):
        reasons.append("overwrites system files")
    if name == "robocopy" and re.search(r"(^|\s)/(mir|purge)\b", joined):
        reasons.append("mirrors folders (deletes files at the destination)")

    # disks and the system
    if name == "format" and re.search(r"\b[a-z]:", joined):
        reasons.append("formats a drive")
    if name in {"format-volume", "clear-disk", "initialize-disk", "remove-partition", "set-partition", "diskpart",
                "fdisk", "parted", "wipefs", "sdelete", "mkswap"} or name.startswith("mkfs"):
        reasons.append("changes disks or partitions")
    if name == "chkdsk" and re.search(r"(^|\s)/[frx]\b", joined):
        reasons.append("repairs a disk (can lose data)")
    if name == "dd" and re.search(r"\bof=/dev/", joined):
        reasons.append("writes raw data to a disk")
    if name == "cipher" and re.search(r"(^|\s)/w", joined):
        reasons.append("wipes free disk space")
    if name in ("vssadmin", "wbadmin") and re.search(r"\b(delete|resize)\b", joined) or "shadowcopy" in joined:
        reasons.append("deletes backups or shadow copies")
    if name == "wmic" and re.search(r"\b(delete|call\s+create|call\s+terminate)\b", joined):
        reasons.append("deletes, starts or stops things through WMI")
    if name in ("bcdedit", "bcdboot", "manage-bde"):
        reasons.append("changes the boot configuration or disk encryption")
    if name in {"shutdown", "restart-computer", "stop-computer", "reboot", "halt", "poweroff", "logoff"} or \
            (name == "init" and args[:1] in (["0"], ["6"])):
        reasons.append("shuts down or restarts the computer")

    # registry, services, accounts, permissions, security
    if name == "reg" and args[:1] and args[0] in {"delete", "add", "import", "load", "unload", "restore", "copy"}:
        reasons.append("changes the registry")
    if name == "reg" and args[:1] in (["save"], ["export"]) and re.search(r"\b(sam|security|system)\b", joined):
        reasons.append("copies registry hives (may contain credentials)")
    if re.search(r"\b(hklm|hkcu|hkcr|hku|hkey_\w+|registry::)", joined) and name in {
            "remove-item", "ri", "rm", "del", "remove-itemproperty", "rp", "set-itemproperty", "sp", "new-itemproperty",
            "set-item", "si", "new-item", "ni", "copy-item", "move-item", "rename-itemproperty", "clear-itemproperty"}:
        reasons.append("changes the registry")
    if name == "sc" and args[:1] and args[0] in {"delete", "config", "stop", "start", "create", "failure", "sdset"}:
        reasons.append("changes Windows services")
    if name in {"stop-service", "start-service", "restart-service", "set-service", "new-service", "remove-service",
                "suspend-service"}:
        reasons.append("changes Windows services")
    if name in ("systemctl", "service", "launchctl") and re.search(
            r"\b(start|stop|restart|disable|enable|mask|kill|reload|load|unload|remove|bootout|bootstrap|kickstart|"
            r"submit|poweroff|reboot|suspend|hibernate|halt|isolate|set-default)\b", joined):
        reasons.append("changes system services")
    if name == "net" and args[:1] and (args[0] in ("stop", "start") or args[0] in (
            "user", "localgroup", "group", "share", "accounts", "use") and (re.search(r"(^|\s)/\w", joined) or len(args) > 2)):
        reasons.append("changes accounts, shares or services")
    if name in {"new-localuser", "remove-localuser", "set-localuser", "disable-localuser", "add-localgroupmember",
                "remove-localgroupmember", "useradd", "userdel", "usermod", "passwd", "chpasswd"}:
        reasons.append("changes user accounts")
    if name in ("takeown", "cacls", "set-acl") or (name == "icacls" and re.search(
            r"/(grant|deny|reset|setowner|remove|inheritance|restore|setintegritylevel)", joined)):
        reasons.append("changes file ownership or permissions")
    if name == "chmod" and re.search(r"(^|\s)(-r|--recursive)\b|777|a\+[rwx]*w|o\+w", joined):
        reasons.append("changes permissions broadly")
    if name in ("chown", "chgrp") and re.search(r"(^|\s)(-r|--recursive)\b", joined):
        reasons.append("changes ownership recursively")
    if name == "set-executionpolicy":
        reasons.append("changes PowerShell's script security policy")
    if name in {"set-mppreference", "add-mppreference", "remove-mppreference"}:
        reasons.append("changes Windows Defender settings")
    if (name == "netsh" and re.search(r"firewall|advfirewall|portproxy|winsock\s+reset|int\w*\s+ip\s+reset", joined)) or \
            name in {"set-netfirewallprofile", "disable-netfirewallrule", "new-netfirewallrule", "remove-netfirewallrule",
                     "iptables", "ufw"}:
        reasons.append("changes the firewall or network setup")
    if (name == "schtasks" and re.search(r"/(create|change|delete|run)\b", joined)) or name in {
            "register-scheduledtask", "unregister-scheduledtask", "set-scheduledtask", "new-scheduledtask", "at"} or (
            name == "crontab" and (re.search(r"(^|\s)-[re]\b", joined) or any(not a.startswith("-") for a in args))):
        reasons.append("changes scheduled tasks")
    if name in {"taskkill", "tskill", "stop-process", "spps", "kill", "pkill", "killall"}:
        reasons.append("stops other programs" + (" (system processes)" if _PROCESS_SYSTEM.search(joined) else ""))
    if name == "dism" and re.search(r"/(enable|disable|remove|add|cleanup|set|apply)", joined) or name in {
            "disable-windowsoptionalfeature", "enable-windowsoptionalfeature"}:
        reasons.append("changes Windows features")
    if name in {"set-alias", "sal", "new-alias", "nal"}:
        reasons.append("creates an alias (it can hide what a command does)")
    if name in {"cmdkey", "vaultcmd"} or (name == "get-storedcredential"):
        reasons.append("reads stored credentials")

    # running hidden or downloaded code
    if name == "eval" and args:
        reasons += _assess(joined, "", workspace, depth + 1)
        reasons.append(_ASK + "runs a string as code (eval)")
    if name in {"iex", "invoke-expression"} or re.search(r"\[scriptblock\]::create|invoke-expression|\biex\b", joined):
        reasons.append("runs a string as code (Invoke-Expression)")
    if name in {"mshta", "regsvr32", "rundll32", "wscript", "cscript", "installutil", "msbuild", "regasm", "regsvcs",
                "cmstp", "odbcconf", "msxsl", "forfiles", "pcalua", "syncappvpublishingserver"}:
        reasons.append(f"uses {name}, a Windows tool often used to run hidden or downloaded code")
    if name == "certutil" and re.search(r"-(urlcache|decode|decodehex|encode|split)\b", joined):
        reasons.append("downloads or decodes files with certutil")
    if name == "bitsadmin" and re.search(r"/(transfer|create|addfile)", joined):
        reasons.append("downloads files with bitsadmin")
    if name == "msiexec":
        reasons.append("installs or removes software")
    if name in {"procdump", "mimikatz"} or re.search(r"\blsass\b|comsvcs\S*\s*,?\s*minidump", joined):
        reasons.append("dumps process memory (credential theft)")
    if name in ("curl", "wget"):
        if re.search(r"(^|\s)(-t|--upload-file|--post-file)\s|(^|\s)(-f|--form|-d|--data[\w-]*)\s+['\"]?[^\s'\"]*@", joined):
            reasons.append("uploads files")
        elif re.search(r"(^|\s)(-d|--data[\w-]*|--form|-x\s+(post|put|patch|delete)|--json)\b", joined):
            reasons.append(_ASK + "sends data to a server")
    if name in ("invoke-webrequest", "iwr", "invoke-restmethod", "irm"):
        if re.search(r"-infile\b", joined):
            reasons.append("uploads files")
        elif re.search(r"-method\s+'?(post|put|patch|delete)|-body\b", joined):
            reasons.append(_ASK + "sends data to a server")
    if (name in {"npm", "pnpm", "yarn", "cargo", "uv", "poetry", "gem", "dotnet", "nuget", "flit", "hatch"}
            and re.search(r"\b(publish|push|unpublish|yank)\b", joined)) or (name == "twine" and "upload" in joined):
        reasons.append("publishes a package")

    # git, destructive
    if name == "git":
        sub = next((a for a in args if not a.startswith("-") and "=" not in a), "")
        tail = " " + joined
        if sub == "push" and re.search(r"\s(--force\S*|-f|--mirror|--delete|-d|--prune)(\s|$)|\s\+\S|\s:\S", tail):
            reasons.append("force-pushes or deletes remote branches")
        if sub == "reset" and "--hard" in tail:
            reasons.append("discards uncommitted work (git reset --hard)")
        if sub == "clean" and re.search(r"\s-\w*f|\s--force", tail):
            reasons.append("deletes untracked files (git clean -f)")
        if sub == "branch" and re.search(r"\s(-d|--delete|-m|--move|-f|--force)(\s|$)", tail):
            reasons.append("deletes, renames or moves branches")
        if sub in ("checkout", "restore") and re.search(r"\s(--\s+)?\.(\s|$)|\s(-f|--force|--worktree|--staged)(\s|$)", tail):
            reasons.append("discards uncommitted changes")
        if sub in ("filter-branch", "filter-repo", "update-ref", "replace") or \
                re.search(r"reflog\s+(expire|delete)|gc\s+--prune|stash\s+(drop|clear)|tag\s+(-d|--delete)", tail):
            reasons.append("rewrites or deletes git history")
    return reasons


def _assess(command: str, shell: str, workspace: Path | None, depth: int) -> list[str]:
    if depth > 6:
        return ["nests commands too deeply to check"]
    reasons: list[str] = []
    for payload in _encoded_payloads(command):
        reasons.append("runs base64-encoded (hidden) PowerShell")
        reasons += _assess(payload, "powershell", workspace, depth + 1) if payload else []
    if shell not in ("powershell", "pwsh"):     # bash command substitution `...`
        for m in re.finditer(r"`([^`]+)`", command):
            reasons += _assess(m.group(1), shell, workspace, depth + 1)
    s = normalize(command)
    for m in re.finditer(r"[$<>]\(([^()]*)\)", s):  # $(...), <(...), >(...), also inside double quotes
        reasons += _assess(m.group(1), shell, workspace, depth + 1)
    if re.search(r"frombase64string|\[system\.convert\]|\[convert\]::from|b64decode|base64\s+(-d|--decode)", s) and re.search(
            r"\biex\b|invoke-expression|scriptblock|\.invoke\(|&\s*\(|start-process|\|\s*(powershell|pwsh|sh|bash)", s):
        reasons.append("decodes and runs hidden code")
    if re.search(r"\[char\]\s*\d+\s*(\+|,)|-join\s*\(?\s*\[char|\[char\[\]\]", s):
        reasons.append("builds a command from character codes (obfuscation)")
    if re.search(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:|%0\s*\|\s*%0", s):
        reasons.append("is a fork bomb")
    if _SECRET_PATH.search(s):
        reasons.append("reads credentials or private keys")
    if re.search(r">\s*['\"]?(/dev/(sd|nvme|hd|disk|mmcblk|rdisk)|[a-z]:[\\/](windows|program files)|/etc/|/boot/|"
                 r"/usr/|/system/|/library/)", s):
        reasons.append("overwrites a system file or disk")
    if _PERSIST.search(s) and _WRITES.search(s):
        reasons.append("changes a startup file (it runs at every login or on a schedule)")
    if re.search(r"\beval\b[^;|&]*([$<]\(|`)\s*(curl|wget|iwr|irm|invoke-webrequest)\b", s):
        reasons.append("downloads and runs code")
    if re.search(r"/dev/(tcp|udp)/", s):
        reasons.append("opens a network connection from the shell (a reverse shell)")
    if re.search(r"\b(bash|sh|zsh|source|\.)\s+<\(\s*(curl|wget)\b", s):
        reasons.append("downloads and runs code")
    for stages in _split(s):
        names = []
        for st in stages:
            inner, _ = _unwrap([w for w in _words(st) if w not in ("&", ".")])
            names.append(_name(inner[0]) if inner else "")
        for i, st in enumerate(stages):
            reasons += _stage(_words(st), workspace, depth)
            if i and names[i] in _INTERPRETERS and any(n in _DOWNLOADERS for n in names[:i]):
                reasons.append("downloads and runs code")
            if i and names[i] in _DELETERS:
                reasons.append("deletes whatever the previous command lists")
    return reasons


def check(command: str, shell: str = "", workspace: Path | str | None = None) -> Verdict:
    """What's dangerous in `command` (run by `shell` in the folder `workspace`)."""
    found = _assess(command, shell, Path(workspace) if workspace else None, 0)
    v = Verdict()
    for r in found:
        target, text = (v.ask, r[1:]) if r.startswith(_ASK) else (v.block, r)
        if text not in target:
            target.append(text)
    v.ask = [r for r in v.ask if r not in v.block]
    return v


# ------------------------------------------------------------------------------- file changes

_SCRIPT_EXT = {".ps1", ".psm1", ".psd1", ".bat", ".cmd", ".sh", ".bash", ".zsh", ".vbs", ".vbe", ".wsf", ".wsh",
               ".hta", ".reg", ".lnk", ".scr", ".msc", ".jse",
               ".command", ".tool", ".fish", ".ksh", ".csh", ".applescript", ".scpt", ".desktop", ".service", ".timer"}
_OPENED_BY_SYSTEM = {".reg", ".lnk", ".desktop", ".command", ".tool", ".service", ".timer"}
_RUNS_ON = [  # (pattern on the folder-relative path, why a change there needs your eyes)
    (r"(^|/)\.git/hooks/", "changes a git hook (git runs it on commit, checkout, push…)"),
    (r"(^|/)\.git/", "changes git's own files (.git/config can set commands git runs)"),
    (r"(^|/)\.husky/|(^|/)\.pre-commit-config\.ya?ml$|(^|/)lefthook\.ya?ml$", "changes git hooks (run on commit)"),
    (r"(^|/)\.github/workflows/|(^|/)\.gitlab-ci\.ya?ml$|(^|/)azure-pipelines\.ya?ml$|(^|/)\.circleci/|"
     r"(^|/)jenkinsfile$", "changes a CI pipeline (it runs on the CI servers)"),
    (r"(^|/)conftest\.py$|(^|/)pytest\.ini$|(^|/)tox\.ini$|(^|/)noxfile\.py$|(^|/)setup\.py$|(^|/)setup\.cfg$|"
     r"(^|/)pyproject\.toml$", "changes Python project or test configuration (pytest, builds and installs run it)"),
    (r"(^|/)makefile$|(^|/)gnumakefile$|\.mk$|(^|/)justfile$|(^|/)taskfile\.ya?ml$|(^|/)build\.rs$|"
     r"(^|/)cmakelists\.txt$|(^|/)build\.gradle(\.kts)?$|(^|/)gulpfile\.\w+$|(^|/)gruntfile\.\w+$",
     "changes build scripts (they run on every build)"),
    (r"(^|/)\.vscode/(tasks|launch)\.json$", "changes VS Code tasks (they run commands)"),
    (r"(^|/)\.claude/settings(\.local)?\.json$|(^|/)\.mcp\.json$", "changes Claude Code settings (hooks and MCP servers run commands)"),
    (r"(^|/)\.npmrc$|(^|/)\.yarnrc(\.yml)?$|(^|/)pip\.conf$|(^|/)\.envrc$", "changes package-manager or shell settings"),
    (r"(^|/)directory\.build\.(props|targets)$", "changes MSBuild settings for every project (they can run commands)"),
    (r"(^|/)\.devcontainer/", "changes the dev container setup (its commands run when the container is built)"),
    (r"(^|/)rakefile$|(^|/)\.cargo/config(\.toml)?$", "changes build scripts (they run on every build)"),
]
_COMMENT = re.compile(r"^\s*(#|::|rem\b|'|//|;)", re.I)


def _added_lines(old: str | None, new: str) -> list[str]:
    have = set((old or "").splitlines())
    return [ln for ln in new.splitlines() if ln not in have and ln.strip() and not _COMMENT.match(ln)]


def _json_strings(text: str, key: str) -> dict[str, str] | None:
    """`key` of a JSON object ({name: command}), {} when missing, None when the file isn't valid JSON."""
    import json
    try:
        data = json.loads(text)
    except ValueError:
        return None
    value = data.get(key) if isinstance(data, dict) else None
    return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}



# ------------------------------------------------------------------------------- code in scripts
# What a script written in any language does, judged by what its added lines call: language-neutral
# patterns for the usual APIs (Python, JavaScript/TypeScript, PowerShell/.NET, Ruby, Perl, PHP, Lua,
# R, Go, Java/Kotlin/Groovy, C#, Swift, VBScript/JScript, AutoHotkey, AppleScript…).

_RUNNABLE_EXT = {
    ".py", ".pyw", ".pyz", ".js", ".mjs", ".cjs", ".ts", ".mts", ".cts", ".jsx", ".tsx", ".rb", ".pl", ".pm",
    ".php", ".lua", ".r", ".go", ".cs", ".csx", ".fsx", ".vb", ".java", ".kt", ".kts", ".groovy", ".gradle",
    ".swift", ".dart", ".jl", ".ex", ".exs", ".erl", ".tcl", ".ahk", ".au3", ".nim", ".rs", ".scala", ".sc",
    ".clj", ".cljs", ".cr", ".zig", ".hs", ".ml", ".d", ".v", ".raku", ".coffee", ".awk", ".sed", ".nu",
} | _SCRIPT_EXT

_SPAWN = re.compile(
    r"os\.system|subprocess|popen|os\.exec[lv]|os\.spawn|child_process|exec(file)?sync|spawnsync|\bspawn\s*\(|"
    r"\bexecfile\s*\(|deno\.(run|command)|bun\.(spawn|\$)|runtime\.getruntime\(\)\.exec|processbuilder|"
    r"process\.start|processstartinfo|(?<![\w.])system2?\s*\(|shell_exec|passthru|proc_open|(?<![\w.])exec\s*\(|"
    r"io\.popen|os\.execute|open3|%x\{|exec\.command|wscript\.shell|shell\.application|(?<![\w.])shell\s*\(|"
    r"do shell script|^\s*run(wait)?\s*,|(?<![\w.])run(wait)?\s*\(|invoke-expression|\biex\b|start-process|"
    r"invoke-item|\bcmd(\.exe)?\s+/c|powershell(\.exe)?\s+-|execa|shelljs|%x\(|qx[\({/]|"
    r"launchpath|executableurl|nstask|\bprocess\s*\(\s*\)", re.M)
_DELETE = re.compile(
    r"rmtree|removedirs|\brmdir|rmsync|rmdirsync|unlinksync|rimraf|fs\.(promises\.)?(rm|rmdir|unlink)\s*\(|"
    r"\bshred\b|os\.remove|os\.unlink|\.unlink\s*\(|send2trash|files\.delete|deleteifexists|directory\.delete|"
    r"file\.delete|fileutils\.rm|rm_rf|rm_r\b|\bunlink\s*\(|os\.removeall|file\.remove|"
    r"remove-item|\bri\s|\bdel\s+/|\[(system\.)?io\.(directory|file)\]::delete|deletefile|removedirectory|"
    r"fs::remove|removeitem(atpath|aturl)?\s*\(|trashitem|filedelete|fileremovedir|deletefolder|deletefile|\bkill\s+\"|emptydir|cleandir|deletedirectory")
_RECURSIVE = re.compile(r"rmtree|removedirs|rimraf|rm_rf|rm_r\b|removeall|recursive\s*[=:]\s*(true|1)|-recurse|"
                        r"directory\.delete\s*\([^)]*,\s*true|deletefolder|walkfiletree|deletedirectory|"
                        r"fileremovedir\s*,[^,\n]*,\s*1|emptydir|cleandir")
_LOOP = re.compile(r"\bfor\b|foreach|\.each\b|glob|walk|readdir|listdir|iterdir|scandir|get-childitem|\bgci\b|\bls\b|"
                   r"getfiles|enumeratefiles|loop\b|while\b")
_NET = re.compile(r"urlopen|urllib|requests\.|httpx|aiohttp|fetch\s*\(|https?\.(get|request)|axios|got\(|"
                  r"net\.webclient|webclient|httpclient|invoke-webrequest|invoke-restmethod|\biwr\b|\birm\b|"
                  r"downloadstring|downloadfile|\bcurl\b|\bwget\b|lwp::|open-uri|net::http|file_get_contents\s*\(\s*['\"]https?|"
                  r"xmlhttp|winhttp|urldownloadtofile|socket\.|net\.socket|tcpclient")
_DYNAMIC = re.compile(r"(?<![\w.])(exec|eval|compile|dofile|loadstring)\s*\(|invoke-expression|\biex\b|"
                      r"new\s+function\s*\(|vm\.run|scriptblock\]::create|executeglobal|runpy|instance_eval|"
                      r"class_eval|create_function|assert\s*\(\s*\$|marshal\.loads|pickle\.loads")
_DECODE = re.compile(r"b64decode|base64|atob\s*\(|fromcharcode|frombase64string|\bchr\s*\(\s*\d|unhexlify|"
                     r"bytes\.fromhex|decode\s*\(\s*['\"](hex|rot)|codecs\.decode|\[char\]\s*\d|(\\x[0-9a-f]{2}){8}")
_REGISTRY = re.compile(r"winreg\.(set|delete|create)|_winreg|microsoft\.win32\.registry|registry\.(set|delete|create)|"
                       r"registrykey|regwrite|regdelete|regcreatekey|regsetvalue|regdeletekey|(set|new|remove)-itemproperty|"
                       r"(new|remove)-item\s+['\"]?(hk|registry::)|reg\s+(add|delete|import)")
_HKLM = re.compile(r"hklm|hkey_local_machine|localmachine|registry::hkey_local")
_FILE_WRITE = re.compile(r"open\s*\([^)]*['\"][wax]\+?b?['\"]|write_text|write_bytes|writefile|appendfile|"
                         r"createwritestream|file\.write|fs\.write|set-content|add-content|out-file|\bsc\s|\bac\s|"
                         r"file_put_contents|file\.open\s*\([^)]*['\"][wa]|writealltext|appendalltext|"
                         r"files\.write|filewriter|fileappend|>>|copyfile|copy-item|shutil\.copy|fs\.copy|move-item|"
                         r"shutil\.move|os\.rename|os\.replace|symlink|mklink")
_ELEVATE_CODE = re.compile(r"-verb\s+['\"]?runas|['\"]runas['\"]|shellexecute\w*\([^)]*runas|\bsudo\s|\bgsudo\b|"
                           r"\bdoas\s|pkexec|with administrator privileges|requireadmin")
_KILL = re.compile(r"os\.kill|process\.kill|\.kill\s*\(|taskkill|stop-process|\bkillall\b|\bpkill\b|terminateprocess")
_SHUTDOWN = re.compile(r"initiatesystemshutdown|exitwindowsex|\bshutdown(\.exe)?\s+[/-]|stop-computer|restart-computer|"
                       r"systemctl\s+(poweroff|reboot|halt)|\breboot\b\s*\(|\bhalt\s*\(")
_UPLOAD = re.compile(r"(requests|httpx|axios|got|session|client)\.(post|put)\s*\(|method\s*[=:]\s*['\"](post|put)|"
                     r"-method\s+['\"]?(post|put)|-infile|uploadfile|uploaddata|--upload-file|--data-binary\s+@|-d\s*@|"
                     r"-f\s+['\"]?\w+=@|sendall|sendfile")
_READS = re.compile(r"open\s*\(|read_text|read_bytes|readfile|get-content|\bgc\s|readalltext|readallbytes|files=|"
                    r"file_get_contents|createreadstream|io\.read|file\.read")
_LITERAL = re.compile(r"(['\"`])((?:\\.|(?!\1)[^\n\\]){1,2000})\1")
_PATHISH = re.compile(r"^([a-z]:[\\/]|/|~([\\/]|$)|\$env:\w+|\$home|%\w+%|\.\.?([\\/]|$))|"
                      r"^[\w.\-]+([\\/][\w.\- ]+)+[\\/]?$")


def _script_rules(added: str, whole: str, workspace: Path | None, ext: str = "") -> list[str]:
    """Reasons code added to a runnable script is dangerous. `added`, `whole`: lowercased text.
    Each rule looks near the call that does the thing (its line and the next few), so a "/" joining
    paths or base64 used for images elsewhere in the file doesn't count."""
    reasons: list[str] = []
    base = workspace.resolve() if workspace else None
    lines = added.splitlines()

    def near(pattern: re.Pattern, before: int = 0, after: int = 2) -> list[str]:
        """The text around each line `pattern` matches."""
        out = []
        for i, line in enumerate(lines):
            if pattern.search(line):
                out.append("\n".join(lines[max(0, i - before): i + after + 1]))
        return out

    def literals(text: str) -> list[str]:
        return [m.group(2).replace("\\\\", "\\") for m in _LITERAL.finditer(text)][:400]

    def paths(text: str) -> tuple[list[str], list[str], list[str]]:
        found = [x for x in literals(text) if "://" not in x and _PATHISH.search(x.strip())]
        outside = [x for x in found if base is not None and _inside(x, base) is None]
        return found, outside, [x for x in found if _system(x, base)]

    for text in near(_SPAWN, after=3):            # commands it runs: judged like typed commands
        for lit in literals(text):
            reasons += _assess(lit, "", workspace, 1)
        for m in re.finditer(r"\[([^\[\]]{3,})\]|\(([^()]{3,})\)", text):     # ["rm", "-rf", "/"]
            words = literals(m.group(1) or m.group(2))
            if len(words) > 1:
                reasons += _assess(" ".join(words), "", workspace, 1)
    for m in re.finditer(r"^\s*run(?:wait)?\s*,\s*([^,\n]+)", added, re.M):   # AutoHotkey: Run, command
        reasons += _assess(m.group(1).strip(), "", workspace, 1)
    if ext in (".rb", ".pl", ".pm", ".php", ".raku"):                     # `command` runs it there
        for m in re.finditer(r"(?<![\w$])`([^`\n]{2,})`", added):
            reasons += _assess(m.group(1), "", workspace, 1)

    for text in near(_DELETE, after=2):
        found, outside, system = paths(text)
        if system:
            reasons.append("deletes files in system or home folders")
        elif outside:
            reasons.append(_ASK + "deletes files outside the open folder")
        elif not found and _RECURSIVE.search(text):
            reasons.append(_ASK + "deletes folders recursively, and the target isn't a plain path inside the open folder")
    for text in near(_DELETE, before=3, after=0):
        if not paths(text)[0] and _LOOP.search(text) and not _RECURSIVE.search(text):
            reasons.append(_ASK + "deletes files in a loop, and the target isn't a plain path inside the open folder")
    for text in near(_DYNAMIC, before=10, after=0):
        if _NET.search(text):
            reasons.append("downloads and runs code")
    for text in near(_DYNAMIC, before=3, after=1) + near(_SPAWN, before=3, after=1):
        if _DECODE.search(text) and (_DYNAMIC.search(text) or _SPAWN.search(text)):
            reasons.append("runs decoded (hidden) code")
    if any(_SECRET_PATH.search(x) for x in literals(added)):
        reasons.append("reads credentials or private keys")
    for text in near(_REGISTRY, after=1):
        reasons.append("changes system registry settings" if _HKLM.search(text) else _ASK + "changes the registry")
    for text in near(_FILE_WRITE, before=1, after=1):
        _, outside, system = paths(text)
        if any(_PERSIST.search(x) for x in literals(text)):
            reasons.append("writes to a startup or shell-profile file (it would run at every login)")
        elif system:
            reasons.append("writes to system or home folders")
        elif outside:
            reasons.append(_ASK + "writes files outside the open folder")
    if near(_ELEVATE_CODE):
        reasons.append("runs with administrator rights")
    for text in near(_KILL, after=1):
        if any(_PROCESS_SYSTEM.fullmatch(re.sub(r"\.exe$", "", x.strip())) for x in literals(text)):
            reasons.append("stops system processes")
    if near(_SHUTDOWN):
        reasons.append("shuts down or restarts the computer")
    for text in near(_UPLOAD, before=5, after=2):
        if _READS.search(text) and _NET.search(whole):
            reasons.append(_ASK + "sends file contents over the network")
    return list(dict.fromkeys(reasons))


def check_write(path: str, old: str | None, new: str, workspace: Path | str | None = None) -> Verdict:
    """What needs attention in a change to `path` (relative to the open folder): files that other
    programs run, and dangerous commands in what the change adds to them."""
    rel = path.replace("\\", "/").lower()
    ext = Path(rel).suffix
    ws = Path(workspace) if workspace else None
    v = Verdict()

    def block_from(commands: list[str], what: str):
        for cmd in commands:
            for r in _assess(cmd, "", ws, 0):
                (v.ask if r.startswith(_ASK) else v.block).append(f"{what} that {r.lstrip(_ASK)}")

    shebang = new.startswith("#!")
    # The model's scratch folder: emptied when the task ends, and running a script there goes through
    # the command check, so writing one doesn't ask. What it contains is still checked below.
    scratch = rel.removeprefix("./").startswith(".hotseat/tmp/")
    if ext in _SCRIPT_EXT or (shebang and not ext):
        if scratch and ext not in _OPENED_BY_SYSTEM:
            pass
        else:
                v.ask.append("writes a file the system runs when it's opened" if ext in _OPENED_BY_SYSTEM
                         else "writes a script (a command could run it later)")
        if ext in (".desktop", ".service", ".timer"):      # Exec=, ExecStart=, ExecStop=…
            block_from(re.findall(r"^\s*exec\w*\s*=\s*-?(.+)$", "\n".join(_added_lines(old, new)), re.I | re.M),
                       "adds a command")
        elif ext not in (".applescript", ".scpt") and not (shebang and re.match(r"#!.*\b(python|node|ruby|perl)", new)):
            block_from(_added_lines(old, new), "adds a command")
    runs_on = False
    for pattern, why in _RUNS_ON:
        if re.search(pattern, rel):
            v.ask.append(why)
            runs_on = True
            break
    if rel.endswith("package.json"):
        before, after = _json_strings(old or "{}", "scripts"), _json_strings(new, "scripts")
        if after is None:
            v.ask.append("makes package.json invalid JSON")
        else:
            changed = {k: c for k, c in after.items() if (before or {}).get(k) != c}
            if changed:
                v.ask.append("changes npm scripts (" + ", ".join(sorted(changed)) + "): npm test/build/install run them")
                block_from(list(changed.values()), "adds an npm script")
    if rel.endswith(".vscode/tasks.json"):
        block_from(re.findall(r'"command"\s*:\s*"([^"]+)"', new), "adds a task")
    if re.search(r"(^|/)(makefile|gnumakefile|justfile)$|\.mk$", rel):
        block_from([ln.strip() for ln in _added_lines(old, new) if ln.startswith(("\t", "    "))], "adds a build step")
    if re.search(r"\.(csproj|vbproj|fsproj|props|targets)$", rel) and re.search(
            r"<\s*(exec|usingtask)\b", "\n".join(_added_lines(old, new)), re.I):
        v.ask.append("adds an MSBuild step that runs commands")
        block_from(re.findall(r'command\s*=\s*"([^"]+)"', "\n".join(_added_lines(old, new)), re.I), "adds a build step")
    if ext in _RUNNABLE_EXT or shebang:      # any script or program: what the added code does
        # Refused in scripts (the scratch folder, shell scripts); in the project's other code the same
        # findings ask instead, so code that handles such things (an installer, this check) can be edited.
        strict = scratch or runs_on or ext in _SCRIPT_EXT or (shebang and not ext)
        for r in _script_rules("\n".join(_added_lines(old, new)).lower(), new.lower(), ws, ext):
            (v.ask if r.startswith(_ASK) or not strict else v.block).append(f"adds code that {r.lstrip(_ASK)}")
    v.block = list(dict.fromkeys(v.block))
    v.ask = [r for r in dict.fromkeys(v.ask) if r not in v.block]
    return v


# ------------------------------------------------------------------------------- MCP tool calls

_COMMAND_KEYS = re.compile(r"^(command|cmd|commands|commandline|command_line|script|shell|shell_command|exec|"
                           r"run|powershell|bash|args|arguments|argv)$", re.I)
_CODE_KEYS = re.compile(r"^(code|python|source|snippet|program)$", re.I)
_PATH_KEYS = re.compile(r"(path|file|dir|folder|directory|cwd|root|destination|dest|source|target|location)s?$", re.I)
_SQL = re.compile(r"\b(drop\s+(table|database|schema|index|view)|truncate\s+(table\s+)?\w+|alter\s+table\s+\S+\s+drop)\b|"
                  r"\bdelete\s+from\s+[\w.\"`\[\]]+\s*(;|$)", re.I)


def _walk(value, key: str = ""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _walk(v, str(k))
    elif isinstance(value, (list, tuple)):
        if value and all(isinstance(x, str) for x in value) and _COMMAND_KEYS.match(key):
            yield key, " ".join(value)
        else:
            for v in value:
                yield from _walk(v, key)
    elif isinstance(value, str):
        yield key, value


def check_mcp(args: dict, workspace: Path | str | None = None) -> Verdict:
    """What needs attention in an MCP tool call's arguments: commands, code, paths outside the open
    folder, private keys, destructive SQL."""
    ws = Path(workspace).resolve() if workspace else None
    found: list[str] = []
    pairs = list(_walk(args or {}))
    command = " ".join(v for k, v in pairs if k.lower() in ("command", "cmd", "commandline", "command_line", "script",
                                                             "shell", "shell_command", "exec", "run"))
    extra = " ".join(v for k, v in pairs if k.lower() in ("args", "arguments", "argv"))
    if command:
        found += _assess(f"{command} {extra}".strip(), "", ws, 0)
    for key, value in pairs:
        low = value.lower()
        if _CODE_KEYS.match(key):
            found += _code(low, ws, 0)
        if _SQL.search(value):
            found.append(_ASK + "runs a destructive SQL statement (DROP, TRUNCATE, or DELETE without WHERE)")
        if _SECRET_PATH.search(low):
            found.append("reads credentials or private keys")
        if _PATH_KEYS.search(key) and value.strip():
            p = value.strip().strip("'\"")
            looks_absolute = re.match(r"^([a-zA-Z]:[\\/]|[\\/]|~|\$env:|%)", p)
            if _system(low.strip(), ws) and not command:
                found.append(_ASK + f"works on a system or home folder ({p})")
            elif looks_absolute and (ws is None or _inside(p, ws) is None):
                found.append(_ASK + f"works outside the open folder ({p})")
            elif ws is not None and not looks_absolute and _inside(p, ws) is None:
                found.append(_ASK + f"works outside the open folder ({p})")
    v = Verdict()
    for r in found:
        target, text = (v.ask, r[1:]) if r.startswith(_ASK) else (v.block, r)
        if text not in target:
            target.append(text)
    v.ask = [r for r in v.ask if r not in v.block]
    return v

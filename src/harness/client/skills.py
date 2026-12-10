"""Agent Skills for the desktop client: folders with a SKILL.md (name and description in YAML front
matter, then instructions) and any files the instructions refer to.

Skills come from the client's own folder (%APPDATA%/local-model-harness/skills/<name>/) and from the
open folder's .claude/skills/<name>/ (the place Claude Code uses). The model sees each enabled skill's
name and description; it loads a skill's instructions with the use_skill tool when one fits, and
reads its bundled files with read_skill_file. Skills can't run their scripts: the client has no
tool that runs commands.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
MAX_FILE_BYTES = 256 * 1024
SKIP = {".git", "__pycache__", "node_modules", ".venv"}

TEMPLATE = """---
{front}---

# {title}

## When to use this skill

Describe the tasks this skill is for.

## Instructions

1. Step one.
2. Step two.

## Examples

Show a short example of the expected result.
"""


class SkillError(Exception):
    pass


@dataclass
class Skill:
    name: str
    description: str
    path: Path          # the skill's folder
    source: str         # "user" or "project"

    @property
    def file(self) -> Path:
        return self.path / "SKILL.md"


def parse_skill_md(text: str) -> tuple[dict, str]:
    """(front matter, body) of a SKILL.md."""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = None
    if not isinstance(meta, dict):
        # Hand-written headers often aren't valid YAML ("description: Do X: then Y"); read key: value lines.
        meta = {}
        for line in m.group(1).splitlines():
            k, sep, v = line.partition(":")
            if sep and k.strip() and not line.startswith((" ", "\t")):
                meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2)


def load_skill(folder: Path, source: str) -> Skill | None:
    f = folder / "SKILL.md"
    if not f.is_file():
        return None
    meta, body = parse_skill_md(f.read_text(encoding="utf-8", errors="replace"))
    name = str(meta.get("name") or folder.name).strip()
    desc = " ".join(str(meta.get("description") or "").split())
    if not desc:  # fall back to the first line of the instructions
        desc = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
    return Skill(name, desc[:1024], folder, source)


def discover(user_dir: Path | None, workspace: Path | None) -> list[Skill]:
    """Every skill; a project skill wins over a user skill of the same name."""
    found: dict[str, Skill] = {}
    roots = [(user_dir, "user")] + ([(workspace / ".claude" / "skills", "project")] if workspace else [])
    for root, source in roots:
        if root and root.is_dir():
            for folder in sorted(p for p in root.iterdir() if p.is_dir()):
                s = load_skill(folder, source)
                if s:
                    found[s.name] = s
    return sorted(found.values(), key=lambda s: s.name)


def skill_files(skill: Skill, limit: int = 200) -> list[str]:
    out = []
    for p in sorted(skill.path.rglob("*")):
        if p.is_file() and p.name != "SKILL.md" and not SKIP & set(p.relative_to(skill.path).parts):
            out.append(p.relative_to(skill.path).as_posix())
            if len(out) >= limit:
                break
    return out


def instructions(skill: Skill) -> str:
    """What use_skill returns: the instructions and the bundled files."""
    _, body = parse_skill_md(skill.file.read_text(encoding="utf-8", errors="replace"))
    files = skill_files(skill)
    text = f"# Skill: {skill.name}\n\n{body.strip()}"
    if files:
        text += ("\n\n## Files in this skill\nRead them with read_skill_file when the instructions refer to them:\n"
                 + "\n".join(f"- {f}" for f in files))
    return text


def read_file(skill: Skill, rel: str) -> str:
    p = (skill.path / rel).resolve()
    if p != skill.path.resolve() and skill.path.resolve() not in p.parents:
        raise SkillError(f"{rel} is outside the skill")
    if not p.is_file():
        raise SkillError(f"{rel} is not a file in the skill {skill.name}")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise SkillError(f"{rel} is larger than {MAX_FILE_BYTES // 1024} KB")
    raw = p.read_bytes()
    if b"\0" in raw[:8192]:
        raise SkillError(f"{rel} is a binary file")
    return raw.decode("utf-8", errors="replace")


def check_name(name: str) -> str:
    if not NAME_RE.match(name):
        raise SkillError("a skill name uses lowercase letters, digits and hyphens (up to 64), e.g. pdf-forms")
    return name


def create_skill(root: Path, name: str, description: str) -> Path:
    check_name(name)
    folder = root / name
    if folder.exists():
        raise SkillError(f"a skill called {name} already exists")
    folder.mkdir(parents=True)
    title = name.replace("-", " ").capitalize()
    desc = description.strip() or "What this skill does, and when the model should use it."
    front = yaml.safe_dump({"name": name, "description": desc}, sort_keys=False, allow_unicode=True, width=1000)
    (folder / "SKILL.md").write_text(TEMPLATE.format(front=front, title=title), encoding="utf-8")
    return folder


def import_skill(source: Path, root: Path) -> Skill:
    """Copy a skill folder (with its SKILL.md) into `root`."""
    skill = load_skill(source, "user")
    if skill is None:
        raise SkillError(f"{source} has no SKILL.md")
    dest = root / (skill.name if NAME_RE.match(skill.name) else source.name)
    if dest.exists():
        raise SkillError(f"a skill called {dest.name} already exists")
    root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns(*SKIP))
    return load_skill(dest, "user")


class SkillSet:
    """The enabled skills, for the agent."""

    def __init__(self, skills: list[Skill], disabled: set[str] | None = None):
        disabled = disabled or set()
        self.all = skills
        self.enabled = [s for s in skills if s.name not in disabled]

    def get(self, name: str) -> Skill | None:
        return next((s for s in self.enabled if s.name == name), None)

    def prompt_section(self) -> str:
        if not self.enabled:
            return ""
        lines = "\n".join(f"- {s.name}: {s.description}" for s in self.enabled)
        return ("\n\nSkills are packaged instructions for particular kinds of tasks. When one of these fits the "
                "task, call use_skill with its name first and follow what it says:\n" + lines)

    def expand_slash(self, text: str) -> tuple[str, str | None]:
        """'/name rest' -> (message with the skill's instructions, name); otherwise (text, None)."""
        m = re.match(r"^/([a-z0-9][a-z0-9-]*)\b\s*(.*)$", text, re.S)
        skill = self.get(m.group(1)) if m else None
        if skill is None:
            return text, None
        rest = m.group(2).strip() or "Apply the skill to this folder."
        return (f'Use the "{skill.name}" skill for this request. Its instructions:\n\n<skill name="{skill.name}">\n'
                f"{instructions(skill)}\n</skill>\n\n{rest}"), skill.name

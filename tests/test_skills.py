"""Agent Skills: SKILL.md folders the model can load."""

import os
import shutil

import httpx
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6.QtCore")

from harness.client.agent import Agent  # noqa: E402
from harness.client.skills import (  # noqa: E402
    SkillError, SkillSet, create_skill, discover, import_skill, instructions, read_file,
)
from harness.client.workspace import Workspace  # noqa: E402

from test_client_core import Script, sse, text_chunk, tool_chunks  # noqa: E402
from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)


def write_skill(root, name, description="Fill PDF forms from a data file.", body="1. Read template.md\n2. Fill it.",
                files=None):
    d = root / name
    d.mkdir(parents=True)
    head = f"---\nname: {name}\ndescription: {description}\n---\n" if description is not None else ""
    (d / "SKILL.md").write_text(head + "\n# " + name + "\n\n" + body + "\n", encoding="utf-8")
    for rel, text in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text, encoding="utf-8")
    return d


def test_discover_and_read(tmp_path):
    user, ws = tmp_path / "user", tmp_path / "proj"
    write_skill(user, "pdf-forms", files={"template.md": "Name: ___", "ref/fields.txt": "name, date"})
    write_skill(user, "release-notes", description="Old wording")
    write_skill(ws / ".claude" / "skills", "release-notes", description="Write release notes from git history.")
    write_skill(user, "bare", description=None, body="Summarise meeting notes into actions.")
    skills = discover(user, ws)
    assert [(s.name, s.source) for s in skills] == [("bare", "user"), ("pdf-forms", "user"), ("release-notes", "project")]
    assert skills[2].description == "Write release notes from git history."       # the project's wins
    assert skills[0].description == "bare"                                        # first line, no front matter
    text = instructions(skills[1])
    assert text.startswith("# Skill: pdf-forms") and "1. Read template.md" in text
    assert "- ref/fields.txt\n- template.md" in text                              # bundled files listed
    assert read_file(skills[1], "template.md") == "Name: ___"
    with pytest.raises(SkillError, match="outside the skill"):
        read_file(skills[1], "../release-notes/SKILL.md")
    (skills[1].path / "logo.png").write_bytes(b"\x89PNG\0\0")
    with pytest.raises(SkillError, match="binary"):
        read_file(skills[1], "logo.png")


def test_create_import_and_names(tmp_path):
    root = tmp_path / "skills"
    folder = create_skill(root, "code-review", "Review a diff for bugs.")
    assert "name: code-review\ndescription: Review a diff for bugs." in (folder / "SKILL.md").read_text()
    create_skill(root, "notes", "Write notes: short, with actions first.")     # a colon in the description
    assert next(k for k in discover(root, None) if k.name == "notes").description == "Write notes: short, with actions first."
    hand = root / "hand"
    hand.mkdir()
    (hand / "SKILL.md").write_text("---\nname: hand\ndescription: Do X: then Y\n---\nBody\n")  # not valid YAML
    assert next(k for k in discover(root, None) if k.name == "hand").description == "Do X: then Y"
    with pytest.raises(SkillError, match="already exists"):
        create_skill(root, "code-review", "")
    with pytest.raises(SkillError, match="lowercase"):
        create_skill(root, "Code Review", "")
    src = write_skill(tmp_path / "elsewhere", "pdf-forms", files={"template.md": "x"})
    skill = import_skill(src, root)
    assert skill.name == "pdf-forms" and (root / "pdf-forms" / "template.md").exists()
    with pytest.raises(SkillError, match="no SKILL.md"):
        import_skill(tmp_path, root)


def test_skill_set_prompt_and_slash(tmp_path):
    write_skill(tmp_path, "pdf-forms")
    write_skill(tmp_path, "secret", description="Not offered.")
    ks = SkillSet(discover(tmp_path, None), disabled={"secret"})
    assert [k.name for k in ks.enabled] == ["pdf-forms"] and ks.get("secret") is None
    assert "- pdf-forms: Fill PDF forms from a data file." in ks.prompt_section() and "secret" not in ks.prompt_section()
    text, used = ks.expand_slash("/pdf-forms use data.csv")
    assert used == "pdf-forms" and '<skill name="pdf-forms">' in text and text.endswith("use data.csv")
    assert ks.expand_slash("/unknown do it") == ("/unknown do it", None)
    assert ks.expand_slash("/secret x")[1] is None


def test_agent_loads_a_skill(tmp_path):
    write_skill(tmp_path / "skills", "pdf-forms", files={"template.md": "Name: ___"})
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    script = Script(sse(*tool_chunks("c1", "use_skill", {"name": "pdf-forms"})),
                    sse(*tool_chunks("c2", "read_skill_file", {"name": "pdf-forms", "path": "template.md"})),
                    sse(*tool_chunks("c3", "use_skill", {"name": "nope"})),
                    sse(text_chunk("Done.")))
    agent = Agent("http://h", Workspace(ws_dir), lambda ch: (True, ""), skills=SkillSet(discover(tmp_path / "skills", None)),
                  http=httpx.Client(transport=httpx.MockTransport(script)))
    agent.send("fill the form", lambda e: None)
    first = script.requests[0]
    assert "- pdf-forms: Fill PDF forms" in first["messages"][0]["content"]
    assert {"use_skill", "read_skill_file"} <= {t["function"]["name"] for t in first["tools"]}
    assert script.requests[1]["messages"][-1]["content"].startswith("# Skill: pdf-forms")
    assert script.requests[2]["messages"][-1]["content"] == "Name: ___"
    assert "there is no skill called 'nope' (skills: pdf-forms)" in script.requests[3]["messages"][-1]["content"]

    plain = Agent("http://h", Workspace(ws_dir), lambda ch: (True, ""))
    assert "use_skill" not in {t["function"]["name"] for t in plain.all_tools()}  # no skills, no skill tools


def test_window_slash_and_menu(tmp_path, qapp):
    from test_gui import FakeHarness, ask, settle, wait_for, window

    write_skill(tmp_path / "skills", "pdf-forms")
    write_skill(tmp_path / "skills", "secret", description="Off.")
    fake = FakeHarness(sse(text_chunk("Filled.")))
    win, _ = window(tmp_path, fake, qapp)
    win.settings.setValue("skills/disabled", ["secret"])
    win._load_skills()
    win._fill_skills_menu()
    labels = [a.text() for a in win.skills_menu.actions() if a.text()]
    assert labels[:2] == ["/pdf-forms", "Manage skills…"]
    win.skills_menu.actions()[0].trigger()                      # inserts /pdf-forms
    assert win.input.toPlainText() == "/pdf-forms "
    ask(win, "/pdf-forms use data.csv")
    wait_for(qapp, lambda: not win.busy)
    sent = fake.chat_requests[0]["messages"][-1]["content"]
    assert sent.startswith('Use the "pdf-forms" skill') and sent.endswith("use data.csv")
    assert "- secret:" not in fake.chat_requests[0]["messages"][0]["content"]   # the disabled skill
    settle(qapp, 0.2)
    assert "skill: pdf-forms" in win.transcript.toPlainText() and "/pdf-forms use data.csv" in win.transcript.toPlainText()
    win.close()


def test_options_skills_tab(tmp_path, qapp, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QDesktopServices
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from harness.client.options import OptionsDialog
    from harness.client.settings import Settings
    from harness.config import PROJECT_ROOT

    for name in ("harness.yaml", "models.yaml"):
        shutil.copy(PROJECT_ROOT / "config" / name, tmp_path / name)
    skills = tmp_path / "skills"
    write_skill(skills, "pdf-forms")
    client = QSettings(str(tmp_path / "c.ini"), QSettings.IniFormat)
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile()))
    answers = iter([("release-notes", True), ("Write release notes from the git log.", True)])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: next(answers))
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)

    dlg = OptionsDialog(Settings.load(tmp_path / "harness.yaml"), client=client, skills_dir=skills)
    dlg.show_tab("Skills")
    assert dlg.tabs.tabText(dlg.tabs.currentIndex()) == "Skills"
    dlg._skill_new()
    assert (skills / "release-notes" / "SKILL.md").exists() and opened[-1].endswith("SKILL.md")
    assert [k.name for k in dlg.skill_items] == ["pdf-forms", "release-notes"]
    dlg.skill_list.setCurrentRow(0)
    dlg.k_enabled.setChecked(False)                             # pdf-forms off
    dlg.skill_list.setCurrentRow(1)
    dlg._skill_remove()                                         # release-notes deleted
    assert not (skills / "release-notes").exists()
    dlg._save()
    assert dlg.saved and dlg.skills_changed
    v = client.value("skills/disabled")
    assert (v if isinstance(v, list) else [v]) == ["pdf-forms"]

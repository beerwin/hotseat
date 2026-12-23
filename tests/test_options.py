"""The Options dialog's frame: the tree of pages, and a window that keeps its size."""

import os
import shutil

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")

from PySide6.QtTest import QTest  # noqa: E402

from test_gui import qapp, settle  # noqa: E402,F401  (qapp is a fixture)

from hotseat.client.options import FIELDS, OptionsDialog  # noqa: E402
from hotseat.client import theme  # noqa: E402
from hotseat.client.settings import Settings  # noqa: E402
from hotseat.config import PROJECT_ROOT  # noqa: E402


@pytest.fixture
def make(qapp, tmp_path):  # noqa: F811
    cfg = tmp_path / "config"
    shutil.copytree(PROJECT_ROOT / "examples" / "m4000-workstation", cfg)
    client = QtCore.QSettings(str(tmp_path / "client.ini"), QtCore.QSettings.IniFormat)
    dialogs = []

    def build(everything=True):
        extra = dict(client=client, mcp_path=tmp_path / "mcp.json", skills_dir=tmp_path / "skills") if everything else {}
        dialogs.append(OptionsDialog(Settings.load(cfg / "hotseat.yaml"), **extra))
        return dialogs[-1]
    yield build
    for d in dialogs:
        d.close()
        d.deleteLater()


def test_switching_pages_keeps_the_window_size(qapp, make):  # noqa: F811
    dlg = make()
    dlg.show()
    settle(qapp, 0.1)
    for size in (None, (760, 480)):                 # as it opens, then as small as it goes
        if size:
            dlg.resize(*size)
        settle(qapp, 0.1)
        before = (dlg.size(), dlg.minimumSizeHint(), dlg.minimumSize())
        for title in dlg.page_titles() * 2:
            dlg.show_page(title)
            settle(qapp, 0.02)
            assert (dlg.size(), dlg.minimumSizeHint(), dlg.minimumSize()) == before, title


def test_the_tree_of_pages(qapp, make):  # noqa: F811
    dlg = make()
    dlg.show()
    groups = [dlg.tree.topLevelItem(i) for i in range(dlg.tree.topLevelItemCount())]
    assert [g.text(0) for g in groups] == ["Client", "Harness", "Models", "Runners", "Tools"]
    assert dlg.current_page() == "Client › Appearance" and dlg.c_appearance.isVisible()
    assert all(g.isExpanded() and not g.flags() & QtCore.Qt.ItemIsSelectable for g in groups)
    settle(qapp, 0.1)

    def click(item):
        QTest.mouseClick(dlg.tree.viewport(), QtCore.Qt.LeftButton,
                         pos=dlg.tree.visualItemRect(item).center())
    seen = []
    for g in groups:
        for i in range(g.childCount()):
            dlg.tree.scrollToItem(g.child(i))
            click(g.child(i))
            seen.append(dlg.current_page())
            assert seen[-1] == f"{g.text(0)} › {g.child(i).text(0)}"
    assert seen == dlg.page_titles() and len(set(seen)) == dlg.stack.count()
    dlg.tree.scrollToItem(groups[1])
    click(groups[1])                                # a heading: the page stays
    assert dlg.current_page() == seen[-1] and [i.text(0) for i in dlg.tree.selectedItems()] == ["Skills"]
    dlg.show_page("Harness › Server")               # arrow keys pass over the headings
    QTest.keyClick(dlg.tree, QtCore.Qt.Key_Up)
    assert dlg.current_page() == "Client › Attachments"
    QTest.keyClick(dlg.tree, QtCore.Qt.Key_Down)
    assert dlg.current_page() == "Harness › Server"

    # Every Hotseat setting has its field on the page FIELDS names, and only there.
    pages = [dlg.stack.widget(i) for i in range(dlg.stack.count())]
    for key, w in dlg.widgets.items():
        on = [t for t, p in zip(dlg.page_titles(), pages) if p.isAncestorOf(w)]
        assert on == [f"Harness › {FIELDS[key][0]}"], key
    assert set(dlg.widgets) == set(FIELDS)

    shots = os.environ.get("HOTSEAT_GUI_SHOTS")
    if shots:
        dlg.resize(1120, 780)                       # as on a real screen (the offscreen one is 800x800)
        for mode in ("light", "dark"):
            theme.apply(mode)
            for n, title in enumerate(dlg.page_titles()):
                dlg.show_page(title)
                settle(qapp, 0.05)
                dlg.grab().save(os.path.join(shots, f"options-{mode}-{n:02}.png"))
        qapp.setStyleSheet("")


def test_pages_that_need_the_client_are_left_out(make):
    titles = make(everything=False).page_titles()
    assert not [t for t in titles if t.startswith(("Client", "Tools"))]
    assert titles[0] == "Harness › Server" and "Models › Image models" in titles


def test_tree_rows_have_the_themes_padding(qapp, make):  # noqa: F811
    """The app has its stylesheet before the dialog is made: the rows were measured without it."""
    font = qapp.font()
    theme.apply("light")
    try:
        dlg = make()
        dlg.show()
        settle(qapp, 0.1)
        row = dlg.tree.visualItemRect(dlg.tree.currentItem()).height()
        assert row >= dlg.tree.fontMetrics().height() + 8
    finally:
        qapp.setStyleSheet("")
        qapp.setFont(font)


def test_the_dialog_says_harness(make):
    """The server is "the harness" here; hotseat stays only in file names and commands."""
    from PySide6.QtWidgets import QComboBox, QWidget
    dlg = make()
    shown = []
    for w in dlg.findChildren(QWidget):
        shown += [getattr(w, name)() for name in ("text", "toolTip", "placeholderText")
                  if callable(getattr(w, name, None))]
        if isinstance(w, QComboBox):
            shown += [w.itemText(i) for i in range(w.count())]
    assert len(shown) > 200 and any("the harness" in t for t in shown)
    assert not [t for t in shown if "Hotseat" in t]

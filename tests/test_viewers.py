"""Right-hand pane views: highlighting, Markdown/HTML previews, images."""

import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtCore = pytest.importorskip("PySide6.QtCore")
from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from harness.client.viewers import FileView, HtmlPreview, kind_for  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    QApplication.setAttribute(QtCore.Qt.AA_ShareOpenGLContexts)
    return QApplication.instance() or QApplication([])


def pump(qapp, cond=lambda: False, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_kinds(tmp_path):
    assert kind_for(tmp_path / "a.PNG") == "image" and kind_for(tmp_path / "x.svg") == "image"
    assert kind_for(tmp_path / "README.md") == "markdown" and kind_for(tmp_path / "i.html") == "html"
    assert kind_for(tmp_path / "a.py") == "text" and kind_for(tmp_path / "notes") == "text"


def test_code_is_highlighted_across_lines(tmp_path, qapp):
    code = 'def f():\n    s = """one\n    two"""\n    return 42  # done\n'
    p = tmp_path / "a.py"
    p.write_text(code)
    view = FileView(p, "a.py", code)
    hl = view.editor.highlighter
    assert hl is not None
    keyword = hl._spans[0][0]                         # "def"
    assert (keyword[0], keyword[1]) == (0, 3)
    # line 2 is inside the triple-quoted string: coloured as a string, though it has no quote of its own
    string_fmt = hl._spans[1][-1][2]
    assert hl._spans[2] and hl._spans[2][0][2].foreground().color() == string_fmt.foreground().color()
    comment = [s for s in hl._spans[3] if s[1] == len("# done")]
    assert comment

    view.editor.appendPlainText("class Later: pass")
    assert pump(qapp, lambda: any(line >= 4 and spans for line, spans in hl._spans.items()), 3)  # re-lexed
    plain = FileView(tmp_path / "notes", "notes", "just text")
    assert plain.editor.highlighter is None


def test_markdown_preview_and_modes(tmp_path, qapp):
    p = tmp_path / "README.md"
    md = "# Title\n\nSome **bold** text.\n\n- item\n"
    p.write_text(md)
    view = FileView(p, "README.md", md)
    view.resize(800, 600)
    view.show()
    pump(qapp, timeout=0.2)
    assert view.mode == "preview" and view.preview.isVisible() and not view.editor.isVisible()
    assert view.preview.toPlainText().startswith("Title")
    view.set_mode("split")
    assert view.preview.isVisible() and view.editor.isVisible()
    view.editor.setPlainText("# Changed\n")
    assert pump(qapp, lambda: view.preview.toPlainText().startswith("Changed"), 3)  # live
    view.set_mode("code")
    assert view.editor.isVisible() and not view.preview.isVisible()
    view.close()


class _Counter(BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):
        type(self).hits += 1
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"body{background:red}")

    def log_message(self, *a):
        pass


@pytest.mark.skipif(HtmlPreview is None, reason="QtWebEngine not installed")
def test_html_preview_css_without_scripts_or_network(tmp_path, qapp):
    server = HTTPServer(("127.0.0.1", 0), _Counter)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    (tmp_path / "style.css").write_text(".note::after { content: ' (styled)'; }")
    html = (f'<html><head><link rel="stylesheet" href="style.css">'
            f'<link rel="stylesheet" href="http://127.0.0.1:{server.server_port}/remote.css"></head>'
            f'<body><p class="note" id="t">static</p>'
            f'<script>document.getElementById("t").textContent = "script ran"</script></body></html>')
    p = tmp_path / "page.html"
    p.write_text(html)
    view = FileView(p, "page.html", html)
    view.resize(800, 600)
    view.show()
    loaded = []
    view.preview.loadFinished.connect(loaded.append)
    view.refresh_preview()
    assert pump(qapp, lambda: loaded, 20) and loaded[-1]
    text = []
    view.preview.page().toPlainText(text.append)
    assert pump(qapp, lambda: text, 5)
    assert "static" in text[0] and "script ran" not in text[0]
    time.sleep(0.3)
    assert _Counter.hits == 0  # the remote stylesheet was blocked
    server.shutdown()
    view.close()


def test_images_fit_and_actual_size(tmp_path, qapp):
    img = QImage(1600, 400, QImage.Format_RGB32)
    img.fill(QColor("#3b82f6"))
    p = tmp_path / "wide.png"
    img.save(str(p))
    view = FileView(p, "wide.png")
    assert view.editor is None and not view.modified and not view.save()
    view.resize(500, 400)
    view.show()
    pump(qapp, timeout=0.3)
    assert "1600 × 400 px" in view.image.info.text()
    assert view.image.label.pixmap().width() <= 500  # fitted
    view._set_zoom("actual")
    assert view.image.label.pixmap().width() == 1600
    img.fill(QColor("#22c55e"))
    img.save(str(p))
    view.reload()  # after the model rewrote it
    assert view.image.label.pixmap().toImage().pixelColor(5, 5) == QColor("#22c55e")
    view.close()

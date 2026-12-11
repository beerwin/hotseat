import json
from pathlib import Path

import httpx
import pytest

from harness.client import web
from harness.client.web import Blocked, Web, WebError, check_url, host_allowed, html_to_text, sensitive

DOMAINS = web.DEFAULT_DOMAINS
PUBLIC = lambda host: ["140.82.112.3"]   # noqa: E731  (a fake DNS answer: a public address)


def mock(handler, seen=None):
    def h(req: httpx.Request):
        if seen is not None:
            seen.append(req)
        return handler(req)
    return httpx.MockTransport(h)


# ---- where requests may go ---------------------------------------------------------------------


@pytest.mark.parametrize("host, ok", [
    ("github.com", True), ("api.github.com", True), ("en.wikipedia.org", True), ("de.wikipedia.org", True),
    ("GitHub.com.", True), ("evilgithub.com", False), ("github.com.evil.com", False), ("wikipedia.org.ru", False),
    ("example.com", False), ("githubusercontent.com", False), ("raw.githubusercontent.com", True),
])
def test_host_allowlist(host, ok):
    assert host_allowed(host, DOMAINS) is ok


@pytest.mark.parametrize("url, why", [
    ("http://github.com/x", "only https"),
    ("https://user:pw@github.com/", "user name or password"),
    ("https://github.com@evil.com/", "user name or password"),
    ("https://140.82.112.3/", "IP address"),
    ("https://[::1]/", "IP address"),
    ("https://github.com:8443/", "standard https port"),
    ("https://evil.com/?q=github.com", "not on the list"),
    ("ftp://github.com/", "only https"),
    ("https://github.com/" + "a" * 600, "longer than"),
])
def test_urls_refused(url, why):
    with pytest.raises(WebError, match=why):
        check_url(url, DOMAINS)


def test_private_address_and_redirects():
    w = Web(DOMAINS, transport=mock(lambda r: httpx.Response(200, text="hi")), resolver=lambda h: ["10.0.0.5"])
    with pytest.raises(WebError, match="private or local"):
        w.fetch("https://github.com/a")

    def redirect(req):
        if req.url.host == "github.com" and req.url.path == "/a":
            return httpx.Response(301, headers={"location": "https://docs.github.com/b"})
        if req.url.path == "/b":
            return httpx.Response(302, headers={"location": "https://evil.example/steal"})
        return httpx.Response(200, text="should not be reached")
    seen = []
    w = Web(DOMAINS, transport=mock(redirect, seen), resolver=PUBLIC)
    with pytest.raises(WebError, match="evil.example is not on the list"):
        w.fetch("https://github.com/a")
    assert [str(r.url.host) for r in seen] == ["github.com", "docs.github.com"]   # the bad hop was never requested


def test_requests_carry_nothing_but_the_url(monkeypatch, tmp_path):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:9")       # ignored: trust_env is off
    seen = []
    w = Web(DOMAINS, tmp_path, transport=mock(lambda r: httpx.Response(
        200, headers={"content-type": "text/plain", "set-cookie": "s=1"}, text="ok"), seen), resolver=PUBLIC)
    w.fetch("https://raw.githubusercontent.com/o/r/main/README")
    w.fetch("https://raw.githubusercontent.com/o/r/main/README")
    for r in seen:
        assert r.method == "GET" and r.content == b""
        assert {k.lower() for k in r.headers} <= {"host", "user-agent", "accept", "accept-encoding", "connection"}
        assert r.headers["user-agent"] == web.USER_AGENT
    assert "cookie" not in seen[1].headers                            # a cookie the site set isn't sent back


def test_size_and_type_limits():
    big = Web(DOMAINS, transport=mock(lambda r: httpx.Response(200, headers={"content-type": "text/html"},
                                                              content=b"x" * (web.MAX_BYTES + 10))), resolver=PUBLIC)
    with pytest.raises(WebError, match="larger than"):
        big.fetch("https://github.com/big")
    exe = Web(DOMAINS, transport=mock(lambda r: httpx.Response(200, headers={"content-type": "application/octet-stream"},
                                                              content=b"MZ")), resolver=PUBLIC)
    with pytest.raises(WebError, match="not a text page"):
        exe.fetch("https://github.com/x.exe")


# ---- what may be sent --------------------------------------------------------------------------


@pytest.mark.parametrize("text, kind", [
    ("-----BEGIN OPENSSH PRIVATE KEY----- b3Blbn", "a private key"),
    ("why does AKIAIOSFODNN7EXAMPLE fail", "an AWS access key"),
    ("ghp_" + "a1B2" * 9, "a GitHub token"),
    ("sk-ant-api03-" + "x7" * 15, "an API key"),
    ("xoxb-1234567890-abcdefghij", "a Slack token"),
    ("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N", "a JSON web token"),
    ("Authorization: Bearer abcdefghijklmnop1234", "a bearer token"),
    ("connect fails password=hunter22", "a password or key value"),
    ("postgres://admin:s3cret@db.example.com/x", "credentials in a URL"),
    ("error from jane.doe@company.com", "an email address"),
    ("cannot reach 192.168.1.20 port 22", "an IP address"),
    ("build01.corp timeout", "an internal host name"),
    ("subscription 3f2504e0-4f89-11d3-9a0c-0305e82c3301 not found", "a UUID"),
    (r"C:\Users\someone\project\x.py", "a user folder path"),
    ("/home/someone/.config", "a user folder path"),
    ("4111 1111 1111 1111 declined", "a card number"),
    ("commit 9fceb02d0ae598e95dc970b74767f19372d61af8", "a long random string"),
])
def test_sensitive_queries_are_refused(text, kind):
    assert any(k.startswith(kind) for k in sensitive(text)), sensitive(text)


@pytest.mark.parametrize("text", [
    "python asyncio gather return_exceptions", "sklearn train_test_split stratify", "PowerShell Get-ChildItem -Recurse",
    "llama.cpp vulkan maxwell slow prompt", "Windows 10.0.19045.3803 update error", "css grid auto-fit minmax",
    "numpy 1.26.4 float64 overflow", "TypeError: 'NoneType' object is not subscriptable", "HTTP 429 retry-after header",
])
def test_ordinary_queries_pass(text):
    assert sensitive(text) == []


@pytest.mark.parametrize("url", [
    "https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Status/401",
    "https://docs.python.org/3/library/asyncio-task.html#asyncio.gather",
    "https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.management/get-childitem?view=powershell-7.4",
    "https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md",
    "https://stackoverflow.com/questions/12345678/how-to-use-asyncio-gather-with-timeouts",
    "https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/README.md",
    "https://pypi.org/project/httpx/0.29.0/",
])
def test_documentation_urls_pass(url):
    assert sensitive(url) == []


def test_identity_and_project_secrets(tmp_path, monkeypatch):
    monkeypatch.setattr(web.getpass, "getuser", lambda: "zoltanq")
    monkeypatch.setattr(web.socket, "gethostname", lambda: "WS-ACME-042")
    assert "your user name" in sensitive("settings for ZoltanQ")
    assert "this computer's name" in sensitive("ws-acme-042 cannot join")
    (tmp_path / ".env").write_text("NODE_ENV=development\nDB_PASSWORD=Tr0ub4dor&3\nSESSION=abcd1234efgh5678\nPORT=3000\n",
                                   encoding="utf-8")
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "appsettings.Development.json").write_text('{"ApiKey": "live-9f8e7d6c"}', encoding="utf-8")
    secrets = web.project_secrets(tmp_path)
    assert secrets == {"Tr0ub4dor&3", "abcd1234efgh5678", "live-9f8e7d6c"}      # development, 3000: not secrets
    assert any("secret files" in k for k in sensitive("login fails with Tr0ub4dor&3", tmp_path))
    assert sensitive("node development mode port 3000", tmp_path) == []


def test_blocked_search_sends_nothing(tmp_path):
    seen = []
    w = Web(DOMAINS, tmp_path, transport=mock(lambda r: httpx.Response(200, json={}), seen), resolver=PUBLIC)
    with pytest.raises(Blocked) as e:
        w.search("api error for jane.doe@company.com with key sk-proj-" + "q1" * 12)
    assert seen == [] and "jane.doe" not in str(e.value) and "sk-proj" not in str(e.value)
    assert e.value.summary.startswith("blocked: an API key, an email address")
    with pytest.raises(Blocked):
        w.fetch("https://github.com/search?q=AKIAIOSFODNN7EXAMPLE")
    assert seen == []
    with pytest.raises(WebError, match="longer than 200"):
        w.search("word " * 50)


# ---- results -----------------------------------------------------------------------------------


def test_search_parses_each_source():
    answers = {
        "en.wikipedia.org": {"query": {"search": [{"title": "Rayleigh scattering", "snippet": 'why the <span class="searchmatch">sky</span> is blue'}]}},
        "api.stackexchange.com": {"items": [{"title": "Why is &quot;x&quot; slow?", "link": "https://stackoverflow.com/q/1",
                                             "score": 12, "answer_count": 3, "is_answered": True}]},
        "developer.mozilla.org": {"documents": [{"title": "fetch()", "mdn_url": "/en-US/docs/Web/API/fetch", "summary": "Starts a request."}]},
        "api.github.com": {"items": [{"full_name": "ggml-org/llama.cpp", "html_url": "https://github.com/ggml-org/llama.cpp",
                                      "description": "LLM inference", "stargazers_count": 90000}]},
        "learn.microsoft.com": {"results": [{"title": "Get-ChildItem", "url": "https://learn.microsoft.com/x", "description": "Gets items."}]},
    }
    seen = []
    w = Web(DOMAINS, contact="https://example.org/me", transport=mock(lambda r: httpx.Response(200, json=answers[r.url.host]), seen),
            resolver=PUBLIC)
    summary, text = w.search("sky blue")
    assert summary == "5 results" and len(seen) == 5
    for want in ("## Wikipedia", "Rayleigh scattering", "https://en.wikipedia.org/wiki/Rayleigh_scattering",
                 "why the sky is blue", 'Why is "x" slow?', "score 12, 3 answers, answered",
                 "https://developer.mozilla.org/en-US/docs/Web/API/fetch", "★90000 LLM inference", "Get-ChildItem",
                 "untrusted"):
        assert want in text, want
    assert all(r.url.params.get("srsearch", r.url.params.get("q", r.url.params.get("search"))) == "sky blue" for r in seen)
    one = Web(DOMAINS, transport=mock(lambda r: httpx.Response(200, json=answers[r.url.host])), resolver=PUBLIC)
    assert one.search("sky", "mdn")[1].count("## ") == 1
    narrow = Web(["wikipedia.org"], contact="x@example.org", transport=mock(lambda r: httpx.Response(200, json=answers[r.url.host])), resolver=PUBLIC)
    assert list(narrow.sources()) == ["wikipedia"]                  # sources follow the allowlist
    with pytest.raises(WebError, match="not allowed source 'github'"):
        narrow.search("x", "github")


def test_wikipedia_contact_goes_to_wikipedia_only():
    seen = []

    def h(r):
        if "wikipedia" in r.url.host and "contact" not in r.headers["user-agent"]:
            return httpx.Response(403, text="Please respect our robot policy")
        return httpx.Response(200, json={}, headers={"content-type": "application/json"})
    plain = Web(DOMAINS, transport=mock(h, seen), resolver=PUBLIC)
    assert "wikipedia" not in plain.sources()
    plain.search("x")
    assert not any("wikipedia" in r.url.host for r in seen)              # left out, not a failing request
    with pytest.raises(WebError, match="refuses programs that give no contact"):
        plain.fetch("https://en.wikipedia.org/wiki/X")
    seen.clear()
    named = Web(DOMAINS, contact="contact: me@example.org", transport=mock(h, seen), resolver=PUBLIC)
    named.search("x")
    by_host = {r.url.host: r.headers["user-agent"] for r in seen}
    assert by_host["en.wikipedia.org"] == "local-model-harness-web/1.0 (desktop client; contact: me@example.org)"
    assert all(ua == web.USER_AGENT for h_, ua in by_host.items() if h_ != "en.wikipedia.org")


def test_one_failing_source_doesnt_sink_the_search():
    def h(r):
        return httpx.Response(503) if r.url.host == "api.github.com" else httpx.Response(200, json={})
    summary, text = Web(DOMAINS, transport=mock(h), resolver=PUBLIC).search("x")
    assert "GitHub repositories: api.github.com answered HTTP 503" in text


def test_page_text_and_paging():
    page = ("<html><head><title>Doc</title><script>evil()</script></head><body><nav>menu</nav><main>"
            "<h1>Title</h1><p>Hello   <b>world</b>.</p><pre>  code\n    indented</pre><ul><li>one</li></ul></main>"
            "<footer>foot</footer></body></html>")
    title, text = html_to_text(page)
    assert title == "Doc" and "evil" not in text and "menu" not in text and "foot" not in text
    assert "\n-\n" not in html_to_text("<ul><li></li><li><a href=x><img></a></li><li>real</li></ul><h2>Head¶</h2>")[1]
    assert html_to_text("<h2>Head<a>¶</a></h2>")[1] == "## Head"
    assert "# Title" in text and "Hello world." in text and "  code\n    indented" in text and "- one" in text
    long = "<p>" + "abc " * 6000 + "</p>"
    w = Web(DOMAINS, transport=mock(lambda r: httpx.Response(200, headers={"content-type": "text/html"}, text=long)),
            resolver=PUBLIC)
    summary, text = w.fetch("https://docs.python.org/3/")
    assert summary.startswith(f"{web.PAGE_CHARS} of ") and "call web_fetch again with start=12000" in text
    assert "untrusted" in text.splitlines()[1]
    assert "more characters" not in w.fetch("https://docs.python.org/3/", start=20000)[1]


# ---- in the agent ------------------------------------------------------------------------------


def test_agent_offers_and_limits_web_tools(tmp_path, monkeypatch):
    from harness.client.agent import MAX_WEB_CALLS, Agent
    from harness.client.workspace import Workspace
    agent = Agent("http://h", Workspace(tmp_path), lambda ch: (True, ""))
    names = {t["function"]["name"] for t in agent.all_tools()}
    assert {"web_search", "web_fetch"} <= names and "github.com" in agent.system()
    agent.disabled_tools = {"web"}
    assert "web_search" not in {t["function"]["name"] for t in agent.all_tools()} and "web_search" not in agent.system()
    agent.disabled_tools, agent.web_domains = set(), []
    assert "web_fetch" not in {t["function"]["name"] for t in agent.all_tools()}
    agent.web_domains = list(DOMAINS)

    monkeypatch.setattr(web, "resolve", PUBLIC)
    real_client = httpx.Client
    monkeypatch.setattr(web.httpx, "Client", lambda **kw: real_client(**dict(kw, transport=mock(
        lambda r: httpx.Response(200, headers={"content-type": "text/plain"}, text="page")))))
    ok, summary, result = agent._dispatch("web_fetch", {"url": "https://pypi.org/project/httpx/"})
    assert ok and "page" in result
    ok, summary, result = agent._dispatch("web_search", {"query": "mail me at a.b@c.com"})
    assert not ok and summary == "blocked: an email address" and "a.b@c.com" not in result
    agent.web_calls = MAX_WEB_CALLS
    ok, summary, result = agent._dispatch("web_fetch", {"url": "https://pypi.org/"})
    assert not ok and summary == "limit reached"


def test_options_save_the_sites(tmp_path, qapp):
    from PySide6.QtCore import QSettings

    from harness.client.gui import web_domains
    from harness.client.options import OptionsDialog
    from harness.client.settings import Settings
    from harness.config import PROJECT_ROOT
    import shutil
    for f in ("harness.yaml", "models.yaml"):
        shutil.copy(PROJECT_ROOT / "config" / f, tmp_path / f)
    client = QSettings(str(tmp_path / "client.ini"), QSettings.IniFormat)
    assert web_domains(client) == DOMAINS
    dlg = OptionsDialog(Settings.load(tmp_path / "harness.yaml"), client=client)
    dlg.t_domains.setPlainText("https://docs.python.org/3/\n*.github.com\n\nDOCS.PYTHON.ORG")
    dlg.t_boxes["web"].setChecked(False)
    dlg.t_contact.setText(" https://example.org/me ")
    dlg._save()
    assert client.value("web/contact") == "https://example.org/me"
    assert web_domains(client) == ["docs.python.org", "github.com"]
    assert "web" in set(client.value("tools/disabled"))
    dlg.close()


from test_gui import qapp  # noqa: E402,F401  (the shared QApplication fixture)

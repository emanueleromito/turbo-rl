import http.client
import json
import os
import threading

import pytest
from typer.testing import CliRunner

from turbo_rl.cli import app
from turbo_rl.dashboard import Dashboard

CSP = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"
HEADERS = {"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff",
           "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}
REFRESH = '<meta http-equiv="refresh" content="10">'


def _step(step, reward):
    return json.dumps({"step": step, "reward_mean": reward}) + "\n"


@pytest.fixture
def runs(tmp_path):
    # the parent looks like a run too: a path out of runs/ would show it
    (tmp_path / "steps.jsonl").write_text(_step(999, 0.999), encoding="utf-8")
    run = tmp_path / "runs" / "my run"
    run.mkdir(parents=True)
    (run / "steps.jsonl").write_text(_step(1, 0.25), encoding="utf-8")
    sample = {"step": 1, "task": "<script>task</script>", "text": "<script>answer</script>"}
    (run / "samples.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    (tmp_path / "runs" / "not_a_run").mkdir()
    return tmp_path / "runs"


@pytest.fixture
def server(runs):
    server = Dashboard(runs)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def _get(server, path, cookie=None, method="GET"):
    """(status, headers, body); every reply is checked for the headers and for scripts."""
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    try:
        conn.request(method, path, headers={"Cookie": cookie} if cookie else {})
        reply = conn.getresponse()
        body = reply.read().decode("utf-8")
        headers = dict(reply.getheaders())
    finally:
        conn.close()
    assert {k: headers.get(k) for k in HEADERS} == HEADERS
    assert "<script" not in body
    return reply.status, headers, body


def _login(server):
    status, headers, _ = _get(server, f"/?token={server.token}")
    assert status == 303 and headers["Location"] == "/"
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/" in cookie
    return cookie.split(";")[0]


def test_access_needs_the_token(server):
    port = server.server_address[1]
    assert server.server_address[0] == "127.0.0.1"
    assert server.url == f"http://127.0.0.1:{port}/?token={server.token}"
    name = f"turbo_rl_dashboard_{port}"
    for path in ("/", "/run/my%20run", "/run/my%20run/samples", "/nothing", "/?token=wrong",
                 "/?token=%C3%A9"):
        for cookie in (None, f"{name}=wrong"):
            status, headers, body = _get(server, path, cookie)
            assert status == 401 and "Set-Cookie" not in headers and "my run" not in body
    cookie = _login(server)
    assert cookie == f"{name}={server.token}"
    assert _get(server, "/", f"other=1; {cookie}")[0] == 200


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "HEAD", "OTHER"])
def test_get_only(server, method):
    assert _get(server, "/", method=method)[0] == 401
    assert _get(server, "/", _login(server), method=method)[0] == 405


@pytest.mark.parametrize("path", [
    "/run/..", "/run/%2e%2e", "/run/a%2fb", "/run/unknown", "/run/not_a_run", "/run/..%2f",
    "/run/%2e%2e/samples", "/run/my%20run/other", "/run", "/nothing",
    "/run/%ff", "/run/%ff/samples",  # not UTF-8 once decoded
])
def test_only_listed_names(server, path):
    status, _, body = _get(server, path, _login(server))
    assert status == 404 and "999" not in body


def test_pages_are_live(server, runs):
    cookie = _login(server)
    status, _, body = _get(server, "/", cookie)
    assert status == 200 and REFRESH in body and "0.25" in body
    assert 'href="/run/my%20run"' in body and "not_a_run" not in body
    assert "finished" not in body
    with open(runs / "my run" / "steps.jsonl", "a", encoding="utf-8") as f:
        f.write(_step(2, 0.75))
    assert "0.75" in _get(server, "/", cookie)[2]
    status, _, body = _get(server, "/run/my%20run", cookie)
    assert status == 200 and REFRESH in body and "<svg" in body
    # finished: summary.json is not older than steps.jsonl
    steps, summary = runs / "my run" / "steps.jsonl", runs / "my run" / "summary.json"
    summary.write_text("{}", encoding="utf-8")
    os.utime(steps, (2000, 2000))
    os.utime(summary, (1000, 1000))
    assert "finished" not in _get(server, "/", cookie)[2]
    os.utime(summary, (2000, 2000))
    assert "finished" in _get(server, "/", cookie)[2]


def test_samples_are_escaped_and_do_not_reload(server):
    status, _, body = _get(server, "/run/my%20run/samples", _login(server))
    assert status == 200 and "http-equiv" not in body
    assert "&lt;script&gt;task" in body and "&lt;script&gt;answer" in body


def test_a_broken_file_gives_a_plain_500(server, runs):
    (runs / "my run" / "summary.json").write_text("{half", encoding="utf-8")
    status, headers, body = _get(server, "/run/my%20run", _login(server))
    assert status == 500 and headers["Refresh"] == "10"
    assert "Traceback" not in body and "JSON" not in body


def test_command_needs_the_directory(tmp_path):
    result = CliRunner().invoke(app, ["dashboard", str(tmp_path / "none")])
    assert result.exit_code == 1

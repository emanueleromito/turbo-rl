"""`turbo-rl dashboard`: a read-only web page of the runs in a directory, on 127.0.0.1 only.

`/` lists the runs, `/run/<name>` shows one, `/run/<name>/samples` its sampled answers. Each
start makes a new token: `?token=...` sets a cookie, and every other request needs that cookie.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote

from turbo_rl.report import _esc, _fmt, page, read_jsonl, runs_html, samples_html

REFRESH_S = 10
SAMPLES = 20  # newest answers on the samples page
_REFRESH = f'<meta http-equiv="refresh" content="{REFRESH_S}">\n'
_CSP = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"
_HEADERS = {"Content-Security-Policy": _CSP, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}

log = logging.getLogger(__name__)


def _names(runs_dir: Path) -> list[str]:
    """The directories directly under `runs_dir` that look like a run."""
    return sorted(d.name for d in runs_dir.iterdir()
                  if d.is_dir() and any((d / f).is_file() for f in ("config.yaml", "steps.jsonl")))


def _link(name: str, text: str, end: str = "") -> str:
    # surrogatepass: a file name does not have to be valid Unicode
    url = quote(name, safe="", errors="surrogatepass")
    return f'<a href="/run/{url}{end}">{_esc(text)}</a>'


def _state(run_dir: Path) -> list[str]:
    """Last step, reward_mean, seconds since steps.jsonl changed, and whether the run finished."""
    steps, summary = run_dir / "steps.jsonl", run_dir / "summary.json"
    if not steps.is_file():
        return ["-", "-", "-", ""]
    last = (read_jsonl(steps) or [{}])[-1]
    changed = steps.stat().st_mtime
    finished = summary.is_file() and summary.stat().st_mtime >= changed
    return [_fmt(last.get("step")), _fmt(last.get("reward_mean")),
            str(max(0, int(time.time() - changed))), "finished" if finished else ""]


def _list_page(runs_dir: Path) -> str:
    keys = ["run", "last step", "reward_mean", "seconds since last step", "state"]
    out = ['<div class="scroll"><table>',
           "<tr>" + "".join(f"<th>{k}</th>" for k in keys) + "</tr>"]
    for name in _names(runs_dir):
        try:
            cells = _state(runs_dir / name)
        except Exception as e:  # one broken run must not hide the others
            log.warning("could not read run %r: %s", name, e)
            cells = ["-", "-", "-", "cannot read"]
        row = "".join(f"<td>{_esc(c)}</td>" for c in cells)
        out.append(f"<tr><td>{_link(name, name)}</td>{row}</tr>")
    out.append("</table></div>")
    return page("turbo-rl dashboard", "\n".join(out), head=_REFRESH)


def _run_page(run_dir: Path, name: str, samples: bool) -> str:
    other = _link(name, "Curves") if samples else _link(name, "Answers", "/samples")
    links = f'<p><a href="/">All runs</a> | {other}</p>\n'
    if not samples:
        return page(name, links + runs_html([run_dir], samples=0), head=_REFRESH)
    rows = read_jsonl(run_dir / "samples.jsonl")
    body = samples_html(rows, SAMPLES) if rows else "<p>No sampled answers.</p>"
    return page(f"Sampled answers: {name}", links + body)


class Dashboard(ThreadingHTTPServer):
    """Serves the runs under `runs_dir`. `url` is the address to open, with the token."""

    daemon_threads = True
    # on Windows, reusing an address would let two servers listen on one port
    allow_reuse_address = os.name != "nt"

    def __init__(self, runs_dir: Path, port: int = 0) -> None:
        self.runs_dir = Path(runs_dir)
        self.token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), _Handler)
        port = self.server_address[1]
        # with the port: cookies do not keep the ports of one host apart
        self.cookie = f"turbo_rl_dashboard_{port}"
        self.url = f"http://127.0.0.1:{port}/?token={self.token}"


class _Handler(BaseHTTPRequestHandler):
    server: Dashboard
    timeout = 30  # seconds a silent client may hold a thread

    def end_headers(self) -> None:
        # here, so that the error replies of the base class have them too
        for key, value in _HEADERS.items():
            self.send_header(key, value)
        super().end_headers()

    def log_message(self, *args) -> None:  # requests are not logged: the first one has the token
        pass

    def _reply(self, code: int, text: str, kind: str = "text/plain", **headers: str) -> None:
        data = text.encode("utf-8", errors="replace")
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _is_token(self, given: str) -> bool:
        return hmac.compare_digest(given.encode("utf-8", errors="replace"),
                                   self.server.token.encode())

    def _allowed(self) -> bool:
        """Whether the request has the cookie. If not, the 401 reply is sent."""
        for part in self.headers.get("Cookie", "").split(";"):
            key, _, value = part.strip().partition("=")
            if key == self.server.cookie and self._is_token(value):
                return True
        self._reply(401, "401: open the address that turbo-rl dashboard printed\n")
        return False

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        if any(self._is_token(t) for t in parse_qs(query).get("token", [])):
            cookie = f"{self.server.cookie}={self.server.token}; HttpOnly; SameSite=Strict; Path=/"
            self._reply(303, "", Location="/", Set_Cookie=cookie)
            return
        if not self._allowed():
            return
        parts = path.split("/")
        samples = len(parts) == 4 and parts[3] == "samples"
        try:
            runs_dir = self.server.runs_dir
            if path == "/":
                text = _list_page(runs_dir)
            else:
                name = None
                if parts[:2] == ["", "run"] and (len(parts) == 3 or samples):
                    try:
                        name = unquote(parts[2], errors="surrogatepass")
                    except UnicodeDecodeError:  # not the link of any run
                        pass
                # only a listed name: a path is never made from what the request says
                if name not in _names(runs_dir):
                    self._reply(404, "404: no such page\n")
                    return
                text = _run_page(runs_dir / name, name, samples)
        except Exception as e:
            log.warning("could not build a page: %s: %s", type(e).__name__, e)
            # a file caught half written must not end the reloading of a live page
            headers = {} if samples else {"Refresh": str(REFRESH_S)}
            self._reply(500, "500: the page could not be built\n", **headers)
            return
        self._reply(200, text, "text/html")

    def _not_get(self) -> None:
        length = self.headers.get("Content-Length", "")
        # a body left unread can reset the connection before the client has the reply
        if length.isdecimal() and int(length) <= 65536:
            self.rfile.read(int(length))
        if self._allowed():
            self._reply(405, "405: GET only\n", Allow="GET")

    def __getattr__(self, name: str):
        if name.startswith("do_"):  # every method but GET
            return self._not_get
        raise AttributeError(name)

"""Live control of a running training: a small HTTP endpoint on the controller.

    GET  /status                      step, paused, stop requested, overrides so far
    POST /pause | /resume             hold the step loop between steps, or let it go on
    POST /checkpoint                  write a checkpoint after the current step
    POST /stop                        write a checkpoint after the current step, then end the run
    POST /set   {"key": value, ...}   change whitelisted config keys from the next step on

Every request needs `Authorization: Bearer <TURBO_RL_TOKEN>`. The server binds to 127.0.0.1 by
default and writes its address to `<run_dir>/control.json` (never the token). Commands act
between steps; a step in flight is not interrupted. Changes are logged to `control.jsonl`.
"""

from __future__ import annotations

import hmac
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ADDRESS_FILE = "control.json"
LOG_FILE = "control.jsonl"
TOKEN_ENV = "TURBO_RL_TOKEN"


def _positive_float(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
        raise ValueError("must be a number > 0")
    return float(v)


def _positive_int(v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError("must be an integer >= 1")
    return v


# key -> check. learning_rate also changes the trainer's optimizer; the others are read by the
# step loop each step.
KEYS = {
    "train.learning_rate": _positive_float,
    "eval.every_steps": _positive_int,
    "cluster.checkpoint_every_steps": _positive_int,
    "run.steps": _positive_int,
}


def check_token() -> str:
    """The token from `TURBO_RL_TOKEN`. Raises if it is not set."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        raise ValueError(f"control.enabled needs a token in {TOKEN_ENV}")
    return token


class Control:
    """Requests arrive on the server thread; the step loop takes them with `take_sets`,
    `take_checkpoint` and reads `paused` / `stop` between steps."""

    def __init__(self, cfg, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self._token = check_token()
        self._lock = threading.Lock()
        self.paused = False
        self.stop = False
        self._checkpoint = False
        self._sets: dict = {}
        self.step = 0  # last finished step
        self.overrides: dict = {}  # applied so far
        self._server = ThreadingHTTPServer((cfg.control.host, cfg.control.port), self._handler())
        self._server.daemon_threads = True
        host, port = self._server.server_address[:2]
        (self.run_dir / ADDRESS_FILE).write_text(
            json.dumps({"host": host, "port": port, "pid": os.getpid()}), encoding="utf-8")
        self._thread = threading.Thread(target=self._server.serve_forever, name="control",
                                        daemon=True)
        self._thread.start()

    # -- step loop side ----------------------------------------------------------------------

    def take_sets(self) -> dict:
        """The config changes asked for since the last call."""
        with self._lock:
            out, self._sets = self._sets, {}
        return out

    def take_checkpoint(self) -> bool:
        """Whether a checkpoint was asked for since the last call."""
        with self._lock:
            out, self._checkpoint = self._checkpoint, False
        return out

    def applied(self, step: int, changes: dict) -> None:
        """Record config changes that are now in effect."""
        with self._lock:
            self.overrides.update(changes)
        self.log(step, "set", changes)

    def log(self, step: int, command: str, body=None) -> None:
        """Append a line to `control.jsonl`."""
        with open(self.run_dir / LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "step": step, "command": command,
                                "body": body}) + "\n")

    def close(self) -> None:
        """Stop the server and remove `control.json`."""
        self._server.shutdown()
        self._server.server_close()
        (self.run_dir / ADDRESS_FILE).unlink(missing_ok=True)

    # -- server side -------------------------------------------------------------------------

    def _status(self) -> dict:
        return {"step": self.step, "paused": self.paused, "stop": self.stop,
                "checkpoint_pending": self._checkpoint, "pending_sets": dict(self._sets),
                "overrides": dict(self.overrides)}

    def _command(self, command: str, body) -> tuple[int, dict]:
        with self._lock:
            if command == "status":
                return 200, self._status()
            if command == "pause":
                self.paused = True
            elif command == "resume":
                self.paused = False
            elif command == "checkpoint":
                self._checkpoint = True
            elif command == "stop":
                self.stop = True
            elif command == "set":
                if not isinstance(body, dict) or not body:
                    return 400, {"error": "set needs a JSON object of key: value"}
                checked = {}
                for key, value in body.items():
                    if key not in KEYS:
                        return 400, {"error": f"{key} cannot be changed; allowed: "
                                              f"{', '.join(KEYS)}"}
                    try:
                        checked[key] = KEYS[key](value)
                    except ValueError as e:
                        return 400, {"error": f"{key} {e}"}
                self._sets.update(checked)
            else:
                return 404, {"error": f"unknown command {command}"}
            return 200, self._status()

    def _handler(self):
        control = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, code: int, body: dict) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                given = self.headers.get("Authorization", "")
                ok = hmac.compare_digest(given.encode(), f"Bearer {control._token}".encode())
                if not ok:
                    self._reply(401, {"error": "bad or missing token"})
                return ok

            def do_GET(self):  # noqa: N802
                if not self._authorized():
                    return
                if self.path.strip("/") != "status":
                    self._reply(404, {"error": "GET serves /status only"})
                    return
                self._reply(*control._command("status", None))

            def do_POST(self):  # noqa: N802
                if not self._authorized():
                    return
                command = self.path.strip("/")
                body = None
                length = int(self.headers.get("Content-Length") or 0)
                if length:
                    try:
                        body = json.loads(self.rfile.read(length))
                    except json.JSONDecodeError:
                        self._reply(400, {"error": "the body is not JSON"})
                        return
                if command == "status":
                    self._reply(404, {"error": "status is GET"})
                    return
                self._reply(*control._command(command, body))

            def log_message(self, *args) -> None:  # no line per request on stderr
                pass

        return Handler


def request(run_dir: Path, command: str, body: dict | None = None,
            timeout_s: float = 10) -> tuple[int, dict]:
    """Send one command to the run under `run_dir`: (HTTP status, reply)."""
    path = Path(run_dir) / ADDRESS_FILE
    if not path.exists():
        raise FileNotFoundError(f"no {ADDRESS_FILE} under {run_dir}: is the run going, "
                                "with control.enabled?")
    addr = json.loads(path.read_text(encoding="utf-8"))
    host = addr["host"] if addr["host"] not in ("0.0.0.0", "::") else "127.0.0.1"
    url = f"http://{host}:{addr['port']}/{command}"
    data = json.dumps(body).encode() if body is not None else None
    method = "GET" if command == "status" else "POST"
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {check_token()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

"""The heartbeat, against servers on this machine."""

import asyncio
import socket
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from test_controller import _config
from turbo_rl import heartbeat
from turbo_rl.config import Config, load_config
from turbo_rl.controller import _between_steps, check_implemented, train


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.delenv(heartbeat.URL_ENV, raising=False)


@pytest.fixture
def server():
    """(address, requests received) of a server that answers 200."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.command, self.path, dict(self.headers)))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/ping/abc", requests
    httpd.shutdown()
    httpd.server_close()


def _unreachable() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/secret-id"  # nothing listens there any more


def _heartbeat_warnings(records) -> list[str]:
    return [str(w.message) for w in records if "heartbeat" in str(w.message)]


def test_run_sends_a_request_that_says_nothing_about_it(tmp_path, model_dir, monkeypatch, server):
    url, requests = server
    monkeypatch.setenv(heartbeat.URL_ENV, url)
    run = train(load_config(_config(tmp_path, model_dir)))
    assert requests
    method, path, headers = requests[0]
    assert (method, path) == ("GET", "/ping/abc")
    assert headers["User-Agent"] == "turbo-rl"
    assert "Content-Length" not in headers and "Transfer-Encoding" not in headers
    assert "smoke" not in str(headers)
    assert url not in (run / "config.yaml").read_text(encoding="utf-8")
    assert url not in (run / "summary.json").read_text(encoding="utf-8")


def test_beats_after_the_check_each_step_and_each_eval(tmp_path, model_dir, monkeypatch):
    beats = []
    monkeypatch.setattr(heartbeat.Heartbeat, "beat", lambda self: beats.append(1))
    train(load_config(_config(tmp_path, model_dir)))
    assert len(beats) == 1 + 3 + 2  # agreement check, 3 steps, evals at steps 2 and 3


def test_a_paused_run_beats():
    class Paused:
        stop, polls = False, 0

        @property
        def paused(self):
            self.polls += 1
            return self.polls <= 3

        def take_sets(self):
            return {}

        def take_checkpoint(self):
            return False

        def log(self, step, event):
            pass

    beats = []

    class Count:
        def beat(self):
            beats.append(1)

    asyncio.run(_between_steps(Paused(), Config(), None, 1, None, False, Count()))
    assert len(beats) == 3


def test_two_quick_beats_send_one_request(server):
    url, requests = server
    hb = heartbeat.Heartbeat(url)
    hb.beat()
    hb.close()  # the first request is over: only the interval holds the second back
    hb.beat()
    hb.close()
    assert len(requests) == 1


def test_a_server_that_never_answers_does_not_delay_beat(monkeypatch):
    monkeypatch.setattr(heartbeat, "MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(heartbeat, "TIMEOUT_S", 2.0)
    with socket.socket() as s, warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        s.bind(("127.0.0.1", 0))
        s.listen()  # connections are accepted by the system and never answered
        hb = heartbeat.Heartbeat(f"http://127.0.0.1:{s.getsockname()[1]}/")
        start = time.monotonic()
        hb.beat()
        first = hb._thread
        hb.beat()  # one is still running: no second one
        assert time.monotonic() - start < 1.0
        assert hb._thread is first
        hb.close()
    assert len(_heartbeat_warnings(records)) == 1


def test_unreachable_address_warns_once_without_the_address(monkeypatch):
    monkeypatch.setattr(heartbeat, "MIN_INTERVAL_S", 0.0)
    url = _unreachable()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        hb = heartbeat.Heartbeat(url)
        for _ in range(2):
            hb.beat()
            hb._thread.join(30)
    [message] = _heartbeat_warnings(records)
    assert "secret-id" not in message and "127.0.0.1" not in message


def test_run_finishes_with_an_unreachable_address(tmp_path, model_dir, monkeypatch):
    monkeypatch.setenv(heartbeat.URL_ENV, _unreachable())
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        run = train(load_config(_config(tmp_path, model_dir)))
    assert (run / "summary.json").exists()
    [message] = _heartbeat_warnings(records)
    assert "secret-id" not in message


def test_unset_starts_no_thread():
    assert heartbeat.url_from_env() is None
    hb = heartbeat.Heartbeat(heartbeat.url_from_env())
    hb.beat()
    hb.close()
    assert hb._thread is None


@pytest.mark.parametrize("url", ["file:///x", "ftp://host/secret-id", "host/secret-id",
                                 "http://[secret-id"])
def test_other_addresses_fail_at_start(monkeypatch, url):
    monkeypatch.setenv(heartbeat.URL_ENV, url)
    with pytest.raises(ValueError, match=heartbeat.URL_ENV) as error:
        check_implemented(Config())
    assert url not in str(error.value) and "secret-id" not in str(error.value)

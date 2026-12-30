"""Heartbeat: request a monitoring address while the run makes progress.

An uptime service alerts when its address has not been requested for a while, so a run that hangs
or whose machine dies is noticed. The address comes from `TURBO_RL_HEARTBEAT_URL`, not from the
config: it is a secret, and the config is written to the run directory and sent to trackers. The
request is a GET that carries nothing about the run.
"""

from __future__ import annotations

import os
import threading
import time
import urllib.request
import warnings
from urllib.parse import urlsplit

URL_ENV = "TURBO_RL_HEARTBEAT_URL"
MIN_INTERVAL_S = 30.0  # at most one request in this time
TIMEOUT_S = 10.0  # of a request
CLOSE_WAIT_S = 5.0  # how long `close` waits for a request on its way


def url_from_env() -> str | None:
    """The address in `TURBO_RL_HEARTBEAT_URL`, or None if unset or empty. Raises on an address
    that is not http:// or https://, without repeating it."""
    url = os.environ.get(URL_ENV, "").strip()
    if not url:
        return None
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.netloc)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{URL_ENV} must be an http:// or https:// address")
    return url


class Heartbeat:
    """Requests `url` on `beat`, in the background. Without a URL it does nothing."""

    def __init__(self, url: str | None):
        self.url = url
        self._thread: threading.Thread | None = None
        self._last = float("-inf")
        self._warned = False

    def beat(self) -> None:
        """Start one request. Never blocks and never raises. Does nothing while a request is
        still running or if the last one started less than `MIN_INTERVAL_S` ago."""
        if not self.url or (self._thread and self._thread.is_alive()):
            return
        now = time.monotonic()
        if now - self._last < MIN_INTERVAL_S:
            return
        self._last = now
        try:
            self._thread = threading.Thread(target=self._get, name="heartbeat", daemon=True)
            self._thread.start()
        except RuntimeError as e:  # no more threads can be started
            self._thread = None
            self._warn(type(e).__name__)

    def close(self) -> None:
        """Wait up to `CLOSE_WAIT_S` for a running request, so that process exit does not cut it."""
        if self._thread:
            self._thread.join(CLOSE_WAIT_S)

    def _get(self) -> None:
        failed = None
        try:
            request = urllib.request.Request(self.url, headers={"User-Agent": "turbo-rl"})
            with urllib.request.urlopen(request, timeout=TIMEOUT_S):
                pass
        except Exception as e:  # its message can hold the address: only the type is reported
            failed = type(e).__name__
        if failed:  # outside the except block: no traceback can chain to the error
            self._warn(failed)

    def _warn(self, error: str) -> None:
        if not self._warned:
            self._warned = True
            warnings.warn(f"heartbeat request failed ({error}); later failures are not reported")

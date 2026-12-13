"""What a backend reports when a model cannot answer right now, and the shared
record of which models are resting or out for the run.

Backends make one attempt per call and raise ModelUnavailable for rate limits,
overload, quota exhaustion and unknown models. agent/llm.py then moves to the
next model in the tier's route list instead of waiting on the one that failed.
"""
from __future__ import annotations

import random
import re
import sys
import threading
import time


class ModelUnavailable(RuntimeError):
    """kind:
    rate_limit - per-minute style limit (429); retry after `retry_after` seconds
    overloaded - provider busy or a server error (503/500/529, timeouts); retry soon
    quota      - daily or plan quota used up; the model is out for the rest of the run
    not_found  - the key cannot use this model (404/403 for the model); out for the run
    """

    def __init__(self, kind: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s")
_IN_RE = re.compile(r"retry in (\d+(?:\.\d+)?)\s*s", re.I)


def parse_retry_delay(text: str) -> float | None:
    m = _DELAY_RE.search(text) or _IN_RE.search(text)
    return float(m.group(1)) if m else None


def is_daily_quota(text: str) -> bool:
    """Gemini names the violated quota, e.g. GenerateRequestsPerDayPerProjectPerModel-FreeTier.
    'limit: 0' means the model is not available on this key's tier at all."""
    return "PerDay" in text or "per day" in text.lower() or bool(re.search(r"limit:\s*0\b", text))


def _say(msg: str):
    sys.stderr.write(msg + "\n")  # one write, so lines from parallel requests do not interleave
    sys.stderr.flush()


class Health:
    """Thread-safe state per (provider, model): resting until a time, or out for the run."""

    REST_BASE = {"rate_limit": 10.0, "overloaded": 5.0}
    REST_MAX = 120.0

    def __init__(self, notify=_say, clock=time.monotonic):
        self._lock = threading.Lock()
        self._rest_until: dict[tuple, float] = {}
        self._failures: dict[tuple, int] = {}
        self._out: dict[tuple, str] = {}
        self._notified: dict[str, float] = {}
        self.notify = notify
        self.clock = clock

    def usable(self, route) -> bool:
        with self._lock:
            return route not in self._out and self._rest_until.get(route, 0) <= self.clock()

    def out(self, route) -> str | None:
        with self._lock:
            return self._out.get(route)

    def rest_remaining(self, route) -> float:
        with self._lock:
            return max(0.0, self._rest_until.get(route, 0) - self.clock())

    def ok(self, route):
        with self._lock:
            self._failures.pop(route, None)

    def fail(self, route, err: ModelUnavailable) -> str:
        """Record a failure; returns a one-line description of what happens to the model."""
        name = f"{route[0]}/{route[1]}"
        with self._lock:
            if err.kind in ("quota", "not_found"):
                why = "quota used up" if err.kind == "quota" else "not available to this key"
                self._out[route] = why
                msg = f"{name}: {why}; not used for the rest of this run"
            else:
                n = self._failures.get(route, 0) + 1
                self._failures[route] = n
                base = self.REST_BASE.get(err.kind, 5.0)
                wait = err.retry_after if err.retry_after else base * 2 ** (n - 1)
                wait = min(self.REST_MAX, wait) * random.uniform(1.0, 1.15)
                until = self.clock() + wait
                self._rest_until[route] = max(self._rest_until.get(route, 0), until)
                label = "rate limited (429)" if err.kind == "rate_limit" else "unavailable (overloaded or server error)"
                msg = f"{name}: {label}; resting {wait:.0f}s"
        self.note(f"fail:{name}:{err.kind}", msg)
        return msg

    def note(self, key: str, msg: str, every: float = 30.0):
        """Print a notice at most once per `every` seconds for the same key."""
        now = self.clock()
        with self._lock:
            if now - self._notified.get(key, -1e9) < every:
                return
            self._notified[key] = now
        self.notify(f"[models] {msg}")

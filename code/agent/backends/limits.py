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
    """True when Gemini names a per-day quota (quotaId ...PerDay...), or a limit of 0, which means the
    model is not available on this key's tier at all. Per-minute limits are not matched."""
    return bool(re.search(r"PerDay|per_day|requests per day", text)) or bool(re.search(r"limit:\s*0\b", text))


def _say(msg: str):
    sys.stderr.write(msg + "\n")  # one write, so lines from parallel requests do not interleave
    sys.stderr.flush()


class Health:
    """Thread-safe state per (provider, model).

    - resting: a rate limit (429) or overload (503/529/timeout) puts the model to rest for the delay
      the provider asks for, else an exponential backoff (5s, 10s, 20s ... at most 2 min, with jitter).
    - quota: the first "quota used up" answer rests the model for 15 minutes; a second one drops it
      for the run (so one misread per-minute limit cannot remove a model).
    - out: not available to this key (404/403) or quota confirmed; not used again in this run.
    - pacing: at most `rpm` requests per minute per model. After a 429 the model's pace halves;
      successes bring it back. rpm 0 turns pacing off.
    """

    REST_BASE = {"rate_limit": 10.0, "overloaded": 5.0}
    REST_MAX = 120.0
    QUOTA_REST = 900.0

    def __init__(self, notify=_say, clock=time.monotonic, rpm=None, stop: threading.Event | None = None):
        self._lock = threading.Lock()
        self._rest_until: dict[tuple, float] = {}
        self._failures: dict[tuple, int] = {}
        self._quota_hits: dict[tuple, int] = {}
        self._out: dict[tuple, str] = {}
        self._notified: dict[str, float] = {}
        self._next_slot: dict[tuple, float] = {}
        self._interval: dict[tuple, float] = {}
        self.rpm = rpm or (lambda route: 0)
        self.notify = notify
        self.clock = clock
        self.stop = stop or threading.Event()

    # ---------------- state ----------------
    def usable(self, route) -> bool:
        with self._lock:
            return route not in self._out and self._rest_until.get(route, 0) <= self.clock()

    def out(self, route) -> str | None:
        with self._lock:
            return self._out.get(route)

    def quota_reported(self, route) -> bool:
        with self._lock:
            return route in self._out or self._quota_hits.get(route, 0) > 0

    def rest_remaining(self, route) -> float:
        with self._lock:
            return max(0.0, self._rest_until.get(route, 0) - self.clock())

    def ok(self, route):
        with self._lock:
            self._failures.pop(route, None)
            self._quota_hits.pop(route, None)
            base = self._base_interval(route)
            if base and route in self._interval:
                self._interval[route] = max(base, self._interval[route] * 0.85)

    def fail(self, route, err: ModelUnavailable) -> str:
        """Record a failure; returns a one-line description of what happens to the model."""
        name = f"{route[0]}/{route[1]}"
        with self._lock:
            if err.kind == "not_found":
                self._out[route] = "not available to this key"
                msg = f"{name}: not available to this key; not used for the rest of this run"
            elif err.kind == "quota":
                n = self._quota_hits.get(route, 0) + 1
                self._quota_hits[route] = n
                if n >= 2:
                    self._out[route] = "quota used up"
                    msg = f"{name}: quota used up again; not used for the rest of this run"
                else:
                    self._rest_until[route] = self.clock() + self.QUOTA_REST
                    msg = (f"{name}: provider reports its quota used up; resting {self.QUOTA_REST / 60:.0f} min "
                           "(dropped for the run if it happens again)")
            else:
                n = self._failures.get(route, 0) + 1
                self._failures[route] = n
                base = self.REST_BASE.get(err.kind, 5.0)
                wait = err.retry_after if err.retry_after else base * 2 ** (n - 1)
                wait = min(self.REST_MAX, wait) * random.uniform(1.0, 1.15)
                self._rest_until[route] = max(self._rest_until.get(route, 0), self.clock() + wait)
                if err.kind == "rate_limit":
                    b = self._base_interval(route) or 1.0
                    self._interval[route] = min(60.0, max(b, self._interval.get(route, b)) * 2)
                label = "rate limited (429)" if err.kind == "rate_limit" else "unavailable (overloaded or server error)"
                msg = f"{name}: {label}; retry {n} after {wait:.0f}s"
        self.note(f"fail:{name}:{err.kind}", msg)
        return msg

    # ---------------- pacing ----------------
    def _base_interval(self, route) -> float:
        rpm = self.rpm(route)
        return 60.0 / rpm if rpm and rpm > 0 else 0.0

    def pace_wait(self, route) -> float:
        """Seconds until this model may take another request under its pace."""
        with self._lock:
            return max(0.0, self._next_slot.get(route, 0) - self.clock())

    def take_slot(self, route):
        with self._lock:
            interval = self._interval.get(route) or self._base_interval(route)
            if interval:
                self._next_slot[route] = max(self._next_slot.get(route, 0), self.clock()) + interval

    def sleep(self, seconds: float) -> bool:
        """Interruptible sleep; returns False if the run is stopping."""
        if seconds > 0:
            return not self.stop.wait(seconds)
        return not self.stop.is_set()

    def note(self, key: str, msg: str, every: float = 30.0):
        """Print a notice at most once per `every` seconds for the same key."""
        now = self.clock()
        with self._lock:
            if now - self._notified.get(key, -1e9) < every:
                return
            self._notified[key] = now
        self.notify(f"[models] {msg}")

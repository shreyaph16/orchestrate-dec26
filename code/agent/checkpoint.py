"""Per-request checkpoint, so a run that stops (Ctrl+C, a crash, a paused provider) resumes where it
left off instead of starting again.

Each finished request is appended to code/traces/<run>/checkpoint.jsonl as soon as its batch is done,
and flushed to disk. A request counts as done on the next run when it is `final`: every model step was
answered by a model or a saved answer, or the run had no model at all. Requests that had a step
answered by the rules because of a rate limit, quota or pause are `provisional` and are run again.

An entry is only reused if its fingerprint still matches: the request row, the agent's code and the
mode (model or rules-only). Changing the code or adding a key therefore reruns the requests, with
saved model answers still reused from code/cache/.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent


def code_version() -> str:
    """Hash of the agent's source files and model settings."""
    h = hashlib.sha256()
    for p in sorted((CODE_DIR / "agent").rglob("*.py")) + [CODE_DIR / "config.py"]:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def is_provisional(trace: dict) -> bool:
    return bool(trace.get("error")) or any(e.get("retry") for e in trace.get("model_calls", []))


class Checkpoint:
    def __init__(self, path: Path, mode: str, fresh: bool = False):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.version = code_version()
        self.mode = mode
        self._lock = threading.Lock()
        self.entries: dict[str, dict] = {}
        self.discarded = 0
        if fresh and self.path.exists():
            self.path.unlink()
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except json.JSONDecodeError:  # a line cut off by a crash
                        self.discarded += 1
                        continue
                    self.entries[e["case_id"]] = e  # the latest entry for a case wins

    def fingerprint(self, req: dict) -> str:
        key = json.dumps({"req": req, "code": self.version, "mode": self.mode}, sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:20]

    def done(self, req: dict) -> dict | None:
        """The saved result for a request, if it is final and still matches."""
        e = self.entries.get(req["case_id"])
        if e and e.get("final") and e.get("fingerprint") == self.fingerprint(req):
            return e
        return None

    def save(self, req: dict, row: dict, trace: dict):
        e = {"case_id": req["case_id"], "fingerprint": self.fingerprint(req), "final": not is_provisional(trace),
             "row": row, "trace": trace}
        line = json.dumps(e, ensure_ascii=False, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            self.entries[req["case_id"]] = json.loads(line)

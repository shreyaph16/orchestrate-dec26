"""Provider-neutral wrapper for structured-JSON model calls.

Backends: Anthropic (Messages API) and Google Gemini (google-genai). The
provider follows the configured key (see agent/backends/__init__.py). Callers ask for
a tier ("small" or "large"), pass Anthropic-style content blocks
(text / base64 image) and a JSON schema, and get parsed JSON back.

- Content-addressed disk cache: identical requests are never paid for twice,
  which also makes reruns deterministic.
- A usage ledger feeding evaluation/usage_report.md.
- If no key is configured, `available()` is False and callers use their
  deterministic fallbacks; nothing is mocked.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
from collections import defaultdict
from pathlib import Path

import config

from .backends import gemini_key_probe, make_backend, resolve_credentials

_lock = threading.Lock()


class Usage:
    def __init__(self):
        self.by_model = defaultdict(lambda: {"calls": 0, "cached_hits": 0, "input": 0,
                                             "output": 0, "cache_read": 0, "cache_write": 0})
        self.by_purpose = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})

    def record(self, model, purpose, usage=None, cached=False):
        """usage: {"input": int, "output": int, "cache_read": int, "cache_write": int}"""
        with _lock:
            m = self.by_model[model]
            if cached:
                m["cached_hits"] += 1
                return
            m["calls"] += 1
            for k in ("input", "output", "cache_read", "cache_write"):
                m[k] += int(usage.get(k) or 0)
            p = self.by_purpose[purpose]
            p["calls"] += 1
            p["input"] += int(usage.get("input") or 0)
            p["output"] += int(usage.get("output") or 0)

    def cost(self, model):
        m = self.by_model[model]
        pin, pout, pcache = config.PRICING.get(model, (0, 0, 0))
        write_mult = 1.25 if model.startswith("claude") else 1.0
        return (m["input"] * pin + m["output"] * pout + m["cache_read"] * pcache
                + m["cache_write"] * pin * write_mult) / 1e6

    def to_dict(self):
        return {"by_model": {k: {**v, "provider": provider_of(k), "cost_usd": round(self.cost(k), 4)}
                             for k, v in self.by_model.items()},
                "by_purpose": dict(self.by_purpose)}


USAGE = Usage()


def provider_of(model: str) -> str:
    return "Google" if model.startswith("gemini") else "Anthropic"


class LLM:
    def __init__(self, cache_dir: Path = config.CACHE_DIR / "llm"):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.credentials = resolve_credentials(probe=gemini_key_probe)
        self.provider = self.credentials.provider
        self._backend = make_backend(self.credentials)
        self._models: dict[str, str] = {}

    def available(self) -> bool:
        return self._backend is not None

    def describe(self) -> str:
        c = self.credentials
        if not self.available():
            return f"no model backend ({c.reason}); model steps use deterministic fallbacks"
        return (f"backend: {c.provider} | key {c.masked()} from {c.source} ({c.reason}) | "
                f"small model: {self.model_for('small')} | large model: {self.model_for('large')}")

    def model_for(self, tier: str) -> str:
        """Resolve a tier ('small'/'large') or an explicit model id to a model id."""
        if tier not in ("small", "large"):
            return tier
        if tier not in self._models:
            prefs = config.model_preferences(self.provider or "anthropic", tier)
            self._models[tier] = self._backend.pick(prefs) if self._backend else prefs[0]
        return self._models[tier]

    def preflight(self) -> str | None:
        """One tiny uncached call to confirm the key and model work. Returns an error message or None."""
        if not self.available():
            return None
        try:
            text, _ = self._backend.generate(self.model_for("small"), "Reply with JSON.", [{"type": "text", "text": "ok"}],
                                             {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                              "required": ["ok"], "additionalProperties": False}, "low", 64)
            return None if text else "empty response"
        except Exception as e:  # surfaced to the user before any case runs
            return str(e)[:300]

    def _cache_path(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def json(self, *, purpose: str, system: str, user: str | list, schema: dict,
             model: str = "small", effort: str = "low", max_tokens: int = config.MAX_TOKENS):
        """Return parsed JSON matching `schema`, or None when no model is available or it declines."""
        if not self.available():
            return None
        model_id = self.model_for(model)
        content = user if isinstance(user, list) else [{"type": "text", "text": user}]
        payload = {"model": model_id, "system": system, "content": content, "schema": schema, "effort": effort}
        path = self._cache_path(payload)
        if path.exists():
            USAGE.record(model_id, purpose, cached=True)
            return json.loads(path.read_text())["result"]
        text, usage = self._backend.generate(model_id, system, content, schema, effort, max_tokens)
        USAGE.record(model_id, purpose, usage)
        if text is None:
            return None
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            return None
        path.write_text(json.dumps({"purpose": purpose, "model": model_id, "result": result}))
        return result


def image_block(path: Path) -> dict:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

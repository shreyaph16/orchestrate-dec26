"""Provider-neutral wrapper for structured-JSON model calls.

Backends: Anthropic (Messages API) and Google Gemini (google-genai). The
provider follows the configured key (see agent/backends/__init__.py). Callers ask for
a tier ("small" or "large"), pass Anthropic-style content blocks
(text / base64 image) and a JSON schema, and get parsed JSON back.

- Content-addressed disk cache: identical requests are never paid for twice,
  which also makes reruns deterministic.
- A usage ledger feeding evaluation/usage_report.md.
- Model routes per tier across the main and the optional backup key, with
  rate-limit and overload failover (see LLM below).
- If no key is configured, `available()` is False and callers use their
  deterministic fallbacks; nothing is mocked.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

import config

from .backends import gemini_key_probe, make_backend, resolve_backup, resolve_credentials
from .backends.limits import Health, ModelUnavailable

_lock = threading.Lock()


class Usage:
    def __init__(self):
        self.by_model = defaultdict(lambda: {"calls": 0, "cached_hits": 0, "input": 0,
                                             "output": 0, "cache_read": 0, "cache_write": 0})
        self.by_purpose = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})
        self.unavailable = defaultdict(lambda: defaultdict(int))  # model -> kind -> count
        self.fallbacks = defaultdict(int)  # purpose -> steps answered by the deterministic rules
        self.fallback_reasons = defaultdict(int)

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

    def record_unavailable(self, model, kind):
        with _lock:
            self.unavailable[model][kind] += 1

    def record_fallback(self, purpose, reason):
        with _lock:
            self.fallbacks[purpose] += 1
            self.fallback_reasons[reason] += 1

    def cost(self, model):
        m = self.by_model[model]
        pin, pout, pcache = config.PRICING.get(model, (0, 0, 0))
        write_mult = 1.25 if model.startswith("claude") else 1.0
        return (m["input"] * pin + m["output"] * pout + m["cache_read"] * pcache
                + m["cache_write"] * pin * write_mult) / 1e6

    def to_dict(self):
        return {"by_model": {k: {**v, "provider": provider_of(k), "cost_usd": round(self.cost(k), 4)}
                             for k, v in self.by_model.items()},
                "by_purpose": dict(self.by_purpose),
                "unavailable": {m: dict(k) for m, k in self.unavailable.items()},
                "fallbacks": dict(self.fallbacks),
                "fallback_reasons": dict(self.fallback_reasons)}


USAGE = Usage()


def provider_of(model: str) -> str:
    return "Google" if model.startswith("gemini") else "Anthropic"


_PING_SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"],
                "additionalProperties": False}


class LLM:
    """Routes each call through the tier's model list (main key first, then the backup key).

    A model that is rate limited or overloaded rests for the time the provider asks
    (or a growing backoff) and the next model answers instead; a model out of quota
    is dropped for the run. Only when every model of the tier is resting does the
    call wait, for at most config.MAX_WAIT_PER_CALL_S; after that, or when every
    model is out, the call returns None and the caller uses its deterministic rules.
    """

    def __init__(self, cache_dir: Path | None = None, health: Health | None = None):
        self.cache_dir = cache_dir or config.CACHE_DIR / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.credentials = resolve_credentials(probe=gemini_key_probe)
        self.provider = self.credentials.provider
        self.backup, self.backup_note = resolve_backup(self.credentials, probe=gemini_key_probe)
        self._backends = {}
        main = make_backend(self.credentials)
        if main is not None:
            self._backends[self.provider] = main
            if self.backup:
                self._backends[self.backup.provider] = make_backend(self.backup)
        self.health = health or Health()
        self._routes: dict[str, list[tuple[str, str]]] = {}
        self._local = threading.local()

    def available(self) -> bool:
        return bool(self._backends)

    # ---------------- routes ----------------
    def routes(self, tier: str) -> list[tuple[str, str]]:
        """Ordered (provider, model) list for a tier, or a single explicit model id."""
        if tier not in ("small", "large"):
            return [(self.provider, tier)]
        if tier not in self._routes:
            out = []
            for prov, backend in self._backends.items():
                prefs = (config.model_preferences(prov, tier) if prov == self.provider
                         else list(config.MODELS[prov][tier]))
                out += [(prov, m) for m in backend.candidates(prefs) if (prov, m) not in out]
            self._routes[tier] = out
        return self._routes[tier]

    def model_for(self, tier: str) -> str:
        """The model currently first in line for a tier."""
        if not self.available():
            return config.model_preferences(self.provider or "anthropic", tier)[0] if tier in ("small", "large") else tier
        routes = self.routes(tier)
        live = [r for r in routes if not self.health.out(r)] or routes
        return live[0][1]

    def describe(self) -> str:
        c = self.credentials
        if not self.available():
            return f"no model backend ({c.reason}); model steps use deterministic fallbacks"
        fmt = lambda t: " → ".join(m for _, m in self.routes(t))
        lines = [f"backend: {c.provider} | key {c.masked()} from {c.source} ({c.reason})"]
        if self.backup:
            b = self.backup
            lines.append(f"backup: {b.provider} | key {b.masked()} from {b.source} ({b.reason})")
        if self.backup_note:
            lines.append(self.backup_note)
        lines.append(f"small models: {fmt('small')}")
        lines.append(f"large models: {fmt('large')}")
        return "\n".join(lines)

    # ---------------- startup check ----------------
    def preflight(self) -> str | None:
        """One tiny uncached call per key. Returns an error message when the main key does not
        work or no model can answer at all; a backup key that does not work is dropped with a notice.
        A rate limit or overload still proves the key works; the model just rests."""
        if not self.available():
            return None
        for prov in list(self._backends):
            backend = self._backends[prov]
            reached, last = False, None
            for route in [r for r in self.routes("small") if r[0] == prov]:
                try:
                    backend.generate(route[1], "Reply with JSON.", [{"type": "text", "text": "ok"}],
                                     _PING_SCHEMA, "low", 256)
                    reached = True
                    break
                except ModelUnavailable as e:
                    self.health.fail(route, e)
                    last = e
                    if e.kind in ("rate_limit", "overloaded", "quota"):
                        reached = True  # the provider accepted the key
                    if e.kind in ("rate_limit", "overloaded"):
                        break
                except Exception as e:
                    last = e
                    break
            if reached:
                continue
            msg = str(last)[:300] if last else "no model available for this key"
            if prov == self.provider:
                return msg
            self.health.notify(f"[models] backup {prov} key dropped: {msg}")
            del self._backends[prov]
            self.backup = None
            self._routes.clear()
        for tier in ("small", "large"):
            if all(self.health.out(r) for r in self.routes(tier)):
                why = "; ".join(f"{m}: {self.health.out((p, m))}" for p, m in self.routes(tier))
                return (f"no {tier} model can answer ({why}). Wait for the quota to reset, add a "
                        f"backup_api_key for the other provider, or pin a model with CAMPAIGN_AGENT_MODEL_{tier.upper()}.")
        return None

    # ---------------- per-case record ----------------
    def begin_case(self):
        self._local.events = []

    def case_events(self) -> list[dict]:
        return list(getattr(self._local, "events", []))

    def _event(self, purpose, source, model=None, reason=None):
        ev = getattr(self._local, "events", None)
        if ev is not None:
            ev.append({k: v for k, v in (("purpose", purpose), ("source", source), ("model", model),
                                         ("reason", reason)) if v is not None})

    def _fallback(self, purpose, reason):
        USAGE.record_fallback(purpose, reason)
        self._event(purpose, "rules", reason=reason)
        return None

    # ---------------- calls ----------------
    def _cache_path(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def json(self, *, purpose: str, system: str, user: str | list, schema: dict,
             model: str = "small", effort: str = "low", max_tokens: int = config.MAX_TOKENS):
        """Return parsed JSON matching `schema`, or None when no model can answer (the caller then
        uses its deterministic rules)."""
        if not self.available():
            return None
        routes = self.routes(model)
        content = user if isinstance(user, list) else [{"type": "text", "text": user}]
        payload = lambda m: {"model": m, "system": system, "content": content, "schema": schema, "effort": effort}
        for _, m in routes:  # any model's saved answer is reused, so reruns are free and stable
            path = self._cache_path(payload(m))
            if path.exists():
                USAGE.record(m, purpose, cached=True)
                self._event(purpose, "cache", m)
                return json.loads(path.read_text())["result"]

        clock = self.health.clock
        deadline = clock() + config.MAX_WAIT_PER_CALL_S
        failures = 0
        while True:
            route = next((r for r in routes if self.health.usable(r)), None)
            if route is None:
                live = [r for r in routes if not self.health.out(r)]
                if not live:
                    return self._fallback(purpose, "every model for this step is out of quota or unavailable")
                wait = min(self.health.rest_remaining(r) for r in live)
                if clock() + wait > deadline:
                    return self._fallback(purpose, "every model for this step stayed rate limited or overloaded")
                self.health.note(f"wait:{model}", f"every {model} model is resting; waiting {wait:.0f}s")
                time.sleep(wait + 0.05)
                continue
            prov, m = route
            try:
                text, usage = self._backends[prov].generate(m, system, content, schema, effort, max_tokens)
            except ModelUnavailable as e:
                self.health.fail(route, e)
                USAGE.record_unavailable(m, e.kind)
                failures += 1
                if failures >= 25:
                    return self._fallback(purpose, "too many failed attempts")
                continue
            except Exception as e:  # bad request or unexpected error: this step only uses its rules
                return self._fallback(purpose, f"{type(e).__name__}: {str(e)[:160]}")
            self.health.ok(route)
            USAGE.record(m, purpose, usage)
            if text is None:
                return self._fallback(purpose, f"{m} declined or returned no text")
            try:
                result = json.loads(text)
            except json.JSONDecodeError:
                return self._fallback(purpose, f"{m} returned invalid JSON")
            self._cache_path(payload(m)).write_text(json.dumps({"purpose": purpose, "model": m, "result": result}))
            self._event(purpose, "model", m)
            return result


def image_block(path: Path) -> dict:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

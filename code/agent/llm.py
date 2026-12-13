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
from collections import defaultdict
from pathlib import Path

import config

from .backends import Credentials, gemini_key_probe, make_backend, resolve_backup, resolve_credentials
from .backends.limits import Health, ModelUnavailable
from .jsoncheck import check, parse_json_text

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

BATCH_NOTE = (
    "\n\nThis request combines several independent inputs. You receive JSON with `items`, each with an "
    "`id` and an `input`. Answer each input on its own, exactly as if it had been sent alone, and return one "
    "entry in `results` per item, with the same `id` and the answer in `result`."
)


class Paused(RuntimeError):
    pass


class LLM:
    """Routes each call through the tier's model list (main key first, then the backup key).

    - Pacing: each model gets at most config.RPM_PER_MODEL requests per minute (halved after a 429).
    - A model that is rate limited or overloaded rests (provider's delay, else exponential backoff)
      while the next model answers; quota and unknown-model answers drop it (see limits.Health).
    - Every answer is parsed and checked against its schema before it is used or cached; an invalid
      answer is retried on the next model.
    - If no model can answer within config.MAX_WAIT_PER_CALL_S, or every model of a tier is out, the
      run pauses: this and later calls return None at once (callers use their deterministic rules)
      and main.py keeps finished requests in the checkpoint for the next run.
    """

    def __init__(self, cache_dir: Path | None = None, health: Health | None = None, enabled: bool = True):
        self.cache_dir = cache_dir or config.CACHE_DIR / "llm"
        self.item_dir = self.cache_dir.parent / "items"
        for d in (self.cache_dir, self.item_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.credentials = (resolve_credentials(probe=gemini_key_probe) if enabled
                            else Credentials(None, "", "", "model calls disabled"))
        self.provider = self.credentials.provider
        self.backup, self.backup_note = (resolve_backup(self.credentials, probe=gemini_key_probe)
                                         if enabled else (None, None))
        self._backends = {}
        main = make_backend(self.credentials)
        if main is not None:
            self._backends[self.provider] = main
            if self.backup:
                self._backends[self.backup.provider] = make_backend(self.backup)
        self.health = health or Health(rpm=lambda route: config.RPM_PER_MODEL.get(route[0], 0))
        self._routes: dict[str, list[tuple[str, str]]] = {}
        self._local = threading.local()
        self.paused: str | None = None

    @classmethod
    def disabled(cls) -> "LLM":
        """An instance that never calls a model (deterministic rules only)."""
        return cls(enabled=False)

    def available(self) -> bool:
        return bool(self._backends)

    def pause(self, reason: str):
        """Stop calling models for the rest of this run; waiting calls return at once."""
        if not self.paused:
            self.paused = reason
            self.health.notify(f"[models] pausing model calls: {reason}")
        self.health.stop.set()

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
        pace = ", ".join(f"{p} {r:g}/min per model" for p, r in config.RPM_PER_MODEL.items() if p in self._backends and r)
        lines.append(f"pacing: {pace or 'off'} | waits at most {config.MAX_WAIT_PER_CALL_S:g}s per call before pausing")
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
            if all(self.health.out(r) or self.health.quota_reported(r) for r in self.routes(tier)):
                why = "; ".join(f"{m}: {self.health.out((p, m)) or 'quota used up'}" for p, m in self.routes(tier))
                return (f"no {tier} model can answer ({why}). Wait for the quota to reset, add a "
                        f"backup_api_key for the other provider, or pin a model with CAMPAIGN_AGENT_MODEL_{tier.upper()}.")
        return None

    # ---------------- per-case record ----------------
    def begin_case(self):
        self._local.events = []

    def case_events(self) -> list[dict]:
        return list(getattr(self._local, "events", []))

    def _event(self, purpose, source, model=None, reason=None, retry=None):
        ev = getattr(self._local, "events", None)
        if ev is not None:
            ev.append({k: v for k, v in (("purpose", purpose), ("source", source), ("model", model),
                                         ("reason", reason), ("retry", retry)) if v is not None})

    def _fallback(self, purpose, reason, retry=False):
        """No model answer for this step: the caller uses its rules. retry=True marks answers that a
        later run should redo (rate limits, quota, pause), so the case stays provisional."""
        USAGE.record_fallback(purpose, reason)
        self._event(purpose, "rules", reason=reason, retry=retry or None)
        return None

    # ---------------- single calls ----------------
    def _cache_path(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def _pick_route(self, routes, skip):
        """The model to call now, honouring rests and pacing. Returns (route, None), (None, wait_seconds)
        or (None, None) when no model is left."""
        live = [r for r in routes if r not in skip and not self.health.out(r)]
        if not live:
            return None, None
        ready = [r for r in live if self.health.usable(r)]
        if ready:
            waits = [(self.health.pace_wait(r), i, r) for i, r in enumerate(ready)]
            first = waits[0]
            if first[0] <= config.PACE_PATIENCE_S:
                return first[2], first[0]
            best = min(waits)
            return best[2], best[0]
        return None, min(self.health.rest_remaining(r) for r in live)

    def json(self, *, purpose: str, system: str, user: str | list, schema: dict,
             model: str = "small", effort: str = "low", max_tokens: int = config.MAX_TOKENS, accept=None):
        """Return JSON matching `schema` (checked and normalized), or None when no model can answer
        (the caller then uses its deterministic rules). `accept(result) -> errors` replaces the schema
        check (used for combined calls, whose items are checked one by one)."""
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
                self._local.last_model = m
                return json.loads(path.read_text(encoding="utf-8"))["result"]
        if self.paused:
            return self._fallback(purpose, f"run paused: {self.paused}", retry=True)

        clock = self.health.clock
        deadline = clock() + config.MAX_WAIT_PER_CALL_S
        skip, failures = set(), 0
        while True:
            if self.paused:
                return self._fallback(purpose, f"run paused: {self.paused}", retry=True)
            route, wait = self._pick_route(routes, skip)
            if route is None:
                if wait is None:
                    if skip:
                        return self._fallback(purpose, "no model returned a valid answer")
                    tier_out = all(self.health.out(r) for r in routes)
                    reason = "every model for this step is out of quota or unavailable"
                    if tier_out:
                        self.pause(reason)
                    return self._fallback(purpose, reason, retry=True)
                if clock() + wait > deadline:
                    self.pause(f"every {model} model stayed rate limited or overloaded for "
                               f"{config.MAX_WAIT_PER_CALL_S:g}s")
                    return self._fallback(purpose, f"run paused: {self.paused}", retry=True)
                self.health.note(f"wait:{model}", f"every {model} model is resting; waiting {wait:.0f}s")
                self.health.sleep(wait + 0.05)
                continue
            if wait:
                if not self.health.sleep(wait):
                    continue  # stopping: loop sees self.paused
            self.health.take_slot(route)
            prov, m = route
            try:
                text, usage = self._backends[prov].generate(m, system, content, schema, effort, max_tokens)
            except ModelUnavailable as e:
                self.health.fail(route, e)
                USAGE.record_unavailable(m, e.kind)
                failures += 1
                if failures >= 25:
                    return self._fallback(purpose, "too many failed attempts", retry=True)
                continue
            except Exception as e:  # bad request or unexpected error: this step only uses its rules
                return self._fallback(purpose, f"{type(e).__name__}: {str(e)[:160]}")
            self.health.ok(route)
            USAGE.record(m, purpose, usage)
            if text is None:
                skip.add(route)
                USAGE.record_unavailable(m, "no_answer")
                continue
            try:
                raw = parse_json_text(text)
            except (ValueError, json.JSONDecodeError):
                skip.add(route)
                USAGE.record_unavailable(m, "invalid_json")
                self.health.note(f"invalid:{m}", f"{prov}/{m}: reply was not valid JSON; trying the next model")
                continue
            if accept is not None:
                result, errors = raw, accept(raw)
            else:
                result, errors = check(raw, schema)
            if errors:
                skip.add(route)
                USAGE.record_unavailable(m, "invalid_output")
                self.health.note(f"invalid:{m}", f"{prov}/{m}: answer did not match the schema "
                                 f"({'; '.join(errors[:2])}); trying the next model")
                continue
            self._cache_path(payload(m)).write_text(json.dumps({"purpose": purpose, "model": m, "result": result}),
                                                   encoding="utf-8")
            self._event(purpose, "model", m)
            self._local.last_model = m
            return result

    # ---------------- combined calls ----------------
    def _item_path(self, purpose, system, item_schema, item) -> Path:
        key = json.dumps({"purpose": purpose, "system": system, "schema": item_schema, "input": item},
                         sort_keys=True, default=str)
        return self.item_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def cached_item(self, purpose, system, item_schema, item):
        p = self._item_path(purpose, system, item_schema, item)
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["result"], d.get("model")
        return None, None

    def json_batch(self, *, purpose: str, system: str, items: dict, item_schema: dict, model: str = "small",
                   effort: str = "low", batch_size: int = 10, max_tokens_per_item: int = 1500,
                   workers: int = 1, meta: dict | None = None) -> dict:
        """Answer several independent inputs with as few calls as possible.

        items: {id: input (str or JSON-able)}. Each input's answer is checked against item_schema and
        cached on its own (keyed by purpose, prompt, schema and input, not by model or batch), so any
        later call with the same input, alone or in another batch, is free. Items a combined answer
        misses or gets wrong are asked again one by one. Returns {id: result} for the items answered;
        the rest are left to the caller's rules. `meta`, if given, receives {id: {"source", "model"}}.
        """
        results, todo = {}, {}
        for i, item in items.items():
            r, m = self.cached_item(purpose, system, item_schema, item)
            if r is not None:
                results[i] = r
                self._event(purpose, "cache", m)
                if m:
                    USAGE.record(m, purpose, cached=True)
                if meta is not None:
                    meta[i] = {"source": "cache", "model": m}
            else:
                todo[i] = item
        if not todo or not self.available():
            return results
        self._local.last_model = None
        ids = list(todo)
        chunks = [ids[k:k + max(1, batch_size)] for k in range(0, len(ids), max(1, batch_size))]
        if workers > 1 and len(chunks) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(lambda c: self._run_chunk(purpose, system, todo, c, item_schema, model,
                                                                effort, max_tokens_per_item), chunks))
        else:
            parts = [self._run_chunk(purpose, system, todo, c, item_schema, model, effort, max_tokens_per_item)
                     for c in chunks]
        for part in parts:
            for i, (r, m) in part.items():
                results[i] = r
                if meta is not None:
                    meta[i] = {"source": "model", "model": m}
        return results

    def _run_chunk(self, purpose, system, todo, chunk, item_schema, model, effort, per_item):
        got = {}
        self._local.last_model = None
        if len(chunk) == 1:
            i = chunk[0]
            item = todo[i]
            text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)
            r = self.json(purpose=purpose, system=system, user=text, schema=item_schema, model=model, effort=effort,
                          max_tokens=min(config.MAX_TOKENS, max(per_item * 2, 4000)))
            if r is not None:
                m = self._last_model()
                self._save_item(purpose, system, item_schema, item, r, m)
                got[i] = (r, m)
            return got
        batch_schema = {"type": "object", "properties": {"results": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "result": item_schema},
            "required": ["id", "result"], "additionalProperties": False}}},
            "required": ["results"], "additionalProperties": False}
        user = json.dumps({"items": [{"id": str(i), "input": todo[i]} for i in chunk]}, ensure_ascii=False, default=str)
        accept = lambda r: [] if isinstance(r, dict) and isinstance(r.get("results"), list) else ["no results list"]
        out = self.json(purpose=f"{purpose}_batch", system=system + BATCH_NOTE, user=user, schema=batch_schema,
                        model=model, effort=effort, accept=accept,
                        max_tokens=min(config.MAX_BATCH_TOKENS, 4000 + per_item * len(chunk)))
        m = self._last_model()
        by_id = {str(i): i for i in chunk}
        for entry in (out or {}).get("results", []):
            if not isinstance(entry, dict) or str(entry.get("id")) not in by_id:
                continue
            i = by_id[str(entry["id"])]
            r, errors = check(entry.get("result"), item_schema)
            if errors or i in got:
                continue
            self._save_item(purpose, system, item_schema, todo[i], r, m)
            got[i] = (r, m)
        missing = [i for i in chunk if i not in got]
        if missing and out is not None and not self.paused:
            for i in missing:  # the combined answer skipped or garbled these: ask them alone
                got.update(self._run_chunk(purpose, system, todo, [i], item_schema, model, effort, per_item))
        return got

    def _save_item(self, purpose, system, item_schema, item, result, model):
        self._item_path(purpose, system, item_schema, item).write_text(
            json.dumps({"purpose": purpose, "model": model, "result": result}, ensure_ascii=False, default=str),
            encoding="utf-8")

    def _last_model(self):
        return getattr(self._local, "last_model", None)


def image_block(path: Path) -> dict:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

"""Provider-neutral wrapper for structured-JSON model calls.

Backends: Anthropic (Messages API) and Google Gemini (google-genai). The
provider follows the configured key (see config.get_provider). Callers ask for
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
import copy
import hashlib
import json
import threading
import time
from collections import defaultdict
from pathlib import Path

import config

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
        key = config.get_api_key()
        self.provider = config.get_provider(key)
        self._backend = None
        if self.provider == "anthropic":
            self._backend = _AnthropicBackend(key)
        elif self.provider == "gemini":
            self._backend = _GeminiBackend(key)
        self._models: dict[str, str] = {}

    def available(self) -> bool:
        return self._backend is not None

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


# ---------------------------------------------------------------- Anthropic
class _AnthropicBackend:
    def __init__(self, key: str):
        import anthropic
        self.client = anthropic.Anthropic(api_key=key, max_retries=4)

    def pick(self, prefs):
        return prefs[0]

    def generate(self, model, system, content, schema, effort, max_tokens):
        import anthropic
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}],
                output_config={"format": {"type": "json_schema", "schema": schema}, "effort": effort},
            )
        except (anthropic.BadRequestError, anthropic.AuthenticationError,
                anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            raise RuntimeError(f"Anthropic request failed: {e}") from e
        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        if resp.stop_reason == "refusal":
            return None, usage
        text = next((b.text for b in resp.content if b.type == "text"), None)
        return text, usage


# ---------------------------------------------------------------- Gemini
class _GeminiBackend:
    # Effort maps to Gemini's thinking level; dropped if a model rejects it.
    THINKING = {"low": "low", "medium": "high", "high": "high"}

    def __init__(self, key: str):
        from google import genai
        self.client = genai.Client(api_key=key)
        self._available = None
        self._no_thinking: set[str] = set()

    def pick(self, prefs):
        """First preferred model this key can see; falls back to the first preference."""
        if self._available is None:
            try:
                self._available = {m.name.split("/")[-1] for m in self.client.models.list()}
            except Exception:
                self._available = set()
        for m in prefs:
            if m in self._available:
                return m
        if self._available:
            flash = sorted(m for m in self._available if "flash" in m and "lite" not in m and "image" not in m
                           and "tts" not in m and "live" not in m and "audio" not in m)
            if flash:
                return flash[-1]
        return prefs[0]

    def generate(self, model, system, content, schema, effort, max_tokens):
        from google.genai import errors, types
        parts = []
        for b in content:
            if b["type"] == "text":
                parts.append(types.Part.from_text(text=b["text"]))
            elif b["type"] == "image":
                parts.append(types.Part.from_bytes(data=base64.standard_b64decode(b["source"]["data"]),
                                                   mime_type=b["source"]["media_type"]))
        cfg = dict(system_instruction=system, response_mime_type="application/json",
                   response_schema=to_gemini_schema(schema), max_output_tokens=max_tokens)
        use_thinking = model not in self._no_thinking
        last = None
        for attempt in range(5):
            try:
                kw = dict(cfg)
                if use_thinking:
                    kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.THINKING.get(effort, "low"))
                resp = self.client.models.generate_content(
                    model=model, contents=[types.Content(role="user", parts=parts)],
                    config=types.GenerateContentConfig(**kw))
                break
            except errors.ClientError as e:
                last = e
                code = getattr(e, "code", None)
                if code == 400 and use_thinking and "think" in str(e).lower():  # model rejects thinking_level
                    use_thinking = False
                    self._no_thinking.add(model)
                    continue
                if code == 429:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise RuntimeError(f"Gemini request failed: {e}") from e
            except errors.ServerError as e:
                last = e
                time.sleep(2 ** attempt * 2)
        else:
            raise RuntimeError(f"Gemini request failed after retries: {last}")
        um = resp.usage_metadata
        usage = {"input": (um.prompt_token_count or 0) if um else 0,
                 # thinking tokens are billed as output
                 "output": ((um.candidates_token_count or 0) + (um.thoughts_token_count or 0)) if um else 0,
                 "cache_read": (um.cached_content_token_count or 0) if um else 0}
        if usage["cache_read"]:
            usage["input"] -= usage["cache_read"]  # prompt count includes cached tokens
        try:
            text = resp.text
        except ValueError:
            text = None
        return text, usage


def to_gemini_schema(schema: dict) -> dict:
    """Convert our JSON Schema subset to Gemini's OpenAPI-style response schema:
    nullable unions become `nullable: true`, null enum members and
    additionalProperties are removed, and property order is kept."""
    s = copy.deepcopy(schema)

    def walk(node):
        if not isinstance(node, dict):
            return node
        out = {}
        t = node.get("type")
        if isinstance(t, list):
            non_null = [x for x in t if x != "null"]
            out["type"] = non_null[0] if non_null else "string"
            if "null" in t:
                out["nullable"] = True
        elif t is not None:
            out["type"] = t
        if "enum" in node:
            vals = [v for v in node["enum"] if v is not None]
            if None in node["enum"]:
                out["nullable"] = True
            out["enum"] = vals
        if "properties" in node:
            out["properties"] = {k: walk(v) for k, v in node["properties"].items()}
            out["property_ordering"] = list(node["properties"])
        if "items" in node:
            out["items"] = walk(node["items"])
        if "required" in node:
            out["required"] = list(node["required"])
        if "description" in node:
            out["description"] = node["description"]
        return out

    return walk(s)


def image_block(path: Path) -> dict:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

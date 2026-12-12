"""Thin wrapper over the Anthropic Messages API.

- Structured JSON output via `output_config.format` (json_schema).
- Content-addressed disk cache: identical requests are never paid for twice,
  which also makes reruns deterministic.
- A usage ledger feeding evaluation/usage_report.md.
- If no API key is configured, `available()` is False and callers use their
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

_lock = threading.Lock()


class Usage:
    def __init__(self):
        self.by_model = defaultdict(lambda: {"calls": 0, "cached_hits": 0, "input": 0,
                                             "output": 0, "cache_read": 0, "cache_write": 0})
        self.by_purpose = defaultdict(lambda: {"calls": 0, "input": 0, "output": 0})

    def record(self, model, purpose, usage=None, cached=False):
        with _lock:
            m = self.by_model[model]
            if cached:
                m["cached_hits"] += 1
                return
            m["calls"] += 1
            m["input"] += usage.get("input_tokens", 0)
            m["output"] += usage.get("output_tokens", 0)
            m["cache_read"] += usage.get("cache_read_input_tokens", 0) or 0
            m["cache_write"] += usage.get("cache_creation_input_tokens", 0) or 0
            p = self.by_purpose[purpose]
            p["calls"] += 1
            p["input"] += usage.get("input_tokens", 0)
            p["output"] += usage.get("output_tokens", 0)

    def cost(self, model):
        m = self.by_model[model]
        pin, pout, pcache = config.PRICING.get(model, (0, 0, 0))
        # cache writes billed at 1.25x input
        return (m["input"] * pin + m["output"] * pout + m["cache_read"] * pcache
                + m["cache_write"] * pin * 1.25) / 1e6

    def to_dict(self):
        return {"by_model": {k: {**v, "cost_usd": round(self.cost(k), 4)} for k, v in self.by_model.items()},
                "by_purpose": dict(self.by_purpose)}


USAGE = Usage()


class LLM:
    def __init__(self, cache_dir: Path = config.CACHE_DIR / "llm"):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = config.get_api_key()
        self._client = None
        if key:
            import anthropic
            self._client = anthropic.Anthropic(api_key=key, max_retries=4)

    def available(self) -> bool:
        return self._client is not None

    def _cache_path(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{h}.json"

    def json(self, *, purpose: str, system: str, user: str | list, schema: dict,
             model: str | None = None, effort: str = "low", max_tokens: int = config.MAX_TOKENS):
        """Return parsed JSON matching `schema`, or None when no model is available."""
        model = model or config.MODEL_SMALL
        content = user if isinstance(user, list) else [{"type": "text", "text": user}]
        payload = {"model": model, "system": system, "content": content, "schema": schema, "effort": effort}
        path = self._cache_path(payload)
        if path.exists():
            USAGE.record(model, purpose, cached=True)
            return json.loads(path.read_text())["result"]
        if not self.available():
            return None
        import anthropic
        try:
            resp = self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}],
                output_config={"format": {"type": "json_schema", "schema": schema}, "effort": effort},
            )
        except (anthropic.BadRequestError, anthropic.AuthenticationError,
                anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            raise RuntimeError(f"LLM request failed ({purpose}): {e}") from e
        USAGE.record(model, purpose, resp.usage.model_dump())
        if resp.stop_reason == "refusal":
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if text is None:
            return None
        result = json.loads(text)
        path.write_text(json.dumps({"purpose": purpose, "model": model, "result": result}))
        return result


def image_block(path: Path) -> dict:
    media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.standard_b64encode(path.read_bytes()).decode()
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}

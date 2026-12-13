"""Google Gemini backend (google-genai SDK): structured JSON output, inline images,
thinking level from effort, and the list of models the key can use.

One attempt per call: rate limits, overload and quota errors are raised as
ModelUnavailable so agent/llm.py can move to another model instead of waiting."""
from __future__ import annotations

import base64
import copy

from .limits import ModelUnavailable, is_daily_quota, parse_retry_delay

TIMEOUT_MS = 180_000


class GeminiBackend:
    provider = "gemini"

    # Effort maps to Gemini's thinking level; dropped if a model rejects it.
    THINKING = {"low": "low", "medium": "high", "high": "high"}

    def __init__(self, key: str):
        from google import genai
        from google.genai import types
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT_MS))
        self._available = None
        self._no_thinking: set[str] = set()

    def _visible(self) -> set[str]:
        if self._available is None:
            try:
                self._available = {m.name.split("/")[-1] for m in self.client.models.list()}
            except Exception:
                self._available = set()
        return self._available

    def candidates(self, prefs: list[str]) -> list[str]:
        """Preferred models this key can see, in order. If the model list could not be
        read, the preferences are used as they are (unknown models drop out on first use)."""
        seen = self._visible()
        if not seen:
            return list(prefs)
        got = [m for m in prefs if m in seen]
        if got:
            return got
        flash = sorted(m for m in seen if "flash" in m and "lite" not in m and "image" not in m
                       and "tts" not in m and "live" not in m and "audio" not in m)
        return flash[-1:] or list(prefs)

    def pick(self, prefs):
        return self.candidates(prefs)[0]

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
        for _ in range(2):  # second pass only when the model rejects thinking_level
            use_thinking = model not in self._no_thinking
            kw = dict(cfg)
            if use_thinking:
                kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.THINKING.get(effort, "low"))
            try:
                resp = self.client.models.generate_content(
                    model=model, contents=[types.Content(role="user", parts=parts)],
                    config=types.GenerateContentConfig(**kw))
                break
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                text = f"{e} {getattr(e, 'details', '')}"
                if code == 400 and use_thinking and "think" in text.lower():
                    self._no_thinking.add(model)
                    continue
                raise classify_gemini_error(code, text, model) from e
            except errors.ServerError as e:
                raise ModelUnavailable("overloaded", f"Gemini {model}: {e}") from e
            except Exception as e:
                if _is_transient(e):
                    raise ModelUnavailable("overloaded", f"Gemini {model}: {type(e).__name__}: {e}") from e
                raise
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


def classify_gemini_error(code, text: str, model: str) -> Exception:
    """Map a Gemini client error to ModelUnavailable, or to a plain error for a bad key or request."""
    if code == 429:
        if is_daily_quota(text):
            return ModelUnavailable("quota", f"Gemini {model}: daily quota used up ({_short(text)})")
        return ModelUnavailable("rate_limit", f"Gemini {model}: rate limited ({_short(text)})",
                                parse_retry_delay(text))
    if code == 404 or (code == 400 and "not supported" in text.lower() and "model" in text.lower()):
        return ModelUnavailable("not_found", f"Gemini {model}: model not available ({_short(text)})")
    if code == 403 and "API_KEY" not in text and "api key" not in text.lower():
        return ModelUnavailable("not_found", f"Gemini {model}: not permitted for this key ({_short(text)})")
    return RuntimeError(f"Gemini request failed: {_short(text, 400)}")


def _is_transient(e: Exception) -> bool:
    """Timeouts and dropped connections, whichever HTTP library this google-genai version uses."""
    kinds = []
    try:
        from google.genai import _api_client
        kinds += list(getattr(_api_client, "_HTTPX_TRANSIENT_EXC", ()))
    except ImportError:
        pass
    for mod in ("httpx2", "httpx"):
        try:
            m = __import__(mod)
            kinds += [getattr(m, n) for n in ("TimeoutException", "NetworkError", "RemoteProtocolError") if hasattr(m, n)]
        except ImportError:
            pass
    return bool(kinds) and isinstance(e, tuple(kinds))


def _short(text: str, n: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "…"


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

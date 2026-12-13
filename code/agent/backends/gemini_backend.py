"""Google Gemini backend (google-genai SDK): structured JSON output, inline images,
thinking level from effort, retries on rate limits, and model choice from the
models the key can access."""
from __future__ import annotations

import base64
import copy
import time


class GeminiBackend:
    provider = "gemini"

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

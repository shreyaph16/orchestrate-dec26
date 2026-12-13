"""Anthropic Messages API backend (structured JSON output)."""
from __future__ import annotations


class AnthropicBackend:
    provider = "anthropic"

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

"""Anthropic Messages API backend (structured JSON output).

One quick retry inside the SDK; after that, rate limits, overload and spend
limits are raised as ModelUnavailable so agent/llm.py can move to another model."""
from __future__ import annotations

from .limits import ModelUnavailable

# Spend or plan limits: waiting a minute does not help, so the model is out for the run.
_QUOTA_ERRORS = ("EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError", "PaymentRequiredError",
                 "LinkedOrganizationSpendLimitReachedError")


class AnthropicBackend:
    provider = "anthropic"

    def __init__(self, key: str):
        import anthropic
        self.client = anthropic.Anthropic(api_key=key, max_retries=1, timeout=180.0)

    def candidates(self, prefs):
        return list(prefs)

    def pick(self, prefs):
        return prefs[0]

    def generate(self, model, system, content, schema, effort, max_tokens):
        try:
            resp = self.client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": content}],
                output_config={"format": {"type": "json_schema", "schema": schema}, "effort": effort},
            )
        except Exception as e:
            raise classify_anthropic_error(e, model) from e
        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0}
        if resp.stop_reason == "refusal":
            return None, usage
        text = next((b.text for b in resp.content if b.type == "text"), None)
        return text, usage


def classify_anthropic_error(e: Exception, model: str) -> Exception:
    import anthropic
    name = f"Anthropic {model}"
    if any(isinstance(e, c) for c in (getattr(anthropic, n, None) for n in _QUOTA_ERRORS) if c):
        return ModelUnavailable("quota", f"{name}: spend or plan limit reached ({e})")
    if isinstance(e, anthropic.RateLimitError):
        return ModelUnavailable("rate_limit", f"{name}: rate limited ({e})", _retry_after(e))
    if isinstance(e, (anthropic.InternalServerError, anthropic.APIConnectionError)):
        return ModelUnavailable("overloaded", f"{name}: unavailable ({type(e).__name__})")
    if isinstance(e, anthropic.NotFoundError):
        return ModelUnavailable("not_found", f"{name}: model not available ({e})")
    if isinstance(e, anthropic.APIError):
        return RuntimeError(f"Anthropic request failed: {e}")
    return e


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None

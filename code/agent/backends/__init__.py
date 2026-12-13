"""Model backends and the rules for choosing one.

Resolution order for the key (first non-empty wins):
  1. config.api_key
  2. CAMPAIGN_AGENT_API_KEY
  3. GEMINI_API_KEY, then GOOGLE_API_KEY
  4. ANTHROPIC_API_KEY (also CAMPAIGN_AGENT_ANTHROPIC_API_KEY)
When the provider is forced (config.provider or CAMPAIGN_AGENT_PROVIDER), only
keys that can belong to that provider are considered, so a Gemini setup is never
overridden by an ANTHROPIC_API_KEY left in the shell.

Provider for provider="auto":
  - "sk-ant-..."                     -> anthropic
  - "AIza..." or "AQ." (Google keys) -> gemini
  - from GEMINI_API_KEY/GOOGLE_API_KEY -> gemini; from ANTHROPIC_API_KEY -> anthropic
  - any other format: checked against Gemini's (free) model list; if Gemini
    accepts it the provider is gemini, otherwise resolution fails with a clear
    message. Unknown keys are never sent to Anthropic.

Backup key (optional): config.backup_api_key or CAMPAIGN_AGENT_BACKUP_API_KEY.
It must belong to the OTHER provider; its models are tried after the main
key's models when those are rate limited, overloaded or out of quota. A backup
key for the same provider is ignored: limits are per project, so it adds nothing.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import config

PROVIDERS = ("gemini", "anthropic")
GOOGLE_PREFIXES = ("AIza", "AQ.")
ANTHROPIC_PREFIX = "sk-ant-"


@dataclass
class Credentials:
    provider: str | None
    key: str
    source: str
    reason: str

    def masked(self) -> str:
        return f"{self.key[:6]}…{self.key[-4:]}" if len(self.key) > 12 else "***"


class CredentialError(RuntimeError):
    pass


def _clean(v: str | None) -> str:
    v = (v or "").strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":  # tolerate a quoted value
        v = v[1:-1].strip()
    return v


def _candidates():
    yield "config.api_key", _clean(config.api_key), None
    yield "CAMPAIGN_AGENT_API_KEY", _clean(os.environ.get("CAMPAIGN_AGENT_API_KEY")), None
    yield "GEMINI_API_KEY", _clean(os.environ.get("GEMINI_API_KEY")), "gemini"
    yield "GOOGLE_API_KEY", _clean(os.environ.get("GOOGLE_API_KEY")), "gemini"
    yield "ANTHROPIC_API_KEY", _clean(os.environ.get("ANTHROPIC_API_KEY")), "anthropic"
    yield "CAMPAIGN_AGENT_ANTHROPIC_API_KEY", _clean(os.environ.get("CAMPAIGN_AGENT_ANTHROPIC_API_KEY")), "anthropic"


def provider_from_format(key: str) -> str | None:
    if key.startswith(ANTHROPIC_PREFIX):
        return "anthropic"
    if key.startswith(GOOGLE_PREFIXES):
        return "gemini"
    return None


def requested_provider() -> str:
    p = _clean(os.environ.get("CAMPAIGN_AGENT_PROVIDER")) or _clean(getattr(config, "provider", "auto")) or "auto"
    p = p.lower()
    if p not in PROVIDERS + ("auto",):
        raise CredentialError(f"provider must be 'auto', 'gemini' or 'anthropic', not {p!r}")
    return p


def resolve_credentials(probe=None) -> Credentials:
    """Pick the key and provider. `probe(key) -> bool` checks an unknown-format key with Gemini."""
    want = requested_provider()
    for source, key, hint in _candidates():
        if not key:
            continue
        fmt = provider_from_format(key)
        if want != "auto":
            # Skip keys that clearly belong to the other provider.
            if (fmt and fmt != want) or (hint and hint != want):
                continue
            return Credentials(want, key, source, f"provider forced to {want}")
        if fmt:
            return Credentials(fmt, key, source, f"key format ({key[:4]}…) identifies {fmt}")
        if hint:
            return Credentials(hint, key, source, f"key came from {source}")
        if probe is not None and probe(key):
            return Credentials("gemini", key, source, "unrecognized key format accepted by the Gemini API")
        raise CredentialError(
            f"Could not tell which provider the key in {source} belongs to (it does not start with "
            f"'{ANTHROPIC_PREFIX}', 'AIza' or 'AQ.', and the Gemini API did not accept it). "
            "Set provider = \"gemini\" or \"anthropic\" in code/config.py, or CAMPAIGN_AGENT_PROVIDER.")
    if want != "auto":
        return Credentials(None, "", "", f"no {want} key configured")
    return Credentials(None, "", "", "no key configured")


def resolve_backup(primary: Credentials, probe=None) -> tuple[Credentials | None, str | None]:
    """The optional second-provider key. Returns (credentials or None, note to print or None)."""
    for source, raw in (("config.backup_api_key", getattr(config, "backup_api_key", "")),
                        ("CAMPAIGN_AGENT_BACKUP_API_KEY", os.environ.get("CAMPAIGN_AGENT_BACKUP_API_KEY"))):
        key = _clean(raw)
        if not key:
            continue
        if primary.provider is None:
            return None, f"backup key in {source} ignored: there is no main key"
        if key == primary.key:
            return None, f"backup key in {source} ignored: it is the main key"
        prov = provider_from_format(key)
        reason = f"key format ({key[:4]}…) identifies {prov}" if prov else None
        if prov is None and probe is not None and probe(key):
            prov, reason = "gemini", "unrecognized key format accepted by the Gemini API"
        if prov is None:
            return None, (f"backup key in {source} ignored: it is not an Anthropic ('{ANTHROPIC_PREFIX}…') "
                          "or Google ('AIza…', 'AQ.…') key")
        if prov == primary.provider:
            return None, (f"backup key in {source} ignored: it is also a {prov} key, and {prov} limits are "
                          "per project, so a second key adds no capacity. Use a key for the other provider")
        return Credentials(prov, key, source, reason), None
    return None, None


def gemini_key_probe(key: str) -> bool:
    """Free check: can this key list Gemini models?"""
    try:
        from google import genai
        next(iter(genai.Client(api_key=key).models.list()), None)
        return True
    except Exception:
        return False


def make_backend(creds: Credentials):
    if creds.provider == "gemini":
        from .gemini_backend import GeminiBackend
        return GeminiBackend(creds.key)
    if creds.provider == "anthropic":
        from .anthropic_backend import AnthropicBackend
        return AnthropicBackend(creds.key)
    return None

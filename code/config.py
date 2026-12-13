"""Runtime configuration for the campaign-planning agent.

Put either an Anthropic API key or a Google Gemini API key in `api_key` below.
The provider is detected from the key ("sk-ant-..." -> Anthropic, "AIza..." ->
Gemini); set CAMPAIGN_AGENT_PROVIDER=anthropic|gemini to force one. Instead of
editing this file you can set CAMPAIGN_AGENT_API_KEY, or the provider's usual
variable (ANTHROPIC_API_KEY, GEMINI_API_KEY or GOOGLE_API_KEY).
Never commit a real key: keep this value empty in version control.
"""
import os
from pathlib import Path

api_key = ""

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
# Defaults assume the repository layout (dataset/ and code/ side by side, output.csv at the root).
# Override when the code is unpacked elsewhere.
DATASET = Path(os.environ.get("CAMPAIGN_AGENT_DATASET", ROOT / "dataset")).resolve()
OUTPUT_CSV = Path(os.environ.get("CAMPAIGN_AGENT_OUTPUT", ROOT / "output.csv")).resolve()
CACHE_DIR = CODE / "cache"
TRACE_DIR = CODE / "traces"

# Two model tiers per provider: "small" for high-volume extraction and
# classification, "large" for vision, judgment calls and plan writing.
# Gemini entries are preference lists: the first model the key can see is used
# (checked once with the models endpoint), because Gemini model names change often.
# Override any tier with CAMPAIGN_AGENT_MODEL_SMALL / CAMPAIGN_AGENT_MODEL_LARGE.
MODELS = {
    "anthropic": {"small": ["claude-haiku-5-5"], "large": ["claude-opus-5-5"]},
    "gemini": {
        "small": ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-2.5-flash"],
        "large": ["gemini-3.1-pro-preview", "gemini-3.8-flash", "gemini-2.5-pro", "gemini-2.5-flash"],
    },
}
MAX_TOKENS = 16000

# USD per million tokens (input, output, cache read) for the usage report.
# Gemini rates are published list prices at the time of writing; check
# https://ai.google.dev/gemini-api/docs/pricing before relying on the totals.
PRICING = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
    "gemini-3-flash-preview": (0.50, 3.00, 0.05),
    "gemini-3.1-pro-preview": (2.00, 12.00, 0.20),
    "gemini-2.5-flash": (0.30, 2.50, 0.03),
    "gemini-2.5-pro": (1.25, 10.00, 0.125),
}


def get_api_key() -> str:
    for v in (api_key, os.environ.get("CAMPAIGN_AGENT_API_KEY"), os.environ.get("CAMPAIGN_AGENT_ANTHROPIC_API_KEY"),
              os.environ.get("ANTHROPIC_API_KEY"), os.environ.get("GEMINI_API_KEY"), os.environ.get("GOOGLE_API_KEY")):
        if v and v.strip():
            return v.strip()
    return ""


def get_provider(key: str | None = None) -> str | None:
    """'anthropic', 'gemini', or None when no key is configured."""
    forced = os.environ.get("CAMPAIGN_AGENT_PROVIDER", "").strip().lower()
    if forced in ("anthropic", "gemini"):
        return forced
    key = get_api_key() if key is None else key
    if not key:
        return None
    if key.startswith("AIza") or (not key.startswith("sk-ant") and (os.environ.get("GEMINI_API_KEY") == key
                                                                    or os.environ.get("GOOGLE_API_KEY") == key)):
        return "gemini"
    return "anthropic"


def model_preferences(provider: str, tier: str) -> list[str]:
    override = os.environ.get(f"CAMPAIGN_AGENT_MODEL_{tier.upper()}")
    return [override] if override else list(MODELS[provider][tier])

"""Runtime configuration for the campaign-planning agent.

Put the Anthropic API key in `api_key` below, or leave it empty and set the
CAMPAIGN_AGENT_ANTHROPIC_API_KEY (or ANTHROPIC_API_KEY) environment variable.
Never commit a real key: keep this value empty in version control.
"""
import os
from pathlib import Path

api_key = ""

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
CODE = ROOT / "code"
CACHE_DIR = CODE / "cache"
TRACE_DIR = CODE / "traces"
OUTPUT_CSV = ROOT / "output.csv"

# Model tiers: Haiku for high-volume extraction/classification, Opus for vision,
# judgment calls and plan writing. Override with environment variables.
MODEL_SMALL = os.environ.get("CAMPAIGN_AGENT_MODEL_SMALL", "claude-haiku-5-5")
MODEL_LARGE = os.environ.get("CAMPAIGN_AGENT_MODEL_LARGE", "claude-opus-5-5")
MAX_TOKENS = 16000

# USD per million tokens (input, output, cache read) for the usage report.
PRICING = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
}


def get_api_key() -> str:
    return (
        api_key
        or os.environ.get("CAMPAIGN_AGENT_ANTHROPIC_API_KEY", "")
        or os.environ.get("ANTHROPIC_API_KEY", "")
    )

"""Runtime configuration for the campaign-planning agent.

Put a Google Gemini API key or an Anthropic API key in `api_key` below.
`provider` chooses the backend: "auto" (default) detects it from the key,
"gemini" or "anthropic" forces it. See agent/backends/__init__.py for the
exact rules. A key is only ever sent to Anthropic if it is an Anthropic key
("sk-ant-...") or the provider is explicitly "anthropic".

Instead of editing this file you can set CAMPAIGN_AGENT_API_KEY (and
CAMPAIGN_AGENT_PROVIDER), or GEMINI_API_KEY / GOOGLE_API_KEY / ANTHROPIC_API_KEY.
Optionally put a key for the other provider in `backup_api_key` (or
CAMPAIGN_AGENT_BACKUP_API_KEY) to fail over to it when the main provider's
models are rate limited or overloaded.
Never commit a real key: keep `api_key` and `backup_api_key` empty in version control.
"""
import os
from pathlib import Path

api_key = "AQ.Ab8RN6Kr8xfYPbvs1RI2-T2D4EbFKijXk7gS7ur8qRajnJPDPQ"
provider = "auto"  # "auto" | "gemini" | "anthropic"
# Optional key for the OTHER provider. Its models take over when every model of
# the main key is rate limited, overloaded or out of quota. Leave empty to use one provider.
backup_api_key = ""

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
# Defaults assume the repository layout (dataset/ and code/ side by side, output.csv at the root).
# Override when the code is unpacked elsewhere.
REQUIRED_DATASET_FILES = ("marketing_requests.csv", "case_scopes.sqlite", "delivery_report.sqlite", "ads.sqlite")


def _dataset_candidates():
    env = os.environ.get("CAMPAIGN_AGENT_DATASET")
    if env:
        yield Path(env).expanduser()
    cwd = Path.cwd()
    for base in (ROOT, CODE, cwd, cwd.parent, ROOT.parent):
        yield base / "dataset"
    yield cwd


def find_dataset() -> Path:
    """The kickoff dataset folder: CAMPAIGN_AGENT_DATASET if set, else the first `dataset/` next to the
    repository, the code folder or the current directory that holds the kickoff files. Paths are
    absolute, so the run works from any working directory."""
    env = os.environ.get("CAMPAIGN_AGENT_DATASET")
    if env:  # an explicit setting is used as given; check_dataset() reports it if it is wrong
        return Path(env).expanduser().resolve()
    tried = []
    for c in _dataset_candidates():
        c = c.resolve()
        if c in tried:
            continue
        tried.append(c)
        if all((c / f).is_file() for f in REQUIRED_DATASET_FILES):
            return c
    return tried[0]  # reported by check_dataset() with the list of places searched


DATASET = find_dataset()
OUTPUT_CSV = Path(os.environ.get("CAMPAIGN_AGENT_OUTPUT", ROOT / "output.csv")).expanduser().resolve()


def check_dataset(dataset: Path | None = None) -> str | None:
    """Return a readable error when the dataset folder or one of its files is missing, else None."""
    d = dataset or DATASET
    missing = [f for f in REQUIRED_DATASET_FILES if not (d / f).is_file()]
    if not missing:
        return None
    if os.environ.get("CAMPAIGN_AGENT_DATASET"):
        where = f"CAMPAIGN_AGENT_DATASET points to {d}, which"
    else:
        where = "searched " + ", ".join(dict.fromkeys(str(c.resolve()) for c in _dataset_candidates())) + "; " + str(d)
    return (f"Kickoff dataset not found: {where} is missing {', '.join(missing)}. "
            "Put the challenge's dataset/ folder next to code/, or set CAMPAIGN_AGENT_DATASET=/path/to/dataset.")
CACHE_DIR = CODE / "cache"
TRACE_DIR = CODE / "traces"

def _env_num(name, default, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except ValueError:
        return default


# ---------------- request pacing, waiting and batching ----------------
# Longest one model call waits for some model to come back from a rate limit or overload.
# Past that the provider is treated as unavailable: the run pauses (finished requests are kept
# in the checkpoint) instead of waiting for hours. Rerun the same command to continue.
MAX_WAIT_PER_CALL_S = _env_num("CAMPAIGN_AGENT_MAX_WAIT", 300)
# Requests per minute per model, so a run does not burst past the provider's limit. A 429 halves
# a model's pace until calls succeed again. CAMPAIGN_AGENT_RPM overrides both; 0 turns pacing off.
RPM_PER_MODEL = {"gemini": 10, "anthropic": 50}
if os.environ.get("CAMPAIGN_AGENT_RPM"):
    RPM_PER_MODEL = {p: _env_num("CAMPAIGN_AGENT_RPM", 0) for p in RPM_PER_MODEL}
# If the first model's next slot is further away than this, a free model lower in the list is used.
PACE_PATIENCE_S = 10.0
# Requests processed together (and checkpointed together); also bounds request spikes.
CASE_BATCH = _env_num("CAMPAIGN_AGENT_BATCH", 12, int)  # a multiple of WRITE_BATCH
# Items combined into one model call. Plan writing is heavier, so fewer per call.
PARSE_BATCH = _env_num("CAMPAIGN_AGENT_PARSE_BATCH", 8, int)
CLASSIFY_BATCH = _env_num("CAMPAIGN_AGENT_CLASSIFY_BATCH", 25, int)
WRITE_BATCH = _env_num("CAMPAIGN_AGENT_WRITE_BATCH", 3, int)
# Output budget for one combined call (non-streaming requests must stay moderate).
MAX_BATCH_TOKENS = 20000

# Two model tiers per provider: "small" for high-volume extraction and
# classification, "large" for vision, judgment calls and plan writing.
# Each tier is an ordered route list. The first model is used while it answers;
# when it is rate limited (429), overloaded (503) or out of quota, the next one
# takes over, then the backup provider's list. Each model has its own rate
# limits, so the list adds capacity. The lists are also the quality floor: a
# tier never falls back to a model that is not listed for it (the "large" list
# has no lite models). If every model is unavailable, that step uses the
# deterministic rules instead. Gemini models the key cannot see are skipped.
# Pin the main provider's tier with CAMPAIGN_AGENT_MODEL_SMALL / CAMPAIGN_AGENT_MODEL_LARGE.
MODELS = {
    "anthropic": {"small": ["claude-haiku-5-5"], "large": ["claude-opus-5-5"]},
    "gemini": {
        "small": ["gemini-3.8-flash", "gemini-3-flash-preview", "gemini-2.5-flash", "gemini-2.5-flash-lite"],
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
    "gemini-2.5-flash-lite": (0.10, 0.40, 0.01),
}


def model_preferences(provider: str, tier: str) -> list[str]:
    override = os.environ.get(f"CAMPAIGN_AGENT_MODEL_{tier.upper()}")
    return [override] if override else list(MODELS[provider][tier])

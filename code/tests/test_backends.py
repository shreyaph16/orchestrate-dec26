"""Backend selection and Gemini integration tests (no network, no real key).

    python3 code/tests/test_backends.py

1. Routing: which provider each key / environment combination selects.
2. Gemini end to end: the whole agent runs on sample requests through the
   Gemini backend with Google's client replaced by an in-process stand-in that
   returns schema-shaped JSON. The Anthropic client is replaced by one that
   fails the test if it is ever constructed.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from agent import backends  # noqa: E402

ENV_KEYS = ["CAMPAIGN_AGENT_API_KEY", "CAMPAIGN_AGENT_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY", "CAMPAIGN_AGENT_ANTHROPIC_API_KEY", "CAMPAIGN_AGENT_BACKUP_API_KEY"]
GEMINI_KEY = "AIzaSyTestKey000000000000000000000000000"
GEMINI_NEW_KEY = "AQ.Ab8RN6TestKey0000000000000000000"
ANTHROPIC_KEY = "sk-ant-api03-TestKey0000000000000000"
ODD_KEY = "custom-format-key-1234567890"


def with_env(cfg_key="", cfg_provider="auto", probe_ok=False, **env):
    saved = {k: os.environ.get(k) for k in ENV_KEYS}
    old = (config.api_key, config.provider)
    try:
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        config.api_key, config.provider = cfg_key, cfg_provider
        try:
            c = backends.resolve_credentials(probe=lambda k: probe_ok)
            return c.provider, c.source
        except backends.CredentialError:
            return "error", None
    finally:
        config.api_key, config.provider = old
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_routing():
    cases = [
        # (description, kwargs, expected provider, expected source)
        ("Gemini key in config.api_key", dict(cfg_key=GEMINI_KEY), "gemini", "config.api_key"),
        ("new-format Google key (AQ.) in config", dict(cfg_key=GEMINI_NEW_KEY), "gemini", "config.api_key"),
        ("quoted Gemini key in config", dict(cfg_key=f'"{GEMINI_KEY}"'), "gemini", "config.api_key"),
        ("Gemini key in config, stray ANTHROPIC_API_KEY in shell",
         dict(cfg_key=GEMINI_KEY, ANTHROPIC_API_KEY=ANTHROPIC_KEY), "gemini", "config.api_key"),
        ("GEMINI_API_KEY env, stray ANTHROPIC_API_KEY in shell",
         dict(GEMINI_API_KEY=GEMINI_KEY, ANTHROPIC_API_KEY=ANTHROPIC_KEY), "gemini", "GEMINI_API_KEY"),
        ("odd-format key in GEMINI_API_KEY", dict(GEMINI_API_KEY=ODD_KEY), "gemini", "GEMINI_API_KEY"),
        ("odd-format key in config, Gemini accepts it", dict(cfg_key=ODD_KEY, probe_ok=True), "gemini", "config.api_key"),
        ("odd-format key in config, Gemini rejects it -> clear error, never Anthropic",
         dict(cfg_key=ODD_KEY, probe_ok=False), "error", None),
        ("provider forced to gemini skips ANTHROPIC_API_KEY",
         dict(cfg_provider="gemini", ANTHROPIC_API_KEY=ANTHROPIC_KEY, GOOGLE_API_KEY=GEMINI_KEY), "gemini", "GOOGLE_API_KEY"),
        ("provider forced via env", dict(cfg_key=ODD_KEY, CAMPAIGN_AGENT_PROVIDER="gemini"), "gemini", "config.api_key"),
        ("Anthropic key in config", dict(cfg_key=ANTHROPIC_KEY), "anthropic", "config.api_key"),
        ("only ANTHROPIC_API_KEY set", dict(ANTHROPIC_API_KEY=ANTHROPIC_KEY), "anthropic", "ANTHROPIC_API_KEY"),
        ("provider forced to anthropic ignores a Gemini key",
         dict(cfg_key=GEMINI_KEY, cfg_provider="anthropic"), None, ""),
        ("no key at all", dict(), None, ""),
    ]
    failures = 0
    for desc, kw, want_p, want_src in cases:
        got = with_env(**kw)
        ok = got == (want_p, want_src)
        failures += not ok
        print(f"  {'ok ' if ok else 'FAIL'} {desc}: {got}")
    assert failures == 0, f"{failures} routing cases failed"


# ---------------------------------------------------------------- stand-ins
def _fake_value(schema):
    if schema is None:
        return None
    s = schema if isinstance(schema, dict) else schema.model_dump(exclude_none=True)
    t = str(s.get("type", "")).lower().replace("type.", "")
    if s.get("enum"):
        return s["enum"][0]
    if s.get("nullable") and t not in ("object", "array", "boolean"):
        return None
    if t == "object":
        return {k: _fake_value(v) for k, v in (s.get("properties") or {}).items()}
    if t == "array":
        return []
    if t == "boolean":
        return True
    if t in ("integer", "number"):
        return 1
    return "stand-in text"


class _FakeModels:
    calls = []

    def list(self):
        class M:
            def __init__(self, n):
                self.name = f"models/{n}"
        return [M("gemini-3.8-flash"), M("gemini-3.1-pro-preview")]

    def generate_content(self, model, contents, config):
        import json
        from google.genai import types
        assert isinstance(config, types.GenerateContentConfig)
        assert config.response_mime_type == "application/json" and config.response_schema is not None
        _FakeModels.calls.append(model)

        class Usage:
            prompt_token_count, candidates_token_count, thoughts_token_count, cached_content_token_count = 100, 20, 5, 0

        schema = config.response_schema
        sd = schema if isinstance(schema, dict) else schema.model_dump(exclude_none=True)
        answer = _fake_value(sd)
        if "results" in (sd.get("properties") or {}):  # a combined call: one result per item, like a model
            item_schema = sd["properties"]["results"]["items"]["properties"]["result"]
            items = json.loads(contents[0].parts[0].text)["items"]
            answer = {"results": [{"id": it["id"], "result": _fake_value(item_schema)} for it in items]}

        class Resp:
            text = json.dumps(answer)
            usage_metadata = Usage()
        return Resp()


class _FakeGenaiClient:
    def __init__(self, api_key=None, **kw):
        assert api_key, "Gemini client created without a key"
        self.models = _FakeModels()


class _NoAnthropic:
    def __init__(self, *a, **kw):
        raise AssertionError("Anthropic client was created while a Gemini key is configured")


def test_gemini_end_to_end():
    import anthropic
    from google import genai

    import main as agent_main
    from agent.llm import USAGE

    tmp = Path(tempfile.mkdtemp(prefix="gemini_test_"))
    saved = (genai.Client, anthropic.Anthropic, config.api_key, config.provider, config.CACHE_DIR, config.TRACE_DIR,
             {k: os.environ.get(k) for k in ENV_KEYS})
    try:
        genai.Client, anthropic.Anthropic = _FakeGenaiClient, _NoAnthropic
        for k in ENV_KEYS:
            os.environ.pop(k, None)
        os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_KEY  # stray shell key must not win
        config.api_key, config.provider = GEMINI_KEY, "auto"
        config.CACHE_DIR, config.TRACE_DIR = tmp / "cache", tmp / "traces"
        saved_rpm, config.RPM_PER_MODEL = config.RPM_PER_MODEL, {}  # the stand-in has no rate limit
        rc = agent_main.main(["--input", "sample", "--cases", "case_01,case_32,case_34", "--workers", "1",
                              "--out", str(tmp / "out.csv")])
        assert rc in (None, 0), f"run exited {rc}"
        assert _FakeModels.calls, "no Gemini calls were made"
        assert all(m.startswith("gemini") for m in _FakeModels.calls)
        models = set(USAGE.by_model)
        assert models and all(m.startswith("gemini") for m in models), models
        rows = (tmp / "out.csv").read_text().splitlines()
        assert len(rows) >= 4, "expected a header and three plans"
        print(f"  ok  {len(_FakeModels.calls)} Gemini calls across models {sorted(set(_FakeModels.calls))}; "
              f"Anthropic never constructed; 3 plans written")
    finally:
        genai.Client, anthropic.Anthropic, config.api_key, config.provider, config.CACHE_DIR, config.TRACE_DIR, env = saved
        config.RPM_PER_MODEL = saved_rpm
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("routing:")
    test_routing()
    print("gemini end to end:")
    test_gemini_end_to_end()
    print("all backend tests passed")

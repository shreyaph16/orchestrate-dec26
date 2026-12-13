"""Rate-limit, overload and quota handling (no network, no real key).

    python3 code/tests/test_rate_limits.py

1. Error mapping: real google-genai and anthropic error objects become the right
   ModelUnavailable kind (rate limit with Google's retry delay, daily quota,
   overload, unknown model) or a plain error for a bad key.
2. Routing: a 429 or 503 moves the call to the next model at once; a daily quota
   drops the model for the run; the backup provider takes over when every main
   model is unavailable; when every model rests longer than the wait limit the
   step uses its rules; a short rest is waited out; saved answers are reused.
3. Backup key rules and the startup check.
4. End to end: sample requests run through Gemini with the first model always
   rate limited and the others failing at random, with an Anthropic backup.
   No request may crash or lose its plan.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from agent import backends  # noqa: E402
from agent.backends.limits import Health, ModelUnavailable  # noqa: E402

GEMINI_KEY = "AIzaSyTestKey000000000000000000000000000"
GEMINI_KEY_2 = "AIzaSyOtherKey00000000000000000000000000"
ANTHROPIC_KEY = "sk-ant-api03-TestKey0000000000000000"
ENV_KEYS = ["CAMPAIGN_AGENT_API_KEY", "CAMPAIGN_AGENT_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY",
            "ANTHROPIC_API_KEY", "CAMPAIGN_AGENT_ANTHROPIC_API_KEY", "CAMPAIGN_AGENT_BACKUP_API_KEY",
            "CAMPAIGN_AGENT_MODEL_SMALL", "CAMPAIGN_AGENT_MODEL_LARGE"]


def ok(msg):
    print(f"  ok  {msg}")


class Env:
    """Temporarily set config keys and clear key environment variables."""

    def __init__(self, api_key="", backup="", provider="auto", max_wait=None):
        self.new = dict(api_key=api_key, backup_api_key=backup, provider=provider)
        self.max_wait = max_wait

    def __enter__(self):
        self.saved_env = {k: os.environ.pop(k, None) for k in ENV_KEYS}
        self.saved_cfg = {k: getattr(config, k) for k in self.new} | {"MAX_WAIT_PER_CALL_S": config.MAX_WAIT_PER_CALL_S,
                                                                      "RPM_PER_MODEL": config.RPM_PER_MODEL}
        for k, v in self.new.items():
            setattr(config, k, v)
        config.RPM_PER_MODEL = {}  # no pacing in tests unless a test sets it
        if self.max_wait is not None:
            config.MAX_WAIT_PER_CALL_S = self.max_wait
        return self

    def __exit__(self, *a):
        for k, v in self.saved_cfg.items():
            setattr(config, k, v)
        for k, v in self.saved_env.items():
            if v is not None:
                os.environ[k] = v


# ---------------------------------------------------------------- 1. error mapping
def _gemini_429(quota_id, delay=None):
    from google.genai import errors
    details = [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                                "quotaId": quota_id}]}]
    if delay:
        details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": f"{delay}s"})
    return errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                              "message": "You exceeded your current quota.", "details": details}})


def _gemini_503():
    from google.genai import errors
    return errors.ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE",
                                              "message": "The model is overloaded. Please try again later."}})


def _gemini_error(code, status, message):
    from google.genai import errors
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


def _anthropic_error(cls_name, status, headers=None):
    import anthropic
    try:
        import httpx2 as httpx
    except ImportError:
        import httpx
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status, headers=headers or {}, request=req)
    return getattr(anthropic, cls_name)("error", response=resp, body=None)


def test_error_mapping():
    from agent.backends.anthropic_backend import classify_anthropic_error
    from agent.backends.gemini_backend import classify_gemini_error

    def gem(e):
        return classify_gemini_error(e.code, f"{e} {e.details}", "m")

    e = gem(_gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", 37))
    assert isinstance(e, ModelUnavailable) and e.kind == "rate_limit" and e.retry_after == 37.0, (e, vars(e))
    ok("Gemini per-minute 429 -> rate_limit, waits Google's retryDelay (37s)")
    e = gem(_gemini_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier", 3600))
    assert e.kind == "quota", e
    ok("Gemini per-day 429 -> quota (model out for the run)")
    e = gem(_gemini_error(404, "NOT_FOUND", "models/gemini-x is not found for API version v1beta"))
    assert e.kind == "not_found", e
    ok("Gemini 404 model -> not_found")
    e = gem(_gemini_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key. API_KEY_INVALID"))
    assert not isinstance(e, ModelUnavailable), e
    ok("Gemini invalid key -> plain error (startup check stops the run)")

    from agent.backends.gemini_backend import GeminiBackend
    b = GeminiBackend.__new__(GeminiBackend)
    b._no_thinking = set()

    class C:
        class models:
            @staticmethod
            def generate_content(**kw):
                raise _gemini_503()
    b.client = C()
    try:
        b.generate("gemini-x", "s", [{"type": "text", "text": "hi"}], {"type": "object", "properties": {}}, "low", 64)
        raise AssertionError("no error")
    except ModelUnavailable as e:
        assert e.kind == "overloaded"
    ok("Gemini 503 -> overloaded")

    e = classify_anthropic_error(_anthropic_error("RateLimitError", 429, {"retry-after": "12"}), "claude")
    assert e.kind == "rate_limit" and e.retry_after == 12.0, vars(e)
    ok("Anthropic 429 -> rate_limit with retry-after")
    e = classify_anthropic_error(_anthropic_error("OverloadedError", 529), "claude")
    assert e.kind == "overloaded"
    ok("Anthropic 529 overloaded -> overloaded")
    e = classify_anthropic_error(_anthropic_error("AuthenticationError", 401), "claude")
    assert not isinstance(e, ModelUnavailable)
    ok("Anthropic 401 -> plain error")

    from agent.backends.gemini_backend import _is_transient
    from google.genai import _api_client
    exc = getattr(_api_client, "_HTTPX_TRANSIENT_EXC", ())
    if exc:
        assert _is_transient(exc[0]("timed out"))
        ok(f"Gemini {exc[0].__name__} -> treated as overloaded (retry on another model)")


# ---------------------------------------------------------------- 2. routing
class ScriptedBackend:
    """Backend whose models fail by a script: {model: callable(n) -> exception or None}."""

    def __init__(self, provider, models, script=None):
        self.provider = provider
        self.models = models
        self.script = script or {}
        self.calls = []

    def candidates(self, prefs):
        return [m for m in prefs if m in self.models]

    def pick(self, prefs):
        return self.candidates(prefs)[0]

    def generate(self, model, system, content, schema, effort, max_tokens):
        n = sum(1 for m in self.calls if m == model)
        self.calls.append(model)
        f = self.script.get(model)
        err = f(n) if f else None
        if err:
            raise err
        return json.dumps({"answer": model}), {"input": 10, "output": 5}


def make_llm(tmp, main, backup=None, small=None, large=None):
    """An LLM wired to scripted backends, bypassing key resolution."""
    from agent.llm import LLM
    llm = LLM(cache_dir=tmp / "llm", health=Health(notify=lambda m: None), enabled=False)
    llm.credentials = backends.Credentials(main.provider, "k" * 20, "test", "test")
    llm.provider = main.provider
    llm.backup = backends.Credentials(backup.provider, "b" * 20, "test", "test") if backup else None
    llm._backends = {main.provider: main}
    if backup:
        llm._backends[backup.provider] = backup
    saved = {p: dict(config.MODELS[p]) for p in config.MODELS}
    if small:
        for p, ms in small.items():
            config.MODELS[p]["small"] = ms
    if large:
        for p, ms in large.items():
            config.MODELS[p]["large"] = ms
    return llm, saved


def restore_models(saved):
    for p, d in saved.items():
        config.MODELS[p] = d


def ask(llm, purpose="t", text="q"):
    llm.begin_case()
    r = llm.json(purpose=purpose, system="s", user=text, schema={"type": "object"})
    return r, llm.case_events()


def test_routing():
    from agent.llm import USAGE
    tmp = Path(tempfile.mkdtemp(prefix="routes_"))
    rl = lambda n: ModelUnavailable("rate_limit", "429", retry_after=60)
    over = lambda n: ModelUnavailable("overloaded", "503")
    quota = lambda n: ModelUnavailable("quota", "per day")
    try:
        with Env():
            # 429 on the first model -> second answers at once, first rests
            g = ScriptedBackend("gemini", ["g1", "g2", "g3"], {"g1": rl})
            llm, saved = make_llm(tmp / "a", g, small={"gemini": ["g1", "g2", "g3"]})
            t0 = time.time()
            r, ev = ask(llm)
            assert r == {"answer": "g2"} and time.time() - t0 < 1, (r, ev)
            r, _ = ask(llm, text="q2")
            assert r == {"answer": "g2"} and g.calls.count("g1") == 1, g.calls
            ok("429 on g1 -> g2 answers without waiting; g1 rests and is not retried during its rest")
            restore_models(saved)

            # 503 on every Gemini model -> Anthropic backup answers
            g = ScriptedBackend("gemini", ["g1", "g2"], {"g1": over, "g2": over})
            a = ScriptedBackend("anthropic", ["c1"])
            llm, saved = make_llm(tmp / "b", g, a, small={"gemini": ["g1", "g2"], "anthropic": ["c1"]})
            r, ev = ask(llm)
            assert r == {"answer": "c1"} and ev[-1]["model"] == "c1", (r, ev)
            ok("503 on every Gemini model -> backup Anthropic model answers")
            restore_models(saved)

            # quota reported -> 15 min rest (not retried meanwhile); reported again after the rest -> dropped
            g = ScriptedBackend("gemini", ["g1", "g2"], {"g1": quota})
            llm, saved = make_llm(tmp / "c", g, small={"gemini": ["g1", "g2"]})
            now = [1000.0]
            llm.health.clock = lambda: now[0]
            for i in range(4):
                ask(llm, text=f"q{i}")
            assert g.calls.count("g1") == 1 and not llm.health.out(("gemini", "g1")), g.calls
            now[0] += 901
            for i in range(4, 8):
                ask(llm, text=f"q{i}")
            assert g.calls.count("g1") == 2 and llm.health.out(("gemini", "g1")) and llm.model_for("small") == "g2"
            ok("quota on g1 -> rests 15 min (1 attempt meanwhile); quota again after the rest -> dropped for the run")
            restore_models(saved)

        with Env(max_wait=0.5):
            # everything rests longer than the wait limit -> the run pauses; this and later steps use rules at once
            before = sum(USAGE.fallbacks.values())
            g = ScriptedBackend("gemini", ["g1", "g2"], {"g1": rl, "g2": rl})
            llm, saved = make_llm(tmp / "d", g, small={"gemini": ["g1", "g2"]})
            t0 = time.time()
            r, ev = ask(llm)
            assert r is None and ev[-1]["source"] == "rules" and ev[-1].get("retry") and time.time() - t0 < 2, (r, ev)
            assert sum(USAGE.fallbacks.values()) == before + 1 and llm.paused
            n = len(g.calls)
            r, ev = ask(llm, text="later")
            assert r is None and len(g.calls) == n and "paused" in ev[-1]["reason"]
            ok("every model rate limited beyond the wait limit -> run pauses; later steps use rules without calling")
            restore_models(saved)

        with Env(max_wait=10):
            # short rest -> waited out, then answered
            short = lambda n: ModelUnavailable("rate_limit", "429", retry_after=0.3) if n == 0 else None
            g = ScriptedBackend("gemini", ["g1"], {"g1": short})
            llm, saved = make_llm(tmp / "e", g, small={"gemini": ["g1"]})
            r, ev = ask(llm)
            assert r == {"answer": "g1"} and g.calls == ["g1", "g1"], (r, g.calls)
            ok("only model rate limited for 0.3s -> waits it out and answers")

            # saved answers are reused, even if the model that wrote them is now resting
            g.script = {"g1": rl}
            r, ev = ask(llm)
            assert r == {"answer": "g1"} and ev[-1]["source"] == "cache" and len(g.calls) == 2, (ev, g.calls)
            ok("saved answer reused without a call")
            restore_models(saved)

            # large tier never borrows a model that is not on its list (quality floor)
            g = ScriptedBackend("gemini", ["pro", "flash", "lite"], {"pro": over, "flash": over})
            llm, saved = make_llm(tmp / "f", g, small={"gemini": ["flash", "lite"]}, large={"gemini": ["pro", "flash"]})
            with Env(max_wait=0.3):
                llm.begin_case()
                r = llm.json(purpose="write_plan", system="s", user="q", schema={"type": "object"}, model="large")
            assert r is None and "lite" not in g.calls, g.calls
            ok("large tier with pro and flash down -> rules, never the lite model")
            restore_models(saved)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 3. backup key and startup check
def test_backup_and_preflight():
    probe = lambda k: False
    with Env(api_key=GEMINI_KEY, backup=ANTHROPIC_KEY):
        c = backends.resolve_credentials(probe)
        b, note = backends.resolve_backup(c, probe)
        assert c.provider == "gemini" and b.provider == "anthropic" and note is None
    ok("Gemini main key + Anthropic backup key -> both used")
    with Env(api_key=GEMINI_KEY, backup=GEMINI_KEY_2):
        c = backends.resolve_credentials(probe)
        b, note = backends.resolve_backup(c, probe)
        assert b is None and "adds no capacity" in note
    ok("second Gemini key as backup -> ignored with a note (limits are per project)")
    with Env(api_key="", backup=ANTHROPIC_KEY):
        c = backends.resolve_credentials(probe)
        b, note = backends.resolve_backup(c, probe)
        assert b is None and "no main key" in note
    ok("backup key without a main key -> ignored with a note")

    tmp = Path(tempfile.mkdtemp(prefix="preflight_"))
    try:
        with Env():
            rl = lambda n: ModelUnavailable("rate_limit", "429", retry_after=30)
            g = ScriptedBackend("gemini", ["g1", "g2"], {"g1": rl})
            llm, saved = make_llm(tmp / "a", g, small={"gemini": ["g1", "g2"]}, large={"gemini": ["g1"]})
            assert llm.preflight() is None
            ok("startup check: rate limited main model still counts as a working key")
            restore_models(saved)

            quota = lambda n: ModelUnavailable("quota", "per day")
            g = ScriptedBackend("gemini", ["g1", "g2"], {"g1": quota, "g2": quota})
            llm, saved = make_llm(tmp / "b", g, small={"gemini": ["g1", "g2"]}, large={"gemini": ["g1"]})
            msg = llm.preflight()
            assert msg and "quota" in msg and "backup_api_key" in msg, msg
            ok("startup check: every model out of quota -> stops before writing anything")
            restore_models(saved)

            class BadKey(ScriptedBackend):
                def generate(self, *a, **k):
                    raise RuntimeError("Anthropic request failed: invalid x-api-key")
            g = ScriptedBackend("gemini", ["g1"])
            a = BadKey("anthropic", ["c1"])
            llm, saved = make_llm(tmp / "c", g, a, small={"gemini": ["g1"], "anthropic": ["c1"]},
                                  large={"gemini": ["g1"], "anthropic": ["c1"]})
            assert llm.preflight() is None and "anthropic" not in llm._backends
            assert llm.routes("small") == [("gemini", "g1")]
            ok("startup check: backup key that does not work is dropped, the run continues on the main key")
            restore_models(saved)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 4. end to end
def _json_value(s):
    if not isinstance(s, dict):
        return None
    t = s.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    if s.get("enum"):
        return next((v for v in s["enum"] if v is not None), None)
    if t == "object":
        return {k: _json_value(v) for k, v in (s.get("properties") or {}).items()}
    if t == "array":
        return []
    if t == "boolean":
        return True
    if t in ("integer", "number"):
        return 1
    return "stand-in text"


def test_end_to_end_under_rate_limits():
    import anthropic
    from google import genai

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_backends import _FakeGenaiClient, _FakeModels

    import main as agent_main
    from agent.llm import USAGE

    rng = random.Random(7)
    gemini_calls, anthropic_calls = [], []

    class FlakyModels(_FakeModels):
        def list(self):
            class M:
                def __init__(self, n):
                    self.name = f"models/{n}"
            return [M(n) for n in ("gemini-3.8-flash", "gemini-3-flash-preview", "gemini-2.5-flash",
                                   "gemini-3.1-pro-preview", "gemini-2.5-pro")]

        def generate_content(self, model, contents, config):
            gemini_calls.append(model)
            if model in ("gemini-3.8-flash", "gemini-3.1-pro-preview"):
                raise _gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", 60)
            if model == "gemini-2.5-pro":
                raise _gemini_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
            if rng.random() < 0.3:
                raise _gemini_503()
            return super().generate_content(model, contents, config)

    class FlakyClient(_FakeGenaiClient):
        def __init__(self, api_key=None, **kw):
            super().__init__(api_key=api_key)
            self.models = FlakyModels()

    class FakeAnthropic:
        def __init__(self, api_key=None, **kw):
            assert api_key == ANTHROPIC_KEY, "a non-Anthropic key reached the Anthropic client"
            self.messages = self

        def create(self, model, max_tokens, system, messages, output_config):
            anthropic_calls.append(model)
            if rng.random() < 0.2:
                raise _anthropic_error("OverloadedError", 529)

            class U:
                input_tokens, output_tokens, cache_read_input_tokens, cache_creation_input_tokens = 50, 10, 0, 0

            class B:
                type = "text"
                text = json.dumps(_json_value(output_config["format"]["schema"]))

            class R:
                usage, stop_reason, content = U(), "end_turn", [B()]
            return R()

    tmp = Path(tempfile.mkdtemp(prefix="flaky_"))
    saved = (genai.Client, anthropic.Anthropic, config.CACHE_DIR, config.TRACE_DIR)
    try:
        with Env(api_key=GEMINI_KEY, backup=ANTHROPIC_KEY, max_wait=30):
            genai.Client, anthropic.Anthropic = FlakyClient, FakeAnthropic
            config.CACHE_DIR, config.TRACE_DIR = tmp / "cache", tmp / "traces"
            cases = "case_01,case_05,case_12,case_20,case_32,case_34"
            t0 = time.time()
            rc = agent_main.main(["--input", "sample", "--cases", cases, "--workers", "3", "--out", str(tmp / "out.csv")])
            took = time.time() - t0
            assert rc in (None, 0), rc
            traces = [json.loads(x) for x in (tmp / "traces" / "sample" / "traces.jsonl").read_text().splitlines()]
            assert len(traces) == 6 and not any(t.get("error") for t in traces), "a request crashed"
            assert not any(i["severity"] == "error" for t in traces for i in t["issues"]), "validator errors"
            answered = {e.get("model") for t in traces for e in t["model_calls"] if e["source"] == "model"}
            assert "gemini-3.8-flash" not in answered and "gemini-3.1-pro-preview" not in answered
            assert gemini_calls.count("gemini-2.5-pro") <= 1, "out-of-quota model was retried"
            assert all(not m.startswith("claude") for m in gemini_calls)
            fallbacks = sum(1 for t in traces for e in t["model_calls"] if e["source"] == "rules")
            assert fallbacks == 0, f"{fallbacks} steps fell back although some model was always able to answer"
            u = USAGE.to_dict()
            print(f"  ok  6 plans, 0 crashed, 0 validator errors in {took:.1f}s; answered by {sorted(answered)}; "
                  f"Gemini calls {len(gemini_calls)}, Anthropic calls {len(anthropic_calls)}; "
                  f"failovers {u['unavailable']}; rule fallbacks {u['fallbacks'] or 0}")
    finally:
        genai.Client, anthropic.Anthropic, config.CACHE_DIR, config.TRACE_DIR = saved
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("error mapping:")
    test_error_mapping()
    print("routing:")
    test_routing()
    print("backup key and startup check:")
    test_backup_and_preflight()
    print("end to end under rate limits:")
    test_end_to_end_under_rate_limits()
    print("all rate-limit tests passed")

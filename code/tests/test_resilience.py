"""Output validation, combined calls, checkpoints and file handling (no network, no real key).

    python3 code/tests/test_resilience.py

1. JSON checks: fences, extra keys, strings for numbers, enum case, missing nullable fields, wrong types.
2. An invalid answer is not used or cached; the next model is asked.
3. Combined calls: several items per call, items the answer garbles are asked alone, every item is
   cached on its own, and the full sample run makes far fewer calls than one call per step.
4. Checkpoints: Ctrl+C mid-run keeps finished requests; a run whose provider stays rate limited
   pauses (exit 3), still writes every row, and the next run finishes only what is left.
5. Files: no ffmpeg anywhere, a missing media file, a missing dataset folder.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import config  # noqa: E402
from test_rate_limits import GEMINI_KEY, Env, ScriptedBackend, _gemini_429, make_llm, ok, restore_models  # noqa: E402


# ---------------------------------------------------------------- 1. JSON checks
def test_json_checks():
    from agent.jsoncheck import check, parse_json_text
    schema = {"type": "object", "properties": {
        "kind": {"type": "string", "enum": ["current", "future"]},
        "amount": {"type": ["number", "null"]}, "count": {"type": "integer"},
        "flag": {"type": "boolean"}, "note": {"type": ["string", "null"]},
        "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["kind", "amount", "count", "flag", "note", "tags"], "additionalProperties": False}
    raw = parse_json_text('```json\n{"kind": "Current", "amount": "12.5", "count": 3.0, "flag": "true", '
                          '"tags": ["a"], "extra": 1}\n```')
    v, errors = check(raw, schema)
    assert not errors and v == {"kind": "current", "amount": 12.5, "count": 3, "flag": True, "note": None,
                                "tags": ["a"]}, (v, errors)
    ok("fences, extra key, '12.5', 3.0, 'true', enum case, missing nullable field -> normalized")
    _, errors = check({"kind": "past", "amount": None, "count": 2.5, "flag": 1, "note": None, "tags": "a"}, schema)
    assert len(errors) == 4, errors
    ok(f"wrong enum, non-integer count, non-boolean flag, non-list tags -> {len(errors)} errors")
    assert parse_json_text('Here you go: {"a": 1} hope that helps') == {"a": 1}
    ok("JSON wrapped in text is still read")


# ---------------------------------------------------------------- 2. invalid answers
class TextBackend(ScriptedBackend):
    """Returns fixed text per model."""

    def __init__(self, provider, replies):
        super().__init__(provider, list(replies))
        self.replies = replies

    def generate(self, model, system, content, schema, effort, max_tokens):
        self.calls.append(model)
        return self.replies[model], {"input": 1, "output": 1}


def test_invalid_answers():
    tmp = Path(tempfile.mkdtemp(prefix="invalid_"))
    schema = {"type": "object", "properties": {"role": {"type": "string", "enum": ["a", "b"]}},
              "required": ["role"], "additionalProperties": False}
    try:
        with Env():
            g = TextBackend("gemini", {"g1": '{"role": "zzz"}', "g2": "not json", "g3": '{"role": "b"}'})
            llm, saved = make_llm(tmp / "a", g, small={"gemini": ["g1", "g2", "g3"]})
            llm.begin_case()
            r = llm.json(purpose="t", system="s", user="q", schema=schema)
            assert r == {"role": "b"} and g.calls == ["g1", "g2", "g3"], (r, g.calls)
            saved_files = [json.loads(p.read_text())["model"] for p in (tmp / "a" / "llm").glob("*.json")]
            assert saved_files == ["g3"], saved_files
            ok("schema-breaking answer (g1) and non-JSON answer (g2) skipped and not cached; g3's valid answer saved")
            g.replies = {"g1": '{"role": 1}', "g2": "{}", "g3": "[]"}
            llm.begin_case()
            r = llm.json(purpose="t", system="s", user="other", schema=schema)
            ev = llm.case_events()
            assert r is None and ev[-1]["source"] == "rules" and not ev[-1].get("retry"), ev
            ok("every model answers invalid JSON -> step uses its rules (not marked for retry)")
            restore_models(saved)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 3. combined calls
class BatchBackend(ScriptedBackend):
    """Answers combined calls; garbles the item whose input contains 'bad' in combined answers."""

    def generate(self, model, system, content, schema, effort, max_tokens):
        self.calls.append(model)
        text = content[0]["text"]
        if "results" in schema.get("properties", {}):
            items = json.loads(text)["items"]
            res = [{"id": it["id"], "result": ({} if "bad" in it["input"] else {"label": it["input"].upper()})}
                   for it in items]
            return json.dumps({"results": res}), {"input": 10, "output": 10}
        return json.dumps({"label": text.upper()}), {"input": 5, "output": 5}


def test_combined_calls():
    tmp = Path(tempfile.mkdtemp(prefix="batch_"))
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
    try:
        with Env():
            g = BatchBackend("gemini", ["g1"])
            llm, saved = make_llm(tmp / "a", g, small={"gemini": ["g1"]})
            items = {f"i{k}": f"note {k}" for k in range(9)} | {"ib": "bad note"}
            got = llm.json_batch(purpose="classify_x", system="sys", items=items, item_schema=schema, batch_size=5)
            assert len(got) == 10 and got["ib"] == {"label": "BAD NOTE"} and got["i3"] == {"label": "NOTE 3"}, got
            assert len(g.calls) == 3, g.calls  # 2 combined calls + 1 single for the garbled item
            ok("10 items, 5 per call: 2 combined calls; the item the answer garbled was asked alone (3 calls total)")
            n = len(g.calls)
            again = llm.json_batch(purpose="classify_x", system="sys", items={"x": "note 4", "y": "bad note"},
                                   item_schema=schema, batch_size=5)
            assert again == {"x": {"label": "NOTE 4"}, "y": {"label": "BAD NOTE"}} and len(g.calls) == n
            ok("same inputs later, in a different batch or alone -> answered from the per-item cache, no call")
            restore_models(saved)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fake_clients(behaviour):
    """Stand-in google-genai client. behaviour(model) -> exception or None (answer normally)."""
    from test_backends import _FakeGenaiClient, _FakeModels

    class Models(_FakeModels):
        def list(self):
            class M:
                def __init__(self, n):
                    self.name = f"models/{n}"
            return [M("gemini-3.8-flash"), M("gemini-3.1-pro-preview")]

        def generate_content(self, model, contents, config):
            err = behaviour(model)
            if err:
                raise err
            return super().generate_content(model, contents, config)

    class Client(_FakeGenaiClient):
        def __init__(self, api_key=None, **kw):
            super().__init__(api_key=api_key)
            self.models = Models()
    return Client


class Run:
    """Run main.main() on sample requests with a stand-in Gemini client and a temporary cache."""

    def __init__(self, tmp):
        self.tmp = tmp

    def __call__(self, behaviour, *args):
        import anthropic
        from google import genai
        import main as agent_main
        from test_backends import _FakeModels, _NoAnthropic
        saved = (genai.Client, anthropic.Anthropic, config.CACHE_DIR, config.TRACE_DIR)
        _FakeModels.calls = []
        try:
            genai.Client, anthropic.Anthropic = _fake_clients(behaviour), _NoAnthropic
            config.CACHE_DIR, config.TRACE_DIR = self.tmp / "cache", self.tmp / "traces"
            rc = agent_main.main(["--input", "sample", "--out", str(self.tmp / "out.csv"), *args])
            return rc, list(_FakeModels.calls)
        finally:
            genai.Client, anthropic.Anthropic, config.CACHE_DIR, config.TRACE_DIR = saved

    def checkpoint(self):
        p = self.tmp / "traces" / "sample" / "checkpoint.jsonl"
        entries = {}
        for line in p.read_text().splitlines():
            e = json.loads(line)
            entries[e["case_id"]] = e
        return entries

    def rows(self):
        return (self.tmp / "out.csv").read_text().splitlines()[1:]


def test_call_count_on_samples():
    from agent.llm import USAGE
    tmp = Path(tempfile.mkdtemp(prefix="count_"))
    try:
        with Env(api_key=GEMINI_KEY):
            USAGE.__init__()
            rc, calls = Run(tmp)(lambda m: None, "--workers", "4")
            assert rc == 0
            per = {p: v["calls"] for p, v in USAGE.to_dict()["by_purpose"].items()}
            steps = sum(1 for line in (tmp / "traces" / "sample" / "traces.jsonl").read_text().splitlines()
                        for e in json.loads(line)["model_calls"])
            assert len(calls) * 2 < steps, (len(calls), steps)
            ok(f"37 sample requests: {len(calls)} model calls for {steps} model steps ({per})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 4. checkpoints
def test_checkpoint_after_interrupt():
    from agent import pipeline
    tmp = Path(tempfile.mkdtemp(prefix="ckpt_"))
    run = Run(tmp)
    orig = pipeline.Agent.run_batch
    calls = {"n": 0}

    def flaky_run_batch(self, reqs, workers=1):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return orig(self, reqs, workers)
    try:
        with Env(api_key=GEMINI_KEY):
            pipeline.Agent.run_batch = flaky_run_batch
            rc, _ = run(lambda m: None, "--batch-size", "10", "--workers", "1")
            pipeline.Agent.run_batch = orig
            entries = run.checkpoint()
            assert rc == 130 and len(entries) == 20 and len(run.rows()) == 37, (rc, len(entries))
            ok("Ctrl+C during batch 3 -> exit 130; 20 requests in the checkpoint; output.csv still has all 37 rows")
            rc, calls_made = run(lambda m: None, "--batch-size", "10", "--workers", "1")
            entries = run.checkpoint()
            assert rc == 0 and all(e["final"] for e in entries.values()) and len(entries) == 37
            rc, calls_made = run(lambda m: None)
            assert rc == 0 and calls_made == ["gemini-3.8-flash"], calls_made  # only the startup check
            ok("rerun finishes the other 17; a third run reruns nothing (only the startup check calls a model)")
    finally:
        pipeline.Agent.run_batch = orig
        shutil.rmtree(tmp, ignore_errors=True)


def test_checkpoint_after_pause():
    tmp = Path(tempfile.mkdtemp(prefix="pause_"))
    run = Run(tmp)
    try:
        with Env(api_key=GEMINI_KEY, max_wait=1):
            attempts = []

            def limited(m):
                attempts.append(m)
                return _gemini_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", 600)
            rc, _ = run(limited)
            calls = attempts
            entries = run.checkpoint() if (tmp / "traces" / "sample" / "checkpoint.jsonl").exists() else {}
            assert rc == 3 and len(run.rows()) == 37, rc
            assert not any(e["final"] for e in entries.values())
            assert len(calls) <= 4, f"kept calling a rate-limited provider: {len(calls)} calls"
            ok(f"provider rate limited for 10 min -> run pauses after {len(calls)} model attempt(s), "
               "exit 3, 37 provisional rows")
            rc, calls = run(lambda m: None)
            entries = run.checkpoint()
            assert rc == 0 and sum(e["final"] for e in entries.values()) == 37
            ok("next run with the provider back -> all 37 requests finished and final")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- 5. files
def test_files():
    import shutil as sh
    from agent import creative
    from agent.data import DataStore
    from agent.llm import LLM
    tmp = Path(tempfile.mkdtemp(prefix="files_"))
    try:
        store = DataStore()
        insp = creative.CreativeInspector(LLM.disabled(), store)
        video = next(Path(config.DATASET, "media").rglob("*.mp4"))
        creative.ffmpeg_exe.cache_clear()
        orig_which = sh.which
        try:
            sh.which = lambda name: None
            sys.modules["imageio_ffmpeg"] = None  # make the bundled copy unavailable too
            creative.ffmpeg_exe.cache_clear()
            frames = insp._frames(video, "ad_x")
            assert frames == [] and "ffmpeg" in insp.missing_tools
            ok("no ffmpeg on the PATH and no bundled copy -> no frames, no FileNotFoundError")
        finally:
            sh.which = orig_which
            sys.modules.pop("imageio_ffmpeg", None)
            creative.ffmpeg_exe.cache_clear()
        if creative.ffmpeg_exe():
            assert insp._frames(video, "ad_x"), "ffmpeg found but no frames"
            ok(f"ffmpeg found ({Path(creative.ffmpeg_exe()).name}): frames extracted without ffprobe")

        class Answering(LLM):
            def available(self):
                return True

            def json(self, **kw):
                return {"summary": "x", "moments": []}
        insp2 = creative.CreativeInspector(Answering(enabled=False), store)
        insp2.cache = tmp
        ad = dict(next(a for a in store.ads.values() if a.get("media_path")))
        ad["media_path"] = "media/does-not-exist/missing.jpg"
        store.ads["ad_missing"] = {**ad, "ad_id": "ad_missing"}
        assert insp2.describe_ad("ad_missing") is None and insp2.missing_media
        ok("ad whose media file is missing -> no description (requirement stays unverified), no FileNotFoundError")

        import main as agent_main
        with Env():
            saved = config.DATASET
            config.DATASET = tmp / "nowhere"
            try:
                rc = agent_main.main(["--input", "sample", "--out", str(tmp / "o.csv")])
            finally:
                config.DATASET = saved
        assert rc == 2 and not (tmp / "o.csv").exists()
        ok("dataset folder missing -> clear message, exit 2, nothing written")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("JSON checks:")
    test_json_checks()
    print("invalid answers:")
    test_invalid_answers()
    print("combined calls:")
    test_combined_calls()
    test_call_count_on_samples()
    print("checkpoints:")
    test_checkpoint_after_interrupt()
    test_checkpoint_after_pause()
    print("files:")
    test_files()
    print("all resilience tests passed")

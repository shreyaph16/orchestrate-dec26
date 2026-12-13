"""Campaign-planning agent: run every marketing request and write output.csv.

    python3 code/main.py                      # 500 scored requests -> ./output.csv
    python3 code/main.py --input sample       # 37 sample requests -> code/traces/sample/output.csv
    python3 code/main.py --cases case_36,case_59 --workers 4
    python3 code/main.py --fresh              # ignore the checkpoint and run every request again

A run resumes from code/traces/<run>/checkpoint.jsonl: requests already finished are not run again.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from agent.backends import CredentialError  # noqa: E402
from agent.checkpoint import Checkpoint, is_provisional  # noqa: E402
from agent.data import DataStore  # noqa: E402
from agent.llm import LLM, USAGE  # noqa: E402
from agent.pipeline import Agent  # noqa: E402
from agent.validator import OUTPUT_COLUMNS  # noqa: E402

INPUTS = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}
EXIT_PAUSED = 3


def say(msg: str):
    sys.stderr.write(msg + "\n")  # one write, so lines from parallel requests do not interleave
    sys.stderr.flush()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=INPUTS, default="scored")
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4, help="requests prepared in parallel within a batch")
    ap.add_argument("--batch-size", type=int, default=config.CASE_BATCH,
                    help="requests processed and checkpointed together")
    ap.add_argument("--fresh", action="store_true", help="ignore the checkpoint and run every request again")
    ap.add_argument("--out", help="output CSV path")
    args = ap.parse_args(argv)

    problem = config.check_dataset()
    if problem:
        say(problem)
        return 2
    store = DataStore()
    try:
        llm = LLM()
    except CredentialError as e:
        say(str(e))
        return 2
    agent = Agent(store, llm)
    reqs = store.load_requests(INPUTS[args.input])
    if args.cases:
        want = set(args.cases.split(","))
        reqs = [r for r in reqs if r["case_id"] in want]
    if args.limit:
        reqs = reqs[: args.limit]

    run_dir = config.TRACE_DIR / args.input
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (config.OUTPUT_CSV if args.input == "scored" else run_dir / "output.csv")
    say(llm.describe())
    if llm.available():
        problem = llm.preflight()
        if problem:
            c = llm.credentials
            say(f"Cannot start with the {c.provider} key from {c.source} ({c.reason}): {problem}\n"
                f"If this is the wrong provider, set provider in code/config.py or CAMPAIGN_AGENT_PROVIDER.")
            return 2

    ckpt = Checkpoint(run_dir / "checkpoint.jsonl", mode="model" if llm.available() else "rules", fresh=args.fresh)
    results: dict[str, tuple[dict, dict]] = {}
    for r in reqs:
        e = ckpt.done(r)
        if e:
            results[r["case_id"]] = (e["row"], e["trace"])
    todo = [r for r in reqs if r["case_id"] not in results]
    history = run_dir / "usage_history.jsonl"
    if args.fresh or not results:
        history.unlink(missing_ok=True)  # usage totals cover the sessions that produced this output
    say(f"requests: {len(reqs)} | already done (checkpoint): {len(results)} | to run: {len(todo)} | "
        f"batches of {args.batch_size} | output: {out_path}")

    t0 = time.time()
    interrupted = False
    try:
        if todo and llm.available():
            agent.prime(todo, workers=args.workers, say=say)
        size = max(1, args.batch_size)
        for k in range(0, len(todo), size):
            if llm.paused:
                break
            batch = todo[k:k + size]
            for req, (row, trace) in zip(batch, agent.run_batch(batch, workers=args.workers)):
                results[req["case_id"]] = (row, trace)
                ckpt.save(req, row, trace)
            done_now = sum(1 for r in todo if r["case_id"] in results)
            fb = sum(USAGE.fallbacks.values())
            say(f"progress: {done_now}/{len(todo)} requests, {time.time() - t0:.0f}s"
                + (f", {fb} model steps used rule fallbacks" if fb else ""))
    except KeyboardInterrupt:
        interrupted = True
        llm.pause("interrupted (Ctrl+C)")
        say("interrupted: finished requests are saved in the checkpoint")

    # Requests not run (paused or interrupted) get a provisional rules-only plan, so output.csv is
    # always complete; the next run redoes them with the model.
    left = [r for r in reqs if r["case_id"] not in results]
    if left:
        say(f"{len(left)} requests not run with the model ({llm.paused or 'stopped'}); "
            "writing rules-only plans for them now and running them again next time")
        rules_agent = Agent(store, LLM.disabled())
        for req, (row, trace) in zip(left, rules_agent.run_batch(left, workers=1)):
            trace["model_calls"] = [{"purpose": "all", "source": "rules", "retry": True,
                                     "reason": f"not run: {llm.paused or 'stopped'}"}]
            results[req["case_id"]] = (row, trace)

    ordered = [results[r["case_id"]] for r in reqs]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")  # LF, as the contract requires
        w.writeheader()
        for row, _ in ordered:
            w.writerow({c: row[c] for c in OUTPUT_COLUMNS})
    with open(run_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for _, tr in ordered:
            f.write(json.dumps(tr, default=str) + "\n")

    session = {"requests_run": len(todo) - len(left), "seconds": round(time.time() - t0, 1),
               "model_available": llm.available(), **USAGE.to_dict()}
    with open(history, "a", encoding="utf-8") as f:
        f.write(json.dumps(session) + "\n")
    usage = combine_usage(history, len(reqs))
    (run_dir / "usage.json").write_text(json.dumps(usage, indent=2), encoding="utf-8")

    errors = sum(1 for _, tr in ordered if tr.get("error"))
    flagged = sum(1 for _, tr in ordered if any(i["severity"] == "error" for i in tr.get("issues", [])))
    provisional = sum(1 for _, tr in ordered if is_provisional(tr))
    say(f"done: {len(ordered)} plans ({len(ordered) - provisional} final, {provisional} provisional), "
        f"{errors} crashed, {flagged} with validator errors, {session['seconds']}s this session")
    if llm.available():
        used = sorted({e["model"] for _, tr in ordered for e in tr.get("model_calls", []) if e.get("model")})
        say(f"models used: {', '.join(used) or 'none'}")
    if provisional:
        say(f"{provisional} plans are provisional (a model step used the rules because of a rate limit, quota or "
            f"pause{': ' + llm.paused if llm.paused else ''}). Run the same command again to finish them: "
            "finished requests and saved model answers are reused.")
    if interrupted:
        return 130
    return EXIT_PAUSED if llm.paused and provisional else 0


def combine_usage(history: Path, n_requests: int) -> dict:
    """Usage summed over the sessions recorded since the checkpoint started."""
    sessions = [json.loads(x) for x in history.read_text(encoding="utf-8").splitlines() if x.strip()]
    out = {"requests": n_requests, "sessions": len(sessions), "seconds": round(sum(s["seconds"] for s in sessions), 1),
           "model_available": any(s.get("model_available") for s in sessions),
           "by_model": {}, "by_purpose": {}, "unavailable": {}, "fallbacks": {}, "fallback_reasons": {}}
    for s in sessions:
        for m, v in s.get("by_model", {}).items():
            d = out["by_model"].setdefault(m, {k: 0 for k in v} | {"provider": v.get("provider")})
            for k, x in v.items():
                if isinstance(x, (int, float)) and k != "provider":
                    d[k] = round(d.get(k, 0) + x, 6)
        for p, v in s.get("by_purpose", {}).items():
            d = out["by_purpose"].setdefault(p, {"calls": 0, "input": 0, "output": 0})
            for k in d:
                d[k] += v.get(k, 0)
        for m, kinds in s.get("unavailable", {}).items():
            d = out["unavailable"].setdefault(m, {})
            for k, x in kinds.items():
                d[k] = d.get(k, 0) + x
        for key in ("fallbacks", "fallback_reasons"):
            for k, x in s.get(key, {}).items():
                out[key][k] = out[key].get(k, 0) + x
    return out


if __name__ == "__main__":
    sys.exit(main())

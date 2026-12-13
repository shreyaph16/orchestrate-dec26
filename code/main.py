"""Campaign-planning agent: run every marketing request and write output.csv.

    python3 code/main.py                      # 500 scored requests -> ./output.csv
    python3 code/main.py --input sample       # 37 sample requests -> code/traces/sample/output.csv
    python3 code/main.py --cases case_36,case_59 --workers 4
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402
from agent.data import DataStore  # noqa: E402
from agent.backends import CredentialError  # noqa: E402
from agent.llm import LLM, USAGE  # noqa: E402
from agent.pipeline import Agent  # noqa: E402
from agent.validator import OUTPUT_COLUMNS  # noqa: E402

INPUTS = {"scored": "marketing_requests.csv", "sample": "sample_marketing_requests.csv"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=INPUTS, default="scored")
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", help="output CSV path")
    args = ap.parse_args(argv)

    store = DataStore()
    try:
        llm = LLM()
    except CredentialError as e:
        print(str(e), file=sys.stderr)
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
    print(llm.describe(), file=sys.stderr)
    if llm.available():
        problem = llm.preflight()
        if problem:
            c = llm.credentials
            print(f"The {c.provider} backend rejected the key from {c.source} ({c.reason}): {problem}\n"
                  f"If this is the wrong provider, set provider in code/config.py or CAMPAIGN_AGENT_PROVIDER.",
                  file=sys.stderr)
            return 2
    print(f"requests: {len(reqs)} | output: {out_path}", file=sys.stderr)

    t0 = time.time()

    def run_one(req):
        try:
            return agent.run(req)
        except Exception as e:  # a failed case must still yield a valid, empty plan
            import traceback
            row = {c: "[]" for c in OUTPUT_COLUMNS if c.endswith("_json")}
            row.update(case_id=req["case_id"], unallocated_budget_usd=float(req["budget_usd"]),
                       rationale=f"No plan: the agent failed on this request ({type(e).__name__}). Budget left unallocated.")
            return row, {"case_id": req["case_id"], "error": traceback.format_exc(), "steps": [], "issues": []}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_one, reqs))

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        w.writeheader()
        for row, _ in results:
            w.writerow({c: row[c] for c in OUTPUT_COLUMNS})
    with open(run_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        for _, tr in results:
            f.write(json.dumps(tr, default=str) + "\n")
    usage = {"requests": len(reqs), "seconds": round(time.time() - t0, 1), "model_available": llm.available(),
             **USAGE.to_dict()}
    (run_dir / "usage.json").write_text(json.dumps(usage, indent=2))
    errors = sum(1 for _, tr in results if tr.get("error"))
    flagged = sum(1 for _, tr in results if any(i["severity"] == "error" for i in tr.get("issues", [])))
    print(f"done: {len(results)} plans, {errors} crashed, {flagged} with validator errors, {usage['seconds']}s",
          file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())

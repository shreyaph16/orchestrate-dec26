"""Evaluator for the campaign-planning agent.

    python3 code/evaluation/main.py --run sample   # score sample run against worked plans
    python3 code/evaluation/main.py --run scored   # verdicts for the 500 scored requests

For every case it reviews the agent's trace and output on three axes:
  Evidence  - right brief and scopes retrieved, cutoff respected, citations exist and were visible
  Reasoning - decision metrics recompute from the cited records; comparisons/tests are well formed,
              address the question, and carry cost/timing when the request prices them
  Decision  - plan follows the objective; eligibility, caps, budget and the secondary limit hold
With gold plans (sample run) it also measures agreement on allocations, metrics and evidence.
An optional LLM judge (when a key is configured) checks prose claims against the fact sheet.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import config  # noqa: E402
from agent.backends import CredentialError  # noqa: E402
from agent.llm import LLM, USAGE  # noqa: E402

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
        "answers_question": {"type": "boolean"},
        "comment": {"type": "string"},
    },
    "required": ["unsupported_claims", "answers_question", "comment"],
    "additionalProperties": False,
}
JUDGE_SYSTEM = (
    "You review a marketing budget plan against the computed evidence it was built from. List every claim in the "
    "rationale, findings, decision rules or creative recommendations that the evidence does not support (wrong "
    "number, crediting a creative element the comparison did not isolate, citing a detail not in the media "
    "description, using a pending result as settled). Say whether the plan answers the client's question. "
    "JSON only."
)


def load_csv(path):
    if not Path(path).is_file():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["case_id"]: r for r in csv.DictReader(f)}


def j(s):
    try:
        return json.loads(s) if s else []
    except json.JSONDecodeError:
        return None


def alloc_set(row):
    return sorted((a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                  for a in (j(row["allocations_json"]) or []))


def review_case(row, trace, req, gold=None, judge=None):
    checks = {"evidence": [], "reasoning": [], "decision": []}
    add = lambda axis, ok, msg: checks[axis].append((ok, msg))
    steps = {s["step"]: s for s in trace.get("steps", [])}
    if trace.get("error"):
        add("decision", False, "agent crashed: " + trace["error"].strip().splitlines()[-1])
        return _verdict(checks), checks, {}

    # ---- Evidence
    ret = steps.get("retrieve_evidence", {})
    log = " ".join(ret.get("log", []))
    add("evidence", "brief" in log and "missing" not in log, "campaign brief retrieved")
    add("evidence", "scopes=0" not in log, "case scopes retrieved")
    issues = trace.get("issues", [])
    ref_errors = [i for i in issues if i["check"] == "evidence_ref" and i["severity"] == "error"]
    late = [i for i in issues if i["check"] == "evidence_ref" and i["severity"] == "warning"]
    add("evidence", not ref_errors, f"all cited sources exist ({len(ref_errors)} unknown)")
    add("evidence", not late, f"no post-cutoff source used as settled ({len(late)} flagged)")
    pend = ret.get("pending", [])
    metrics = j(row["decision_metrics_json"]) or []
    if pend:
        add("evidence", any(m["secondary"]["status"] == "pending" or m["primary"]["status"] == "pending" for m in metrics)
            or not metrics, f"pending reports surfaced as pending ({len(pend)} at cutoff)")

    # ---- Reasoning
    bad = []
    for m in metrics:
        p, s, n = m["primary"], m.get("spend_usd"), m.get("qualifying_outcomes")
        if p["status"] == "confirmed" and p["name"] == "cost_per_outcome" and n:
            if abs(round(s / n, 2) - p["value"]) > 0.011:
                bad.append(f"{m['ad_variant_id']}/{m['scope']['scope_id']} cost {p['value']} != {s}/{n}")
        sec = m["secondary"]
        if sec["status"] == "confirmed" and sec["value"] is not None:
            ok = sec["value"] <= sec["limit"] + 1e-9 if sec["operator"] == "<=" else sec["value"] >= sec["limit"] - 1e-9
            if ok != sec["meets_limit"]:
                bad.append(f"{m['ad_variant_id']} meets_limit inconsistent")
    add("reasoning", not bad, "decision metrics recompute from records" + (f": {bad[:2]}" if bad else ""))
    comps = j(row["comparisons_json"]) or []
    spec = steps.get("parse_request", {}).get("spec", {})
    asks = set(spec.get("asks", []))
    completed = [c for c in steps.get("comparisons", {}).get("completed", []) if c["status"] == "analyzed"]
    if completed:
        add("reasoning", any(c["status"] == "analyzed" for c in comps), "completed comparison reported with both arms")
    if "proposed_test" in asks:
        prop = [c for c in comps if c["status"] == "proposed"]
        add("reasoning", bool(prop) and all(c.get("decision_rule") and c.get("held_fixed") for c in prop),
            "proposed test names arms, fixed factors and a decision rule")
        if spec.get("test_media_per_arm_usd") is not None:
            add("reasoning", bool(prop) and "estimated_cost_usd" in prop[0] and "fits_budget" in prop[0],
                "test cost compared with post-rollout balance")
        if spec.get("test_result_needed_by"):
            add("reasoning", bool(prop) and "fits_deadline" in prop[0], "test timing checked against the review date")
    if "timestamp_citation" in asks:
        add("reasoning", any(r.get("reference") for r in j(row["creative_recommendations_json"]) or []),
            "creative claim cites a timestamp, image detail or copy line")
    if judge:
        add("reasoning", not judge["unsupported_claims"], "LLM judge: claims supported by evidence"
            + (f" ({judge['unsupported_claims'][:2]})" if judge["unsupported_claims"] else ""))
        add("reasoning", judge["answers_question"], "LLM judge: answers the client's question")

    # ---- Decision
    errs = [i for i in issues if i["severity"] == "error" and i["check"] != "evidence_ref"]
    add("decision", not errs, "budget, eligibility, caps and secondary limit respected"
        + (f": {[e['detail'] for e in errs[:2]]}" if errs else ""))
    total = sum(a[2] for a in alloc_set(row))
    add("decision", abs(total + float(row["unallocated_budget_usd"]) - float(req["budget_usd"])) < 0.011,
        "unallocated budget = budget - rollout allocations")

    gold_stats = {}
    if gold:
        ga, ma = alloc_set(gold), alloc_set(row)
        gold_stats["alloc_exact"] = ga == ma
        gold_stats["unalloc_match"] = abs(float(gold["unallocated_budget_usd"]) - float(row["unallocated_budget_usd"])) < 0.011
        gm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in j(gold["decision_metrics_json"]) or []}
        mm = {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in metrics}
        both = set(gm) & set(mm)
        agree = sum(1 for k in both if _close(gm[k]["primary"].get("value"), mm[k]["primary"].get("value"))
                    and _close(gm[k]["secondary"].get("value"), mm[k]["secondary"].get("value"))
                    and gm[k]["secondary"].get("meets_limit") == mm[k]["secondary"].get("meets_limit"))
        gold_stats["metric_agreement"] = (agree, len(both), len(gm))
        gref = {r["source_id"] for r in j(gold["evidence_refs_json"]) or []}
        mref = {r["source_id"] for r in j(row["evidence_refs_json"]) or []}
        gold_stats["evidence_recall"] = (len(gref & mref), len(gref))
        gc = {(c["status"], c.get("comparison_id")) for c in j(gold["comparisons_json"]) or []}
        mc = {(c["status"], c.get("comparison_id")) for c in comps}
        gold_stats["comparison_match"] = gc <= mc
        add("decision", gold_stats["alloc_exact"], "allocation matches the worked plan")
    return _verdict(checks), checks, gold_stats


def _close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) < 0.011


def _verdict(checks):
    dec = all(ok for ok, _ in checks["decision"])
    rest = all(ok for ax in ("evidence", "reasoning") for ok, _ in checks[ax])
    return "PASS" if dec and rest else ("PARTIAL" if dec else "FAIL")


def run_judge(llm, row, trace):
    facts = {s["step"]: s for s in trace.get("steps", [])}
    payload = {"question": facts.get("parse_request", {}).get("spec", {}).get("question"),
               "evidence": {"metrics": json.loads(row["decision_metrics_json"]),
                            "completed_comparisons": facts.get("comparisons", {}).get("completed"),
                            "creative": facts.get("inspect_creative", {}).get("findings", {}).get("best_segment_by_ad"),
                            "media": facts.get("inspect_creative", {}).get("findings", {}).get("descriptions")},
               "plan": {k: row[k] for k in ("allocations_json", "creative_recommendations_json", "comparisons_json", "rationale")}}
    return llm.json(purpose="eval_judge", system=JUDGE_SYSTEM, user=json.dumps(payload, default=str),
                    schema=JUDGE_SCHEMA, model="small", effort="medium")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", choices=["scored", "sample"], default="scored")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args(argv)

    problem = config.check_dataset()
    if problem:
        print(problem, file=sys.stderr)
        return 2
    run_dir = config.TRACE_DIR / args.run
    out_csv = config.OUTPUT_CSV if args.run == "scored" else run_dir / "output.csv"
    reqs = load_csv(config.DATASET / ("marketing_requests.csv" if args.run == "scored" else "sample_marketing_requests.csv"))
    rows = load_csv(out_csv)
    traces = {}
    if not (run_dir / "traces.jsonl").exists() or not out_csv.exists():
        hint = "python3 code/main.py" + (" --input sample" if args.run == "sample" else "")
        print(f"No {args.run} run found ({run_dir / 'traces.jsonl'}). Run `{hint}` first.", file=sys.stderr)
        return 1
    with open(run_dir / "traces.jsonl", encoding="utf-8") as f:
        for line in f:
            t = json.loads(line)
            traces[t["case_id"]] = t
    golds = load_csv(config.DATASET / "sample_output.csv") if args.run == "sample" else {}
    try:
        llm = LLM()
    except CredentialError as e:
        print(f"{e}\nRunning without the LLM judge.", file=sys.stderr)
        llm = None
    use_judge = llm is not None and llm.available() and not args.no_judge
    if use_judge and llm.preflight():
        print("model key did not work; running without the LLM judge", file=sys.stderr)
        use_judge = False

    results = []
    for cid in sorted(reqs, key=lambda c: int(c.split("_")[1])):
        row = rows.get(cid)
        if row is None:
            results.append((cid, "FAIL", {"decision": [(False, "no output row")]}, {}))
            continue
        judge = run_judge(llm, row, traces.get(cid, {})) if use_judge else None
        v, checks, gs = review_case(row, traces.get(cid, {}), reqs[cid], golds.get(cid), judge)
        results.append((cid, v, checks, gs))

    # header checks on the whole file
    with open(out_csv, encoding="utf-8-sig") as f:
        header = f.readline().strip()
    contract = config.DATASET / "output.csv"
    expected = contract.read_text(encoding="utf-8-sig").strip().splitlines()[0] if contract.is_file() else header

    lines = [f"# Evaluation ({args.run} run)", ""]
    counts = {k: sum(1 for r in results if r[1] == k) for k in ("PASS", "PARTIAL", "FAIL")}
    lines += [f"- Output header matches contract: **{header == expected}**",
              f"- Rows: {len(rows)} for {len(reqs)} requests (missing: {len(set(reqs) - set(rows))})",
              f"- Verdicts: PASS {counts['PASS']}, PARTIAL {counts['PARTIAL']}, FAIL {counts['FAIL']}",
              f"- LLM claim judge: {'on' if use_judge else 'off (no API key or --no-judge)'}",
              f"- Requests where a model step fell back to the deterministic rules (rate limits, overload or "
              f"quota): {sum(1 for t in traces.values() if any(e.get('source') == 'rules' for e in t.get('model_calls', [])))}",
              ""]
    if golds:
        n = len(results)
        ex = sum(1 for r in results if r[3].get("alloc_exact"))
        un = sum(1 for r in results if r[3].get("unalloc_match"))
        ag = [r[3]["metric_agreement"] for r in results if r[3].get("metric_agreement")]
        rc = [r[3]["evidence_recall"] for r in results if r[3].get("evidence_recall")]
        cm = sum(1 for r in results if r[3].get("comparison_match"))
        lines += ["## Agreement with worked sample plans", "",
                  f"- Allocations exactly matching: {ex}/{n}",
                  f"- Unallocated budget matching: {un}/{n}",
                  f"- Decision metrics agreeing (shared ad/scope pairs): {sum(a for a, _, _ in ag)}/{sum(b for _, b, _ in ag)} "
                  f"(gold lists {sum(c for _, _, c in ag)})",
                  f"- Evidence recall vs gold citations: {sum(a for a, _ in rc)}/{sum(b for _, b in rc)}",
                  f"- Comparisons (analyzed ids / proposed) covering gold: {cm}/{n}", ""]
    lines += ["## Verdicts by case", "", "Each verdict reviews evidence retrieval, reasoning and the final decision. "
              "PASS: all checks hold. PARTIAL: decision is valid but an evidence or reasoning check failed. "
              "FAIL: a decision check failed.", ""]
    for cid, v, checks, gs in results:
        failed = [f"{ax}: {msg}" for ax, cs in checks.items() for ok, msg in cs if not ok]
        passed = sum(1 for cs in checks.values() for ok, _ in cs if ok)
        total = sum(len(cs) for cs in checks.values())
        reason = "; ".join(failed) if failed else "all checks hold"
        lines.append(f"- **{cid}** — {v} ({passed}/{total} checks). {reason}")
    out = HERE / ("evaluation.md" if args.run == "scored" else f"evaluation_{args.run}.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_usage_report(run_dir)
    print(f"wrote {out}: {counts}", file=sys.stderr)


def write_usage_report(run_dir: Path):
    path = run_dir / "usage.json"
    u = (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else
         {"requests": 0, "seconds": 0, "model_available": False})
    ev_usage = USAGE.to_dict()
    n = u["requests"] or 1
    sessions = u.get("sessions", 1)
    lines = ["# Token usage and cost", "", f"Run: `{run_dir.name}` — {u['requests']} requests, {u['seconds']}s wall time"
             + (f" over {sessions} sessions (resumed from the checkpoint)." if sessions > 1 else "."),
             f"Model calls available: {u['model_available']}. Prices: USD per 1M tokens from `code/config.py`.", "",
             "| Phase | Provider | Model | Calls (cache hits) | Input tokens | Output tokens | Cache read | Cost (USD) |",
             "|---|---|---|---|---|---|---|---|"]
    tot = {"calls": 0, "input": 0, "output": 0, "cost": 0.0}
    for phase, data in (("agent", u.get("by_model", {})), ("evaluator", ev_usage["by_model"])):
        for model, m in data.items():
            lines.append(f"| {phase} | {m.get('provider', 'Anthropic')} | {model} | {m['calls']} ({m['cached_hits']}) | {m['input']:,} | "
                         f"{m['output']:,} | {m['cache_read']:,} | {m['cost_usd']:.4f} |")
            tot["calls"] += m["calls"]; tot["input"] += m["input"]; tot["output"] += m["output"]; tot["cost"] += m["cost_usd"]
    if tot["calls"] == 0:
        lines.append("| — | — | none (deterministic fallbacks) | 0 | 0 | 0 | 0 | 0 |")
    tt = tot["input"] + tot["output"]
    lines += ["", f"- Total model calls: {tot['calls']}",
              f"- Total tokens: {tt:,} (input {tot['input']:,}, output {tot['output']:,})",
              f"- Average tokens per request: {tt / n:,.0f}",
              f"- Estimated total cost: ${tot['cost']:.4f}",
              f"- Estimated cost per request: ${tot['cost'] / n:.5f}", "",
              "Calls by purpose (agent run):", ""]
    for p, m in u.get("by_purpose", {}).items():
        lines.append(f"- {p}: {m['calls']} calls, {m['input']:,} in / {m['output']:,} out")
    if u.get("unavailable"):
        lines += ["", "Model failovers (agent run): times each model was unavailable and the next model in its "
                  "route list was tried.", ""]
        for model, kinds in u["unavailable"].items():
            lines.append(f"- {model}: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    if u.get("fallbacks"):
        lines += ["", "Model steps answered by the deterministic rules because no model could answer:", ""]
        for p, k in u["fallbacks"].items():
            lines.append(f"- {p}: {k}")
        for r, k in u.get("fallback_reasons", {}).items():
            lines.append(f"  - reason: {r} ({k})")
    name = "usage_report.md" if run_dir.name == "scored" else f"usage_report_{run_dir.name}.md"
    (HERE / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())

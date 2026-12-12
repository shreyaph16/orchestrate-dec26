"""Deterministic checks on a finished plan. Returns a list of issues
(each {"severity": "error"|"warning", "check": ..., "detail": ...})."""
from __future__ import annotations

import re

OUTPUT_COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                  "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
STATUSES = {"confirmed", "pending", "unavailable", "partial_window", "projected"}


def validate(row: dict, spec, ev, alloc, pairs) -> list[dict]:
    issues = []
    err = lambda c, d: issues.append({"severity": "error", "check": c, "detail": d})
    warn = lambda c, d: issues.append({"severity": "warning", "check": c, "detail": d})

    for col in OUTPUT_COLUMNS:
        if col not in row:
            err("schema", f"missing column {col}")
    for col in [c for c in OUTPUT_COLUMNS if c.endswith("_json")]:
        v = row.get(col)
        if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
            err("schema", f"{col} must be an array of objects")

    allocs = row.get("allocations_json", [])
    total = sum(a["allocation_usd"] for a in allocs)
    if total > spec.budget_usd + 0.01:
        err("budget", f"allocated {total} exceeds budget {spec.budget_usd}")
    if abs(spec.budget_usd - total - (row.get("unallocated_budget_usd") or 0)) > 0.01:
        err("budget", f"unallocated {row.get('unallocated_budget_usd')} != budget - allocations ({spec.budget_usd - total:.2f})")

    scope_by_id = {s["scope_id"]: s for s in ev.scopes}
    pair_by = {(p.scope_id, p.ad_id): p for p in pairs}
    per_scope = {}
    for a in allocs:
        sid, ad, amt = a["scope"]["scope_id"], a["ad_variant_id"], a["allocation_usd"]
        if amt <= 0:
            err("allocation", f"non-positive allocation {ad}/{sid}")
        s = scope_by_id.get(sid)
        if s is None:
            err("eligibility", f"{sid} is not a scope of {spec.case_id}")
            continue
        if s["eligible"] != 1:
            err("eligibility", f"{sid} is not eligible")
        per_scope[sid] = per_scope.get(sid, 0) + amt
        lim = alloc.limits.get(f"{sid}|{ad}", {})
        if lim.get("max_spend") is not None and amt > lim["max_spend"] + 0.01:
            err("ad_limit", f"{ad}/{sid} {amt} exceeds {lim['limit_id']} {lim['max_spend']}")
        p = pair_by.get((sid, ad))
        if p is None:
            err("evidence", f"{ad}/{sid} funded without delivery evidence")
        else:
            if p.meets_limit is not True:
                err("secondary_limit", f"{ad}/{sid} funded but secondary meets_limit={p.meets_limit}")
            if p.primary_status != "confirmed":
                err("primary", f"{ad}/{sid} funded on {p.primary_status} primary")
            if spec.min_confirmed_outcomes and (p.outcomes or 0) < spec.min_confirmed_outcomes:
                err("min_outcomes", f"{ad}/{sid} has {p.outcomes} < {spec.min_confirmed_outcomes}")
    for sid, amt in per_scope.items():
        cap = scope_by_id[sid]["max_spend_usd"]
        if cap is not None and amt > cap + 0.01:
            err("scope_cap", f"{sid} total {amt} exceeds scope cap {cap}")
    if alloc.shared_cap:
        sh = sum(a["allocation_usd"] for a in allocs if a["ad_variant_id"] in alloc.shared_cap["ad_ids"])
        if sh > alloc.shared_cap["amount_usd"] + 0.01:
            err("shared_cap", f"shared-cap ads total {sh} > {alloc.shared_cap['amount_usd']}")

    for m in row.get("decision_metrics_json", []):
        for k in ("primary", "secondary"):
            if m.get(k, {}).get("status") not in STATUSES:
                err("schema", f"bad status in decision metric {m.get('ad_variant_id')}")
        s = m.get("secondary", {})
        if s.get("status") != "confirmed" and s.get("meets_limit") is not None:
            err("secondary_limit", f"meets_limit must be null when secondary is {s.get('status')}")

    # Evidence references must exist and be visible (or explicitly pending) at the cutoff.
    known = _known_ids(ev, spec)
    for r in row.get("evidence_refs_json", []):
        sid = r.get("source_id")
        if sid not in known:
            err("evidence_ref", f"unknown source {sid}")
        elif known[sid] == "future":
            warn("evidence_ref", f"{sid} was reported after the cutoff; cite only as arriving later")

    for c in row.get("comparisons_json", []):
        for k in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(k), list) or not all(isinstance(x, str) for x in c[k]):
                err("schema", f"comparison {k} must be a list of strings")
        if c.get("status") == "proposed" and not c.get("decision_rule"):
            err("comparison", "proposed test lacks a decision rule")
        if c.get("status") == "analyzed" and not c.get("finding"):
            err("comparison", "analyzed comparison lacks a finding")
    if "proposed_test" in spec.asks and not any(c.get("status") == "proposed" for c in row.get("comparisons_json", [])):
        warn("coverage", "request asks for a test but none is proposed")
    if "timestamp_citation" in spec.asks and not any(r.get("reference") for r in row.get("creative_recommendations_json", [])):
        warn("coverage", "request asks for a timestamp/image/copy citation but none is given")

    # Numbers in the rationale should trace back to the plan's facts.
    facts = _fact_numbers(row, spec)
    for n in re.findall(r"\$?(\d+(?:\.\d+)?)%?", row.get("rationale", "")):
        v = float(n)
        if v > 31 and not any(abs(v - f) < 0.011 for f in facts):
            warn("claim_number", f"rationale number {n} not found in computed facts")
    return issues


def _known_ids(ev, spec):
    ids = {spec.case_id: "visible", spec.campaign_id: "visible"}
    for s in ev.scopes:
        ids[s["scope_id"]] = "visible"
    for d in ev.deliveries:
        ids[d["delivery_id"]] = d["status"]
    for col, key in ((ev.outcomes, "report_id"), (ev.secondaries, "report_id"), (ev.limits, "limit_id"),
                     (ev.segments, "segment_report_id")):
        for r in col:
            ids[r[key]] = r["status"]
    for a in ev.ab_rows:
        ids[a["comparison_id"]] = a["status"]
        ids[a["arm_id"]] = a["status"]
    for a in ev.ads:
        ids[a] = "visible"
    return ids


def _fact_numbers(row, spec):
    import json
    nums = set()
    blob = json.dumps({k: v for k, v in row.items() if k != "rationale"})
    for n in re.findall(r"-?\d+(?:\.\d+)?", blob):
        nums.add(abs(float(n)))
    nums |= {spec.budget_usd, spec.secondary_limit_pct}
    # differences and headroom derived from facts
    base = list(nums)
    for a in base[:200]:
        nums.add(round(abs(spec.secondary_limit_pct - a), 2))
    return nums

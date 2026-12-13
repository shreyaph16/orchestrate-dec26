"""Prose fields: rationale, creative recommendations and comparison write-ups.

Numbers come from the computed fact sheet; the model words them and chooses
what to test. Proposed-test cost and timing fields are filled by code after
the model responds, so the model cannot change them.
"""
from __future__ import annotations

import config


WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "creative_recommendations": {"type": "array", "items": {"type": "object", "properties": {
            "ad_variant_id": {"type": ["string", "null"]},
            "element": {"type": "string"},
            "proposed_change": {"type": "string"},
            "reference": {"type": ["string", "null"]},
            "reason": {"type": "string"},
            "source_id": {"type": ["string", "null"]}},
            "required": ["ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id"],
            "additionalProperties": False}},
        "analyzed": {"type": "array", "items": {"type": "object", "properties": {
            "comparison_id": {"type": "string"},
            "varied": {"type": "array", "items": {"type": "string"}},
            "held_fixed": {"type": "array", "items": {"type": "string"}},
            "finding": {"type": "string"}},
            "required": ["comparison_id", "varied", "held_fixed", "finding"], "additionalProperties": False}},
        "proposed": {"type": "array", "items": {"type": "object", "properties": {
            "arms": {"type": "array", "items": {"type": "string"}},
            "varied": {"type": "array", "items": {"type": "string"}},
            "held_fixed": {"type": "array", "items": {"type": "string"}},
            "decision_rule": {"type": "string"}},
            "required": ["arms", "varied", "held_fixed", "decision_rule"], "additionalProperties": False}},
    },
    "required": ["rationale", "creative_recommendations", "analyzed", "proposed"],
    "additionalProperties": False,
}

WRITE_SYSTEM = """You are a performance-marketing strategist writing a budget plan for a client.
You receive a fact sheet computed from the client's records. The allocation, metrics and test
costs are final: do not change, recompute or contradict them. Your job:

1. rationale: 2-4 plain sentences on how the plan fits the client's goal, budget and secondary
   limit. Explain unallocated money and what evidence would change the plan. Answer the specific
   question asked. Only use numbers that appear in the fact sheet.
2. analyzed: for each completed comparison in the fact sheet, list what varied, what was held
   fixed, and a finding that reports both arms' primary and secondary results, which arms met the
   limit, and whether the result changes the recommendation. Credit a specific creative element
   only if the comparison isolates it (all else held fixed, randomized, uncontaminated arms).
3. proposed: if the request asks for a test, or more evidence would change the decision, propose
   exactly one A/B test: short arm names, one varied element, what is held fixed, and a decision
   rule on BOTH the primary metric and the secondary limit after both arms settle. Otherwise [].
4. creative_recommendations: keep/edit/make recommendations only where the request asks or the
   evidence supports one. Cite the exact timestamp (mm:ss–mm:ss from the start of the original
   video), frame/image detail, or line of copy in `reference`, and the source id (e.g. a
   video-segment report, ad id) in `source_id`. Use only details present in the media
   descriptions, copy or segment data. A peer ad may inspire an idea but is a benchmark only when
   goal, audience and measurement window match.
Answer with JSON only."""


def fact_sheet(spec, row, pairs, alloc, comps, feas, creative, ev):
    scope_by_id = {s["scope_id"]: s for s in ev.scopes}
    return {
        "request": {"case_id": spec.case_id, "question": spec.question, "as_of": spec.as_of,
                    "budget_usd": spec.budget_usd, "objective": spec.objective, "success_event": spec.success_event,
                    "secondary": f"{spec.secondary_metric} {spec.secondary_operator} {spec.secondary_limit_pct}%",
                    "asks": spec.asks, "account_note": spec.account_note,
                    "min_confirmed_outcomes": spec.min_confirmed_outcomes},
        "brief_excerpt": (ev.brief or "")[:1500],
        "scopes": [{k: s[k] for k in ("scope_id", "region", "audience", "channel", "os", "language", "eligible", "max_spend_usd")}
                   for s in ev.scopes],
        "allocations": row["allocations_json"], "unallocated_budget_usd": row["unallocated_budget_usd"],
        "binding_constraints": [{"ad": a.ad_id, "scope": a.scope_id, "amount": a.amount, "bound_by": a.binding}
                                for a in alloc.allocations],
        "decision_metrics": row["decision_metrics_json"],
        "rejected_options": alloc.rejected,
        "pending_or_unavailable": [{"ad": p.ad_id, "scope": p.scope_id, "notes": p.notes[:4]} for p in pairs
                                   if p.outcome_status != "confirmed" or p.sec_status != "confirmed"],
        "completed_comparisons": comps,
        "test_feasibility": feas,
        "creative": {"ads": creative.get("ads"), "best_segments": creative.get("best_segment_by_ad"),
                     "media_descriptions": creative.get("descriptions"),
                     "segments": creative.get("segments", [])[:24]},
        "scope_regions": {sid: s["region"] for sid, s in scope_by_id.items()},
    }


def write_prose(llm, spec, row, pairs, alloc, comps, feas, creative, ev):
    """One plan's prose (single call; usually a cache hit when write_many() ran first)."""
    facts = fact_sheet(spec, row, pairs, alloc, comps, feas, creative, ev)
    out = None
    if llm.available():
        out = llm.json_batch(purpose="write_plan", system=WRITE_SYSTEM, items={"c": facts}, item_schema=WRITE_SCHEMA,
                             model="large", effort="medium", max_tokens_per_item=WRITE_TOKENS).get("c")
    return finish_prose(out, spec, row, alloc, comps, feas, creative)


WRITE_TOKENS = 5000  # output budget per plan, including the model's thinking


def write_many(llm, facts_by_id: dict, workers: int = 1, meta: dict | None = None) -> dict:
    """Write several plans in combined calls (config.WRITE_BATCH plans per call). Each plan's answer is
    checked and cached on its own; plans a combined answer misses are written one by one."""
    if not llm.available() or not facts_by_id:
        return {}
    return llm.json_batch(purpose="write_plan", system=WRITE_SYSTEM, items=facts_by_id, item_schema=WRITE_SCHEMA,
                          model="large", effort="medium", batch_size=config.WRITE_BATCH,
                          max_tokens_per_item=WRITE_TOKENS, workers=workers, meta=meta)


def finish_prose(out, spec, row, alloc, comps, feas, creative):
    """Merge the model's prose with code-computed fields, or use the template when there is none."""
    src = "llm"
    if out is None:
        out, src = _template(spec, row, alloc, comps, feas, creative), "template"
    return _merge(out, comps, feas), src


def _merge(out, comps, feas):
    comparisons = []
    arms_by_id = {c["comparison_id"]: c for c in comps if c["status"] == "analyzed"}
    for a in out.get("analyzed", []):
        c = arms_by_id.get(a["comparison_id"])
        if not c:
            continue
        comparisons.append({"status": "analyzed", "comparison_id": a["comparison_id"],
                            "arms": [x["arm_id"] for x in c["arms"]], "varied": a["varied"],
                            "held_fixed": a["held_fixed"], "finding": a["finding"],
                            "arm_results": [{k: x[k] for k in ("arm_id", "ad_id", "deliveries", "spend_usd",
                                             "qualifying_outcomes", "primary_value", "primary_status",
                                             "secondary_rate", "secondary_status", "meets_limit")} for x in c["arms"]]})
    for p in out.get("proposed", [])[:1]:
        item = {"status": "proposed", "comparison_id": None, "arms": p["arms"], "varied": p["varied"],
                "held_fixed": p["held_fixed"], "decision_rule": p["decision_rule"]}
        if feas:
            item.update(feas)
        comparisons.append(item)
    recs = [{k: v for k, v in r.items() if v is not None or k == "ad_variant_id"}
            for r in out.get("creative_recommendations", [])]
    return {"rationale": out["rationale"], "creative_recommendations_json": recs, "comparisons_json": comparisons}


def _template(spec, row, alloc, comps, feas, creative):
    """Deterministic wording when no model is configured."""
    sec = f"{spec.secondary_metric.replace('_', ' ')} {spec.secondary_operator} {spec.secondary_limit_pct:g}%"
    parts = []
    if alloc.allocations:
        funded = "; ".join(f"{a.ad_id} in {a.scope_id} ${a.amount:g} (bound by {a.binding})" for a in alloc.allocations)
        parts.append(f"Fund {funded}: the best confirmed {spec.objective.replace('_', ' ')} among options that "
                     f"meet {sec}.")
    else:
        parts.append(f"No option has a confirmed result that meets {sec} in an eligible scope, so nothing is funded.")
    if row["unallocated_budget_usd"]:
        parts.append(f"${row['unallocated_budget_usd']:g} stays unallocated because no further eligible, "
                     f"limit-passing room is supported by the evidence at {spec.as_of}.")
    rej = [r for r in alloc.rejected if any("pending" in x for x in r["reasons"])]
    if rej:
        parts.append("Pending results (" + ", ".join(f"{r['ad_id']} in {r['scope_id']}" for r in rej[:3]) +
                     ") could change the plan once they settle.")
    analyzed = []
    for c in comps:
        if c["status"] != "analyzed":
            continue
        desc = "; ".join(f"{a['arm_id']} ({a['ad_id']}) {a['qualifying_outcomes']} outcomes on ${a['spend_usd']:g}, "
                         f"{a['secondary_rate']}% {'meets' if a['meets_limit'] else 'misses' if a['meets_limit'] is False else 'unsettled vs'} limit"
                         for a in c["arms"])
        analyzed.append({"comparison_id": c["comparison_id"], "varied": [c["arms"][0]["changed_element"][:120] if c["arms"] else ""],
                         "held_fixed": [c["held_fixed_note"][:160] if c.get("held_fixed_note") else ""], "finding": desc})
    proposed = []
    if "proposed_test" in spec.asks:
        base = alloc.allocations[0].ad_id if alloc.allocations else (spec.named_ad_ids[:1] or ["current ad"])[0]
        proposed.append({"arms": [f"{base} current", f"{base} with one creative change"], "varied": ["one creative element"],
                         "held_fixed": ["audience", "placement", "offer", "CTA", "spend per arm", "dates"],
                         "decision_rule": f"Switch if the variant improves {spec.objective.replace('_', ' ')} and "
                                          f"{sec} holds after both arms settle."})
    recs = []
    for ad, s in creative.get("best_segment_by_ad", {}).items():
        if "creative_recommendation" in spec.asks or "timestamp_citation" in spec.asks:
            recs.append({"ad_variant_id": ad, "element": "video segment", "reference": s["window"],
                         "proposed_change": f"Test opening with the {s['window']} moment, which drew the most CTA clicks per playback.",
                         "reason": f"{s['cta_per_100_playbacks']} CTA clicks per 100 playbacks in that window.",
                         "source_id": s["segment_report_id"]})
    return {"rationale": " ".join(parts), "creative_recommendations": recs[:2], "analyzed": analyzed, "proposed": proposed}

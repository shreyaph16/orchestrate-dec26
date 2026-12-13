"""Deterministic metric computation per (scope, ad) pair."""
from __future__ import annotations

from dataclasses import dataclass, field

from .classify import Classifier
from .data import CaseEvidence
from .spec import RequestSpec


@dataclass
class PairMetrics:
    scope_id: str
    ad_id: str
    eligible: bool
    deliveries: list[str]
    spend_usd: float | None
    outcomes: int | None
    outcome_status: str
    outcome_refs: list[str]
    sec_num: int | None
    sec_den: int | None
    sec_rate: float | None
    sec_status: str
    sec_refs: list[str]
    meets_limit: bool | None
    primary_value: float | None = None
    primary_status: str = "unavailable"
    rank_key: float | None = None
    notes: list[str] = field(default_factory=list)
    excluded_deliveries: list[str] = field(default_factory=list)


def _latest(rows):
    return max(rows, key=lambda r: (r["reported_on"], r["report_id"])) if rows else None


def outcome_for_delivery(ev: CaseEvidence, did: str, spec: RequestSpec, clf: Classifier):
    rows = [o for o in ev.outcomes if o["delivery_id"] == did and o["event"] == spec.success_event
            and o["stage"] == "outcome"]
    if not rows:
        return None, "unavailable", [], ["no qualifying-outcome report"]
    notes, usable = [], []
    for r in rows:
        role = clf.outcome(r["measurement_definition"])["role"]
        r["_role"] = role
        if role == "non_qualifying":
            notes.append(f"{r['report_id']} ignored: {role}")
            continue
        usable.append(r)
    visible = [r for r in usable if r["status"] == "visible"]
    pending = [r for r in usable if r["status"] == "pending"]
    future = [r for r in usable if r["status"] == "future"]
    latest_vis = _latest(visible)
    latest_pend = _latest(pending)
    if latest_pend and (not latest_vis or latest_pend["reported_on"] >= latest_vis["reported_on"]):
        # A reconciliation is open and newer than the last settled count.
        return None, "pending", [latest_pend["report_id"]], notes + [f"{latest_pend['report_id']} pending until {latest_pend['settles_on']}"]
    if latest_vis:
        for f in future:
            notes.append(f"{f['report_id']} reported {f['reported_on']}, after cutoff")
        return latest_vis["count"], "confirmed", [latest_vis["report_id"]], notes
    if future:
        return None, "pending", [future[0]["report_id"]], notes + ["outcome report arrives after cutoff"]
    return None, "unavailable", [], notes


def secondary_for_delivery(ev: CaseEvidence, did: str, spec: RequestSpec):
    rows = [s for s in ev.secondaries if s["delivery_id"] == did and s["metric"] == spec.secondary_metric]
    if not rows:
        return None, None, "unavailable", [], ["no secondary report"]
    usable = [r for r in rows if r["status"] != "future"]
    future = [r for r in rows if r["status"] == "future"]
    r = _latest(usable)
    notes = [f"{f['report_id']} reported {f['reported_on']}, after cutoff" for f in future]
    if r is None:
        return None, None, "pending", [future[0]["report_id"]], notes
    if r["status"] == "pending":
        return None, r["denominator"], "pending", [r["report_id"]], notes + [f"settles {r['settles_on']}"]
    if not r["denominator"]:
        return r["numerator"], r["denominator"], "unavailable", [r["report_id"]], notes + ["zero denominator"]
    return r["numerator"], r["denominator"], "confirmed", [r["report_id"]], notes


def meets(rate, op, limit):
    if rate is None:
        return None
    eps = 1e-9
    return rate <= limit + eps if op == "<=" else rate >= limit - eps


def compute_pairs(ev: CaseEvidence, spec: RequestSpec, clf: Classifier) -> list[PairMetrics]:
    scope_by_id = {s["scope_id"]: s for s in ev.scopes}
    contaminated = set()
    for a in ev.ab_rows:
        if a["status"] == "visible" and clf.ab(a["assignment_method"] or "").get("contaminated"):
            contaminated.add(a["delivery_id"])

    groups: dict[tuple, list[dict]] = {}
    for d in ev.deliveries:
        if d.get("reference_only") or d["scope_id"] not in scope_by_id:
            continue
        groups.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    pairs = []
    for (sid, ad), dels in sorted(groups.items()):
        scope = scope_by_id[sid]
        spend = 0.0
        n_tot, n_status, o_refs = 0, "confirmed", []
        num_tot, den_tot, s_status, s_refs = 0, 0, "confirmed", []
        notes, used, excluded = [], [], []
        for d in sorted(dels, key=lambda x: x["delivery_id"]):
            if d["status"] == "future":
                excluded.append(d["delivery_id"]); notes.append(f"{d['delivery_id']} delivered after cutoff")
                continue
            if d["delivery_id"] in contaminated and len(dels) > 1:
                excluded.append(d["delivery_id"]); notes.append(f"{d['delivery_id']} excluded: left randomized roster")
                continue
            n, st, refs, nn = outcome_for_delivery(ev, d["delivery_id"], spec, clf)
            num, den, sst, srefs, sn = secondary_for_delivery(ev, d["delivery_id"], spec)
            used.append(d["delivery_id"]); spend += d["spend_usd"] or 0
            o_refs += refs; s_refs += srefs; notes += nn + sn
            if st != "confirmed":
                n_status = st if n_status == "confirmed" or st == "pending" else n_status
            else:
                n_tot += n
            if sst != "confirmed":
                s_status = sst if s_status == "confirmed" or sst == "pending" else s_status
            else:
                num_tot += num; den_tot += den
        if not used:
            continue
        outcomes = n_tot if n_status == "confirmed" else None
        rate = round(100 * num_tot / den_tot, 2) if s_status == "confirmed" and den_tot else None
        if s_status == "confirmed" and not den_tot:
            s_status = "unavailable"
        p = PairMetrics(
            scope_id=sid, ad_id=ad, eligible=scope["eligible"] == 1, deliveries=used, spend_usd=spend,
            outcomes=outcomes, outcome_status=n_status, outcome_refs=o_refs,
            sec_num=num_tot if s_status == "confirmed" else None, sec_den=den_tot or None, sec_rate=rate,
            sec_status=s_status, sec_refs=s_refs,
            meets_limit=meets(rate, spec.secondary_operator, spec.secondary_limit_pct),
            notes=notes, excluded_deliveries=excluded,
        )
        _primary(p, spec)
        pairs.append(p)
    return pairs


def contribution_for(spec: RequestSpec, ad_id: str, limit_terms: dict | None = None) -> float | None:
    """Per-outcome value before incentive: request terms > signed finance terms > request value column."""
    terms = [c for c in spec.contribution_per_outcome if c["ad_id"] == ad_id
             and (not c.get("effective_on") or c["effective_on"] <= spec.as_of)]
    if terms:
        return max(terms, key=lambda c: c.get("effective_on") or "")["usd"]
    if limit_terms and limit_terms.get(ad_id) is not None:
        return limit_terms[ad_id]
    return spec.outcome_value_usd


def _primary(p: PairMetrics, spec: RequestSpec, limit_terms: dict | None = None):
    if p.outcome_status != "confirmed":
        p.primary_status = p.outcome_status
        return
    p.primary_status = "confirmed"
    n, s = p.outcomes, p.spend_usd
    if spec.objective == "cost_per_outcome":
        p.primary_value = round(s / n, 2) if n else None
        p.primary_status = "confirmed" if n else "unavailable"
        p.rank_key = s / n if n else None
    elif spec.objective == "max_confirmed_outcomes":
        p.primary_value = n
        p.rank_key = -(n / s) if s else None
    else:
        value = contribution_for(spec, p.ad_id, limit_terms)
        if value is None:
            p.primary_status = "unavailable"
            p.notes.append("no per-outcome value available")
            return
        net = (value - (spec.incentive_cost_usd or 0)) * n - s
        p.primary_value = round(net, 2)
        p.rank_key = -(net / s) if s else None


def apply_limit_terms(pairs, spec, limit_terms):
    if spec.objective == "net_value":
        for p in pairs:
            _primary(p, spec, limit_terms)

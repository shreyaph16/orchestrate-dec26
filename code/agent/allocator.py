"""Constrained budget allocator.

Candidates are (scope, ad) pairs that are eligible, have a confirmed primary
result, pass the secondary limit, meet any minimum-outcome rule and have
positive value. They are funded greedily in objective order, each up to the
smallest of: its ad-specific limit, the scope's remaining room, any shared cap,
outcome capacity, and the remaining budget. Unsupported money stays
unallocated.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .classify import Classifier
from .data import CaseEvidence
from .metrics import PairMetrics, apply_limit_terms, contribution_for
from .spec import RequestSpec


@dataclass
class LimitChoice:
    limit_id: str | None
    max_spend: float | None
    capacity: int | None
    kind: str | None
    creative_requirement: str | None
    indivisible: bool
    ignored: list = field(default_factory=list)


def choose_limit(ev: CaseEvidence, scope_id: str, ad_id: str, clf: Classifier) -> LimitChoice:
    rows = [l for l in ev.limits if l["scope_id"] == scope_id and l["ad_id"] == ad_id]
    if not rows:
        return LimitChoice(None, None, None, None, None, False)
    ignored, usable = [], []
    for r in rows:
        c = clf.limit(r["reason"])
        r["_cls"] = c
        if r["status"] != "visible":
            ignored.append((r["limit_id"], r["status"]))
        elif c["kind"] == "future":
            ignored.append((r["limit_id"], "future terms"))
        else:
            usable.append(r)
    if not usable:
        return LimitChoice(None, None, None, None, None, False, ignored)
    primary = [r for r in usable if r["_cls"]["kind"] not in ("provisional", "backup")] or usable
    best = max(primary, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
    for r in usable:
        if r is not best:
            ignored.append((r["limit_id"], "superseded"))
    c = best["_cls"]
    return LimitChoice(best["limit_id"], best["max_spend_usd"], best["remaining_capacity"], c["kind"],
                       c.get("creative_requirement"), bool(c.get("indivisible_block")), ignored)


@dataclass
class Allocation:
    ad_id: str
    scope_id: str
    amount: float
    binding: str
    projected_outcomes: int | None = None
    projected_net: float | None = None


@dataclass
class AllocationResult:
    allocations: list[Allocation]
    unallocated: float
    candidates: list[dict]
    rejected: list[dict]
    limits: dict
    shared_cap: dict | None
    mode: str


def _money(x):
    return math.floor(x * 100 + 1e-6) / 100


def allocate(ev: CaseEvidence, spec: RequestSpec, pairs: list[PairMetrics], clf: Classifier,
             creative_ok=lambda ad, req: True) -> AllocationResult:
    scope_by_id = {s["scope_id"]: s for s in ev.scopes}
    limits = {(p.scope_id, p.ad_id): choose_limit(ev, p.scope_id, p.ad_id, clf) for p in pairs}
    terms = limit_terms(ev, limits)
    apply_limit_terms(pairs, spec, terms)
    candidates, rejected = [], []
    for p in pairs:
        lc = limits[(p.scope_id, p.ad_id)]
        reasons = []
        if not p.eligible:
            reasons.append("scope not eligible")
        if p.primary_status != "confirmed" or p.rank_key is None:
            reasons.append(f"primary {p.primary_status}")
        if p.meets_limit is not True:
            reasons.append("secondary limit failed" if p.meets_limit is False else f"secondary {p.sec_status}")
        if spec.min_confirmed_outcomes and (p.outcomes or 0) < spec.min_confirmed_outcomes:
            reasons.append(f"fewer than {spec.min_confirmed_outcomes} confirmed outcomes")
        if spec.objective == "net_value" and p.primary_value is not None and p.primary_value <= 0 and not spec.full_budget_alternatives:
            reasons.append("non-positive net value")
        if lc.max_spend is not None and lc.max_spend <= 0:
            reasons.append(f"ad limit {lc.limit_id} is $0")
        if lc.creative_requirement and not creative_ok(p.ad_id, lc.creative_requirement):
            reasons.append("served creative does not meet placement requirement")
        if reasons:
            rejected.append({"scope_id": p.scope_id, "ad_id": p.ad_id, "reasons": reasons})
        else:
            candidates.append(p)

    shared = _active_shared_cap(spec)
    if spec.full_budget_alternatives or any(limits[(p.scope_id, p.ad_id)].indivisible for p in candidates):
        return _alternatives(spec, candidates, limits, rejected, shared, terms, scope_by_id)

    candidates.sort(key=lambda p: (p.rank_key, p.scope_id, p.ad_id))
    room = {sid: (s["max_spend_usd"] if s["max_spend_usd"] is not None else math.inf) for sid, s in scope_by_id.items()}
    shared_left = shared["amount_usd"] if shared else None
    left = spec.budget_usd
    out = []
    for p in candidates:
        lc = limits[(p.scope_id, p.ad_id)]
        caps = {"budget": left, "scope cap": room[p.scope_id]}
        if lc.max_spend is not None:
            caps[f"ad limit {lc.limit_id}"] = lc.max_spend
        if lc.capacity is not None and spec.objective == "cost_per_outcome" and p.primary_value:
            caps["outcome capacity"] = lc.capacity * p.primary_value
        if shared and p.ad_id in shared["ad_ids"]:
            caps["shared cap"] = shared_left
        binding = min(caps, key=caps.get)
        amt = _money(max(0.0, caps[binding]))
        if amt <= 0:
            continue
        out.append(Allocation(p.ad_id, p.scope_id, amt, binding))
        left -= amt
        room[p.scope_id] -= amt
        if shared and p.ad_id in shared["ad_ids"]:
            shared_left -= amt
    return AllocationResult(out, round(left, 2), [_cdict(p) for p in candidates], rejected,
                            {f"{k[0]}|{k[1]}": v.__dict__ for k, v in limits.items()}, shared, "greedy")


def _active_shared_cap(spec):
    caps = [c for c in spec.shared_caps if not c.get("effective_on") or c["effective_on"] <= spec.as_of]
    return max(caps, key=lambda c: c.get("effective_on") or "") if caps else None


def _alternatives(spec, candidates, limits, rejected, shared, terms, scope_by_id):
    """All-or-nothing bookings: project each at its block price and pick the best one."""
    best, options = None, []
    for p in candidates:
        lc = limits[(p.scope_id, p.ad_id)]
        cap = scope_by_id[p.scope_id]["max_spend_usd"]
        # Signed block price if there is one; otherwise the full budget, limited by the scope's cap.
        price = lc.max_spend if lc.max_spend is not None else min(spec.budget_usd, cap if cap is not None else math.inf)
        reason = None
        if price <= 0:
            reason = "no bookable amount"
        elif price > spec.budget_usd + 1e-9:
            reason = "block price exceeds budget"
        elif cap is not None and price > cap + 1e-9:
            reason = "block price exceeds scope cap"
        elif shared and p.ad_id in shared["ad_ids"] and price > shared["amount_usd"] + 1e-9:
            reason = "block price exceeds shared cap"
        if reason:
            rejected.append({"scope_id": p.scope_id, "ad_id": p.ad_id, "reasons": [reason]})
            continue
        rate = p.outcomes / p.spend_usd if p.spend_usd else 0
        proj = price * rate
        proj = math.floor(proj + 1e-9) if spec.projection_rounding != "round" else round(proj)
        value = None
        if spec.objective == "net_value":
            unit = contribution_for(spec, p.ad_id, terms)
            value = None if unit is None else round(proj * (unit - (spec.incentive_cost_usd or 0)) - price, 2)
            score = value if value is not None else -math.inf
        elif spec.objective == "max_confirmed_outcomes":
            score = proj
        else:
            score = -(price / proj) if proj else -math.inf
        options.append((score, p, price, proj, value))
    options.sort(key=lambda o: (-o[0], o[1].scope_id, o[1].ad_id))
    out = []
    if options:
        score, p, price, proj, value = options[0]
        if spec.objective != "net_value" or (value is not None and value > 0):
            best = Allocation(p.ad_id, p.scope_id, _money(price), "indivisible block", proj, value)
            out.append(best)
    left = spec.budget_usd - sum(a.amount for a in out)
    cands = [dict(_cdict(o[1]), block_price=o[2], projected_outcomes=o[3], projected_net=o[4]) for o in options]
    return AllocationResult(out, round(left, 2), cands, rejected,
                            {f"{k[0]}|{k[1]}": v.__dict__ for k, v in limits.items()}, shared, "alternatives")


def limit_terms(ev: CaseEvidence, limits: dict) -> dict:
    """Per-ad contribution from the signed finance terms that apply now."""
    by_id = {l["limit_id"]: l for l in ev.limits}
    out = {}
    for (sid, ad), lc in limits.items():
        row = by_id.get(lc.limit_id)
        if row and row.get("_cls", {}).get("contribution_usd") is not None:
            out[ad] = row["_cls"]["contribution_usd"]
    return out


def _cdict(p: PairMetrics):
    return {"scope_id": p.scope_id, "ad_id": p.ad_id, "primary": p.primary_value, "outcomes": p.outcomes,
            "spend": p.spend_usd, "secondary": p.sec_rate}

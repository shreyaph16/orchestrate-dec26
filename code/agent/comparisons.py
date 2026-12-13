"""Completed A/B comparisons (analysis) and proposed tests (design + feasibility)."""
from __future__ import annotations

from datetime import date, timedelta

from .classify import Classifier
from .data import CaseEvidence
from .metrics import meets, outcome_for_delivery, secondary_for_delivery
from .spec import RequestSpec


def analyze_completed(ev: CaseEvidence, spec: RequestSpec, clf: Classifier) -> list[dict]:
    """Per-arm primary/secondary results for every comparison visible at the cutoff."""
    comps: dict[str, dict] = {}
    for a in ev.ab_rows:
        comps.setdefault(a["comparison_id"], {}).setdefault(a["arm_id"], []).append(a)
    out = []
    for cid, arms in sorted(comps.items()):
        rows = [r for rs in arms.values() for r in rs]
        if all(r["status"] == "future" for r in rows):
            out.append({"comparison_id": cid, "status": "not_reported", "arms": sorted(arms),
                        "reported_on": min(r["reported_on"] for r in rows)})
            continue
        arm_res = []
        for arm_id, rs in sorted(arms.items()):
            spend, n, num, den, dels, excl, refs = 0.0, 0, 0, 0, [], [], []
            st_o, st_s = "confirmed", "confirmed"
            for r in rs:
                cls = clf.ab(r["assignment_method"] or "")
                d = next((x for x in ev.deliveries if x["delivery_id"] == r["delivery_id"]), None)
                if d is None:
                    continue
                if cls.get("contaminated") and len(rs) > 1:
                    excl.append(r["delivery_id"])
                    continue
                dels.append(r["delivery_id"])
                spend += d["spend_usd"] or 0
                c, st, orefs, _ = outcome_for_delivery(ev, r["delivery_id"], spec, clf)
                nu, de, sst, srefs, _ = secondary_for_delivery(ev, r["delivery_id"], spec)
                refs += orefs + srefs
                if st == "confirmed":
                    n += c
                else:
                    st_o = st
                if sst == "confirmed":
                    num += nu; den += de
                else:
                    st_s = sst
            ad = next((x["ad_id"] for x in ev.deliveries if x["delivery_id"] in dels), None)
            rate = round(100 * num / den, 2) if st_s == "confirmed" and den else None
            primary = None
            if st_o == "confirmed":
                primary = round(spend / n, 2) if spec.objective == "cost_per_outcome" and n else n
            arm_res.append({
                "arm_id": arm_id, "ad_id": ad, "deliveries": dels, "excluded_deliveries": excl,
                "spend_usd": spend, "qualifying_outcomes": n if st_o == "confirmed" else None,
                "primary_value": primary, "primary_status": st_o,
                "secondary_counts": f"{num}/{den}" if st_s == "confirmed" else None,
                "secondary_rate": rate, "secondary_status": st_s,
                "meets_limit": meets(rate, spec.secondary_operator, spec.secondary_limit_pct),
                "changed_element": rs[0]["changed_element"], "assignment": rs[0]["assignment_method"],
                "refs": refs,
            })
        out.append({"comparison_id": cid, "status": "analyzed", "arms": arm_res,
                    "held_fixed_note": rows[0]["held_fixed"]})
    return out


def test_feasibility(spec: RequestSpec, unallocated: float, window_days: int = 7, report_lag_days: int = 3) -> dict | None:
    if spec.test_media_per_arm_usd is None:
        return None
    cost = 2 * spec.test_media_per_arm_usd + (spec.test_fixed_fees_usd or 0)
    out = {"estimated_cost_usd": round(cost, 2), "available_for_test_usd": round(unallocated, 2),
           "fits_budget": cost <= unallocated + 1e-9}
    if spec.test_result_needed_by:
        # Both arms deliver for one day starting the day after the cutoff, then the
        # secondary window must close and its report publish (lag seen in this case's data).
        start = date.fromisoformat(spec.as_of) + timedelta(days=1)
        settle = start + timedelta(days=window_days + report_lag_days)
        out["estimated_result_date"] = settle.isoformat()
        out["fits_deadline"] = settle.isoformat() <= spec.test_result_needed_by
    return out

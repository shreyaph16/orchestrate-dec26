"""Run one request end to end and return the output row plus a trace."""
from __future__ import annotations

import json
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date

from .allocator import allocate
from .classify import Classifier
from .comparisons import analyze_completed, test_feasibility
from .creative import CreativeInspector
from .data import DataStore
from .llm import LLM
from .metrics import compute_pairs
from .spec import build_spec, prime_specs
from .validator import validate
from .writer import fact_sheet, finish_prose, write_many, write_prose

UNITS = {"cost_per_outcome": "USD", "max_confirmed_outcomes": "count", "net_value": "USD"}


def _num(x):
    if x is None:
        return None
    return int(x) if float(x).is_integer() else round(float(x), 2)


@dataclass
class Prepared:
    """Everything computed for one request before its prose is written."""
    req: dict
    spec: object
    ev: object
    pairs: list
    alloc: object
    comps: list
    feas: dict
    creative: dict
    row: dict
    trace: dict
    facts: dict
    events: list = field(default_factory=list)


class Agent:
    def __init__(self, store: DataStore | None = None, llm: LLM | None = None):
        self.store = store or DataStore()
        self.llm = llm or LLM()
        self.clf = Classifier(self.llm)
        self.creative = CreativeInspector(self.llm, self.store)

    # ---------------- warm-up: combined calls for the whole run ----------------
    def prime(self, reqs: list[dict], workers: int = 1, say=None) -> dict:
        """Read every request and classify every reachable note in combined calls before the
        per-request work, so those steps are cache hits later. Returns counts for the progress line."""
        if not self.llm.available() or not reqs:
            return {}
        out = {"questions": prime_specs(self.llm, reqs, workers=workers)}
        if say:
            say(f"warm-up: read {out['questions']} distinct request texts")
        out["notes"] = self.clf.prime(self.store, [r["case_id"] for r in reqs], workers=workers)
        if say:
            say(f"warm-up: classified {out['notes']} distinct record notes")
        return out

    # ---------------- one request ----------------
    def run(self, req: dict) -> tuple[dict, dict]:
        p = self.prepare(req)
        prose, src = write_prose(self.llm, p.spec, p.row, p.pairs, p.alloc, p.comps, p.feas, p.creative, p.ev)
        return self.finish(p, prose=prose, src=src)

    def prepare(self, req: dict) -> Prepared:
        trace = {"case_id": req["case_id"], "steps": []}
        step = lambda name, **kw: trace["steps"].append({"step": name, **kw})

        spec = build_spec(req, self.llm)
        step("parse_request", source=spec.source, spec=spec.to_dict())

        ev = self.store.case_evidence(req)
        step("retrieve_evidence", log=ev.retrieval_log,
             pending=[o["report_id"] for o in ev.outcomes + ev.secondaries if o["status"] == "pending"],
             after_cutoff=[o["report_id"] for o in ev.outcomes + ev.secondaries if o["status"] == "future"])

        pairs = compute_pairs(ev, spec, self.clf)
        self.creative.prime_requirements(ev, self.clf)
        alloc = allocate(ev, spec, pairs, self.clf, creative_ok=self.creative.meets_requirement)
        step("compute_metrics", pairs=[p.__dict__ for p in pairs])
        step("allocate", mode=alloc.mode, allocations=[a.__dict__ for a in alloc.allocations],
             unallocated=alloc.unallocated, rejected=alloc.rejected, shared_cap=alloc.shared_cap,
             limits=alloc.limits)

        comps = analyze_completed(ev, spec, self.clf)
        windows = [s["window_days"] for s in ev.secondaries if s.get("window_days")]
        lags = [(date.fromisoformat(s["reported_on"]) - date.fromisoformat(d["delivery_date"])).days
                for s in ev.secondaries for d in ev.deliveries if d["delivery_id"] == s["delivery_id"]]
        feas = test_feasibility(spec, alloc.unallocated, max(windows) if windows else 7,
                                max(0, (max(lags) - max(windows))) if lags and windows else 3)
        step("comparisons", completed=comps, test_feasibility=feas)

        creative = self.creative.inspect_case(ev, spec, alloc, pairs)
        step("inspect_creative", findings=creative)

        row = self._assemble(spec, ev, pairs, alloc, comps, feas, creative)
        facts = fact_sheet(spec, row, pairs, alloc, comps, feas, creative, ev)
        return Prepared(req, spec, ev, pairs, alloc, comps, feas, creative, row, trace, facts)

    def finish(self, p: Prepared, out=None, prose=None, src=None) -> tuple[dict, dict]:
        """Merge the written prose (or the template) into the row, validate, and serialize."""
        if prose is None:
            prose, src = finish_prose(out, p.spec, p.row, p.alloc, p.comps, p.feas, p.creative)
        p.row.update(prose)
        p.trace["steps"].append({"step": "write", "source": src})
        issues = validate(p.row, p.spec, p.ev, p.alloc, p.pairs)
        p.trace["steps"].append({"step": "validate", "issues": issues})
        p.trace["issues"] = issues
        return _serialize(p.row), p.trace

    # ---------------- a batch of requests ----------------
    def run_batch(self, reqs: list[dict], workers: int = 1) -> list[tuple[dict, dict]]:
        """Prepare the requests in parallel, write their plans in combined calls, then finish each.
        A request that fails still yields a valid plan with its budget unallocated."""
        def prep(req):
            self.llm.begin_case()
            try:
                p = self.prepare(req)
                p.events = self.llm.case_events()
                return p
            except Exception:
                return (req, traceback.format_exc(), self.llm.case_events())

        if workers > 1 and len(reqs) > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                prepared = list(pool.map(prep, reqs))
        else:
            prepared = [prep(r) for r in reqs]

        ok = {i: p for i, p in enumerate(prepared) if isinstance(p, Prepared)}
        meta: dict = {}
        self.llm.begin_case()
        outs = write_many(self.llm, {str(i): p.facts for i, p in ok.items()}, workers=workers, meta=meta)
        batch_events = self.llm.case_events()

        results = []
        for i, p in enumerate(prepared):
            if not isinstance(p, Prepared):
                req, err, events = p
                row, trace = failed_plan(req, err)
                trace["model_calls"] = events
                results.append((row, trace))
                continue
            out = outs.get(str(i))
            row, trace = self.finish(p, out=out)
            events = list(p.events)
            if out is not None:
                m = meta.get(str(i), {})
                events.append({"purpose": "write_plan", "source": m.get("source", "model"), "model": m.get("model")})
            elif self.llm.available():
                why = (f"run paused: {self.llm.paused}" if self.llm.paused else
                       next((e.get("reason") for e in reversed(batch_events) if e.get("source") == "rules"),
                            "no model returned a valid plan"))
                events.append({"purpose": "write_plan", "source": "rules", "reason": why,
                               **({"retry": True} if self.llm.paused else {})})
            trace["model_calls"] = events
            results.append((row, trace))
        return results

    # ------------------------------------------------------------------
    def _assemble(self, spec, ev, pairs, alloc, comps, feas, creative):
        funded = {(a.scope_id, a.ad_id) for a in alloc.allocations}
        allocations = [{"ad_variant_id": a.ad_id, "scope": {"scope_id": a.scope_id}, "allocation_usd": _num(a.amount)}
                       for a in alloc.allocations]
        scope_elig = {s["scope_id"]: s["eligible"] for s in ev.scopes}
        relevant = [p for p in pairs if scope_elig.get(p.scope_id) == 1 or p.ad_id in spec.named_ad_ids]
        relevant.sort(key=lambda p: ((p.scope_id, p.ad_id) not in funded, p.scope_id, p.rank_key if p.rank_key is not None else 1e9))
        metrics = []
        for p in relevant:
            metrics.append({
                "ad_variant_id": p.ad_id, "scope": {"scope_id": p.scope_id},
                "spend_usd": _num(p.spend_usd), "qualifying_outcomes": p.outcomes,
                "primary": {"name": spec.objective, "unit": UNITS.get(spec.objective, "USD"),
                            "value": _num(p.primary_value), "status": p.primary_status},
                "secondary": {"name": spec.secondary_metric, "unit": "percent", "value": _num(p.sec_rate),
                              "status": p.sec_status, "limit": _num(spec.secondary_limit_pct),
                              "operator": spec.secondary_operator, "meets_limit": p.meets_limit},
            })
        for a in alloc.allocations:
            if a.projected_outcomes is not None:
                for m in metrics:
                    if m["ad_variant_id"] == a.ad_id and m["scope"]["scope_id"] == a.scope_id:
                        m["forecast"] = {"projected_outcomes": a.projected_outcomes, "projected_net_usd": a.projected_net,
                                         "status": "projected"}

        refs = [{"source_id": spec.case_id, "detail": f"Budget ${_num(spec.budget_usd)}, {spec.objective}, "
                 f"{spec.secondary_metric} {spec.secondary_operator} {_num(spec.secondary_limit_pct)}%, cutoff {spec.as_of}."}]
        if ev.brief:
            refs.append({"source_id": spec.campaign_id, "detail": "Campaign brief: goal, audience and qualifying outcome."})
        scope_by_id = {s["scope_id"]: s for s in ev.scopes}
        for sid in sorted({p.scope_id for p in relevant} | {a.scope_id for a in alloc.allocations}):
            s = scope_by_id[sid]
            cap = "no scope cap" if s["max_spend_usd"] is None else f"scope cap ${_num(s['max_spend_usd'])}"
            refs.append({"source_id": sid, "detail": f"{s['region']} {s['channel']} {s['os']}: "
                         f"{'eligible' if s['eligible'] == 1 else 'not eligible'}, {cap}."})
        dmap = {d["delivery_id"]: d for d in ev.deliveries}
        for p in relevant:
            for did in p.deliveries:
                d = dmap[did]
                refs.append({"source_id": did, "detail": f"{d['ad_id']} ran in {scope_by_id[d['scope_id']]['region']} on "
                             f"{d['delivery_date']}: ${_num(d['spend_usd'])} spent, {d['impressions']:,} impressions, "
                             f"{d['clicks']:,} clicks."})
            for r in p.outcome_refs:
                refs.append({"source_id": r, "detail": f"{p.ad_id} in {p.scope_id}: {p.outcomes if p.outcomes is not None else p.outcome_status} "
                             f"qualifying outcomes on ${_num(p.spend_usd)} spend ({p.outcome_status})."})
            for r in p.sec_refs:
                val = f"{p.sec_num} of {p.sec_den} ({_num(p.sec_rate)}%)" if p.sec_rate is not None else p.sec_status
                refs.append({"source_id": r, "detail": f"{p.ad_id} in {p.scope_id}: {spec.secondary_metric} {val}."})
        for key, lc in alloc.limits.items():
            sid, ad = key.split("|")
            if lc["limit_id"] and ((sid, ad) in funded or (lc["max_spend"] is not None and lc["max_spend"] <= 0)):
                refs.append({"source_id": lc["limit_id"], "detail": f"{ad} in {sid}: limit ${_num(lc['max_spend'])} ({lc['kind']})."})
        for c in comps:
            if c["status"] == "analyzed":
                refs.append({"source_id": c["comparison_id"], "detail": "Completed comparison: " +
                             "; ".join(f"{a['arm_id']} {a['ad_id']} {a['qualifying_outcomes']} outcomes, "
                                       f"{spec.secondary_metric} {a['secondary_rate']}%" for a in c["arms"])})
        for d in spec.reference_delivery_ids:
            refs.append({"source_id": d, "detail": "Reference extract named in the request."})
        cited_ads = {a.ad_id for a in alloc.allocations} | set(spec.named_ad_ids) | set(creative.get("descriptions", {}))
        cited_ads |= {k.split("|")[1] for k, lc in alloc.limits.items() if lc.get("creative_requirement")}
        for ad in sorted(cited_ads):
            if ad in ev.ads:
                a = ev.ads[ad]
                refs.append({"source_id": ad, "detail": f"{a['brand']} {a['ad_source']} ad copy, CTA '{a['cta']}', and linked creative."})
        for f in creative.get("refs", []):
            refs.append(f)
        seen, uniq = set(), []
        for r in refs:
            k = (r["source_id"], r["detail"])
            if k not in seen:
                seen.add(k); uniq.append(r)

        return {"case_id": spec.case_id, "allocations_json": allocations,
                "unallocated_budget_usd": _num(alloc.unallocated), "decision_metrics_json": metrics,
                "creative_recommendations_json": [], "comparisons_json": [], "evidence_refs_json": uniq,
                "rationale": ""}


def failed_plan(req: dict, error: str) -> tuple[dict, dict]:
    """A valid, empty plan for a request the agent could not process."""
    from .validator import OUTPUT_COLUMNS
    row = {c: "[]" for c in OUTPUT_COLUMNS if c.endswith("_json")}
    row.update(case_id=req["case_id"], unallocated_budget_usd=float(req["budget_usd"]),
               rationale="No plan: the agent failed on this request. Budget left unallocated.")
    return row, {"case_id": req["case_id"], "error": error, "steps": [], "issues": []}


def _serialize(row: dict) -> dict:
    out = {}
    for k, v in row.items():
        # compact, single-line JSON, as in the output contract's sample
        out[k] = json.dumps(v, ensure_ascii=False, separators=(",", ":")) if k.endswith("_json") else v
    return out

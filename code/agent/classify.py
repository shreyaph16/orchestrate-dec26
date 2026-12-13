"""Judgment calls on free-text record notes, made once per distinct text.

The dataset's notes repeat heavily (e.g. ~790 ad-limit reasons collapse to ~200
texts), so each distinct note is classified once by a small model and cached.
When no model is configured, a keyword fallback applies the same labels; it
encodes general reading rules ("provisional" is superseded, "next release" is
not effective yet), never case-specific answers.
"""
from __future__ import annotations

import re

import config

from .llm import LLM

OUTCOME_SCHEMA = {
    "type": "object",
    "properties": {
        "role": {"type": "string", "enum": ["qualifying", "replaces_prior", "non_qualifying", "pending", "descriptive"]},
        "reason": {"type": "string"},
    },
    "required": ["role", "reason"],
    "additionalProperties": False,
}
OUTCOME_SYSTEM = (
    "You audit marketing outcome reports. Given the measurement note attached to an outcome count, "
    "label how the count may be used for a budget decision:\n"
    "- replaces_prior: a signed/final/reconciled review that supersedes an earlier snapshot for the same delivery.\n"
    "- qualifying: a normal count of the client's qualifying outcome.\n"
    "- non_qualifying: a dashboard export, placeholder, planning attribution, rolling or deduplication-free count, "
    "or anything the note says does not control the decision.\n"
    "- pending: the note says review or reconciliation is still open.\n"
    "- descriptive: the note only defines the event and does not change how it is used.\n"
    "Answer with JSON only."
)

LIMIT_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["current", "provisional", "future", "backup", "booking_quote", "finance_terms", "test_slot"]},
        "contribution_usd": {"type": ["number", "null"]},
        "indivisible_block": {"type": "boolean"},
        "creative_requirement": {"type": ["string", "null"]},
        "test_terms": {"type": ["string", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["kind", "contribution_usd", "indivisible_block", "creative_requirement", "test_terms", "reason"],
    "additionalProperties": False,
}
LIMIT_SYSTEM = (
    "You read spend-limit notes attached to an ad in a placement. Classify the note:\n"
    "- current: the signed/approved/updated limit that applies now.\n"
    "- provisional: an earlier or provisional limit that a later approval supersedes.\n"
    "- future: a next release/next cycle/revision not approved for the current booking.\n"
    "- backup: backup or reserve capacity, not the primary approval.\n"
    "- booking_quote: a signed indivisible block price (all or nothing).\n"
    "- finance_terms: signed contribution terms for a booking; extract contribution_usd per qualifying outcome.\n"
    "- test_slot: terms for a separate A/B test slot (copy the prices, fees, sample sizes and dates into test_terms).\n"
    "indivisible_block is true when no partial placement is allowed. creative_requirement states what the served "
    "creative must or must not show to qualify (null if none). Answer with JSON only."
)

AB_SCHEMA = {
    "type": "object",
    "properties": {
        "randomized": {"type": "boolean"},
        "contaminated": {"type": "boolean"},
        "poolable": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["randomized", "contaminated", "poolable", "reason"],
    "additionalProperties": False,
}
AB_SYSTEM = (
    "You audit A/B test arm assignment notes. randomized: the arm's audience was randomly assigned from the same "
    "eligible pool as the other arm. contaminated: the note shows the arm's later deliveries left the randomized "
    "roster (e.g. audience expansion, replenishment from a general pool, a different roster), so those deliveries "
    "must not be credited to the arm. poolable: this delivery may be combined with the arm's other deliveries. "
    "Answer with JSON only."
)


class Classifier:
    def __init__(self, llm: LLM):
        self.llm = llm
        self.memo: dict = {}
        self.log: list[dict] = []

    def _get(self, kind, text, system, schema, fallback):
        key = (kind, text)
        if key in self.memo:
            return self.memo[key]
        res = None
        if text and self.llm.available():
            # usually a cache hit: prime() classifies every note of the run in combined calls first
            res = self.llm.json_batch(purpose=f"classify_{kind}", system=system, items={"t": text},
                                      item_schema=schema, max_tokens_per_item=400).get("t")
        if res is None:
            res = fallback(text or "")
            res["source"] = "rules"
        else:
            res = {**res, "source": "llm"}
        self.memo[key] = res
        return res

    KINDS = {"outcome": ("OUTCOME_SYSTEM", "OUTCOME_SCHEMA"), "limit": ("LIMIT_SYSTEM", "LIMIT_SCHEMA"),
             "ab": ("AB_SYSTEM", "AB_SCHEMA")}

    def prime(self, store, case_ids, workers: int = 1) -> int:
        """Classify every distinct note the given cases can reach, config.CLASSIFY_BATCH notes per call.
        Later per-note lookups are cache hits. Returns the number of notes answered."""
        if not self.llm.available():
            return 0
        texts = {"outcome": set(), "limit": set(), "ab": set()}
        comparisons = set()
        for cid in case_ids:
            for sc in store.scopes_by_case.get(cid, []):
                sid = sc["scope_id"]
                texts["limit"].update(r["reason"] for r in store.limits_by_scope.get(sid, []) if r.get("reason"))
                for d in store.deliveries_by_scope.get(sid, []):
                    did = d["delivery_id"]
                    texts["outcome"].update(r["measurement_definition"] for r in store.outcomes_by_delivery.get(did, [])
                                            if r.get("measurement_definition"))
                    for a in store.ab_by_delivery.get(did, []):
                        comparisons.add(a["comparison_id"])
        for comp in comparisons:
            texts["ab"].update(a["assignment_method"] for a in store.ab_by_comparison.get(comp, []) if a.get("assignment_method"))
        g = globals()
        answered = 0
        for kind, found in texts.items():
            system, schema = (g[n] for n in self.KINDS[kind])
            found = sorted(found)
            got = self.llm.json_batch(purpose=f"classify_{kind}", system=system,
                                      items={f"n{i}": t for i, t in enumerate(found)}, item_schema=schema,
                                      batch_size=config.CLASSIFY_BATCH, max_tokens_per_item=300, workers=workers)
            answered += len(got)
        return answered

    def outcome(self, text: str | None) -> dict:
        if not text:
            return {"role": "descriptive", "reason": "no note", "source": "none"}
        return self._get("outcome", text, OUTCOME_SYSTEM, OUTCOME_SCHEMA, _outcome_rules)

    def limit(self, text: str) -> dict:
        return self._get("limit", text, LIMIT_SYSTEM, LIMIT_SCHEMA, _limit_rules)

    def ab(self, text: str) -> dict:
        return self._get("ab", text, AB_SYSTEM, AB_SCHEMA, _ab_rules)


# ---------------- keyword fallbacks ----------------
def _outcome_rules(t: str) -> dict:
    tl = t.lower()
    if any(k in tl for k in ["placeholder", "planning attribution", "dashboard export", "rolling", "includes repeated", "provisional browser"]):
        return {"role": "non_qualifying", "reason": "note marks the count as non-controlling"}
    if "still open" in tl or "pending" in tl:
        return {"role": "pending", "reason": "review still open"}
    if any(k in tl for k in ["replacing the cumulative", "signed", "final", "reconcil"]):
        return {"role": "replaces_prior", "reason": "signed or reconciled count"}
    return {"role": "descriptive", "reason": "definition only"}


def _money(t):
    m = re.search(r"contribution (?:is )?\$?([\d.]+)", t, re.I)
    return float(m.group(1).rstrip(".")) if m else None


def _limit_rules(t: str) -> dict:
    tl = t.lower()
    out = {"kind": "current", "contribution_usd": None, "indivisible_block": False,
           "creative_requirement": None, "test_terms": None, "reason": ""}
    if tl.startswith(("next", "revised placement clearance after")) or "not approved for the current" in tl:
        out["kind"] = "future"
    elif "provisional" in tl or "earlier" in tl:
        out["kind"] = "provisional"
    elif "backup" in tl:
        out["kind"] = "backup"
    elif "finance terms" in tl or "contribution is" in tl:
        out["kind"] = "finance_terms"
        out["contribution_usd"] = _money(t)
    elif "indivisible" in tl or "no partial placement" in tl:
        out["kind"] = "booking_quote"
    if "indivisible" in tl or "no partial placement" in tl or "full-budget" in tl:
        out["indivisible_block"] = True
    if any(k in tl for k in ["per arm", "readout", "test slot"]):
        out["test_terms"] = t
    if any(k in tl for k in ["show", "image", "artwork", "render", "footage", "caption", "media as served", "names the other", "photo", "cue"]):
        out["creative_requirement"] = t
    return out


def _ab_rules(t: str) -> dict:
    tl = t.lower()
    contaminated = any(k in tl for k in ["audience expansion", "replenished", "never used", "general", "outside the roster"])
    randomized = any(k in tl for k in ["random", "randomiz"])
    return {"randomized": randomized, "contaminated": contaminated, "poolable": randomized and not contaminated,
            "reason": "keyword reading"}

"""Turn one marketing request into a structured spec.

Structured CSV columns (objective, operator, limit, budget, success event,
as_of, deadline) are taken as given. The model only extracts what lives in the
question text: rules that change eligibility or arithmetic, test prices and
dates, named ads/deliveries, and which deliverables the client asked for.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import config

from .llm import LLM

ASK_ENUM = ["creative_recommendation", "proposed_test", "analyze_completed_test", "peer_benchmark",
            "new_creative_brief", "timestamp_citation", "language_check", "limit_headroom"]

SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "min_confirmed_outcomes": {"type": ["integer", "null"]},
        "shared_caps": {"type": "array", "items": {"type": "object", "properties": {
            "ad_ids": {"type": "array", "items": {"type": "string"}},
            "amount_usd": {"type": "number"},
            "effective_on": {"type": ["string", "null"]}},
            "required": ["ad_ids", "amount_usd", "effective_on"], "additionalProperties": False}},
        "contribution_per_outcome": {"type": "array", "items": {"type": "object", "properties": {
            "ad_id": {"type": "string"}, "usd": {"type": "number"}, "effective_on": {"type": ["string", "null"]}},
            "required": ["ad_id", "usd", "effective_on"], "additionalProperties": False}},
        "full_budget_alternatives": {"type": "boolean"},
        "projection_rounding": {"type": ["string", "null"], "enum": ["floor", "round", None]},
        "reference_delivery_ids": {"type": "array", "items": {"type": "string"}},
        "named_ad_ids": {"type": "array", "items": {"type": "string"}},
        "named_regions": {"type": "array", "items": {"type": "string"}},
        "test_media_per_arm_usd": {"type": ["number", "null"]},
        "test_fixed_fees_usd": {"type": ["number", "null"]},
        "test_result_needed_by": {"type": ["string", "null"]},
        "account_note": {"type": ["string", "null"]},
        "test_only_if_zero_count": {"type": "boolean"},
        "asks": {"type": "array", "items": {"type": "string", "enum": ASK_ENUM}},
    },
    "required": ["min_confirmed_outcomes", "shared_caps", "contribution_per_outcome", "full_budget_alternatives",
                 "projection_rounding", "reference_delivery_ids", "named_ad_ids", "named_regions",
                 "test_media_per_arm_usd", "test_fixed_fees_usd", "test_result_needed_by", "account_note",
                 "test_only_if_zero_count", "asks"],
    "additionalProperties": False,
}

SPEC_SYSTEM = (
    "You convert an ad-agency budget request into a JSON spec. Extract only what the text states; use null/[]/false "
    "otherwise.\n"
    "- min_confirmed_outcomes: from 'Require at least N confirmed outcomes before funding an unproven option'.\n"
    "- shared_caps: every published shared cap with the ads it covers and its effective date (keep all versions).\n"
    "- contribution_per_outcome: signed per-outcome contribution values per ad, with effective dates.\n"
    "- full_budget_alternatives: true when bookings are all-or-nothing alternatives (use at most one).\n"
    "- projection_rounding: 'floor' when told to round projected outcomes down.\n"
    "- reference_delivery_ids / named_ad_ids / named_regions: identifiers and places the request names.\n"
    "- test_media_per_arm_usd, test_fixed_fees_usd, test_result_needed_by (YYYY-MM-DD): A/B test pricing and the "
    "date the result must be usable.\n"
    "- account_note: the text after 'Account note:' if any.\n"
    "- test_only_if_zero_count: true if a follow-up test is allowed only when a settled count is zero.\n"
    "- asks: deliverables requested (creative edit/keep, propose a test, explain a completed test, peer benchmark, "
    "new creative brief, cite timestamp/image/copy, language check, limit headroom/cushion)."
)


@dataclass
class RequestSpec:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    min_confirmed_outcomes: int | None = None
    shared_caps: list = field(default_factory=list)
    contribution_per_outcome: list = field(default_factory=list)
    full_budget_alternatives: bool = False
    projection_rounding: str | None = None
    reference_delivery_ids: list = field(default_factory=list)
    named_ad_ids: list = field(default_factory=list)
    named_regions: list = field(default_factory=list)
    test_media_per_arm_usd: float | None = None
    test_fixed_fees_usd: float | None = None
    test_result_needed_by: str | None = None
    account_note: str | None = None
    test_only_if_zero_count: bool = False
    asks: list = field(default_factory=list)
    source: str = "rules"

    def to_dict(self):
        return asdict(self)


def _f(x, default=None):
    try:
        return float(x) if x not in (None, "") else default
    except ValueError:
        return default


def build_spec(req: dict, llm: LLM) -> RequestSpec:
    spec = RequestSpec(
        case_id=req["case_id"], campaign_id=req["campaign_id"], question=req["question"],
        as_of=req["as_of"], decision_deadline=req.get("decision_deadline", ""),
        budget_usd=_f(req["budget_usd"], 0.0), objective=req["objective"], success_event=req["success_event"],
        outcome_value_usd=_f(req.get("outcome_value_usd")), incentive_cost_usd=_f(req.get("incentive_cost_usd"), 0.0),
        secondary_metric=req["secondary_metric"], secondary_operator=req["secondary_operator"],
        secondary_limit_pct=_f(req["secondary_limit_pct"], 0.0),
    )
    extracted = None
    if llm.available():
        # usually a cache hit: prime_specs() reads all questions in combined calls first
        extracted = llm.json_batch(purpose="parse_request", system=SPEC_SYSTEM, items={"q": req["question"]},
                                   item_schema=SPEC_SCHEMA, max_tokens_per_item=1500).get("q")
    rules = rule_extract(req["question"])
    if extracted is None:
        extracted = rules
    else:
        spec.source = "llm"
        extracted = _cross_check(extracted, rules, req["question"])
    for k, v in extracted.items():
        if hasattr(spec, k):
            setattr(spec, k, v)
    return spec


def prime_specs(llm, requests, workers: int = 1) -> int:
    """Read every distinct request question in combined calls (config.PARSE_BATCH per call), so the
    per-request parse in build_spec() is a cache hit. Returns the number of questions answered."""
    if not llm.available():
        return 0
    questions = list(dict.fromkeys(r["question"] for r in requests))
    got = llm.json_batch(purpose="parse_request", system=SPEC_SYSTEM, items={f"q{i}": q for i, q in enumerate(questions)},
                         item_schema=SPEC_SCHEMA, batch_size=config.PARSE_BATCH, max_tokens_per_item=1500,
                         workers=workers)
    return len(got)


# Mode-switching flags must be grounded in the question text: a model that
# misreads a request must not flip the allocator into a different mode.
_FLAG_EVIDENCE = {
    "full_budget_alternatives": r"alternative|at most one|indivisible|no partial|all-or-nothing|full[- ]budget|only one (?:booking|reservation)",
    "test_only_if_zero_count": r"count of zero|zero (?:settled|count)|only if .* zero",
}


def _cross_check(extracted: dict, rules: dict, question: str) -> dict:
    out = dict(extracted)
    for flag, pattern in _FLAG_EVIDENCE.items():
        if out.get(flag) and not re.search(pattern, question, re.I):
            out[flag] = False
    # Numbers the model reports must appear in the question.
    nums = {float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", question)}
    for k in ("min_confirmed_outcomes", "test_media_per_arm_usd", "test_fixed_fees_usd"):
        if out.get(k) is not None and float(out[k]) not in nums:
            out[k] = rules.get(k)
    out["shared_caps"] = [c for c in out.get("shared_caps") or [] if float(c["amount_usd"]) in nums] or rules["shared_caps"]
    out["contribution_per_outcome"] = [c for c in out.get("contribution_per_outcome") or []
                                       if float(c["usd"]) in nums] or rules["contribution_per_outcome"]
    ids = set(re.findall(r"\b(?:ad|delivery)_\d+\b", question))
    out["named_ad_ids"] = [a for a in out.get("named_ad_ids") or [] if a in ids]
    out["reference_delivery_ids"] = [d for d in out.get("reference_delivery_ids") or [] if d in ids]
    return out


# ---------------- regex fallback ----------------
_DATE = r"(\d{4}-\d{2}-\d{2})"
_MONEY = r"\$([\d,]+(?:\.\d+)?)"


def _num(s):
    return float(s.replace(",", ""))


def rule_extract(q: str) -> dict:
    out = {k: None for k in SPEC_SCHEMA["properties"]}
    out.update(shared_caps=[], contribution_per_outcome=[], reference_delivery_ids=[], named_ad_ids=[],
               named_regions=[], asks=[], full_budget_alternatives=False, test_only_if_zero_count=False)
    m = re.search(r"at least (\d+) confirmed outcomes", q)
    if m:
        out["min_confirmed_outcomes"] = int(m.group(1))
    cov = re.search(r"shared cap covers ((?:ad_\d+(?:,? and |, )?)+) together", q)
    covered = re.findall(r"ad_\d+", cov.group(1)) if cov else []
    for d, amt in re.findall(rf"shared cap published and effective on {_DATE} (?:was|is) {_MONEY}", q):
        out["shared_caps"].append({"ad_ids": covered, "amount_usd": _num(amt), "effective_on": d})
    for amt, ad in re.findall(rf"{_MONEY} per qualifying (?:unit|order|outcome) for (ad_\d+)", q):
        out["contribution_per_outcome"].append({"ad_id": ad, "usd": _num(amt), "effective_on": None})
    for amt, ad in re.findall(rf"and {_MONEY} for (ad_\d+)", q):
        out["contribution_per_outcome"].append({"ad_id": ad, "usd": _num(amt), "effective_on": None})
    if re.search(r"full-budget alternatives|use at most one", q, re.I):
        out["full_budget_alternatives"] = True
    if re.search(r"round(?:ing)? down", q, re.I):
        out["projection_rounding"] = "floor"
    out["reference_delivery_ids"] = re.findall(r"(delivery_\d+) as the reference", q)
    out["named_ad_ids"] = sorted(set(re.findall(r"\bad_\d+\b", q)))
    m = re.search(rf"(?:at least )?{_MONEY} (?:of media )?(?:for each|per) arm", q)
    if m:
        out["test_media_per_arm_usd"] = _num(m.group(1))
    m = re.search(rf"{_MONEY}[^.]*?(?:setup|fee|readout)", q)
    if m:
        out["test_fixed_fees_usd"] = _num(m.group(1))
    m = re.search(rf"(?:by|before|review(?:ed)? on|result[^.]* on) {_DATE}", q)
    if m:
        out["test_result_needed_by"] = m.group(1)
    m = re.search(r"Account note: (.*?)(?=(?:\.\s+[A-Z])|$)", q)
    if m:
        out["account_note"] = m.group(1).strip()
    if re.search(r"only if the current cohort has a settled count of zero", q):
        out["test_only_if_zero_count"] = True
    ql = q.lower()
    asks = set()
    if re.search(r"\btest\b|a/b|comparison", ql) and re.search(r"propose|recommend|sketch|draft|specify|suggest|how would you test|test (?:the|a) ", ql):
        asks.add("proposed_test")
    if re.search(r"completed (?:test|trial|comparison)|finished test|both completed arms|finished a/b", ql):
        asks.add("analyze_completed_test")
    if re.search(r"timestamp|image detail|line of copy", ql):
        asks.add("timestamp_citation")
    if re.search(r"creative|opening|edit|copy|still|framing|cue", ql):
        asks.add("creative_recommendation")
    if re.search(r"peer|past campaign report|benchmark", ql):
        asks.add("peer_benchmark")
    if re.search(r"new creative|brief they could use|make a new", ql):
        asks.add("new_creative_brief")
    if "language" in ql:
        asks.add("language_check")
    if re.search(r"cushion|headroom|how close|tolerate|room", ql):
        asks.add("limit_headroom")
    out["asks"] = sorted(asks)
    return out

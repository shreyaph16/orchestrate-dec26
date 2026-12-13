"""Data layer: loads the kickoff SQLite files and CSVs, and serves evidence
for one case with an explicit visibility status relative to the request's
`as_of` cutoff.

Nothing is silently dropped. Every record comes back tagged:
  visible     reported on or before as_of and settled
  pending     reported by as_of but its value settles later (value is null)
  future      reported after as_of (not usable today; only cited as "arrives later")
  not_yet_effective   (ad limits) reported by as_of but effective after it
"""
from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import config

TABLES = {
    "case_scopes": "case_scopes",
    "delivery_report": "delivery_report",
    "outcome_reports": "outcome_reports",
    "secondary_reports": "secondary_reports",
    "ad_limits": "ad_limits",
    "ads": "ads",
    "ab_tests": "ab_tests",
    "video_segment_metrics": "video_segment_metrics",
}


def _rows(path: Path, table: str) -> list[dict[str, Any]]:
    if not path.is_file():  # sqlite3.connect would silently create an empty file instead
        raise FileNotFoundError(f"{path.name} not found in {path.parent}. "
                                "Set CAMPAIGN_AGENT_DATASET to the kickoff dataset/ folder.")
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(f"SELECT * FROM {table}")]
    finally:
        con.close()


def _index(rows, key):
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r[key], []).append(r)
    return out


def report_status(row: dict, as_of: str, value_key: str) -> str:
    if row["reported_on"] > as_of:
        return "future"
    if row.get(value_key) is None:
        return "pending"
    return "visible"


def limit_status(row: dict, as_of: str) -> str:
    if row["reported_on"] > as_of:
        return "future"
    if row["effective_on"] > as_of:
        return "not_yet_effective"
    return "visible"


@dataclass
class CaseEvidence:
    request: dict
    brief: str | None
    scopes: list[dict]
    deliveries: list[dict]
    outcomes: list[dict]
    secondaries: list[dict]
    limits: list[dict]
    ab_rows: list[dict]
    segments: list[dict]
    ads: dict[str, dict]
    retrieval_log: list[str] = field(default_factory=list)


class DataStore:
    """In-memory view of the dataset (the files are small)."""

    def __init__(self, dataset: Path = config.DATASET):
        self.dataset = dataset
        t = {name: _rows(dataset / f"{name}.sqlite", tbl) for name, tbl in TABLES.items()}
        self.scopes_by_case = _index(t["case_scopes"], "case_id")
        self.scope_by_id = {r["scope_id"]: r for r in t["case_scopes"]}
        self.deliveries_by_scope = _index(t["delivery_report"], "scope_id")
        self.delivery_by_id = {r["delivery_id"]: r for r in t["delivery_report"]}
        self.outcomes_by_delivery = _index(t["outcome_reports"], "delivery_id")
        self.secondaries_by_delivery = _index(t["secondary_reports"], "delivery_id")
        self.limits_by_scope = _index(t["ad_limits"], "scope_id")
        self.ab_by_delivery = _index(t["ab_tests"], "delivery_id")
        self.ab_by_comparison = _index(t["ab_tests"], "comparison_id")
        self.segments_by_delivery = _index(t["video_segment_metrics"], "delivery_id")
        self.ads = {r["ad_id"]: r for r in t["ads"]}
        self.raw = t

    # ---------- requests and briefs ----------
    def load_requests(self, filename: str) -> list[dict]:
        path = self.dataset / filename
        if not path.is_file():
            raise FileNotFoundError(f"{filename} not found in {self.dataset}. "
                                    "Set CAMPAIGN_AGENT_DATASET to the kickoff dataset/ folder.")
        with open(path, newline="", encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    @lru_cache(maxsize=64)
    def brief(self, campaign_id: str) -> str | None:
        d = self.dataset / "campaign_briefs"
        if not d.is_dir():
            return None
        for p in sorted(d.iterdir()):
            if not p.is_file():
                continue
            text = p.read_text(encoding="utf-8", errors="replace")
            if f"`{campaign_id}`" in text:
                return text
        return None

    # ---------- per-case retrieval ----------
    def case_evidence(self, request: dict) -> CaseEvidence:
        """Collect every record linked to the case, tagged with status."""
        case_id, as_of = request["case_id"], request["as_of"]
        log = [f"request {case_id}: as_of={as_of}, budget={request['budget_usd']}"]
        brief = self.brief(request["campaign_id"])
        log.append(f"brief {request['campaign_id']}: {'found' if brief else 'missing'}")

        scopes = [dict(s) for s in self.scopes_by_case.get(case_id, [])]
        deliveries, outcomes, secondaries, limits, ab_rows, segments = [], [], [], [], [], []
        for s in scopes:
            for lim in self.limits_by_scope.get(s["scope_id"], []):
                limits.append({**lim, "status": limit_status(lim, as_of)})
            for d in self.deliveries_by_scope.get(s["scope_id"], []):
                d = dict(d)
                d["status"] = "future" if d["delivery_date"] > as_of else "visible"
                deliveries.append(d)
                did = d["delivery_id"]
                for o in self.outcomes_by_delivery.get(did, []):
                    outcomes.append({**o, "status": report_status(o, as_of, "count")})
                for o in self.secondaries_by_delivery.get(did, []):
                    secondaries.append({**o, "status": report_status(o, as_of, "numerator")})
                for a in self.ab_by_delivery.get(did, []):
                    ab_rows.append({**a, "status": "visible" if a["reported_on"] <= as_of else "future"})
                for g in self.segments_by_delivery.get(did, []):
                    segments.append({**g, "status": "visible" if g["reported_on"] <= as_of else "future"})

        # Peer / reference deliveries named in the question (e.g. "Use delivery_1963
        # as the reference extract") may sit outside this case's scopes.
        for did in _mentioned(request["question"], "delivery_"):
            if did in self.delivery_by_id and not any(d["delivery_id"] == did for d in deliveries):
                d = dict(self.delivery_by_id[did])
                d["status"] = "visible" if d["delivery_date"] <= as_of else "future"
                d["reference_only"] = True
                deliveries.append(d)
                for o in self.outcomes_by_delivery.get(did, []):
                    outcomes.append({**o, "status": report_status(o, as_of, "count")})
                for o in self.secondaries_by_delivery.get(did, []):
                    secondaries.append({**o, "status": report_status(o, as_of, "numerator")})
                for g in self.segments_by_delivery.get(did, []):
                    segments.append({**g, "status": "visible" if g["reported_on"] <= as_of else "future"})
                log.append(f"reference delivery {did} pulled from outside case scopes")

        # Comparisons: pull every arm of each comparison touching this case.
        comp_ids = {a["comparison_id"] for a in ab_rows}
        seen = {(a["comparison_id"], a["arm_id"], a["delivery_id"]) for a in ab_rows}
        for cid in comp_ids:
            for a in self.ab_by_comparison.get(cid, []):
                if (a["comparison_id"], a["arm_id"], a["delivery_id"]) not in seen:
                    ab_rows.append({**a, "status": "visible" if a["reported_on"] <= as_of else "future"})

        ad_ids = {d["ad_id"] for d in deliveries} | {l["ad_id"] for l in limits if l["ad_id"]}
        ad_ids |= set(_mentioned(request["question"], "ad_"))
        ads = {a: dict(self.ads[a]) for a in ad_ids if a in self.ads}
        # Peer ads for the same campaign are candidates for creative ideas.
        for a in self.ads.values():
            if a["campaign_id"] == request["campaign_id"] and a["ad_id"] not in ads:
                ads[a["ad_id"]] = dict(a)

        log.append(
            f"scopes={len(scopes)} deliveries={len(deliveries)} outcomes={len(outcomes)} "
            f"secondaries={len(secondaries)} limits={len(limits)} ab_rows={len(ab_rows)} "
            f"segments={len(segments)} ads={len(ads)}"
        )
        return CaseEvidence(request, brief, scopes, deliveries, outcomes, secondaries,
                            limits, ab_rows, segments, ads, log)


def _mentioned(text: str, prefix: str) -> list[str]:
    import re
    return re.findall(rf"\b{prefix}\d+\b", text or "")

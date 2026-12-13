"""Creative inspection: cached vision descriptions of the served media, checks
against placement requirements, and video-segment engagement.

Vision output is cached per media file (several ads share a file), so each
image or video is described once per run history.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import config

from .llm import LLM, image_block

DESCRIBE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "moments": {"type": "array", "items": {"type": "object", "properties": {
            "timestamp": {"type": ["string", "null"]},
            "frame": {"type": ["integer", "null"]},
            "description": {"type": "string"},
            "on_screen_text": {"type": ["string", "null"]}},
            "required": ["timestamp", "frame", "description", "on_screen_text"], "additionalProperties": False}},
        "product_first_shown": {"type": ["string", "null"]},
        "call_to_action_shown": {"type": ["string", "null"]},
        "people": {"type": ["string", "null"]},
        "language_of_text": {"type": ["string", "null"]},
    },
    "required": ["summary", "moments", "product_first_shown", "call_to_action_shown", "people", "language_of_text"],
    "additionalProperties": False,
}
DESCRIBE_SYSTEM = (
    "You catalogue ad creatives for a media buyer. Describe exactly what a viewer sees: products, colours and "
    "models, people and hands, setting, any store names or addresses, and every line of on-screen text verbatim. "
    "For video frames, each image is labelled with its timestamp from the start of the original video; report "
    "moments with those timestamps (mm:ss). For multi-image ads, use frame numbers starting at 1. Be literal; do "
    "not guess at what is not visible."
)
REQ_SCHEMA = {
    "type": "object",
    "properties": {"meets": {"type": ["boolean", "null"]}, "evidence": {"type": "string"}},
    "required": ["meets", "evidence"], "additionalProperties": False,
}
REQ_SYSTEM = (
    "A placement accepts an ad only if its served creative satisfies a requirement. Given the creative's copy, "
    "CTA and a literal description of its media, decide whether it satisfies the requirement. Cite the exact "
    "detail (timestamp, frame, or line of copy). Use null when the description cannot settle it."
)


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str | None:
    """ffmpeg on the PATH, else the copy bundled with the imageio-ffmpeg package, else None.
    Without it, videos are not sampled (their requirement checks are marked unverified)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def video_duration(exe: str, video: Path) -> float:
    """Duration in seconds from ffmpeg's own header output (no ffprobe needed)."""
    r = subprocess.run([exe, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", r.stderr)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else 0.0


def _fmt(ms: float) -> str:
    s = int(round(ms / 1000))
    return f"{s // 60:02d}:{s % 60:02d}"


class CreativeInspector:
    def __init__(self, llm: LLM, store):
        self.llm = llm
        self.store = store
        self.cache = config.CACHE_DIR / "vision"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.unverified: list = []
        self.missing_media: set[str] = set()
        self.missing_tools: set[str] = set()

    # ---------------- media description ----------------
    def media_files(self, ad: dict) -> list[Path]:
        paths = [p.strip().replace("\\", "/") for p in (ad.get("media_path") or "").splitlines() if p.strip()]
        return [config.DATASET / p for p in paths]

    def describe_ad(self, ad_id: str) -> dict | None:
        ad = self.store.ads.get(ad_id)
        if not ad:
            return None
        files = self.media_files(ad)
        if not files:
            return {"summary": "No media; text-only ad.", "moments": [], "files": []}
        key = hashlib.sha256("\n".join(str(f.relative_to(config.DATASET)) for f in files).encode()).hexdigest()[:20]
        path = self.cache / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if not self.llm.available():
            return None
        present = [f for f in files if f.is_file()]
        if not present:
            self.missing_media.update(str(f) for f in files)
            return None
        if len(present) < len(files):
            self.missing_media.update(str(f) for f in files if not f.is_file())
        files = present
        blocks = []
        for i, f in enumerate(files, 1):
            if f.suffix.lower() == ".mp4":
                for ts, frame in self._frames(f, ad_id):
                    blocks.append({"type": "text", "text": f"Frame at {ts}"})
                    blocks.append(image_block(frame))
            else:
                blocks.append({"type": "text", "text": f"Frame {i}"})
                blocks.append(image_block(f))
        if not any(b["type"] == "image" for b in blocks):
            return None  # nothing to look at (no frames could be extracted); requirement checks stay unverified
        blocks.append({"type": "text", "text": "Describe this creative."})
        desc = self.llm.json(purpose="vision_describe", system=DESCRIBE_SYSTEM, user=blocks,
                             schema=DESCRIBE_SCHEMA, model="large", effort="medium")
        if desc is None:
            return None
        desc["files"] = [str(f.relative_to(config.DATASET)) for f in files]
        path.write_text(json.dumps(desc, indent=1), encoding="utf-8")
        return desc

    def _frames(self, video: Path, ad_id: str):
        exe = ffmpeg_exe()
        if exe is None:
            self.missing_tools.add("ffmpeg")
            return []
        dur = video_duration(exe, video)
        if dur <= 0:
            return []
        step = max(1.0, dur / 30)
        times = {round(t * step, 2) for t in range(int(dur / step) + 1)}
        # add segment boundaries reported for deliveries of this ad
        for segs in self.store.segments_by_delivery.values():
            for g in segs:
                d = self.store.delivery_by_id.get(g["delivery_id"])
                if d and d["ad_id"] == ad_id:
                    times.add(round(g["segment_start_ms"] / 1000, 2))
        tmp = Path(tempfile.mkdtemp(prefix="frames_"))
        out = []
        for t in sorted(x for x in times if x < dur):
            fp = tmp / f"{t:07.2f}.jpg"
            subprocess.run([exe, "-v", "error", "-ss", str(t), "-i", str(video), "-frames:v", "1",
                            "-vf", "scale=512:-2", "-q:v", "4", "-y", str(fp)], check=False, capture_output=True)
            if fp.exists():
                out.append((_fmt(t * 1000), fp))
        return out

    # ---------------- placement requirement ----------------
    def _requirement_item(self, ad_id: str, requirement: str):
        ad = self.store.ads.get(ad_id, {})
        desc = self.describe_ad(ad_id)
        if desc is None:
            return None
        return {"requirement": requirement, "copy": ad.get("ad_copy"), "cta": ad.get("cta"), "media": desc}

    def prime_requirements(self, ev, clf) -> int:
        """Check every (ad, placement requirement) pair of a case in one combined call, so the
        allocator's per-pair checks are cache hits."""
        if not self.llm.available():
            return 0
        items = {}
        for lim in ev.limits:
            if lim.get("status") != "visible" or not lim.get("reason") or lim.get("ad_id") not in ev.ads:
                continue
            req = clf.limit(lim["reason"]).get("creative_requirement")
            if req:
                item = self._requirement_item(lim["ad_id"], req)
                if item is not None:
                    items[f"r{len(items)}"] = item
        if not items:
            return 0
        return len(self.llm.json_batch(purpose="creative_requirement", system=REQ_SYSTEM, items=items,
                                       item_schema=REQ_SCHEMA, model="large", effort="medium", batch_size=5,
                                       max_tokens_per_item=600))

    def meets_requirement(self, ad_id: str, requirement: str) -> bool:
        item = self._requirement_item(ad_id, requirement)
        if item is None:
            self.unverified.append((ad_id, requirement))
            return True  # cannot verify without vision; flagged in the trace and the evaluator
        res = self.llm.json_batch(purpose="creative_requirement", system=REQ_SYSTEM, items={"r": item},
                                  item_schema=REQ_SCHEMA, model="large", effort="medium",
                                  max_tokens_per_item=600).get("r")
        if res is None or res["meets"] is None:
            self.unverified.append((ad_id, requirement))
            return True
        return bool(res["meets"])

    # ---------------- per-case findings ----------------
    def inspect_case(self, ev, spec, alloc, pairs) -> dict:
        funded = [a.ad_id for a in alloc.allocations]
        focus = list(dict.fromkeys(funded + spec.named_ad_ids + [p.ad_id for p in pairs if p.eligible]))
        segs = []
        for g in ev.segments:
            if g["status"] != "visible":
                continue
            d = next((x for x in ev.deliveries if x["delivery_id"] == g["delivery_id"]), None)
            if not d:
                continue
            start = g["playbacks_at_start"] or 0
            segs.append({"segment_report_id": g["segment_report_id"], "delivery_id": g["delivery_id"],
                         "ad_id": d["ad_id"], "window": f"{_fmt(g['segment_start_ms'])}–{_fmt(g['segment_end_ms'])}",
                         "start_ms": g["segment_start_ms"], "end_ms": g["segment_end_ms"],
                         "cta_clicks": g["cta_clicks"], "playbacks_at_start": start,
                         "playbacks_at_end": g["playbacks_at_end"],
                         "cta_per_100_playbacks": round(100 * g["cta_clicks"] / start, 2) if start else None,
                         "retention": round(g["playbacks_at_end"] / start, 3) if start else None})
        best = {}
        for s in segs:
            if s["cta_per_100_playbacks"] is None:
                continue
            if s["ad_id"] not in best or s["cta_per_100_playbacks"] > best[s["ad_id"]]["cta_per_100_playbacks"]:
                best[s["ad_id"]] = s
        descriptions = {}
        wants = {"creative_recommendation", "timestamp_citation", "new_creative_brief", "peer_benchmark", "language_check"}
        if wants & set(spec.asks):
            for a in focus[:4] + [x for x in ev.ads if ev.ads[x]["ad_source"] == "peer"][:2]:
                d = self.describe_ad(a)
                if d:
                    descriptions[a] = d
        best_deliveries = {b["delivery_id"] for b in best.values()}
        refs = [{"source_id": s["segment_report_id"], "detail": f"{s['ad_id']} {s['window']} in {s['delivery_id']}: "
                 f"{s['playbacks_at_start']} playbacks at start, {s['playbacks_at_end']} at end, {s['cta_clicks']} CTA clicks "
                 f"({s['cta_per_100_playbacks']} per 100)."}
                for s in segs if s["delivery_id"] in best_deliveries]
        ads = {a: {k: ev.ads[a].get(k) for k in ("ad_copy", "cta", "media_path", "ad_source", "brand")}
               for a in focus + [x for x in ev.ads if ev.ads[x]["ad_source"] == "peer"] if a in ev.ads}
        unverified = [u for u in self.unverified if u[0] in ev.ads]
        return {"segments": segs, "best_segment_by_ad": best, "descriptions": descriptions, "ads": ads,
                "unverified_requirements": unverified, "refs": refs}

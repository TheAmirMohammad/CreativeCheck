"""Core: decoded images in -> persisted verdicts out. Shared by the sync API and the worker."""
import hashlib
import time
from dataclasses import dataclass

import numpy as np

from creativecheck import checks, db, metrics
from creativecheck.config import Settings
from creativecheck.imaging import ImageRejected, decode_safe, preprocess
from creativecheck.model import Classifier
from creativecheck.policy import PolicyConfig, decision, evaluate


@dataclass
class Job:
    data: bytes
    advertiser_id: str | None = None
    placement: str | None = None
    policy_id: str = "default"
    source: str = "sync"


class Analyzer:
    def __init__(self, settings: Settings, engine, clf: Classifier, ocr: checks.Ocr | None):
        self.s, self.engine, self.clf, self.ocr = settings, engine, clf, ocr

    def decode(self, data: bytes) -> np.ndarray:
        s = self.s
        return decode_safe(data, s.max_bytes, s.max_pixels, s.max_side)

    def run(self, jobs: list[Job]) -> list[dict | ImageRejected]:
        """Decode every job (failures are returned, never raised), one batched inference call for
        the survivors, then per-image checks + policy + persistence."""
        decoded: list[tuple[int, np.ndarray]] = []
        results: list[dict | ImageRejected] = [None] * len(jobs)  # type: ignore[list-item]
        for i, j in enumerate(jobs):
            try:
                decoded.append((i, self.decode(j.data)))
            except ImageRejected as e:
                metrics.REJECTED_INPUT.labels(e.code).inc()
                results[i] = e
        if not decoded:
            return results
        batch = np.stack([preprocess(rgb) for _, rgb in decoded])
        t0 = time.perf_counter()
        probs = self.clf.predict(batch)
        metrics.INFER_LATENCY.observe(time.perf_counter() - t0)
        metrics.INFER_BATCH.observe(len(decoded))
        for (i, rgb), p in zip(decoded, probs, strict=True):
            try:
                results[i] = self._finish(jobs[i], rgb, float(p))
            except ImageRejected as e:  # unknown placement / policy
                results[i] = e
        return results

    def _finish(self, job: Job, rgb: np.ndarray, unsafe: float) -> dict:
        row = db.get_policy(self.engine, job.policy_id)
        if row is None:
            raise ImageRejected("unknown_policy", f"policy '{job.policy_id}' not found", 404)
        cfg = PolicyConfig.model_validate(row["config"])
        if job.placement and job.placement not in cfg.placements:
            raise ImageRejected("unknown_placement", f"placement '{job.placement}' not in policy", 422)
        rules = cfg.resolve(job.placement, job.advertiser_id)
        h, w = rgb.shape[:2]
        scores = {"unsafe_score": round(unsafe, 4), "width": w, "height": h,
                  "blur": round(checks.blur_score(rgb), 2), "text_ratio": round(checks.text_ratio(rgb), 4)}  # fmt: skip
        skipped: list[str] = []
        hits: list[str] = []
        if rules.banned_phrases:
            if self.ocr is None:
                skipped.append("claims_ocr")
            else:
                text = self.ocr.read(rgb).lower()
                hits = [p for p in rules.banned_phrases if p.lower() in text]
        dh = checks.dhash(rgb)
        dup = None
        if rules.duplicate_action != "off":
            best = min(((vid, checks.hamming(dh, o)) for vid, o in db.recent_dhashes(self.engine)),
                       key=lambda t: t[1], default=None)  # fmt: skip
            dup = best
            if best:
                scores["duplicate_distance"] = best[1]
        reasons = evaluate(rules, scores, hits, dup)
        dec = decision(reasons)
        vid = db.insert_verdict(
            self.engine, sha256=hashlib.sha256(job.data).hexdigest(), width=w, height=h,
            advertiser_id=job.advertiser_id, placement=job.placement,
            model_version=self.clf.version, policy_id=job.policy_id, policy_version=row["version"],
            decision=dec, reasons=[r.model_dump() for r in reasons], scores=scores,
            checks_skipped=skipped, dhash=dh,
        )  # fmt: skip
        metrics.VERDICTS.labels(dec, job.source).inc()
        return {"id": vid, "decision": dec, "reasons": [r.model_dump() for r in reasons],
                "scores": scores, "checks_skipped": skipped, "model_version": self.clf.version,
                "policy_id": job.policy_id, "policy_version": row["version"]}  # fmt: skip

"""Batch worker: queue -> micro-batch -> Analyzer -> DB -> webhook when a batch completes."""
import signal

import redis
import structlog
from prometheus_client import start_http_server
from sqlalchemy import func, select

from creativecheck import db, webhook
from creativecheck.config import Settings, get_settings
from creativecheck.imaging import ImageRejected
from creativecheck.pipeline import Analyzer, Job
from creativecheck.queue import WorkQueue

log = structlog.get_logger()


def batch_view(engine, batch_id: str) -> dict | None:
    with engine.connect() as c:
        b = c.execute(select(db.batches).where(db.batches.c.id == batch_id)).mappings().first()
        if not b:
            return None
        items = c.execute(select(db.batch_items).where(db.batch_items.c.batch_id == batch_id)).mappings().all()
        vids = [i["verdict_id"] for i in items if i["verdict_id"]]
        vmap = {v["id"]: v for v in c.execute(select(db.verdicts).where(db.verdicts.c.id.in_(vids))).mappings()} if vids else {}
    done = sum(1 for i in items if i["status"] != "queued")
    out_items = []
    for i in items:
        o = {"item_id": i["id"], "filename": i["filename"], "status": i["status"], "error": i["error"]}
        if i["verdict_id"]:
            v = vmap[i["verdict_id"]]
            o.update(verdict_id=v["id"], decision=v["decision"], reasons=v["reasons"],
                     model_version=v["model_version"], policy_version=v["policy_version"])  # fmt: skip
        out_items.append(o)
    return {"id": batch_id, "total": len(items), "done": done,
            "status": "complete" if done == len(items) else "processing",
            "webhook_status": b["webhook_status"], "items": out_items}  # fmt: skip


def process(an: Analyzer, q: WorkQueue, s: Settings, taken: list[tuple[str, bytes | None]]) -> None:
    eng = an.engine
    with eng.connect() as c:
        meta = {}
        for iid, _ in taken:
            row = c.execute(
                select(db.batch_items.c.id, db.batch_items.c.batch_id, db.batch_items.c.status,
                       db.batches.c.policy_id, db.batches.c.advertiser_id, db.batches.c.placement)
                .join(db.batches, db.batches.c.id == db.batch_items.c.batch_id)
                .where(db.batch_items.c.id == iid)
            ).mappings().first()  # fmt: skip
            meta[iid] = row
    todo = [(iid, data) for iid, data in taken if meta.get(iid) and meta[iid]["status"] == "queued"]
    jobs, missing = [], []
    for iid, data in todo:
        if data is None:  # TTL expired or lost
            missing.append(iid)
            continue
        m = meta[iid]
        jobs.append((iid, Job(data, m["advertiser_id"], m["placement"], m["policy_id"], "batch")))
    results = an.run([j for _, j in jobs]) if jobs else []
    touched = set()
    with eng.begin() as c:
        for (iid, _), res in zip(jobs, results, strict=True):
            if isinstance(res, ImageRejected):
                vals = {"status": "error", "error": f"{res.code}: {res.message}"}
            else:
                vals = {"status": "done", "verdict_id": res["id"]}
            c.execute(db.batch_items.update().where(db.batch_items.c.id == iid).values(**vals))
            touched.add(meta[iid]["batch_id"])
        for iid in missing:
            c.execute(db.batch_items.update().where(db.batch_items.c.id == iid).values(status="error", error="image_expired"))
            touched.add(meta[iid]["batch_id"])
    for iid, _ in taken:
        q.ack(iid)  # also acks ids we skipped as already-done (idempotent redelivery)
    for bid in touched:
        maybe_webhook(eng, s, bid)


def maybe_webhook(eng, s: Settings, bid: str) -> None:
    with eng.begin() as c:
        remaining = c.execute(select(func.count()).select_from(db.batch_items).where(
            (db.batch_items.c.batch_id == bid) & (db.batch_items.c.status == "queued"))).scalar()
        # claim the webhook atomically so concurrent workers send it once
        claimed = remaining == 0 and c.execute(
            db.batches.update().where((db.batches.c.id == bid) & (db.batches.c.webhook_status == "pending"))
            .values(webhook_status="sending")).rowcount == 1  # fmt: skip
        url = c.execute(select(db.batches.c.webhook_url).where(db.batches.c.id == bid)).scalar()
    if not claimed:
        return
    status = webhook.deliver(url, batch_view(eng, bid) or {}, s.webhook_secret, s.allow_private_webhooks) if url else "none"
    with eng.begin() as c:
        c.execute(db.batches.update().where(db.batches.c.id == bid).values(webhook_status=status))


def main() -> None:
    from creativecheck.checks import make_ocr
    from creativecheck.model import OnnxClassifier

    s = get_settings()
    eng = db.make_engine(s.database_url)
    q = WorkQueue(redis.Redis.from_url(s.redis_url), s.worker_id, s.image_ttl_s)
    an = Analyzer(s, eng, OnnxClassifier(s.model_path), make_ocr(s.ocr))
    start_http_server(s.worker_metrics_port)
    log.info("worker_start", recovered=q.recover(), model=an.clf.version)
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    while not stop:
        taken = q.take(s.batch_size, s.batch_wait_ms)
        if taken:
            try:
                process(an, q, s, taken)
            except Exception:  # keep the worker alive; ids stay in processing list for recover()
                log.exception("batch_failed")


if __name__ == "__main__":
    main()

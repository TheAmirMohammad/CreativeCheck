import hmac
from contextlib import asynccontextmanager
from pathlib import Path

import redis
import structlog
import yaml
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ValidationError
from sqlalchemy import select

from creativecheck import db, metrics, webhook
from creativecheck.checks import make_ocr
from creativecheck.config import Settings, get_settings
from creativecheck.imaging import ImageRejected
from creativecheck.model import Classifier, OnnxClassifier
from creativecheck.pipeline import Analyzer, Job
from creativecheck.policy import PolicyConfig
from creativecheck.queue import WorkQueue
from creativecheck.worker import batch_view

log = structlog.get_logger()


def seed_policies(engine, d: str) -> None:
    for f in sorted(Path(d).glob("*.yaml")):
        if db.get_policy(engine, f.stem) is None:  # never overwrite what an operator changed
            db.upsert_policy(engine, f.stem, PolicyConfig.model_validate(yaml.safe_load(f.read_text())).model_dump())


def create_app(settings: Settings | None = None, clf: Classifier | None = None,
               rds: redis.Redis | None = None) -> FastAPI:  # fmt: skip
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = db.make_engine(s.database_url)
        seed_policies(engine, s.policies_dir)
        app.state.engine = engine
        app.state.an = Analyzer(s, engine, clf or OnnxClassifier(s.model_path), make_ocr(s.ocr))
        app.state.q = WorkQueue(rds or redis.Redis.from_url(s.redis_url), s.worker_id, s.image_ttl_s)
        yield

    app = FastAPI(title="CreativeCheck", version="0.1.0", lifespan=lifespan,
                  description="Ad-creative moderation demo. Not a certified moderation system.")  # fmt: skip

    @app.exception_handler(ImageRejected)
    async def _rej(_: Request, e: ImageRejected):
        return JSONResponse({"error": {"code": e.code, "message": e.message}}, status_code=e.status)

    def admin(x_admin_token: str = Header("")):
        if not hmac.compare_digest(x_admin_token, s.admin_token):
            raise HTTPException(401, "invalid admin token")

    async def read_capped(f: UploadFile) -> bytes:
        data = await f.read(s.max_bytes + 1)  # never buffer more than limit+1 bytes of hostile input
        if len(data) > s.max_bytes:
            metrics.REJECTED_INPUT.labels("file_too_large").inc()
            raise ImageRejected("file_too_large", f"file exceeds {s.max_bytes} bytes", 413)
        return data

    @app.get("/healthz")
    def healthz(request: Request):
        try:
            with request.app.state.engine.connect() as c:
                c.execute(select(1))
            request.app.state.q.r.ping()
        except Exception as e:  # noqa: BLE001 - health must report any dependency failure
            return JSONResponse({"status": "unhealthy", "error": type(e).__name__}, status_code=503)
        return {"status": "ok", "model_version": request.app.state.an.clf.version}

    @app.get("/metrics")
    def prom(request: Request):
        metrics.QUEUE_DEPTH.set(request.app.state.q.depth())
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/check")
    async def check(request: Request, file: UploadFile = File(...), advertiser_id: str | None = Form(None),
                    placement: str | None = Form(None), policy_id: str = Form("default")):  # fmt: skip
        with metrics.REQ_LATENCY.time():
            data = await read_capped(file)
            res = request.app.state.an.run([Job(data, advertiser_id, placement, policy_id)])[0]
        if isinstance(res, ImageRejected):
            raise res
        return res

    @app.get("/v1/verdicts/{vid}")
    def verdict(vid: str, request: Request):
        with request.app.state.engine.connect() as c:
            r = c.execute(select(db.verdicts).where(db.verdicts.c.id == vid)).mappings().first()
            rv = c.execute(select(db.reviews).where(db.reviews.c.verdict_id == vid)).mappings().first()
        if not r:
            raise HTTPException(404, "verdict not found")
        return {**db.verdict_dict(r), "review": dict(rv) if rv else None} | {"review": _rv(rv)}

    def _rv(rv):
        return None if rv is None else {**dict(rv), "created_at": rv["created_at"].isoformat()}

    @app.post("/v1/batches", status_code=202)
    async def submit(request: Request, files: list[UploadFile] = File(...), advertiser_id: str | None = Form(None),
                     placement: str | None = Form(None), policy_id: str = Form("default"),
                     webhook_url: str | None = Form(None)):  # fmt: skip
        eng = request.app.state.engine
        if not 1 <= len(files) <= s.max_batch_items:
            raise HTTPException(422, f"between 1 and {s.max_batch_items} files per batch")
        pol = db.get_policy(eng, policy_id)
        if pol is None:
            raise HTTPException(404, f"policy '{policy_id}' not found")
        if placement and placement not in pol["config"].get("placements", {}):
            raise HTTPException(422, f"placement '{placement}' not in policy")
        if webhook_url:
            try:
                webhook.check_url(webhook_url, s.allow_private_webhooks)
            except (ValueError, OSError) as e:
                raise HTTPException(422, f"bad webhook_url: {e}") from e
        payloads = [(f.filename or "upload", await read_capped(f)) for f in files]
        bid = db.uid()
        with eng.begin() as c:
            c.execute(db.batches.insert().values(
                id=bid, policy_id=policy_id, advertiser_id=advertiser_id, placement=placement,
                webhook_url=webhook_url, created_at=db.now(), webhook_status="pending" if webhook_url else "none"))  # fmt: skip
            ids = []
            for name, _ in payloads:
                iid = db.uid()
                ids.append(iid)
                c.execute(db.batch_items.insert().values(id=iid, batch_id=bid, filename=name[:255], status="queued"))
        for iid, (_, data) in zip(ids, payloads, strict=True):  # enqueue after commit: worker always finds the row
            request.app.state.q.put(iid, data)
        return {"batch_id": bid, "items": len(ids)}

    @app.get("/v1/batches/{bid}")
    def batch(bid: str, request: Request):
        v = batch_view(request.app.state.engine, bid)
        if v is None:
            raise HTTPException(404, "batch not found")
        return v

    class PolicyIn(BaseModel):
        config: PolicyConfig

    @app.put("/v1/policies/{pid}", dependencies=[Depends(admin)])
    def put_policy(pid: str, body: dict, request: Request):
        try:
            cfg = PolicyConfig.model_validate(body.get("config", body))
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False)) from e
        v = db.upsert_policy(request.app.state.engine, pid, cfg.model_dump())
        return {"id": pid, "version": v}

    @app.get("/v1/policies/{pid}")
    def get_policy(pid: str, request: Request):
        r = db.get_policy(request.app.state.engine, pid)
        if not r:
            raise HTTPException(404, "policy not found")
        return {"id": pid, "version": r["version"], "config": r["config"]}

    class ReviewIn(BaseModel):
        decision: str
        reviewer: str
        note: str | None = None

    @app.post("/v1/reviews/{vid}", status_code=201, dependencies=[Depends(admin)])
    def review(vid: str, body: ReviewIn, request: Request):
        if body.decision not in ("approve", "reject"):
            raise HTTPException(422, "decision must be approve or reject")
        with request.app.state.engine.begin() as c:
            v = c.execute(select(db.verdicts.c.decision).where(db.verdicts.c.id == vid)).scalar()
            if v is None:
                raise HTTPException(404, "verdict not found")
            if v != "review":
                raise HTTPException(409, "only verdicts in 'review' state can be reviewed")
            if c.execute(select(db.reviews.c.verdict_id).where(db.reviews.c.verdict_id == vid)).first():
                raise HTTPException(409, "already reviewed")
            c.execute(db.reviews.insert().values(verdict_id=vid, reviewer=body.reviewer, decision=body.decision,
                                                 note=body.note, created_at=db.now()))  # fmt: skip
        return {"verdict_id": vid, "decision": body.decision}

    @app.get("/v1/reviews/pending")
    def pending(request: Request, limit: int = 50):
        q = (select(db.verdicts.c.id, db.verdicts.c.created_at, db.verdicts.c.reasons, db.verdicts.c.scores)
             .where(db.verdicts.c.decision == "review")
             .where(~db.verdicts.c.id.in_(select(db.reviews.c.verdict_id)))
             .order_by(db.verdicts.c.created_at).limit(min(limit, 200)))  # fmt: skip
        with request.app.state.engine.connect() as c:
            return [db.verdict_dict(r) for r in c.execute(q).mappings()]

    @app.get("/v1/reviews/export", dependencies=[Depends(admin)])
    def export(request: Request):
        """Reviewer decisions joined with model scores = labeled data for the next training run."""
        q = select(db.verdicts.c.id, db.verdicts.c.sha256, db.verdicts.c.scores, db.reviews.c.decision.label("label"),
                   db.reviews.c.reviewer).join(db.reviews, db.reviews.c.verdict_id == db.verdicts.c.id)  # fmt: skip
        with request.app.state.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    return app


def app_factory() -> FastAPI:
    return create_app()

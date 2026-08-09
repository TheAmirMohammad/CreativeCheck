import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    select,
)
from sqlalchemy.engine import Engine

md = MetaData()
policies = Table(
    "policies", md,
    Column("id", String(64), primary_key=True), Column("version", Integer, nullable=False),
    Column("config", JSON, nullable=False), Column("updated_at", DateTime(timezone=True)),
)  # fmt: skip
policy_history = Table(  # every version ever served stays explainable
    "policy_history", md,
    Column("id", String(64), primary_key=True), Column("version", Integer, primary_key=True),
    Column("config", JSON, nullable=False), Column("created_at", DateTime(timezone=True)),
)  # fmt: skip
batches = Table(
    "batches", md,
    Column("id", String(36), primary_key=True), Column("policy_id", String(64)),
    Column("advertiser_id", String(128)), Column("placement", String(128)),
    Column("webhook_url", Text), Column("created_at", DateTime(timezone=True)),
    Column("webhook_status", String(32)),
)  # fmt: skip
batch_items = Table(
    "batch_items", md,
    Column("id", String(36), primary_key=True), Column("batch_id", String(36), ForeignKey("batches.id"), index=True),
    Column("filename", String(255)), Column("status", String(16), nullable=False),  # queued|done|error
    Column("verdict_id", String(36)), Column("error", Text),
)  # fmt: skip
verdicts = Table(
    "verdicts", md,
    Column("id", String(36), primary_key=True), Column("created_at", DateTime(timezone=True), index=True),
    Column("sha256", String(64), index=True), Column("width", Integer), Column("height", Integer),
    Column("advertiser_id", String(128)), Column("placement", String(128)),
    Column("model_version", String(128), nullable=False), Column("policy_id", String(64), nullable=False),
    Column("policy_version", Integer, nullable=False), Column("decision", String(16), nullable=False),
    Column("reasons", JSON, nullable=False), Column("scores", JSON, nullable=False),
    Column("checks_skipped", JSON, nullable=False), Column("dhash", String(16)),
)  # fmt: skip
reviews = Table(
    "reviews", md,
    Column("verdict_id", String(36), ForeignKey("verdicts.id"), primary_key=True),
    Column("reviewer", String(128), nullable=False), Column("decision", String(16), nullable=False),
    Column("note", Text), Column("created_at", DateTime(timezone=True)),
)  # fmt: skip


def now() -> datetime:
    return datetime.now(UTC)


def uid() -> str:
    return str(uuid.uuid4())


def make_engine(url: str) -> Engine:
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {"pool_pre_ping": True}
    eng = create_engine(url, **kw)
    md.create_all(eng)
    return eng


def upsert_policy(eng: Engine, pid: str, config: dict) -> int:
    """Bump version on every change; keep history. Returns the new version."""
    with eng.begin() as c:
        cur = c.execute(select(policies.c.version).where(policies.c.id == pid)).scalar()
        v = (cur or 0) + 1
        row = {"id": pid, "version": v, "config": config, "updated_at": now()}
        if cur:
            c.execute(policies.update().where(policies.c.id == pid).values(version=v, config=config, updated_at=row["updated_at"]))
        else:
            c.execute(policies.insert().values(**row))
        c.execute(policy_history.insert().values(id=pid, version=v, config=config, created_at=now()))
    return v


def get_policy(eng: Engine, pid: str):
    with eng.connect() as c:
        return c.execute(select(policies).where(policies.c.id == pid)).mappings().first()


def insert_verdict(eng: Engine, **v) -> str:
    vid = uid()
    with eng.begin() as c:
        c.execute(verdicts.insert().values(id=vid, created_at=now(), **v))
    return vid


def recent_dhashes(eng: Engine, limit: int = 20000):
    # ponytail: linear Hamming scan over the newest `limit` hashes. Ceiling ~1e5 rows; past that
    # move to a BK-tree or pgvector/bit-ops index.
    with eng.connect() as c:
        q = select(verdicts.c.id, verdicts.c.dhash).where(verdicts.c.dhash.is_not(None))
        return c.execute(q.order_by(verdicts.c.created_at.desc()).limit(limit)).all()


def verdict_dict(row) -> dict:
    d = dict(row)
    d["created_at"] = d["created_at"].isoformat() if d.get("created_at") else None
    return d


def count_by_decision(eng: Engine) -> dict:
    with eng.connect() as c:
        return dict(c.execute(select(verdicts.c.decision, func.count()).group_by(verdicts.c.decision)).all())


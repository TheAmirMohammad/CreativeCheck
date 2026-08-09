"""Redis-backed work queue with a per-worker processing list (reliable-queue pattern).

Item ids go through lists; image bytes sit in keys with a TTL so a stuck queue cannot grow
memory forever. A worker that dies mid-batch leaves ids in its processing list; on restart it
moves them back (recover). ponytail: recovery assumes WORKER_ID is stable per replica; a reaper
for permanently-dead ids is the upgrade.
"""
import time

import redis

Q = "cc:queue"


class WorkQueue:
    def __init__(self, r: redis.Redis, worker_id: str = "w1", ttl: int = 3600):
        self.r, self.ttl = r, ttl
        self.proc = f"cc:processing:{worker_id}"

    def put(self, item_id: str, data: bytes) -> None:
        pipe = self.r.pipeline()
        pipe.set(f"cc:img:{item_id}", data, ex=self.ttl)
        pipe.rpush(Q, item_id)
        pipe.execute()

    def depth(self) -> int:
        return int(self.r.llen(Q))  # type: ignore[arg-type]

    def recover(self) -> int:
        n = 0
        while self.r.lmove(self.proc, Q, "RIGHT", "LEFT"):
            n += 1
        return n

    def take(self, max_items: int, wait_ms: int, block_s: float = 1.0) -> list[tuple[str, bytes | None]]:
        """Block for the first item, then keep filling the micro-batch for up to wait_ms."""
        first = self.r.blmove(Q, self.proc, block_s, "LEFT", "RIGHT")
        if first is None:
            return []
        ids = [first]
        deadline = time.monotonic() + wait_ms / 1000
        while len(ids) < max_items:
            nxt = self.r.lmove(Q, self.proc, "LEFT", "RIGHT")
            if nxt is None:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.002)
                continue
            ids.append(nxt)
        out: list[tuple[str, bytes | None]] = []
        for i in ids:
            sid = i.decode() if isinstance(i, bytes) else str(i)
            out.append((sid, self.r.get(f"cc:img:{sid}")))
        return out

    def ack(self, item_id: str) -> None:
        pipe = self.r.pipeline()
        pipe.lrem(self.proc, 1, item_id)
        pipe.delete(f"cc:img:{item_id}")
        pipe.execute()

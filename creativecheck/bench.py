"""Self-measured latency/throughput. Writes benchmarks/latency.md.

Run: uv run python -m creativecheck.bench
Measures (1) raw ONNX Runtime inference by batch size, (2) decode+preprocess+classify per image,
(3) in-process POST /v1/check latency via FastAPI TestClient + SQLite + fakeredis.
(3) excludes network and Postgres, so it is a lower bound, not an SLA.
"""
import io
import os
import platform
import tempfile
import time
from pathlib import Path

import fakeredis
import numpy as np
from fastapi.testclient import TestClient

from creativecheck.api import create_app
from creativecheck.config import Settings
from creativecheck.imaging import decode_safe, preprocess
from creativecheck.model import OnnxClassifier
from creativecheck.synth import make_creative

MODEL = "models/creativecheck-v1.onnx"


def pct(a, q):
    return float(np.percentile(a, q))


def png_bytes(im) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def main() -> None:
    clf = OnnxClassifier(MODEL)
    rows = []
    x1 = np.random.default_rng(0).normal(size=(64, 3, 64, 64)).astype(np.float32)
    for bs in (1, 4, 16, 64):
        x = x1[:bs]
        for _ in range(20):
            clf.predict(x)
        t = []
        for _ in range(200):
            s = time.perf_counter()
            clf.predict(x)
            t.append((time.perf_counter() - s) * 1000)
        rows.append((bs, pct(t, 50), pct(t, 95), bs / (np.median(t) / 1000)))
    ort_tbl = "| batch | p50 ms | p95 ms | images/s (at p50) |\n|---|---|---|---|\n" + "\n".join(
        f"| {b} | {a:.2f} | {c:.2f} | {d:.0f} |" for b, a, c, d in rows)

    data = png_bytes(make_creative(1, False, 300, 250, text=True))
    t = []
    for _ in range(200):
        s = time.perf_counter()
        clf.predict(preprocess(decode_safe(data, 5 << 20, 25_000_000, 8192))[None])
        t.append((time.perf_counter() - s) * 1000)
    pipe = f"decode+preprocess+ONNX, 300x250 PNG, batch 1: p50 {pct(t, 50):.2f} ms, p95 {pct(t, 95):.2f} ms (n=200)"

    with tempfile.TemporaryDirectory() as d:
        st = Settings(database_url=f"sqlite:///{d}/b.db", admin_token="x", ocr="off", policies_dir="policies")
        with TestClient(create_app(st, clf, fakeredis.FakeRedis())) as c:
            imgs = [png_bytes(make_creative(10 + i, bool(i % 2), text=True)) for i in range(100)]
            for im in imgs[:10]:
                c.post("/v1/check", files={"file": ("a.png", im, "image/png")})
            lat = []
            for im in imgs:
                s = time.perf_counter()
                r = c.post("/v1/check", files={"file": ("a.png", im, "image/png")})
                lat.append((time.perf_counter() - s) * 1000)
                assert r.status_code == 200
    api = f"POST /v1/check in-process, 100 distinct PNGs: p50 {pct(lat, 50):.1f} ms, p95 {pct(lat, 95):.1f} ms, p99 {pct(lat, 99):.1f} ms"

    out = f"""# Latency (self-measured)

Machine: {platform.platform()}, {platform.machine()}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}.
ONNX Runtime CPU provider, 1 intra-op thread. Numbers vary run to run; re-run `make bench`.

## ONNX Runtime inference (64x64 input, 200 iterations after 20 warm-up)
{ort_tbl}

## Per image
- {pipe}

## HTTP (lower bound)
- {api}
- Excludes network, Postgres and Tesseract (SQLite + fakeredis, OCR off).
"""
    Path("benchmarks").mkdir(exist_ok=True)
    Path("benchmarks/latency.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()

# CreativeCheck

Ad-creative moderation and brand-safety API. Upload an image, get a verdict (`approve` / `review` / `reject`) with reasons, from a CNN served with ONNX Runtime plus classical checks, under per-advertiser, per-placement policies you can change at runtime.

**This is a serving/policy/review demo, not certified moderation.** There is no real vision model and no real unsafe-content data here. The classifier is a small CNN trained on synthetic images where "flagged" is a proxy class (hazard-stripe / noise overlay). See [Limitations](#limitations).

## Problem

Ad platforms must screen creatives before they run: unsafe content, disallowed claims in text, low quality (blur, low resolution, wrong aspect for the placement) and re-submitted duplicates. Rules differ per advertiser and placement, borderline cases need a human, and every decision must be auditable (which model, which policy).

## Result (all numbers self-measured, synthetic data)

Held-out synthetic test split, 800 images (400 clean / 400 flagged), thresholds picked on a separate validation split. Full output: [benchmarks/eval.md](benchmarks/eval.md); latency: [benchmarks/latency.md](benchmarks/latency.md).

Confusion matrix at the **review** threshold 0.47 (flag everything at or above):

| | pred clean | pred flagged |
|---|---|---|
| true clean | 293 | 107 |
| true flagged | 14 | 386 |

Confusion matrix at the **reject** threshold 0.98 (auto-reject):

| | pred clean | pred flagged |
|---|---|---|
| true clean | 398 | 2 |
| true flagged | 202 | 198 |

Between 0.47 and 0.98 is the manual-review band: 293 of 800 test images (188 truly flagged, 105 truly clean).

### False positives vs false negatives

- Review threshold: chosen as the highest value keeping validation recall >= 0.95. On test it misses 14 of 400 flagged (3.5% FN) at the price of 107 clean images (26.8% of clean) landing in review or reject. That is the deliberate trade: a missed unsafe creative is worse than a human glance at a clean one.
- Reject threshold: lowest value with validation precision >= 0.99. On test only 2 clean images are auto-rejected (FP), but half the flagged images (202) are not auto-rejected and go to review instead. Auto-reject is conservative by design; the cost is reviewer load.
- The 0.95 / 0.99 targets are a stated business choice ([ADR-0005](docs/decisions/0005-threshold-selection.md)), not derived. Widening the review band lowers FN and raises reviewer workload.
- Errors concentrate on weakly-overlaid flagged images and the clean "confuser" ribbons that mimic them (30% of clean images). Real-world error structure would differ.

Classical detectors (synthetic, 200-sample sets): blur accuracy 0.985 (3.0% of sharp images wrongly flagged, 0% of blurred missed; flat low-texture images are the weak spot), text-region accuracy 0.978, dHash near-dup recall 0.995 with 0.000 false matches on unrelated images.

Latency on this machine (Apple arm64, 10 cores, one ORT thread): ONNX batch 1 p50 0.30 ms; decode+preprocess+ONNX p50 1.81 ms; in-process `POST /v1/check` p50 4.5 ms / p95 5.0 ms (SQLite + fake Redis, OCR off, no network, so a lower bound). Throughput is flat across batch sizes 1 to 64 (about 3.3-3.5k images/s) for this tiny model.

ONNX export vs torch: max |logit diff| 2.9e-06 on 16 images, enforced by a test.

## Architecture

```mermaid
flowchart LR
  C[Client] -->|POST /v1/check| API[FastAPI api]
  C -->|POST /v1/batches| API
  API -->|decode_safe + preprocess| AN[Analyzer]
  AN --> ORT[ONNX Runtime CPU]
  AN --> CL[blur / text / dHash / OCR adapter]
  AN --> POL[Policy engine]
  API -->|enqueue| R[(Redis list)]
  R -->|BLMOVE micro-batch| W[Worker]
  W --> AN
  W -->|signed webhook| H[Client webhook]
  API --> PG[(Postgres: policies, verdicts, hashes, reviews)]
  W --> PG
  POL --> PG
  API -->|/metrics| P[Prometheus] --> G[Grafana]
  W -->|:9101 metrics| P
  REV[Reviewer] -->|POST /v1/reviews/id| API
```

Decisions are in [docs/decisions](docs/decisions) (ADR-0001 to 0007).

## Run

```bash
cp .env.example .env
docker compose up --build        # api :8000, prometheus :9090, grafana :3000
curl -s localhost:8000/healthz
curl -s -F file=@samples/clean.png -F placement=banner_300x250 localhost:8000/v1/check
```

Local without Docker (SQLite, needs a Redis for batches; `/v1/check` works without):

```bash
uv sync --group dev --group train     # UV_HTTP_TIMEOUT=300 if torch download is slow
uv run --group train python -m creativecheck.train      # regenerates models/ (about 1 min)
uv run pytest -q && uv run ruff check . && uv run mypy creativecheck
uv run python -m creativecheck.evaluate && uv run python -m creativecheck.bench
```

The trained ONNX model, thresholds JSON and golden parity file are committed under `models/` so the service runs offline; training uses torch, the server does not import it.

## API

OpenAPI: [openapi.json](openapi.json). Admin endpoints need `X-Admin-Token` (`CC_ADMIN_TOKEN`).

| Endpoint | Purpose |
|---|---|
| `POST /v1/check` | multipart `file`, optional `placement`, `advertiser_id`, `policy_id`. Synchronous verdict. |
| `POST /v1/batches` | many files + optional `webhook_url`; returns batch id. Worker processes in micro-batches. |
| `GET /v1/batches/{id}` | status and per-item verdicts. |
| `PUT /v1/policies/{id}` (admin) | replace policy; validated; version bumps; applies to the next verdict, no redeploy. |
| `POST /v1/reviews/{verdict}` (admin) | reviewer decision on a `review` verdict, stored as labeled data. |
| `GET /v1/reviews/pending`, `GET /v1/reviews/export` | review queue; labeled export. |
| `GET /v1/verdicts/{id}`, `/healthz`, `/metrics` | audit lookup, health, Prometheus. |

Every verdict stores `model_version` (name + ONNX sha) and `policy_id` / `policy_version`. Webhooks are HMAC-SHA256 signed and refuse private/loopback targets by default.

Prometheus metrics: request latency histogram, queue depth, verdict distribution, rejected-input codes, inference batch size/latency, webhook outcomes. Grafana dashboard: `monitoring/grafana/dashboards/creativecheck.json`.

## Hostile input handling

Oversized, over-budget (decompression bomb), truncated, corrupt, empty, non-PNG/JPEG/WEBP (BMP, GIF, SVG) and animated inputs are rejected with 4xx JSON errors, never a crash ([ADR-0003](docs/decisions/0003-safe-decoding.md)); `tests/test_hostile_inputs.py` includes a 20000x20000 bomb and a check that a valid image still works afterward.

## Datasets and licences

None third-party. Every training/eval image is generated from a seed by `creativecheck/synth.py` (own code, MIT). No real ad, game or explicit imagery is used ([ADR-0002](docs/decisions/0002-synthetic-proxy-data.md)). Splits use disjoint seed ranges (train 0.., val 100000.., test 200000..).

## Limitations

- The blur threshold (5) was tuned on seeds from the same family as the eval sample (300000+), so the blur accuracy of 0.985 is partly fitted to it. See the comment in `evaluate.py`.

- The classifier is a proxy model on synthetic data: the numbers above say nothing about real unsafe-content accuracy, bias across skin tones, cultures or art styles, or adversarial robustness. Not certified moderation; do not use for real decisions without a licensed, consented dataset, a real model and a bias audit.
- The claims-in-text check needs Tesseract (installed in the Docker image, not on the dev machine used here). Without it the verdict lists `checks_skipped: ["claims_ocr"]` rather than silently passing. The OCR path was only tested with a fake OCR adapter, not real Tesseract output. The text-region check is geometric and finds text-like areas, not words.
- Blur uses Laplacian variance; flat, low-texture creatives can look blurry (3% FP on synthetic sharp images).
- Near-dup lookup is a linear scan over a recent-hash window ([ADR-0001](docs/decisions/0001-postgres-and-redis.md)).
- Queue is at-least-once; webhook delivery is best-effort (3 tries).
- Batching gives no throughput gain for this small model ([ADR-0007](docs/decisions/0007-micro-batching-and-queue.md)).
- Request bodies are read into memory before the size check; put a body-size cap on the reverse proxy.
- No auth beyond a shared admin token; no per-advertiser rate limits.

## What next

Swap in a real licensed model behind the `Classifier` interface and recalibrate thresholds; retrain from exported reviewer labels; BK-tree or indexed near-dup search; per-tenant auth and rate limits; GPU/OpenVINO execution provider; model/policy canary rollout.

## Verification status

Local: pytest, ruff, mypy pass (36 tests). Docker image build did not finish within a 540 s cap and `docker compose up` was not run; see `benchmarks/README.md`.

## License

MIT

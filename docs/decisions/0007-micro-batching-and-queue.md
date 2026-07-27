# ADR-0007: Micro-batching worker

Status: accepted

## Context
Batching usually amortises per-call overhead for CNN inference, but single `/v1/check` calls must stay low-latency. Measured caveat: for this tiny 64x64 CNN on one ORT thread, throughput is flat across batch sizes (about 3.3-3.5k images/s for batch 1 to 64, benchmarks/latency.md), so batching buys little here; it is kept because a real, larger model benefits and the queue needs a unit of work.

## Decision
`/v1/check` runs synchronously (batch of 1). `/v1/batches` enqueues items; the worker takes up to `CC_BATCH_SIZE` items or waits `CC_BATCH_WAIT_MS` after the first, runs one batched ONNX call, writes verdicts, acks, then posts an HMAC-SHA256-signed webhook with retries. Webhook URLs are checked against private/loopback ranges (SSRF) unless `CC_ALLOW_PRIVATE_WEBHOOKS` is set.

## Consequences
Wait time adds up to `batch_wait_ms` latency to bulk items. One ORT thread per worker process: scale by adding workers. Webhook delivery is best-effort (3 tries); clients can always poll `GET /v1/batches/{id}`.

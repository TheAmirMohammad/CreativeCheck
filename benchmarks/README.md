# Benchmarks

Self-measured only. Regenerate: `make eval` (eval.md) and `make bench` (latency.md).

- `eval.md`: confusion matrices, review band, detector accuracy on synthetic held-out data.
- `latency.md`: ONNX Runtime inference by batch size, per-image pipeline, in-process HTTP latency.

Not measured: real Postgres/Redis/network latency, Tesseract OCR, concurrent load, Docker image run.

## Docker status (this machine, 2026-11-18)
`docker compose build` was run with a 540 s cap and was killed by the cap (exit 124) while still installing Python deps in the image (apt tesseract install took about 3 min on this network). `docker compose up` was NOT run; the image and compose stack are unverified.

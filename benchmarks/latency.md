# Latency (self-measured)

Machine: macOS-27.3-arm64-arm-64bit, arm64, 10 logical CPUs, Python 3.12.0.
ONNX Runtime CPU provider, 1 intra-op thread. Numbers vary run to run; re-run `make bench`.

## ONNX Runtime inference (64x64 input, 200 iterations after 20 warm-up)
| batch | p50 ms | p95 ms | images/s (at p50) |
|---|---|---|---|
| 1 | 0.30 | 0.34 | 3321 |
| 4 | 1.16 | 1.26 | 3445 |
| 16 | 4.60 | 4.72 | 3480 |
| 64 | 18.80 | 19.76 | 3404 |

## Per image
- decode+preprocess+ONNX, 300x250 PNG, batch 1: p50 1.81 ms, p95 1.86 ms (n=200)

## HTTP (lower bound)
- POST /v1/check in-process, 100 distinct PNGs: p50 4.5 ms, p95 5.0 ms, p99 5.2 ms
- Excludes network, Postgres and Tesseract (SQLite + fakeredis, OCR off).

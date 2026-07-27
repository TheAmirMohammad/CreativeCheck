# ADR-0003: Safe image decoding limits

Status: accepted

## Context
Uploads are hostile by default: decompression bombs, truncated/corrupt files, polyglots, animated images, SVG.

## Decision
`imaging.decode_safe` checks in order: byte size, header-only `Image.open` (no pixel decode), format allowlist PNG/JPEG/WEBP (by sniffed content, not filename or content-type), pixel budget (w*h) and max side, reject animation, only then full decode (Pillow's default refuses truncated files). All failures raise `ImageRejected(code, message, status)` mapped to a 4xx JSON error. A `DecompressionBombError` from Pillow is also caught and mapped to a rejection as a second line of defence; the explicit pixel budget is the primary guard.

## Consequences
Legit large images above 25 Mpx / 8192 px are rejected (configurable via `CC_MAX_PIXELS`, `CC_MAX_SIDE`). Request bodies are still read into memory before the size check; a reverse proxy should cap body size in production (documented limitation).

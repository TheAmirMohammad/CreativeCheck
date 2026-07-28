"""Safe decode + the ONE preprocessing function shared by training and serving (ADR-0004)."""
import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
INPUT_SIZE = 64
MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
STD = np.array([0.25, 0.25, 0.25], dtype=np.float32)


class ImageRejected(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def decode_safe(data: bytes, max_bytes: int, max_pixels: int, max_side: int) -> np.ndarray:
    """Return RGB uint8 HxWx3. Every failure mode becomes ImageRejected, never a crash.

    Order matters: size -> header-only open (dimensions, format) -> pixel budget -> full decode.
    Pillow's own MAX_IMAGE_PIXELS guard is not relied upon (it only warns below 2x the limit).
    """
    if not data:
        raise ImageRejected("empty_file", "file is empty", 400)
    if len(data) > max_bytes:
        raise ImageRejected("file_too_large", f"file exceeds {max_bytes} bytes", 413)
    try:
        with Image.open(io.BytesIO(data)) as im:  # parses the header only
            fmt, (w, h) = im.format, im.size
            if fmt not in ALLOWED:
                raise ImageRejected("unsupported_format", f"format {fmt} not allowed", 415)
            if w * h > max_pixels or max(w, h) > max_side:
                raise ImageRejected(
                    "too_many_pixels", f"{w}x{h} exceeds pixel budget (decompression bomb)", 413
                )
            if getattr(im, "n_frames", 1) > 1:
                raise ImageRejected("animated_image", "animated images are not accepted", 415)
            im.load()
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImageRejected:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError, MemoryError) as e:
        # OSError covers truncated files; SyntaxError is what Pillow raises for broken PNG chunks
        raise ImageRejected("malformed_image", f"cannot decode image: {type(e).__name__}") from e
    except Image.DecompressionBombError as e:  # pragma: no cover - belt and braces
        raise ImageRejected("too_many_pixels", "decompression bomb", 413) from e


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 -> float32 CHW normalized. Used by train.py AND the server, unchanged."""
    small = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    x = (small.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(x.transpose(2, 0, 1))

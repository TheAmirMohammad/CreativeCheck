"""Classical checks: blur, text regions, perceptual hash, optional OCR adapter."""
import shutil
import subprocess
from typing import Protocol

import cv2
import numpy as np


def _gray(rgb: np.ndarray, max_side: int = 512) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = max_side / max(g.shape)
    if s < 1:  # scale-normalise so blur scores are comparable across resolutions
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return g


def blur_score(rgb: np.ndarray) -> float:
    """Variance of the Laplacian on a <=512px grayscale copy. Low = blurry (or flat)."""
    return float(cv2.Laplacian(_gray(rgb), cv2.CV_64F).var())


def text_ratio(rgb: np.ndarray) -> float:
    """Fraction of image area covered by text-like regions (no OCR, geometry only).

    Morphological gradient -> Otsu -> close horizontally to merge letters into lines ->
    keep wide, short, dense components. Heuristic: it finds text-like texture, not words.
    """
    g = _gray(rgb)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    h, w = g.shape
    area = 0
    for i in range(1, n):
        _, _, cw, ch, a = stats[i]
        if cw >= 3 * ch and ch >= 6 and cw >= 20 and ch <= h * 0.25 and a / (cw * ch) > 0.35:
            area += cw * ch
    return min(1.0, area / float(w * h))


def dhash(rgb: np.ndarray) -> str:
    """64-bit difference hash as 16 hex chars."""
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


class Ocr(Protocol):
    def read(self, rgb: np.ndarray) -> str: ...


class TesseractOcr:
    def read(self, rgb: np.ndarray) -> str:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            return ""
        p = subprocess.run(
            ["tesseract", "stdin", "stdout"], input=buf.tobytes(), capture_output=True, timeout=10, check=False
        )
        return p.stdout.decode("utf-8", "ignore")


def make_ocr(mode: str) -> Ocr | None:
    """None means 'claims check unavailable' and the verdict says so instead of silently passing."""
    if mode == "off":
        return None
    return TesseractOcr() if shutil.which("tesseract") else None

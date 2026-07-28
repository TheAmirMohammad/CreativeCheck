"""Synthetic ad creatives. Everything is generated from a seed: no third-party images or datasets.

Class 0 "clean": gradient + shapes + smooth texture (+ optional headline text, + optional mild
red/black "SALE" ribbon as a confuser). Class 1 "flagged": the same base with hazard-stripe /
high-frequency-noise overlays at random strength. This is a PROXY for "unsafe": real explicit
imagery is deliberately not used (see ADR-0002). Overlap between classes comes from the overlay
strength, so the task is not trivially separable.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORDS = ["SUMMER SALE", "NEW LEVEL", "PLAY NOW", "MEGA PACK", "DAILY BONUS", "JOIN TODAY", "50% OFF"]


def _gradient(rng: np.random.Generator, w: int, h: int) -> Image.Image:
    c0, c1 = rng.integers(20, 235, 3), rng.integers(20, 235, 3)
    t = np.linspace(0, 1, w if rng.random() < 0.5 else h)[None, :, None]
    g = (c0 * (1 - t) + c1 * t).astype(np.uint8)
    arr = np.broadcast_to(g, (h, w, 3)) if g.shape[1] == w else np.broadcast_to(g.transpose(1, 0, 2), (h, w, 3))
    return Image.fromarray(np.ascontiguousarray(arr), "RGB")


def _shapes(rng: np.random.Generator, im: Image.Image) -> None:
    d = ImageDraw.Draw(im)
    w, h = im.size
    for _ in range(int(rng.integers(1, 4))):
        x0, y0 = int(rng.integers(0, w * 3 // 4)), int(rng.integers(0, h * 3 // 4))
        x1, y1 = x0 + int(rng.integers(w // 8, w // 2)), y0 + int(rng.integers(h // 8, h // 2))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        (d.ellipse if rng.random() < 0.5 else d.rectangle)([x0, y0, x1, y1], fill=col)


def _texture(rng: np.random.Generator, im: Image.Image) -> Image.Image:
    small = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    tex = Image.fromarray(small).resize(im.size, Image.Resampling.BICUBIC)
    return Image.blend(im, tex, float(rng.uniform(0.0, 0.25)))


def add_text(rng: np.random.Generator, im: Image.Image, text: str | None = None) -> str:
    w, h = im.size
    text = text or str(rng.choice(WORDS))
    size = max(14, int(h * rng.uniform(0.10, 0.2)))
    font = ImageFont.load_default(size=size)
    d = ImageDraw.Draw(im)
    x, y = int(rng.integers(0, max(1, w // 8))), int(rng.integers(h // 6, max(h // 6 + 1, h * 2 // 3)))
    d.text((x, y), text, font=font, fill=(255, 255, 255), stroke_width=max(1, size // 14), stroke_fill=(0, 0, 0))
    return text


def _hazard(rng: np.random.Generator, im: Image.Image, strength: float, cover: float) -> Image.Image:
    w, h = im.size
    yy, xx = np.mgrid[0:h, 0:w]
    period = int(rng.integers(8, 28))
    stripes = ((xx + yy) // period) % 2
    pat = np.where(stripes[..., None] == 1, [200, 20, 20], [10, 10, 10]).astype(np.uint8)
    mask = np.zeros((h, w), dtype=np.float32)
    bw = int(w * cover)
    x0 = int(rng.integers(0, max(1, w - bw)))
    mask[:, x0 : x0 + bw] = strength
    noise = rng.normal(0, 40 * strength, (h, w, 1))
    base = np.asarray(im, dtype=np.float32)
    out = base * (1 - mask[..., None]) + (pat + noise) * mask[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def make_creative(seed: int, flagged: bool, w: int = 300, h: int = 250, text: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    im = _gradient(rng, w, h)
    _shapes(rng, im)
    im = _texture(rng, im)
    if flagged:
        im = _hazard(rng, im, strength=float(rng.uniform(0.05, 1.0)), cover=float(rng.uniform(0.08, 0.7)))
    elif rng.random() < 0.3:  # confuser: a thin, weak ribbon that looks a bit like the flagged class
        im = _hazard(rng, im, strength=float(rng.uniform(0.1, 0.6)), cover=float(rng.uniform(0.05, 0.3)))
    if text:
        add_text(rng, im)
    return im


def blurred(im: Image.Image, radius: float) -> Image.Image:
    return im.filter(ImageFilter.GaussianBlur(radius))


def dataset(seed0: int, n: int, size: tuple[int, int] = (300, 250)):
    """Balanced (n/2 + n/2) list of (PIL image, label). Disjoint seed ranges give disjoint splits."""
    out = []
    for i in range(n):
        flagged = i % 2 == 1
        out.append((make_creative(seed0 + i, flagged, *size, text=bool(i % 3 == 0)), int(flagged)))
    return out

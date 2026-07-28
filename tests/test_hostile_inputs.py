"""DoD: malformed, oversized or hostile images are rejected without crashing the service."""
import io

import pytest
from PIL import Image

from creativecheck.synth import make_creative
from tests.conftest import png


def post(client, data: bytes, name="x.png"):
    return client.post("/v1/check", files={"file": (name, data)})


def bomb() -> bytes:
    # 20000x20000 = 400 MP solid colour: a few hundred KB on disk, ~1.2 GB if decoded
    b = io.BytesIO()
    Image.new("RGB", (20000, 20000)).save(b, "PNG", compress_level=9)
    return b.getvalue()


def test_decompression_bomb(client, settings):
    data = bomb()
    assert len(data) < 5_000_000
    client.app.state.an.s.max_bytes = 10_000_000
    r = post(client, data)
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_many_pixels"


@pytest.mark.parametrize("data,code,status", [
    (b"", "empty_file", 400),
    (b"not an image at all", "malformed_image", 422),
    (b"<svg xmlns='http://www.w3.org/2000/svg'><script>alert(1)</script></svg>", "malformed_image", 422),
    (b"GIF89a" + b"\x00" * 50, "malformed_image", 422),
    (b"\xff\xd8\xff\xe0" + b"\x00" * 30, "malformed_image", 422),
    (b"A" * 300_000, "file_too_large", 413),
])  # fmt: skip
def test_rejections(client, data, code, status):
    r = post(client, data)
    assert (r.status_code, r.json()["error"]["code"]) == (status, code)
    assert client.get("/healthz").status_code == 200  # still alive


def test_truncated_png(client):
    good = png(make_creative(1, False))
    r = post(client, good[: len(good) // 2])
    assert r.status_code == 422 and r.json()["error"]["code"] == "malformed_image"


def test_corrupt_png_chunk(client):
    good = bytearray(png(make_creative(1, False)))
    for i in range(40, 90):
        good[i] ^= 0xFF
    assert post(client, bytes(good)).status_code == 422


def test_bmp_format_not_allowed(client):
    b = io.BytesIO()
    make_creative(1, False, 50, 50).save(b, "BMP")
    r = post(client, b.getvalue())
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_format"


def test_animated_rejected(client):
    b = io.BytesIO()
    a = make_creative(1, False, 40, 40)
    a.save(b, "GIF", save_all=True, append_images=[make_creative(2, False, 40, 40)])
    assert post(client, b.getvalue()).status_code == 415


def test_valid_after_hostile(client):
    post(client, b"junk")
    assert post(client, png(make_creative(3, False))).status_code == 200

import numpy as np

from creativecheck import checks
from creativecheck.synth import add_text, blurred, make_creative


def arr(im):
    return np.asarray(im.convert("RGB"))


def test_blur_orders_sharp_over_blurred():
    im = make_creative(5, False, 300, 250, text=True)
    assert checks.blur_score(arr(im)) > 3 * checks.blur_score(arr(blurred(im, 4)))


def test_text_detected():
    rng = np.random.default_rng(0)
    plain = make_creative(11, False)
    texty = plain.copy()
    add_text(rng, texty, "MEGA PACK")
    assert checks.text_ratio(arr(texty)) > checks.text_ratio(arr(plain)) + 0.02


def test_dhash_near_dup():
    a = make_creative(3, False)
    b = a.resize((150, 125))
    c = make_creative(4, True)
    ha, hb, hc = (checks.dhash(arr(x)) for x in (a, b, c))
    assert checks.hamming(ha, hb) <= 6 < checks.hamming(ha, hc)

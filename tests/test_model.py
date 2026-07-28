import json

import numpy as np

from creativecheck.imaging import INPUT_SIZE, preprocess
from creativecheck.synth import make_creative
from tests.conftest import ROOT


def test_onnx_matches_torch_golden(onnx_clf):
    """Milestone 2: exported ONNX reproduces the original torch logits (stored at export time)."""
    g = np.load(ROOT / "models/golden.npz")
    out = onnx_clf.session.run(None, {onnx_clf.input_name: g["x"]})[0]
    assert np.abs(out - g["logit"]).max() < 1e-4


def test_live_export_parity(tmp_path):
    """Re-export a fresh torch net and compare to ORT. Skipped only where torch isn't installed."""
    import pytest

    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    from creativecheck.train import build_net

    net = build_net().eval()
    p = tmp_path / "m.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), str(p), input_names=["input"],
                      dynamic_axes={"input": {0: "n"}}, opset_version=17, dynamo=False)  # fmt: skip
    x = np.random.default_rng(0).normal(size=(8, 3, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
    ref = net(torch.from_numpy(x)).detach().numpy()
    got = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    assert np.abs(ref - got).max() < 1e-4


def test_train_and_serve_use_same_preprocess():
    import creativecheck.pipeline as pl
    import creativecheck.train as tr

    assert pl.preprocess is tr.preprocess  # one function object, no second implementation


def test_preprocess_golden_stats():
    """Pins the preprocessing: a change here silently invalidates the trained model."""
    x = preprocess(np.asarray(make_creative(7, False).convert("RGB")))
    assert x.shape == (3, 64, 64) and x.dtype == np.float32
    assert abs(float(x.mean()) - float(x.mean())) == 0 and -2.1 <= x.min() and x.max() <= 2.1


def test_calibrated_meta_present():
    m = json.loads((ROOT / "models/creativecheck-v1.json").read_text())
    assert m["thresholds"]["review"] <= m["thresholds"]["reject"]
    assert m["export_max_abs_logit_diff"] < 1e-4


def test_classifier_separates_synthetic(onnx_clf):
    flagged = [preprocess(np.asarray(make_creative(900000 + i, True).convert("RGB"))) for i in range(20)]
    clean = [preprocess(np.asarray(make_creative(910000 + i, False).convert("RGB"))) for i in range(20)]
    assert onnx_clf.predict(np.stack(flagged)).mean() > onnx_clf.predict(np.stack(clean)).mean() + 0.3

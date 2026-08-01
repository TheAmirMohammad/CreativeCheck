"""Train the baseline CNN on synthetic data, export to ONNX, write eval + calibration artifacts.

Run:  uv run --group train python -m creativecheck.train
Needs torch (train group). The server never imports this module.
Splits use disjoint seed ranges: train 0.., val 100000.., test 200000..
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from creativecheck.imaging import INPUT_SIZE, preprocess

MODEL_NAME = "creativecheck-v1"
OUT = Path("models")
N_TRAIN, N_VAL, N_TEST = 2400, 600, 800


def to_xy(split):
    x = np.stack([preprocess(np.asarray(im.convert("RGB"))) for im, _ in split])
    y = np.array([lab for _, lab in split], dtype=np.float32)
    return x, y


def build_net():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 1),
    )  # fmt: skip


def pr_table(y: np.ndarray, p: np.ndarray):
    rows = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = p >= t
        tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        rows.append({"t": float(t), "precision": tp / (tp + fp) if tp + fp else 1.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0, "fp": fp, "fn": fn})  # fmt: skip
    return rows


def pick_thresholds(rows):
    """review = highest t that still keeps recall >= 0.95 (send anything above it to a human);
    reject = lowest t with precision >= 0.99 (auto-reject only when nearly certain). ADR-0005."""
    review = max((r["t"] for r in rows if r["recall"] >= 0.95), default=0.05)
    reject = min((r["t"] for r in rows if r["precision"] >= 0.99), default=0.95)
    return review, max(reject, review)


def confusion(y, p, t):
    pred = p >= t
    return {"tn": int(((pred == 0) & (y == 0)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
            "fn": int(((pred == 0) & (y == 1)).sum()), "tp": int(((pred == 1) & (y == 1)).sum())}  # fmt: skip


def main() -> None:
    import onnxruntime as ort
    import torch
    from torch import nn

    from creativecheck.synth import dataset

    torch.manual_seed(0)
    np.random.seed(0)
    xtr, ytr = to_xy(dataset(0, N_TRAIN))
    xva, yva = to_xy(dataset(100_000, N_VAL))
    xte, yte = to_xy(dataset(200_000, N_TEST))
    net = build_net()
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    lossf = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(xtr), torch.from_numpy(ytr)
    for epoch in range(15):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            lossf(net(xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
    net.eval()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{MODEL_NAME}.onnx"
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    torch.onnx.export(net, (dummy,), str(path), input_names=["input"], output_names=["logit"],
                      dynamic_axes={"input": {0: "n"}, "logit": {0: "n"}}, opset_version=17,
                      dynamo=False)  # fmt: skip

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def probs(x):
        return 1 / (1 + np.exp(-sess.run(None, {"input": x})[0].reshape(-1)))

    pva, pte = probs(xva), probs(xte)
    review_t, reject_t = pick_thresholds(pr_table(yva, pva))
    with torch.no_grad():
        ref = net(torch.from_numpy(xte[:16])).numpy()
    ort_out = sess.run(None, {"input": xte[:16]})[0]
    parity = float(np.abs(ref - ort_out).max())
    # golden file lets the parity test run in environments without torch
    np.savez_compressed(OUT / "golden.npz", x=xte[:16], logit=ref)
    meta = {
        "name": MODEL_NAME, "input_size": INPUT_SIZE, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "task": "synthetic proxy classifier (hazard-stripe/noise overlay vs clean creative)",
        "splits": {"train": N_TRAIN, "val": N_VAL, "test": N_TEST},
        "thresholds": {"review": review_t, "reject": reject_t},
        "test_confusion_at_review": confusion(yte, pte, review_t),
        "test_confusion_at_reject": confusion(yte, pte, reject_t),
        "test_confusion_at_0.5": confusion(yte, pte, 0.5),
        "val_pr": pr_table(yva, pva), "test_pr": pr_table(yte, pte),
        "export_max_abs_logit_diff": parity,
    }  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in meta if "confusion" in k or k in ("thresholds", "export_max_abs_logit_diff")}, indent=1))


if __name__ == "__main__":
    main()

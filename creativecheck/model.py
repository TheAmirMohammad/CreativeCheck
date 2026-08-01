"""ONNX Runtime adapter. The model is behind `Classifier` so tests/other backends can swap it."""
import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime as ort


class Classifier(Protocol):
    version: str

    def predict(self, batch: np.ndarray) -> np.ndarray:
        """float32 (N,3,H,W) -> P(flagged) float32 (N,)"""
        ...


class OnnxClassifier:
    def __init__(self, path: str):
        p = Path(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1  # one worker/process per core scales better than fat threads
        self.session = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta_path = p.with_suffix(".json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        self.version = f"{meta.get('name', p.stem)}+{sha}"
        self.meta = meta

    def predict(self, batch: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        return (1.0 / (1.0 + np.exp(-logits.reshape(-1)))).astype(np.float32)

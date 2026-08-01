import io
from pathlib import Path

import fakeredis
import numpy as np
import pytest
from fastapi.testclient import TestClient

from creativecheck.api import create_app
from creativecheck.config import Settings
from creativecheck.model import OnnxClassifier

ROOT = Path(__file__).resolve().parent.parent


def png(im) -> bytes:
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


class StubClf:
    """Deterministic stand-in: P(flagged) = mean red-ness. Lets API tests avoid model variance."""

    version = "stub+0"

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return np.full(len(batch), 0.0, dtype=np.float32)


@pytest.fixture(scope="session")
def onnx_clf():
    return OnnxClassifier(str(ROOT / "models/creativecheck-v1.onnx"))


@pytest.fixture
def settings(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path}/t.db", admin_token="tok",
                    policies_dir=str(ROOT / "policies"), ocr="off", max_bytes=200_000,
                    allow_private_webhooks=True, batch_wait_ms=5)  # fmt: skip


@pytest.fixture
def redis_fake():
    return fakeredis.FakeRedis()


@pytest.fixture
def client(settings, onnx_clf, redis_fake):
    with TestClient(create_app(settings, onnx_clf, redis_fake)) as c:
        yield c

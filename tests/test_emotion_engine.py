"""Tests for the Facial Emotion Detection Agent."""

from __future__ import annotations

import io
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from emotion_engine import EMOTION_LABELS, preprocess_face_grayscale, softmax


def test_softmax_sums_to_one() -> None:
    probs = softmax(np.array([1.2, -0.5, 2.3, 0.1, 0.0, -1.0, 0.4, 0.2]))
    assert np.isclose(np.sum(probs), 1.0)
    assert np.all(probs >= 0.0)


def test_grayscale_clahe_shape() -> None:
    sample = np.full((120, 120, 3), 90, dtype=np.uint8)
    tensor = preprocess_face_grayscale(sample, apply_clahe=True)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32


def test_health_endpoint() -> None:
    client = TestClient(app)
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["emotions"] == EMOTION_LABELS


def test_predict_upload_end_to_end() -> None:
    client = TestClient(app)
    img = Image.new("RGB", (128, 128), color=(110, 85, 70))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    res = client.post(
        "/api/predict",
        files={"file": ("face.jpg", buf.getvalue(), "image/jpeg")},
        data={"apply_clahe": "true"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["primary_emotion"] in EMOTION_LABELS
    assert 0.0 <= data["primary_confidence"] <= 100.0
    assert data["annotated_image"].startswith("data:image/jpeg;base64,")

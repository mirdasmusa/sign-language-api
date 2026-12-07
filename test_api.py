from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

import app as api_app
from model_service import NUM_KEYPOINTS, SEQUENCE_LENGTH, extract_keypoints

client = TestClient(api_app.app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["actions"] == ["hello", "thanks", "iloveyou"]


def test_metrics_endpoint():
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "total_requests" in data
    assert "avg_latency_ms" in data


def test_extract_keypoints_empty_results():
    dummy_results = SimpleNamespace(
        pose_landmarks=None,
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=None,
    )
    kp = extract_keypoints(dummy_results)
    assert kp.shape == (NUM_KEYPOINTS,)
    assert np.all(kp == 0)


def test_predict_keypoints_valid_mocked(monkeypatch):
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.85, 0.10, 0.05]])
    monkeypatch.setattr(api_app.service, "model", mock_model)

    payload = {"keypoints": [[0.0] * NUM_KEYPOINTS for _ in range(SEQUENCE_LENGTH)]}
    response = client.post("/predict-keypoints", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["action"] == "hello"
    assert data["confidence"] == 0.85


def test_predict_keypoints_invalid_shape(monkeypatch):
    mock_model = MagicMock()
    monkeypatch.setattr(api_app.service, "model", mock_model)

    payload = {"keypoints": [[0.0] * 10 for _ in range(5)]}
    response = client.post("/predict-keypoints", json=payload)

    assert response.status_code == 400

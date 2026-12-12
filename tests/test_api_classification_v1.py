from __future__ import annotations

import base64
import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from backend.agents.classification.model import CLASS_NAMES, WasteClassifier, save_model
from backend.agents.classification.schemas import ClassificationResult
from backend.agents.classification import service as classification_service
from backend.api import classification as classification_api
from backend.main import app


@pytest.fixture
def classifier_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    checkpoint_path = tmp_path / "waste_efficientnet_b0_v2.pt"
    save_model(
        WasteClassifier(weights=None),
        checkpoint_path,
        {
            "val_accuracy": 0.5,
            "test_accuracy": 0.4,
            "model_version": "test-classifier-v1",
            "trained_at": "2025-01-01T00:00:00+00:00",
            "metadata": {
                "dataset_provenance": "taco_v1",
                "is_synthetic": False,
            },
        },
    )
    monkeypatch.setattr(classification_api, "MODEL_PATH", checkpoint_path)
    monkeypatch.setattr(classification_service, "MODEL_PATH", checkpoint_path)
    classification_service.clear_model_cache()
    with TestClient(app) as client:
        yield client
    classification_service.clear_model_cache()
    torch.set_num_threads(previous_threads)


def _encoded_png(size: tuple[int, int] = (224, 224)) -> str:
    image = Image.new("RGB", size, (50, 100, 150))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def test_classify_valid_image(classifier_client: TestClient):
    response = classifier_client.post(
        "/v1/classification/classify",
        json={"image_base64": _encoded_png()},
    )

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["top_confidence"] <= 1
    assert len(body["predictions"]) == 3
    assert body["dataset_provenance"] == "taco_v1"
    assert body["model_version"]
    assert body["trained_classes"] == list(CLASS_NAMES)
    assert body["missing_classes"] == ["organic"]
    assert isinstance(body["needs_review"], bool)
    assert isinstance(body["review_threshold"], float)


def test_classify_needs_review(classifier_client: TestClient, monkeypatch: pytest.MonkeyPatch):
    result = ClassificationResult(
        predictions=[
            {"category": "glass", "confidence": 0.5},
            {"category": "paper", "confidence": 0.3},
            {"category": "metal", "confidence": 0.2},
        ],
        top_category="glass",
        top_confidence=0.5,
        needs_review=True,
        review_threshold=0.7,
        model_version="test-classifier-v1",
        trained_classes=list(CLASS_NAMES),
        missing_classes=["organic"],
        dataset_provenance="taco_v1",
        is_synthetic=False,
    )
    monkeypatch.setattr(classification_api, "classify_image", lambda _request: result)

    response = classifier_client.post(
        "/v1/classification/classify",
        json={"image_base64": _encoded_png()},
    )

    assert response.status_code == 200
    assert response.json()["needs_review"] is True


def test_classify_corrupted_image_returns_422(classifier_client: TestClient):
    response = classifier_client.post(
        "/v1/classification/classify",
        json={"image_base64": base64.b64encode(b"not an image").decode("ascii")},
    )

    assert response.status_code == 422


def test_classify_oversized_image_returns_422(classifier_client: TestClient):
    oversized_payload = base64.b64encode(b"x" * (10 * 1024 * 1024 + 1)).decode("ascii")

    response = classifier_client.post(
        "/v1/classification/classify",
        json={"image_base64": oversized_payload},
    )

    assert response.status_code == 422


def test_health_ready(classifier_client: TestClient):
    response = classifier_client.get("/v1/classification/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["model_version"] == "test-classifier-v1"


def test_health_model_missing_returns_unavailable_and_classify_503(
    classifier_client: TestClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    missing_model = tmp_path / "missing.pt"
    monkeypatch.setattr(classification_api, "MODEL_PATH", missing_model)
    monkeypatch.setattr(classification_service, "MODEL_PATH", missing_model)
    classification_service.clear_model_cache()

    with TestClient(app) as missing_client:
        health = missing_client.get("/v1/classification/health")
        prediction = missing_client.post(
            "/v1/classification/classify",
            json={"image_base64": _encoded_png()},
        )

    assert health.status_code == 200
    assert health.json()["status"] == "unavailable"
    assert prediction.status_code == 503


def test_info_endpoint(classifier_client: TestClient):
    response = classifier_client.get("/v1/classification/info")

    assert response.status_code == 200
    assert response.json()["classes"] == list(CLASS_NAMES)
    assert response.json()["trained_classes"] == list(CLASS_NAMES)
    assert response.json()["missing_classes"] == ["organic"]
    assert response.json()["dataset_provenance"] == "taco_v1"
    assert response.json()["review_threshold"] == 0.7


def test_latency_under_one_second(classifier_client: TestClient):
    import time

    started = time.perf_counter()
    response = classifier_client.post(
        "/v1/classification/classify",
        json={"image_base64": _encoded_png()},
    )
    latency = time.perf_counter() - started

    assert response.status_code == 200
    assert latency < 1

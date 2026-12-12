import base64

import pytest
from pydantic import ValidationError

from backend.agents.classification import (
    ClassificationRequest,
    ClassificationResult,
    ModelStatus,
    classify_image,
)
from backend.agents.classification import service as classification_service


def _result(
    confidences: list[tuple[str, float]],
    *,
    threshold: float = 0.7,
    needs_review: bool | None = None,
) -> ClassificationResult:
    sorted_confidences = sorted(confidences, key=lambda value: value[1], reverse=True)
    top_category, top_confidence = sorted_confidences[0]
    return ClassificationResult(
        predictions=[
            {"category": category, "confidence": confidence}
            for category, confidence in confidences
        ],
        top_category=top_category,
        top_confidence=top_confidence,
        needs_review=top_confidence < threshold if needs_review is None else needs_review,
        review_threshold=threshold,
        model_version="untrained-skeleton",
        trained_classes=["glass", "paper", "cardboard", "plastic", "metal", "trash", "unknown"],
        missing_classes=["organic"],
        dataset_provenance="taco_v1",
        is_synthetic=False,
    )


def test_valid_request_small_image():
    encoded_image = base64.b64encode(b"x" * 10_000).decode("ascii")

    request = ClassificationRequest(image_base64=encoded_image)

    assert len(base64.b64decode(request.image_base64)) == 10_000


def test_reject_oversized_image():
    oversized_payload = b"x" * (10 * 1024 * 1024 + 1)
    encoded_image = base64.b64encode(oversized_payload).decode("ascii")

    with pytest.raises(ValidationError, match="10 MiB"):
        ClassificationRequest(image_base64=encoded_image)


def test_reject_malformed_base64():
    with pytest.raises(ValidationError, match="valid standard base64"):
        ClassificationRequest(image_base64="not base64!")


def test_top3_sorted_by_confidence():
    result = _result(
        [("glass", 0.2), ("paper", 0.7), ("metal", 0.1)],
    )

    assert [item.category for item in result.predictions] == ["paper", "glass", "metal"]
    assert [item.confidence for item in result.predictions] == [0.7, 0.2, 0.1]


def test_needs_review_triggered():
    result = _result([("plastic", 0.5), ("paper", 0.3)], threshold=0.7)

    assert result.needs_review is True


def test_needs_review_not_triggered():
    result = _result([("metal", 0.9), ("glass", 0.1)], threshold=0.7)

    assert result.needs_review is False


def test_reject_invalid_category():
    with pytest.raises(ValidationError):
        _result([("unicorn", 0.9)])


def test_classify_image_fails_when_checkpoint_is_missing(tmp_path, monkeypatch):
    request = ClassificationRequest(image_base64=base64.b64encode(b"image").decode("ascii"))
    missing_checkpoint = tmp_path / "missing.pt"
    monkeypatch.setattr(classification_service, "MODEL_PATH", missing_checkpoint)
    classification_service.clear_model_cache()

    with pytest.raises(FileNotFoundError, match="Classification model not found"):
        classify_image(request)
    classification_service.clear_model_cache()


def test_schema_version_present():
    result = _result([("glass", 0.9), ("paper", 0.1)])

    assert result.schema_version == "1.0"


def test_reject_empty_predictions():
    with pytest.raises(ValidationError, match="at least 1 item"):
        ClassificationResult(
            predictions=[],
            top_category="unknown",
            top_confidence=0,
            needs_review=True,
            review_threshold=0.7,
            model_version="untrained-skeleton",
            trained_classes=["glass", "paper", "cardboard", "plastic", "metal", "trash", "unknown"],
            missing_classes=["organic"],
            dataset_provenance="taco_v1",
            is_synthetic=False,
        )


def test_reject_confidence_sum_over_tolerance():
    with pytest.raises(ValidationError, match="must not exceed 1.01"):
        _result([("paper", 0.8), ("cardboard", 0.22)])


def test_model_status_exported():
    assert ModelStatus.READY.value == "ready"
    assert ModelStatus.MISSING.value == "missing"

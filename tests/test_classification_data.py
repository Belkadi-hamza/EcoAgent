import json

from backend.agents.classification.data import (
    load_taco_annotations,
    map_taco_to_waste_category,
)


def test_map_taco_category_known():
    assert map_taco_to_waste_category("Plastic bottle") == "plastic"


def test_map_taco_category_unknown(caplog):
    assert map_taco_to_waste_category("Random object") == "unknown"
    assert "unmapped_taco_category" in caplog.text


def test_load_taco_annotations_uses_coco_index(tmp_path):
    annotation_path = tmp_path / "annotations.json"
    annotation_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "image.jpg"}],
                "annotations": [
                    {
                        "id": 2,
                        "image_id": 1,
                        "category_id": 3,
                        "bbox": [0, 0, 20, 20],
                        "area": 400,
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 3, "name": "Plastic bottle"}],
                "licenses": [],
            }
        ),
        encoding="utf-8",
    )

    annotations = load_taco_annotations(annotation_path)

    assert annotations["images"][0]["id"] == 1
    assert annotations["annotations"][0]["category_id"] == 3

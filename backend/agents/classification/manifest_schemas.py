"""Pydantic contracts for traceable TACO crop datasets and source-level splits."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.agents.classification.schemas import WasteCategory


class CropEntry(BaseModel):
    """A cropped annotation and its source-image, category, geometry, and license provenance."""

    model_config = ConfigDict(extra="forbid")

    crop_path: str = Field(min_length=1)
    source_image_id: int
    taco_category: str = Field(min_length=1)
    waste_category: WasteCategory
    license: str = Field(min_length=1)
    area_px: int = Field(ge=0)
    bbox: tuple[float, float, float, float]


class CropManifest(BaseModel):
    """Collection of crops with counts and dataset provenance for reproducibility."""

    model_config = ConfigDict(extra="forbid")

    entries: list[CropEntry]
    n_total: int = Field(ge=0)
    n_per_category: dict[str, int]
    dataset_provenance: Literal["taco_v1", "trashnet_v1"] = "taco_v1"
    generated_at: datetime
    seed: int = 42
    n_skipped_small: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> CropManifest:
        if self.n_total != len(self.entries):
            raise ValueError("n_total must match the number of manifest entries.")
        expected_counts: dict[str, int] = {}
        for entry in self.entries:
            expected_counts[entry.waste_category] = (
                expected_counts.get(entry.waste_category, 0) + 1
            )
        if self.n_per_category != expected_counts:
            raise ValueError("n_per_category must match the manifest entries.")
        return self


class SplitManifest(BaseModel):
    """Train/validation/test crop manifests created without splitting source images."""

    model_config = ConfigDict(extra="forbid")

    train: CropManifest
    val: CropManifest
    test: CropManifest

    @model_validator(mode="after")
    def validate_source_isolation(self) -> SplitManifest:
        source_sets = [
            {entry.source_image_id for entry in manifest.entries}
            for manifest in (self.train, self.val, self.test)
        ]
        if source_sets[0] & source_sets[1] or source_sets[0] & source_sets[2]:
            raise ValueError("A source image cannot appear in multiple splits.")
        if source_sets[1] & source_sets[2]:
            raise ValueError("A source image cannot appear in multiple splits.")
        return self

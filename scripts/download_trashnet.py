"""Download and prepare a checksum-pinned TrashNet resized dataset fallback."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
from typing import Any
from zipfile import ZipFile

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from backend.agents.classification.data import split_train_val_test
from backend.agents.classification.manifest_schemas import CropEntry, CropManifest

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "external" / "trashnet"
DEFAULT_PROCESSED_DIR = ROOT / "data" / "processed"
TRASHNET_URL = (
    "https://huggingface.co/datasets/garythung/trashnet/"
    "resolve/main/dataset-resized.zip"
)
TRASHNET_SHA256 = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"
TRASHNET_CLASSES = (
    "glass",
    "paper",
    "cardboard",
    "plastic",
    "metal",
    "trash",
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(output_dir: Path, force: bool) -> Path:
    archive_path = output_dir / "dataset-resized.zip"
    if not archive_path.is_file() or force:
        temporary_path = archive_path.with_suffix(".zip.part")
        digest = hashlib.sha256()
        try:
            session = requests.Session()
            retry = Retry(
                total=4,
                connect=4,
                read=2,
                status=4,
                backoff_factor=1,
                status_forcelist=(429, 500, 502, 503, 504),
                allowed_methods=frozenset({"GET"}),
            )
            session.mount("https://", HTTPAdapter(max_retries=retry))
            with session.get(
                TRASHNET_URL, stream=True, timeout=(15, 120)
            ) as response:
                response.raise_for_status()
                with temporary_path.open("wb") as file_handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            file_handle.write(chunk)
                            digest.update(chunk)
            if digest.hexdigest() != TRASHNET_SHA256:
                raise ValueError("TrashNet archive SHA-256 checksum mismatch.")
            os.replace(temporary_path, archive_path)
        except (requests.RequestException, OSError, ValueError):
            temporary_path.unlink(missing_ok=True)
            raise
    elif _sha256(archive_path) != TRASHNET_SHA256:
        raise ValueError("Existing TrashNet archive SHA-256 checksum mismatch.")
    return archive_path


def _extract_archive(archive_path: Path, output_dir: Path) -> Path:
    dataset_dir = output_dir / "dataset-resized"
    if dataset_dir.is_dir():
        return dataset_dir

    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                raise ValueError(f"Unsafe path in TrashNet archive: {member.filename!r}")
        archive.extractall(output_dir)
    if not dataset_dir.is_dir():
        raise ValueError("TrashNet archive does not contain dataset-resized/.")
    return dataset_dir


def download_trashnet(
    output_dir: Path = DEFAULT_OUT_DIR,
    *,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    force: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Fetch TrashNet, verify its published SHA-256, and make source-image splits.

    The Hugging Face dataset repository provides the resized images but does
    not provide a clear image-level license grant. The images are kept local;
    do not redistribute them or crops without verifying rights.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = _download_archive(output_dir, force)
    dataset_dir = _extract_archive(archive_path, output_dir)

    entries: list[CropEntry] = []
    category_counts: dict[str, int] = {}
    source_image_id = 0
    for category in TRASHNET_CLASSES:
        category_dir = dataset_dir / category
        if not category_dir.is_dir():
            raise ValueError(f"TrashNet category folder is missing: {category_dir}")
        images = sorted(
            path
            for path in category_dir.iterdir()
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        category_counts[category] = len(images)
        for image_path in images:
            with Image.open(image_path) as image:
                width, height = image.size
            entries.append(
                CropEntry(
                    crop_path=image_path.relative_to(output_dir).as_posix(),
                    source_image_id=source_image_id,
                    taco_category=f"TrashNet:{category}",
                    waste_category=category,
                    license="unspecified by TrashNet image source",
                    area_px=width * height,
                    bbox=(0.0, 0.0, float(width), float(height)),
                )
            )
            source_image_id += 1
    if any(count == 0 for count in category_counts.values()):
        raise ValueError(f"TrashNet is missing images for one or more classes: {category_counts}")

    manifest = CropManifest(
        entries=entries,
        n_total=len(entries),
        n_per_category=category_counts,
        dataset_provenance="trashnet_v1",
        generated_at=datetime.now(timezone.utc),
        seed=seed,
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = processed_dir / "trashnet_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "LICENSE_ATTRIBUTION.md").write_text(
        "# TrashNet attribution and image rights\n\n"
        "Dataset: Gary Thung and Mindy Yang, TrashNet, 2016; cite the "
        "[TrashNet repository](https://github.com/garythung/trashnet) when "
        "using these data. The MIT license in that repository applies to its "
        "code; it does not explicitly establish a license for each photograph. "
        "The Hugging Face dataset repository does not provide an image-level "
        "license grant. Keep this copy local and verify image rights before "
        "redistribution or publication.\n",
        encoding="utf-8",
    )
    splits = split_train_val_test(
        manifest,
        seed=seed,
        output_dir=processed_dir,
        output_prefix="trashnet",
    )
    result = {
        "event": "trashnet_dataset_prepared",
        "archive_sha256_verified": True,
        "archive_size_mb": round(archive_path.stat().st_size / (1024 * 1024), 2),
        "archive_sha256": TRASHNET_SHA256,
        "n_images": manifest.n_total,
        "n_per_category": category_counts,
        "split_sizes": {
            name: getattr(splits, name).n_total
            for name in ("train", "val", "test")
        },
        "manifest_path": str(manifest_path),
        "dataset_dir": str(dataset_dir),
    }
    logger.info(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    download_trashnet(
        args.out_dir,
        processed_dir=args.processed_dir,
        force=args.force,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

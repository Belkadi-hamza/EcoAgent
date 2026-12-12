"""Download pinned TACO annotations and source images with per-file SHA-256 records."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse
from zipfile import ZipFile

import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "data" / "external" / "taco"
TACO_COMMIT = "70479ad9adc3da971a8ae75ac97eb1026910eec7"
ANNOTATIONS_URL = (
    "https://raw.githubusercontent.com/pedropro/TACO/"
    f"{TACO_COMMIT}/data/annotations.json"
)
ANNOTATIONS_SHA256 = "812c2e3f0d336b437f276597715de2abb08bb8a641599c45f593d233ec66457b"
ZENODO_RECORD_URL = "https://zenodo.org/records/3587843"
ZENODO_ARCHIVE_URL = "https://zenodo.org/api/records/3587843/files/TACO.zip/content"
ZENODO_ARCHIVE_PUBLISHED_MD5 = "e9149407d883e21a8d224feef8210920"
ALLOWED_IMAGE_HOSTS = {"img.tacodataset.org", "olm-s3.s3.eu-west-1.amazonaws.com"}
LICENSE_ATTRIBUTION = """# TACO license and attribution notes

Dataset citation:

Pedro F. Proença and Pedro Simões. *TACO: Trash Annotations in Context for
Litter Detection*. arXiv:2003.06975, 2020.

The annotation dataset is distributed under CC BY 4.0 according to the
[Zenodo v1.0 record](https://doi.org/10.5281/zenodo.3587843). The official
annotation file is pinned to commit `70479ad9adc3da971a8ae75ac97eb1026910eec7`
and verified against its SHA-256 before use.

Image rights are separate from annotation rights. The pinned annotations'
`images[].license` values are preserved verbatim in the download and crop
manifests. Some image records have no license value; these are recorded as
`unspecified by TACO annotations` and must not be treated as cleared for
redistribution. Review each image's original source and attribution requirements
before publishing or redistributing it.

The official 2.7 GB Zenodo archive publishes MD5
`e9149407d883e21a8d224feef8210920`, not a publisher-provided SHA-256. This
pipeline verifies the pinned annotations with SHA-256, the Zenodo fallback
archive with its published MD5, and records a computed SHA-256 for each image.
These hashes establish integrity but do not replace upstream license checks.
"""

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def _safe_relative_path(file_name: str) -> Path:
    if "\\" in file_name:
        raise ValueError(f"Unsafe TACO file_name path: {file_name!r}")
    relative = PurePosixPath(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe TACO file_name path: {file_name!r}")
    return Path(*relative.parts)


def _download_annotations(output_dir: Path, force: bool) -> tuple[Path, dict[str, Any]]:
    annotation_path = output_dir / "annotations.json"
    if annotation_path.exists() and not force:
        payload = annotation_path.read_bytes()
    else:
        response = requests.get(ANNOTATIONS_URL, timeout=(10, 90))
        response.raise_for_status()
        payload = response.content
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != ANNOTATIONS_SHA256:
        raise ValueError(
            "Pinned TACO annotations checksum mismatch: "
            f"expected {ANNOTATIONS_SHA256}, got {checksum}"
        )
    if not annotation_path.exists() or force:
        temporary_path = annotation_path.with_suffix(".json.part")
        temporary_path.write_bytes(payload)
        os.replace(temporary_path, annotation_path)
    return annotation_path, json.loads(payload)


def _download_image(
    image: dict[str, Any], output_dir: Path, force: bool
) -> tuple[int, str]:
    relative_path = _safe_relative_path(str(image["file_name"]))
    destination = output_dir / relative_path
    url = str(image["flickr_url"])
    parsed_url = urlparse(url)
    if parsed_url.scheme != "https" or parsed_url.hostname not in ALLOWED_IMAGE_HOSTS:
        raise ValueError(f"Unexpected TACO image URL: {url}")
    if destination.exists() and not force:
        digest = hashlib.sha256()
        size = 0
        with destination.open("rb") as file_handle:
            for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
        return size, digest.hexdigest()

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".part")
    try:
        for attempt in range(3):
            digest = hashlib.sha256()
            size = 0
            try:
                with requests.get(url, stream=True, timeout=(10, 30)) as response:
                    response.raise_for_status()
                    with temporary_path.open("wb") as file_handle:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                file_handle.write(chunk)
                                digest.update(chunk)
                                size += len(chunk)
                break
            except requests.RequestException as exc:
                temporary_path.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                logger.warning(
                    json.dumps(
                        {
                            "event": "taco_image_download_retry",
                            "image_id": image["id"],
                            "attempt": attempt + 1,
                            "reason": str(exc),
                        }
                    )
                )
                time.sleep(2**attempt)
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def _download_zenodo_archive(
    output_dir: Path, images: list[dict[str, Any]], *, force: bool = False
) -> None:
    """Download and verify the Zenodo fallback, then normalize image paths."""
    archive_path = output_dir / "TACO.zip"
    if not archive_path.is_file() or force:
        temporary_path = archive_path.with_suffix(".zip.part")
        digest = hashlib.md5()
        try:
            with requests.get(
                ZENODO_ARCHIVE_URL,
                stream=True,
                timeout=(10, 120),
            ) as response:
                response.raise_for_status()
                with temporary_path.open("wb") as file_handle:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            file_handle.write(chunk)
                            digest.update(chunk)
            if digest.hexdigest() != ZENODO_ARCHIVE_PUBLISHED_MD5:
                raise ValueError(
                    "Zenodo TACO archive does not match its published MD5."
                )
            os.replace(temporary_path, archive_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    digest = hashlib.md5()
    with archive_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ZENODO_ARCHIVE_PUBLISHED_MD5:
        raise ValueError("Existing Zenodo TACO archive checksum mismatch.")

    staging_dir = output_dir / ".taco_archive_extract"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(archive_path) as archive:
            files: list[str] = []
            for member in archive.infolist():
                member_path = PurePosixPath(member.filename)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or "\\" in member.filename
                ):
                    raise ValueError(
                        f"Unsafe path in Zenodo TACO archive: {member.filename!r}"
                    )
                if not member.is_dir():
                    files.append(member.filename)
            archive.extractall(staging_dir)

            for image in images:
                relative_path = _safe_relative_path(str(image["file_name"]))
                suffix = relative_path.as_posix()
                candidates = [
                    name
                    for name in files
                    if name == suffix or name.endswith(f"/{suffix}")
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"Expected one archive member for image {image['id']}, "
                        f"found {len(candidates)}."
                    )
                source_path = staging_dir / Path(
                    *PurePosixPath(candidates[0]).parts
                )
                destination = output_dir / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source_path, destination)
    finally:
        shutil.rmtree(staging_dir)


def _hash_file(path: Path) -> tuple[int, str]:
    """Return a file's byte count and SHA-256 without loading it into memory."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _collect_image_records(
    images: list[dict[str, Any]], output_dir: Path
) -> list[dict[str, Any]]:
    """Build hashed image provenance records after archive extraction."""
    records: list[dict[str, Any]] = []
    for image in images:
        path = output_dir / _safe_relative_path(str(image["file_name"]))
        size, checksum = _hash_file(path)
        records.append(
            {
                "image_id": image["id"],
                "file_name": image["file_name"],
                "sha256": checksum,
                "size_bytes": size,
                "license": image.get("license")
                if image.get("license") not in (None, "")
                else "unspecified by TACO annotations",
                "source_url": image["flickr_url"],
            }
        )
    return records


def download_taco(
    output_dir: Path = DEFAULT_OUT_DIR,
    *,
    force: bool = False,
    dry_run: bool = False,
    workers: int = 8,
    use_zenodo_archive: bool = False,
    only_available_images: bool = False,
    include_categories: set[str] | None = None,
) -> dict[str, Any]:
    """Fetch checksum-pinned annotations and official image URLs into ``output_dir``."""
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    if only_available_images and include_categories:
        raise ValueError("only_available_images and include_categories are exclusive.")
    if include_categories and use_zenodo_archive:
        raise ValueError("A category subset cannot use the full Zenodo archive.")
    if dry_run:
        logger.info(
            json.dumps(
                {
                    "event": "taco_download_dry_run",
                    "annotations_url": ANNOTATIONS_URL,
                    "annotations_sha256": ANNOTATIONS_SHA256,
                    "zenodo_archive_url": ZENODO_ARCHIVE_URL,
                    "zenodo_archive_published_md5": ZENODO_ARCHIVE_PUBLISHED_MD5,
                    "output_dir": str(output_dir),
                    "workers": workers,
                    "use_zenodo_archive": use_zenodo_archive,
                    "only_available_images": only_available_images,
                    "include_categories": sorted(include_categories or ()),
                    "download_started": False,
                }
            )
        )
        return {"download_started": False}

    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path, annotations = _download_annotations(output_dir, force)
    all_images = annotations.get("images", [])
    if include_categories:
        from backend.agents.classification.data import TACO_TO_WASTE_MAP

        valid_categories = set(TACO_TO_WASTE_MAP.values())
        invalid_categories = include_categories - valid_categories
        if invalid_categories:
            raise ValueError(
                f"Unknown waste categories for TACO subset: {sorted(invalid_categories)}"
            )
        category_ids = {
            category["id"]
            for category in annotations.get("categories", [])
            if TACO_TO_WASTE_MAP.get(category["name"]) in include_categories
        }
        selected_image_ids = {
            annotation["image_id"]
            for annotation in annotations.get("annotations", [])
            if annotation.get("category_id") in category_ids
        }
        images = [
            image for image in all_images if image["id"] in selected_image_ids
        ]
    elif only_available_images:
        images = [
            image
            for image in all_images
            if (output_dir / _safe_relative_path(str(image["file_name"]))).is_file()
        ]
    else:
        images = all_images
    image_records: list[dict[str, Any] | None] = [None] * len(images)
    used_archive = use_zenodo_archive
    if only_available_images:
        complete_image_records = _collect_image_records(images, output_dir)
    elif use_zenodo_archive:
        _download_zenodo_archive(output_dir, images, force=force)
        complete_image_records = _collect_image_records(images, output_dir)
    else:
        try:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_index = {
                    executor.submit(_download_image, image, output_dir, force): index
                    for index, image in enumerate(images)
                }
                for completed_count, future in enumerate(
                    as_completed(future_to_index), start=1
                ):
                    index = future_to_index[future]
                    image = images[index]
                    size, checksum = future.result()
                    image_records[index] = {
                        "image_id": image["id"],
                        "file_name": image["file_name"],
                        "sha256": checksum,
                        "size_bytes": size,
                        "license": image.get("license")
                        if image.get("license") not in (None, "")
                        else "unspecified by TACO annotations",
                        "source_url": image["flickr_url"],
                    }
                    if completed_count % 100 == 0:
                        logger.info(
                            json.dumps(
                                {
                                    "event": "taco_download_progress",
                                    "n_images_downloaded": completed_count,
                                    "n_images_total": len(images),
                                }
                            )
                        )
            complete_image_records = [
                record for record in image_records if record is not None
            ]
            if include_categories:
                available_images = [
                    image
                    for image in all_images
                    if (
                        output_dir
                        / _safe_relative_path(str(image["file_name"]))
                    ).is_file()
                ]
                complete_image_records = _collect_image_records(
                    available_images, output_dir
                )
        except requests.RequestException as exc:
            if include_categories:
                raise
            used_archive = True
            logger.warning(
                json.dumps(
                    {
                        "event": "taco_image_download_fallback",
                        "reason": str(exc),
                        "archive_url": ZENODO_ARCHIVE_URL,
                        "published_md5": ZENODO_ARCHIVE_PUBLISHED_MD5,
                    }
                )
            )
            _download_zenodo_archive(output_dir, images, force=force)
            complete_image_records = _collect_image_records(images, output_dir)
    total_bytes = annotation_path.stat().st_size + sum(
        int(record["size_bytes"]) for record in complete_image_records
    )

    manifest_image_ids = {
        int(record["image_id"]) for record in complete_image_records
    }
    download_manifest = {
        "dataset_provenance": "taco_v1",
        "is_subset": only_available_images or bool(include_categories),
        "source_image_count": len(all_images),
        "included_categories": sorted(include_categories or ()),
        "annotations_url": ANNOTATIONS_URL,
        "annotations_sha256": ANNOTATIONS_SHA256,
        "annotations_checksum_verified": True,
        "zenodo_archive_md5_verified": used_archive,
        "images": complete_image_records,
    }
    (output_dir / "download_manifest.json").write_text(
        json.dumps(download_manifest, indent=2), encoding="utf-8"
    )
    (output_dir / "LICENSE_ATTRIBUTION.md").write_text(
        LICENSE_ATTRIBUTION, encoding="utf-8"
    )
    result = {
        "event": "taco_download_complete",
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "n_images": len(complete_image_records),
        "is_subset": only_available_images or bool(include_categories),
        "n_images_in_annotations": len(all_images),
        "n_annotations": sum(
            annotation.get("image_id") in manifest_image_ids
            for annotation in annotations.get("annotations", [])
        ),
        "checksum_verified": True,
        "checksum_scope": (
            "pinned annotations.json SHA-256 and Zenodo archive MD5"
            if used_archive
            else "pinned annotations.json SHA-256"
        ),
        "n_images_with_unspecified_license": sum(
            record["license"] == "unspecified by TACO annotations"
            for record in complete_image_records
        ),
        "output_dir": str(output_dir),
    }
    logger.info(json.dumps(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--force", action="store_true", help="Download metadata and images again."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show sources without downloading."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--use-zenodo-archive",
        action="store_true",
        help="Use the published Zenodo archive instead of per-image URLs.",
    )
    parser.add_argument(
        "--only-available-images",
        action="store_true",
        help="Create a traceable manifest for images already present; do not download.",
    )
    parser.add_argument(
        "--include-category",
        action="append",
        choices=(
            "glass",
            "paper",
            "cardboard",
            "plastic",
            "metal",
            "organic",
            "trash",
            "unknown",
        ),
        help="Download all source images containing this EcoAgent category; repeatable.",
    )
    args = parser.parse_args()
    download_taco(
        args.out_dir,
        force=args.force,
        dry_run=args.dry_run,
        workers=args.workers,
        use_zenodo_archive=args.use_zenodo_archive,
        only_available_images=args.only_available_images,
        include_categories=set(args.include_category or ()),
    )


if __name__ == "__main__":
    main()

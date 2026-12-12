"""Download pinned TACO annotations and source images with per-file SHA-256 records."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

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
pipeline instead verifies the pinned annotations with SHA-256 and records a
computed SHA-256 for each downloaded image; these per-file hashes establish
integrity after download but do not replace upstream license checks.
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
    digest = hashlib.sha256()
    size = 0
    try:
        with requests.get(url, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with temporary_path.open("wb") as file_handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file_handle.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return size, digest.hexdigest()


def download_taco(
    output_dir: Path = DEFAULT_OUT_DIR,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fetch checksum-pinned annotations and official image URLs into ``output_dir``."""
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
                    "download_started": False,
                }
            )
        )
        return {"download_started": False}

    output_dir.mkdir(parents=True, exist_ok=True)
    annotation_path, annotations = _download_annotations(output_dir, force)
    image_records: list[dict[str, Any]] = []
    total_bytes = annotation_path.stat().st_size
    for index, image in enumerate(annotations.get("images", []), start=1):
        size, checksum = _download_image(image, output_dir, force)
        total_bytes += size
        image_records.append(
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
        if index % 100 == 0:
            logger.info(
                json.dumps(
                    {
                        "event": "taco_download_progress",
                        "n_images_downloaded": index,
                        "n_images_total": len(annotations.get("images", [])),
                    }
                )
            )

    download_manifest = {
        "dataset_provenance": "taco_v1",
        "annotations_url": ANNOTATIONS_URL,
        "annotations_sha256": ANNOTATIONS_SHA256,
        "annotations_checksum_verified": True,
        "images": image_records,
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
        "n_images": len(annotations.get("images", [])),
        "n_annotations": len(annotations.get("annotations", [])),
        "checksum_verified": True,
        "checksum_scope": "pinned annotations.json SHA-256",
        "n_images_with_unspecified_license": sum(
            record["license"] == "unspecified by TACO annotations"
            for record in image_records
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
    args = parser.parse_args()
    download_taco(args.out_dir, force=args.force, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

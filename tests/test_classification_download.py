from __future__ import annotations

import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from scripts import download_taco


class _FakeResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        yield self.content


def _archive_bytes(member_name: str, payload: bytes) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(member_name, payload)
    return buffer.getvalue()


def test_zenodo_archive_extracts_expected_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    archive_bytes = _archive_bytes(
        "TACO/data/batch_1/000001.jpg",
        b"image bytes",
    )
    monkeypatch.setattr(
        download_taco,
        "ZENODO_ARCHIVE_PUBLISHED_MD5",
        hashlib.md5(archive_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        download_taco.requests,
        "get",
        lambda *_args, **_kwargs: _FakeResponse(archive_bytes),
    )

    download_taco._download_zenodo_archive(
        tmp_path,
        [{"id": 1, "file_name": "batch_1/000001.jpg"}],
    )

    assert (tmp_path / "batch_1" / "000001.jpg").read_bytes() == b"image bytes"
    assert (tmp_path / "TACO.zip").is_file()
    assert not (tmp_path / ".taco_archive_extract").exists()


def test_zenodo_archive_rejects_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    archive_bytes = _archive_bytes("../outside.jpg", b"not allowed")
    monkeypatch.setattr(
        download_taco,
        "ZENODO_ARCHIVE_PUBLISHED_MD5",
        hashlib.md5(archive_bytes).hexdigest(),
    )
    monkeypatch.setattr(
        download_taco.requests,
        "get",
        lambda *_args, **_kwargs: _FakeResponse(archive_bytes),
    )

    with pytest.raises(ValueError, match="Unsafe path"):
        download_taco._download_zenodo_archive(tmp_path, [])

    assert not (tmp_path.parent / "outside.jpg").exists()

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ImageRecord:
    claimed_identity: str
    image_id: str
    path: str
    bytes_data: bytes | None = None


def iter_image_records(input_path: Path) -> Iterator[ImageRecord]:
    if input_path.is_file() and input_path.suffix.lower() == ".zip":
        yield from _iter_zip(input_path)
        return

    if input_path.is_dir():
        yield from _iter_directory(input_path)
        return

    raise ValueError(f"Unsupported input path: {input_path}")


def _iter_zip(zip_path: Path) -> Iterator[ImageRecord]:
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            suffix = Path(name).suffix.lower()
            parts = Path(name).parts
            if suffix not in IMAGE_SUFFIXES or len(parts) < 2:
                continue
            claimed_identity = parts[0]
            yield ImageRecord(
                claimed_identity=claimed_identity,
                image_id=Path(name).stem,
                path=f"{zip_path.name}:{name}",
                bytes_data=archive.read(name),
            )


def _iter_directory(root: Path) -> Iterator[ImageRecord]:
    for image_path in root.rglob("*"):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = image_path.relative_to(root)
        if len(rel.parts) < 2:
            continue
        yield ImageRecord(
            claimed_identity=rel.parts[0],
            image_id=image_path.stem,
            path=str(image_path),
        )

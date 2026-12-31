from __future__ import annotations

from functools import lru_cache
from pathlib import Path

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def image_to_text(path: Path | str) -> str:
    result, _ = _engine()(str(path))
    if not result:
        return ""
    lines = sorted(result, key=lambda item: (round(item[0][0][1] / 15), item[0][0][0]))
    return "\n".join(item[1] for item in lines)


def read_document(path: Path | str) -> str:
    path = Path(path)
    if path.suffix.lower() in IMAGE_TYPES:
        return image_to_text(path)
    return path.read_text(encoding="utf-8")

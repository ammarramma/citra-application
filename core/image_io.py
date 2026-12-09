"""Utilitas baca/tulis citra untuk CitraLab."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

try:
    import pydicom
except Exception:  # pragma: no cover - pydicom is optional at runtime
    pydicom = None


IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".dcm",
)


def project_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def dataset_dir() -> Path:
    return project_dir() / "dataset"


def output_dir() -> Path:
    path = project_dir() / "output"
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_images(folder: str | Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    files = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _load_dicom(path: Path) -> np.ndarray:
    if pydicom is None:
        raise RuntimeError("pydicom belum terpasang, tidak bisa membaca file DICOM.")
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
        arr = arr[0]
    mn, mx = float(arr.min()), float(arr.max())
    if mx > mn:
        arr = (arr - mn) / (mx - mn) * 255.0
    else:
        arr = np.zeros_like(arr)
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = 255.0 - arr
    return np.clip(arr, 0, 255).astype(np.uint8)


def load_image(path: str | Path) -> np.ndarray:
    """Muat citra sebagai array uint8 grayscale (H,W) atau RGB (H,W,3)."""
    path = Path(path)
    if path.suffix.lower() == ".dcm":
        return _load_dicom(path)

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("L", "I", "I;16", "F"):
            arr = np.asarray(img.convert("L"), dtype=np.uint8)
        elif img.mode == "RGBA":
            background = Image.new("RGB", img.size, (255, 255, 255))
            background.paste(img, mask=img.getchannel("A"))
            arr = np.asarray(background, dtype=np.uint8)
        else:
            arr = np.asarray(img.convert("RGB"), dtype=np.uint8)

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    return np.ascontiguousarray(arr)


def save_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    Image.fromarray(arr).save(path)

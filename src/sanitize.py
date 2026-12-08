"""Safe Image Ingestion & Deterministic File Filtering."""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def list_image_files(directory: Path, extensions: Tuple[str, ...] = (".png",)) -> List[Path]:
    """Return sorted regular files matching allowed extensions (case-insensitive)."""
    if not directory.is_dir():
        return []
    exts = tuple(e.lower() for e in extensions)
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.name.lower().endswith(exts)
    ]
    return sorted(files, key=lambda p: p.name)


def list_png_files(directory: Path) -> List[Path]:
    """Return sorted regular files ending in .png (case-insensitive) inside directory."""
    return list_image_files(directory, extensions=(".png",))


def load_and_sanitize_image(path: Path) -> Optional[np.ndarray]:
    """Safely read an image from disk and normalize to 3-channel uint8 BGR."""
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None

        if img.dtype == np.uint16:
            img = (img / 256.0).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3:
            ch = img.shape[2]
            if ch == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif ch == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif ch != 3:
                return None
        else:
            return None

        if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            return None
        return img
    except Exception:
        return None

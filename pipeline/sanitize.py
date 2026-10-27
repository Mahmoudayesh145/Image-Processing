"""
Stage 1: Load and Sanitize
==========================
Guarantees robust loading of images under all operating conditions:
1. Filters exclusively for files ending in '.png' (sorted).
2. Converts any format (grayscale, RGBA, 16-bit) to standardized 3-channel uint8 BGR.
3. Completely wrapped in try/except to prevent crashes on corrupted inputs.
4. Provides fallback class (most frequent class = 1) if an image cannot be parsed.
"""

from pathlib import Path
from typing import List, Optional, Tuple
import cv2
import numpy as np

# Most frequent class in the training distribution (Class 1: 31.9%)
FALLBACK_CLASS = 1


def list_png_files(directory: Path) -> List[Path]:
    """
    List only files whose names end in .png (case-sensitive and lowercase check per brief),
    ignoring OS artifacts (.DS_Store, thumbs.db, .txt, etc.), returned in sorted order.
    """
    if not directory.is_dir():
        return []
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.name.lower().endswith(".png")
    ]
    return sorted(files, key=lambda p: p.name)


def load_and_sanitize_image(path: Path) -> Optional[np.ndarray]:
    """
    Reads an image safely from disk and normalizes it to a 3-channel uint8 BGR array.
    Returns None if reading fails, allowing zero-crash fallback handling.
    """
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return None
            
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
            
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
            
        # Handle bit-depth (e.g. 16-bit uint16)
        if img.dtype == np.uint16:
            img = (img / 256.0).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
            
        # Handle channels
        if len(img.shape) == 2:
            # Grayscale -> 3-channel BGR
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif len(img.shape) == 3:
            channels = img.shape[2]
            if channels == 4:
                # BGRA -> BGR
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif channels == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif channels == 3:
                pass  # Standard BGR
            else:
                return None
        else:
            return None

        # Sanity check shape and type
        if img.size == 0 or img.shape[0] == 0 or img.shape[1] == 0:
            return None

        return img
    except Exception:
        return None

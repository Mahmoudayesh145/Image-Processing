"""Safe Image Ingestion & Deterministic File Filtering."""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def list_image_files(directory: Path, extensions: Tuple[str, ...] = (".png",), recursive: bool = False) -> List[Path]:
    """Return sorted regular files matching allowed extensions (case-insensitive)."""
    if not directory.is_dir():
        return []
    exts = tuple(e.lower() for e in extensions)
    it = directory.rglob("*") if recursive else directory.iterdir()
    files = [
        p for p in it
        if p.is_file() and p.name.lower().endswith(exts)
    ]
    return sorted(files, key=lambda p: str(p.relative_to(directory)))


def localize_sign_roi(img_bgr: np.ndarray, min_side: int = 88, pad_ratio: float = 0.14) -> np.ndarray:
    """Detect and crop centered traffic sign ROI on large uncropped scene images using classical HSV masks."""
    h, w = img_bgr.shape[:2]
    if min(h, w) < min_side:
        return img_bgr
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 65, 40), (14, 255, 255))
    red2 = cv2.inRange(hsv, (162, 65, 40), (180, 255, 255))
    blue = cv2.inRange(hsv, (95, 70, 40), (132, 255, 255))
    mask = cv2.bitwise_or(cv2.bitwise_or(red1, red2), blue)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = float(h * w)
    best_box = None
    best_area = 0.0
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = float(cw * ch)
        aspect = float(cw) / float(max(ch, 1))
        if 0.02 * img_area <= area <= 0.85 * img_area and 0.45 <= aspect <= 2.2 and area > best_area:
            best_area = area
            best_box = (x, y, cw, ch)
    if best_box is None:
        return img_bgr
    x, y, cw, ch = best_box
    side = int(max(cw, ch) * (1.0 + 2.0 * pad_ratio))
    cx, cy = x + cw // 2, y + ch // 2
    x0 = max(0, cx - side // 2)
    y0 = max(0, cy - side // 2)
    x1 = min(w, x0 + side)
    y1 = min(h, y0 + side)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return img_bgr
    return img_bgr[y0:y1, x0:x1]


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

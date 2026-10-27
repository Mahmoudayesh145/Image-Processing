"""
Stage 11: 20-vs-30 Cascade Specialist
=====================================
Dedicated binary classifier focusing specifically on separating Class 0 (Speed 20)
from Class 1 (Speed 30) using Branch F features.

Branch F Features:
1. Inner core: Central 60% of luminance normalized to 32x32.
2. Left half: Left 50% of the inner core (32x16), isolating the '2' vs '3' glyph.
3. Fine-scale HOG (4x4 cell) on the left half (756 values).
4. Fine-scale HOG (4x4 cell) on the full core (1764 values).
5. Ink projection profiles: horizontal and vertical stroke density projections (112 values).
"""

from typing import Dict, Tuple
import cv2
import numpy as np
from skimage.feature import hog


def extract_branch_f(lum_64: np.ndarray) -> np.ndarray:
    """
    Extracts the high-resolution Branch F 20-vs-30 specialist features.
    """
    # 1. Central 60% core
    margin = int(64 * 0.20)  # 13 px
    core = lum_64[margin:64 - margin, margin:64 - margin]
    core_32 = cv2.resize(core, (32, 32), interpolation=cv2.INTER_AREA)

    # 2. Left half isolating the first digit
    left_half = core_32[:, :16]  # 32 x 16

    # 3. Fine HOG on left half (4x4 cell, 2x2 block, 9 ori)
    # (32/4 - 1) = 7, (16/4 - 1) = 3 -> 21 blocks * 36 = 756 features
    hog_left = hog(
        left_half,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    ).astype(np.float32)

    # 4. Fine HOG on full core (4x4 cell, 2x2 block, 9 ori) -> 1764 features
    hog_core = hog(
        core_32,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    ).astype(np.float32)

    # 5. Ink projection profiles via Otsu binarization
    # Digits are dark on light background in speed limit signs
    # Invert so ink = 255
    _, binary = cv2.threshold(core_32, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary > 0).astype(np.float32)

    # Horizontal and vertical projections of core
    h_proj = np.sum(ink, axis=1) / 32.0  # 32
    v_proj = np.sum(ink, axis=0) / 32.0  # 32

    # Projections of left half
    ink_left = ink[:, :16]
    h_proj_left = np.sum(ink_left, axis=1) / 16.0  # 32
    v_proj_left = np.sum(ink_left, axis=0) / 32.0  # 16

    profiles = np.concatenate([h_proj, v_proj, h_proj_left, v_proj_left]).astype(np.float32)

    return np.concatenate([hog_left, hog_core, profiles])

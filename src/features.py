"""
features.py — Feature extraction engine.

Covers lecture concepts:
- L05_HoG: Histogram of Oriented Gradients (Dalal-Triggs representation)
- L01: HSV Color representation for separating chrominance from luminance
"""

import cv2
import numpy as np
from src.preprocessing import resize_canonical, apply_clahe, smooth_gaussian


def compute_hog_descriptor(
    gray_img: np.ndarray,
    win_size=(48, 48),
    block_size=(16, 16),
    block_stride=(8, 8),
    cell_size=(8, 8),
    nbins=9
) -> np.ndarray:
    """
    Computes Histogram of Oriented Gradients (HOG) feature vector.
    Parameters:
      - win_size: Canonical window dimensions
      - block_size: Normalization block (2x2 cells)
      - block_stride: Overlap stride (50% overlap)
      - cell_size: Spatial histogram binning cell
      - nbins: Orientation histogram bins (0 to 180 degrees)
    """
    hog = cv2.HOGDescriptor(
        _winSize=win_size,
        _blockSize=block_size,
        _blockStride=block_stride,
        _cellSize=cell_size,
        _nbins=nbins
    )
    return hog.compute(gray_img).flatten()


def compute_color_histogram(hsv_img: np.ndarray, h_bins: int = 12, s_bins: int = 6) -> np.ndarray:
    """
    Computes normalized Hue and Saturation histograms from an HSV image.
    Helps distinguish color signatures (e.g. Blue signs vs Red signs).
    """
    hist_h = cv2.calcHist([hsv_img], [0], None, [h_bins], [0, 180]).flatten()
    hist_s = cv2.calcHist([hsv_img], [1], None, [s_bins], [0, 256]).flatten()
    color_vec = np.concatenate([hist_h, hist_s])
    total = np.sum(color_vec)
    return color_vec / (total + 1e-6)


def extract_features(img_bgr: np.ndarray, target_size=(48, 48)) -> np.ndarray:
    """
    Master feature extraction pipeline for an individual image:
    1. Canonical resize
    2. Grayscale conversion + CLAHE contrast equalization
    3. Global HOG descriptor
    4. Center crop HOG descriptor (to isolate inner digits/pictograms)
    5. HSV color histogram
    """
    # 1. Resize
    resized = resize_canonical(img_bgr, target_size)

    # 2. Convert to grayscale and apply CLAHE
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    gray_clahe = apply_clahe(gray)

    # 3. Global HOG
    hog_global = compute_hog_descriptor(gray_clahe, win_size=target_size)

    # 4. Center Crop HOG (inner 60% region where digits/symbols are concentrated)
    # Extracts the central window [10:38, 10:38] and resizes to 32x32
    inner = gray_clahe[10:38, 10:38]
    inner_resized = cv2.resize(inner, (32, 32), interpolation=cv2.INTER_AREA)
    hog_inner = compute_hog_descriptor(inner_resized, win_size=(32, 32))

    # 5. Color histogram in HSV
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    color_feats = compute_color_histogram(hsv)

    # Concatenate into one dense 1D vector
    return np.hstack([hog_global, hog_inner, color_feats]).astype(np.float32)

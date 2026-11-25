"""
Stage 2: Raw Pixel Quality Metrics & Gating Calibration
=======================================================
Computes 5 raw quality metrics prior to resizing or contrast enhancement:
  [mean_v, mean_s, contrast_spread, log_sharpness, log_size]
"""

from typing import Dict

import cv2
import numpy as np


def compute_raw_quality(img_bgr: np.ndarray) -> np.ndarray:
    """Compute the 5-dimensional raw quality vector from an unresized BGR image."""
    h, w = img_bgr.shape[:2]
    log_size = float(np.log(max(min(h, w), 1)))

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mean_s = float(np.mean(hsv[:, :, 1]))
    mean_v = float(np.mean(hsv[:, :, 2]))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    p5, p95 = np.percentile(gray, [5, 95])
    contrast_spread = float(p95 - p5)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    log_sharpness = float(np.log(max(lap_var, 1e-4)))

    return np.array([mean_v, mean_s, contrast_spread, log_sharpness, log_size], dtype=np.float32)


def calibrate_quality_thresholds(raw_quality_matrix: np.ndarray) -> Dict[str, float]:
    """Derive CLAHE gating threshold strictly from training-set contrast spread quantiles."""
    spread_vals = raw_quality_matrix[:, 2]
    sharpness_vals = raw_quality_matrix[:, 3]
    mean_v_vals = raw_quality_matrix[:, 0]
    return {
        "spread_40th": float(np.percentile(spread_vals, 40)),
        "sharpness_20th": float(np.percentile(sharpness_vals, 20)),
        "mean_v_median": float(np.median(mean_v_vals)),
        "mean_v_dark": 88.0,
        "mean_v_overexposed": 168.0,
    }


def classify_defect(raw_q: np.ndarray) -> str:
    """Rule-based defect tag used for per-defect evaluation reporting."""
    mean_v, mean_s, contrast_spread, log_sharpness, _ = raw_q
    lap_var = float(np.exp(log_sharpness))
    if mean_v < 65.0:
        return "dark"
    if mean_v > 185.0:
        return "overexposed"
    if lap_var < 50.0:
        return "blurred"
    if mean_s < 40.0 and contrast_spread < 110.0:
        return "washed_out"
    return "normal"

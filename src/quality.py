"""Raw Image Quality Metrics, Noise Estimation & Leak-Free Threshold Calibration."""

from typing import Dict

import cv2
import numpy as np


_LAP_NOISE_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def compute_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer 3x3 high-frequency noise sigma estimator."""
    h, w = gray.shape[:2]
    denom = 6.0 * float(max(1, (w - 2) * (h - 2)))
    resp = np.abs(cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, _LAP_NOISE_K))
    return float(np.sum(resp) * np.sqrt(0.5 * np.pi) / denom)


def compute_raw_quality(img_bgr: np.ndarray) -> np.ndarray:
    """Compute 5-D quality vector [mean_v, mean_s, contrast_spread, log_sharpness, log_size]."""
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
    """Derive CLAHE gating threshold strictly from training-set quantiles."""
    spread_vals = raw_quality_matrix[:, 2]
    sharpness_vals = raw_quality_matrix[:, 3]
    mean_v_vals = raw_quality_matrix[:, 0]
    return {
        "spread_40th": float(np.percentile(spread_vals, 40)),
        "sharpness_20th": float(np.percentile(sharpness_vals, 20)),
        "mean_v_median": float(np.median(mean_v_vals)),
    }

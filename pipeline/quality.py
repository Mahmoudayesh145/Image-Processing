"""
Stage 2: Measure Quality on Raw Pixels & Gating Rules
=====================================================
Computes 5 quality metrics on the original un-resized image:
1. mean_v: Mean Value channel in HSV (0..255) -> lighting / exposure
2. mean_s: Mean Saturation channel in HSV (0..255) -> washout / color richness
3. contrast_spread: 95th - 5th percentile of grayscale intensity -> global dynamic range
4. log_sharpness: log(Laplacian variance) -> blur measure
5. log_size: log(min(H, W)) -> native scale cue

These numbers serve two critical roles:
1. As Branch E quality features fed directly to classifiers (standardized).
2. As gating indicators for downstream preprocessing (adaptive gamma, CLAHE, denoise skipping).
"""

import json
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import cv2
import numpy as np


class QualityExtractor:
    def __init__(self, thresholds_path: Optional[Union[str, Path]] = None):
        self.thresholds = {
            "spread_40th": 130.0,
            "sharpness_20th": 3.8,
            "mean_v_dark": 88.0,
            "mean_v_overexposed": 168.0,
            "chroma_cast_90th": 18.0,
            "scaler_mean": [0.0] * 5,
            "scaler_scale": [1.0] * 5,
        }
        if thresholds_path and Path(thresholds_path).is_file():
            with open(thresholds_path) as f:
                self.thresholds.update(json.load(f))

    def compute_raw_quality(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Computes the 5-dimensional raw quality vector:
        [mean_v, mean_s, contrast_spread, log_sharpness, log_size]
        """
        h, w = img_bgr.shape[:2]
        smaller_side = min(h, w)
        log_size = float(np.log(max(smaller_side, 1)))

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mean_s = float(np.mean(hsv[:, :, 1]))
        mean_v = float(np.mean(hsv[:, :, 2]))

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        p5, p95 = np.percentile(gray, [5, 95])
        contrast_spread = float(p95 - p5)

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        log_sharpness = float(np.log(max(lap_var, 1e-4)))

        return np.array([mean_v, mean_s, contrast_spread, log_sharpness, log_size], dtype=np.float32)

    def standardize_quality(self, raw_vec: np.ndarray) -> np.ndarray:
        """Standardizes using training set mean & scale."""
        mean = np.array(self.thresholds["scaler_mean"], dtype=np.float32)
        scale = np.array(self.thresholds["scaler_scale"], dtype=np.float32)
        return (raw_vec - mean) / np.maximum(scale, 1e-6)

    def is_dark(self, mean_v: float) -> bool:
        return mean_v < self.thresholds["mean_v_dark"]

    def is_overexposed(self, mean_v: float) -> bool:
        return mean_v > self.thresholds["mean_v_overexposed"]

    def needs_clahe(self, contrast_spread: float) -> bool:
        """CLAHE is triggered if dynamic range is below the 40th percentile."""
        return contrast_spread < self.thresholds["spread_40th"]

    def is_severely_blurred(self, log_sharpness: float) -> bool:
        """Skip smoothing if already in the bottom 20% of sharpness."""
        return log_sharpness < self.thresholds["sharpness_20th"]

"""
preprocessing.py — Image preprocessing and defect handling.

Covers lecture concepts:
- L01: Color space representations (RGB, HSV, Grayscale)
- L02: Spatial filtering and convolution
- L03: Smoothing (Gaussian filter for sensor noise, CLAHE for illumination defects)
"""

import cv2
import numpy as np


def resize_canonical(img: np.ndarray, target_size=(48, 48)) -> np.ndarray:
    """
    Resizes input image to a fixed canonical size using area interpolation.
    """
    return cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(4, 4)) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE)
    to handle uneven illumination, glare, and shadows.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def smooth_gaussian(img: np.ndarray, ksize=(3, 3), sigma: float = 0.8) -> np.ndarray:
    """
    Applies Gaussian smoothing to suppress high-frequency acquisition noise
    prior to edge/gradient calculations.
    """
    return cv2.GaussianBlur(img, ksize, sigmaX=sigma, sigmaY=sigma)

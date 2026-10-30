"""
src/preprocessing.py — Classical image enhancement and defect restoration.
"""

import cv2
import numpy as np
from src.config import (
    CANONICAL_SIZE,
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    BILATERAL_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    UNSHARP_AMOUNT,
    BLUR_LAPLACIAN_THRESHOLD,
)


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Corrects ambient lighting color casts using damped Gray-World assumption."""
    img_float = img_bgr.astype(np.float32)
    avg_b = np.mean(img_float[:, :, 0]) + 1e-6
    avg_g = np.mean(img_float[:, :, 1]) + 1e-6
    avg_r = np.mean(img_float[:, :, 2]) + 1e-6
    avg_gray = (avg_b + avg_g + avg_r) / 3.0

    # Clamp gains to [0.80, 1.25] so thick red borders never distort interior colors
    gain_b = np.clip(avg_gray / avg_b, 0.80, 1.25)
    gain_g = np.clip(avg_gray / avg_g, 0.80, 1.25)
    gain_r = np.clip(avg_gray / avg_r, 0.80, 1.25)

    img_float[:, :, 0] *= gain_b
    img_float[:, :, 1] *= gain_g
    img_float[:, :, 2] *= gain_r
    return np.clip(img_float, 0, 255).astype(np.uint8)


def apply_clahe_lab(img_bgr: np.ndarray) -> np.ndarray:
    """Applies CLAHE to the L channel in CIE LAB space."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID_SIZE,
    )
    l_eq = clahe.apply(l_ch)
    lab_eq = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def adaptive_unsharp_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Applies stronger unsharp masking to blurry images."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    amount = UNSHARP_AMOUNT * 1.5 if lap_var < BLUR_LAPLACIAN_THRESHOLD else UNSHARP_AMOUNT
    gaussian = cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(img_bgr, 1.0 + amount, gaussian, -amount, 0)
    return sharpened


def clean_and_normalize_image(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    target_w, target_h = CANONICAL_SIZE
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_CUBIC
    resized = cv2.resize(img_bgr, CANONICAL_SIZE, interpolation=interp)

    wb = gray_world_white_balance(resized)
    clahe_img = apply_clahe_lab(wb)
    denoised = cv2.bilateralFilter(
        clahe_img,
        d=BILATERAL_D,
        sigmaColor=BILATERAL_SIGMA_COLOR,
        sigmaSpace=BILATERAL_SIGMA_SPACE,
    )
    final_img = adaptive_unsharp_mask(denoised)
    return final_img
"""
Stages 3, 5 & 6: Color Balance, Canonical Resize & Luminance Normalization
==========================================================================
1. Stage 6: Selective neutral-pixel white balance (protects blue Class 4 signs).
2. Stage 3: Canonical resize to 64x64 (INTER_AREA when shrinking, INTER_LINEAR when enlarging).
3. Stage 5: Lab L-channel percentile stretch [2, 98], gated adaptive gamma, quality-gated CLAHE.
"""

from typing import Dict

import cv2
import numpy as np

from src.config import PipelineConfig


def apply_neutral_white_balance(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Correct strong color casts using only near-neutral pixels (low S, high V)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    neutral_mask = (hsv[:, :, 1] <= cfg.wb_s_max) & (hsv[:, :, 2] >= cfg.wb_v_min)
    if np.count_nonzero(neutral_mask) < cfg.wb_min_neutral_pixels:
        return img_bgr

    b_mean = float(np.mean(img_bgr[:, :, 0][neutral_mask]))
    g_mean = float(np.mean(img_bgr[:, :, 1][neutral_mask]))
    r_mean = float(np.mean(img_bgr[:, :, 2][neutral_mask]))
    gray_tgt = (b_mean + g_mean + r_mean) / 3.0
    if gray_tgt < 10.0:
        return img_bgr

    max_dev = max(abs(b_mean - gray_tgt), abs(g_mean - gray_tgt), abs(r_mean - gray_tgt)) / gray_tgt
    if max_dev < cfg.wb_cast_dev_thresh:
        return img_bgr

    alpha = cfg.wb_alpha
    gains = [
        float(np.clip(1.0 + alpha * ((gray_tgt / max(m, 1.0)) - 1.0), 0.7, 1.4))
        for m in (b_mean, g_mean, r_mean)
    ]
    balanced = img_bgr.astype(np.float32)
    for c, g in enumerate(gains):
        balanced[:, :, c] *= g
    return np.clip(balanced, 0, 255).astype(np.uint8)


def resize_canonical(img_bgr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize image to target_size x target_size with alias-free downscaling."""
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if (h >= target_size and w >= target_size) else cv2.INTER_LINEAR
    return cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)


def normalize_luminance(
    lab_64: np.ndarray,
    contrast_spread: float,
    spread_thresh: float,
    cfg: PipelineConfig,
    force_clahe_clip: float = 0.0,
) -> np.ndarray:
    """Normalize Lab L channel via percentile stretch, adaptive gamma, and quality-gated CLAHE."""
    lum = lab_64[:, :, 0].astype(np.float32)
    p_low, p_high = np.percentile(lum, cfg.stretch_percentiles)
    if p_high > p_low:
        lum = np.clip((lum - p_low) * (255.0 / (p_high - p_low)), 0, 255)

    cur_mean = float(np.mean(lum))
    if abs(cur_mean - 128.0) > cfg.gamma_gate_delta and 5.0 < cur_mean < 250.0:
        gamma = float(np.clip(np.log(cfg.gamma_target) / np.log(cur_mean / 255.0), 0.5, 2.0))
        lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)

    lum_u8 = lum.astype(np.uint8)
    if force_clahe_clip > 0.0:
        lum_u8 = cv2.createCLAHE(clipLimit=force_clahe_clip, tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size)).apply(lum_u8)
    elif contrast_spread < spread_thresh:
        lum_u8 = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size)).apply(lum_u8)
    return lum_u8


def preprocess_image(
    img_bgr: np.ndarray,
    contrast_spread: float,
    spread_thresh: float,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """Run Stage 6 -> Stage 3 -> Stage 5 preprocessing and return shared views."""
    balanced_bgr = apply_neutral_white_balance(img_bgr, cfg)
    res64 = resize_canonical(balanced_bgr, cfg.target_size)
    lab64 = cv2.cvtColor(res64, cv2.COLOR_BGR2LAB)
    hsv64 = cv2.cvtColor(res64, cv2.COLOR_BGR2HSV)
    lum_u8 = normalize_luminance(lab64, contrast_spread, spread_thresh, cfg)
    lum_clahe = normalize_luminance(lab64, contrast_spread, spread_thresh, cfg, force_clahe_clip=2.0)
    return {
        "res64": res64,
        "lab64": lab64,
        "hsv64": hsv64,
        "lum_u8": lum_u8,
        "lum_clahe": lum_clahe,
    }

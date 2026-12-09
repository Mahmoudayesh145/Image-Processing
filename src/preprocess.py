"""
Modular Classical Image Preprocessing Pipeline (Mockingbird)
===========================================================
Every preprocessing step lives in one focused, single-purpose function:
  1. Sensor sanitization: periodic scanline repair & isolated S&P spike removal.
  2. Occlusion cleanup: surgical Telea (View B) & sensitive central foliage/graffiti Telea (View A).
  3. Three complementary views:
     - View A: Dark-lifted 96->48/32 CLAHE + noise-gated bilateral/unsharp buffers.
     - View B: Neutral-WB 64x64 + [p2, p98] stretch + adaptive gamma + high-pass `loc_norm_32`.
     - View C: Damped Gray-World 48x48 + Lab CLAHE + adaptive unsharp (for inner 24x24 extraction).
"""

from typing import Callable, Dict, List

import cv2
import numpy as np

from src.config import PipelineConfig
from src.quality import compute_noise_sigma
from src.sanitize import localize_sign_roi

PREFILTER_HOOKS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "median3": lambda im: cv2.medianBlur(im, 3),
    "bilateral": lambda im: cv2.bilateralFilter(im, 5, 40, 40),
}


def register_prefilter(name: str):
    """Register an optional classical image pre-filter under PipelineConfig.custom_prefilter."""
    def _wrap(fn: Callable[[np.ndarray], np.ndarray]):
        PREFILTER_HOOKS[name] = fn
        return fn
    return _wrap


def repair_scanlines(img_bgr: np.ndarray, dark_ratio: float) -> np.ndarray:
    """Repair periodic dark horizontal scanlines while leaving clean signs unchanged."""
    h, w = img_bgr.shape[:2]
    if h < 12 or w < 8:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    rm = np.mean(gray.astype(np.float32), axis=1)
    nb_min = np.minimum(rm[:-2], rm[2:])
    dark_idx = np.where((rm[1:-1] < dark_ratio * nb_min) & (nb_min > 12.0))[0] + 1
    if not (max(3, int(0.10 * h)) <= len(dark_idx) <= int(0.45 * h)):
        return img_bgr

    out = img_bgr.copy()
    nb_avg = 0.5 * (out[dark_idx - 1].astype(np.float32) + out[dark_idx + 1].astype(np.float32))
    for pos, r in enumerate(dark_idx):
        if rm[r] < 8.0:
            out[r] = np.clip(nb_avg[pos], 0, 255).astype(np.uint8)
        else:
            scale = min(3.5, float(0.5 * (rm[r - 1] + rm[r + 1])) / max(float(rm[r]), 1.0))
            repaired = out[r].astype(np.float32) * scale
            out[r] = np.clip(0.6 * repaired + 0.4 * nb_avg[pos], 0, 255).astype(np.uint8)
    return out


def repair_impulse_noise(img_bgr: np.ndarray, min_frac: float) -> np.ndarray:
    """Suppress isolated salt-and-pepper noise impulses without blurring clean details."""
    h, w = img_bgr.shape[:2]
    if min(h, w) < 12:
        return img_bgr
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    med3 = cv2.medianBlur(gray, 3)
    diff = np.abs(gray.astype(np.int16) - med3.astype(np.int16))
    imp = (diff > 55) & ((gray > 220) | (gray < 35))
    if float(np.mean(imp)) < min_frac:
        return img_bgr
    out = img_bgr.copy()
    out[imp] = cv2.medianBlur(img_bgr, 3)[imp]
    return out


def clean_sensor_artifacts(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Apply optional ROI crop, prefilter hook, and conditional scanline/S&P cleanup."""
    out = img_bgr
    if getattr(cfg, "enable_roi_crop", False):
        out = localize_sign_roi(out, int(getattr(cfg, "roi_min_side", 88)), float(getattr(cfg, "roi_pad_ratio", 0.14)))
    pf_key = str(getattr(cfg, "custom_prefilter", "")).strip()
    if pf_key and pf_key in PREFILTER_HOOKS:
        out = PREFILTER_HOOKS[pf_key](out)
    out = repair_scanlines(out, cfg.scanline_dark_ratio)
    return repair_impulse_noise(out, cfg.impulse_min_frac)


def strict_clean_occlusions(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Surgical Telea inpainting for vivid artificial green/magenta patches (View B)."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, (35, cfg.vb_telea_s_green, 40), (88, 255, 220))
    magenta_mask = cv2.inRange(hsv, (138, cfg.vb_telea_s_magenta, 50), (166, 255, 255))
    occ_mask = cv2.bitwise_or(green_mask, magenta_mask)
    occ_ratio = float(np.count_nonzero(occ_mask)) / float(max(h * w, 1))
    if occ_ratio < cfg.vb_telea_min_ratio or occ_ratio > cfg.vb_telea_max_ratio:
        return img_bgr
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.inpaint(img_bgr, cv2.dilate(occ_mask, k3, iterations=1), 3, cv2.INPAINT_TELEA)


def sensitive_clean_occlusions(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Central-ROI foliage & magenta Telea inpainting (View A, handles blurred foliage)."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    inv_g = cv2.inRange(hsv, (cfg.va_telea_h_min, cfg.va_telea_s_green, cfg.va_telea_v_min), (cfg.va_telea_h_max, 255, 255))
    inv_m = cv2.inRange(hsv, (135, cfg.va_telea_s_magenta, 28), (166, 255, 255))
    bad = cv2.bitwise_or(inv_g, inv_m)

    cy0, cy1 = int(h * 0.11), max(int(h * 0.89), 1)
    cx0, cx1 = int(w * 0.11), max(int(w * 0.89), 1)
    roi_bad = np.zeros_like(bad)
    roi_bad[cy0:cy1, cx0:cx1] = bad[cy0:cy1, cx0:cx1]

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_bad = cv2.morphologyEx(roi_bad, cv2.MORPH_OPEN, k3) if min(h, w) >= 24 else roi_bad
    frac = float(np.count_nonzero(clean_bad)) / max(float((cy1 - cy0) * (cx1 - cx0)), 1.0)
    if cfg.va_telea_min_ratio <= frac <= cfg.va_telea_max_ratio:
        mask = cv2.dilate(bad if frac > 0.05 else clean_bad, k3, iterations=1)
        return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)
    return img_bgr


def apply_neutral_white_balance(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Correct strong lighting casts using low-saturation bright neutral pixels."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    neutral = (hsv[:, :, 1] <= cfg.wb_s_max) & (hsv[:, :, 2] >= cfg.wb_v_min)
    if np.count_nonzero(neutral) < cfg.wb_min_neutral_pixels:
        return img_bgr

    means = [float(np.mean(img_bgr[:, :, c][neutral])) for c in range(3)]
    gray_tgt = sum(means) / 3.0
    if gray_tgt < 10.0:
        return img_bgr

    max_dev = max(abs(m - gray_tgt) for m in means) / gray_tgt
    if max_dev < cfg.wb_cast_dev_thresh:
        return img_bgr

    bal = img_bgr.astype(np.float32)
    for c, m in enumerate(means):
        gain = float(np.clip(1.0 + cfg.wb_alpha * ((gray_tgt / max(m, 1.0)) - 1.0), 0.7, 1.4))
        bal[:, :, c] *= gain
    return np.clip(bal, 0, 255).astype(np.uint8)


def pad_to_square(img: np.ndarray) -> np.ndarray:
    """Symmetrically pad non-square images using BORDER_REPLICATE."""
    h, w = img.shape[:2]
    if h == w:
        return img
    if h < w:
        pt = (w - h) // 2
        return cv2.copyMakeBorder(img, pt, w - h - pt, 0, 0, cv2.BORDER_REPLICATE)
    pl = (h - w) // 2
    return cv2.copyMakeBorder(img, 0, 0, pl, h - w - pl, cv2.BORDER_REPLICATE)


def crop_center_and_resize(img: np.ndarray, ratio: float, out_size: int) -> np.ndarray:
    """Crop central region by ratio and resize to square out_size."""
    h, w = img.shape[:2]
    ch, cw = max(1, int(h * ratio)), max(1, int(w * ratio))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (out_size, out_size), interpolation=cv2.INTER_AREA)


def normalize_luminance(
    lab_64: np.ndarray,
    contrast_spread: float,
    spread_thresh: float,
    sigma_noise: float,
    cfg: PipelineConfig,
    force_clahe_clip: float = 0.0,
) -> np.ndarray:
    """Stretch luminance percentiles, apply adaptive gamma, and apply gated CLAHE."""
    lum = lab_64[:, :, 0].astype(np.float32)
    if sigma_noise > cfg.noise_sigma_thresh:
        lum = cv2.bilateralFilter(lum.astype(np.uint8), d=5, sigmaColor=55, sigmaSpace=55).astype(np.float32)

    p_lo, p_hi = np.percentile(lum, cfg.stretch_percentiles)
    if p_hi > p_lo:
        lum = np.clip((lum - p_lo) * (255.0 / (p_hi - p_lo)), 0, 255)

    cur_mean = float(np.mean(lum))
    if abs(cur_mean - 128.0) > cfg.gamma_gate_delta and 4.0 < cur_mean < 251.0:
        gamma = float(np.clip(np.log(cfg.gamma_target) / np.log(cur_mean / 255.0), 0.32, 2.2))
        lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)

    lum_u8 = lum.astype(np.uint8)
    clip = force_clahe_clip if force_clahe_clip > 0.0 else (cfg.clahe_clip_limit if contrast_spread < spread_thresh else 0.0)
    if clip > 0.0:
        lum_u8 = cv2.createCLAHE(clipLimit=clip, tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size)).apply(lum_u8)
    return lum_u8


def compute_highpass_core(lum_64: np.ndarray) -> tuple:
    """Extract 32x32 central luminance crop and flare-immune high-pass residual."""
    margin = int(lum_64.shape[0] * 0.20)
    norm_in32 = cv2.resize(lum_64[margin:lum_64.shape[0] - margin, margin:lum_64.shape[1] - margin], (32, 32), interpolation=cv2.INTER_AREA)
    bg32 = cv2.GaussianBlur(norm_in32.astype(np.float32), (15, 15), 4.0)
    loc_norm_32 = np.clip(128.0 + 2.2 * (norm_in32.astype(np.float32) - bg32), 0, 255).astype(np.uint8)
    return norm_in32, loc_norm_32


def prepare_view_b(
    img_clean_strict: np.ndarray,
    contrast_spread: float,
    spread_thresh: float,
    sigma_noise: float,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """Produce normalized 64x64 View B color, LAB, HSV, luminance, and high-pass buffers."""
    bal = apply_neutral_white_balance(img_clean_strict, cfg)
    h, w = bal.shape[:2]
    interp = cv2.INTER_AREA if (h >= cfg.target_size and w >= cfg.target_size) else cv2.INTER_LINEAR
    res64 = cv2.resize(bal, (cfg.target_size, cfg.target_size), interpolation=interp)
    lab64 = cv2.cvtColor(res64, cv2.COLOR_BGR2LAB)
    if sigma_noise > cfg.noise_sigma_thresh:
        lab64[:, :, 1] = cv2.GaussianBlur(lab64[:, :, 1], (3, 3), 0.8)
        lab64[:, :, 2] = cv2.GaussianBlur(lab64[:, :, 2], (3, 3), 0.8)
        res64_col = cv2.cvtColor(lab64, cv2.COLOR_LAB2BGR)
    else:
        res64_col = res64
    hsv64 = cv2.cvtColor(res64_col, cv2.COLOR_BGR2HSV)

    lum_u8 = normalize_luminance(lab64, contrast_spread, spread_thresh, sigma_noise, cfg)
    lum_clahe = normalize_luminance(lab64, contrast_spread, spread_thresh, sigma_noise, cfg, force_clahe_clip=2.5)
    norm_in32, loc_norm_32 = compute_highpass_core(lum_u8)
    return {
        "res64": res64_col,
        "lab64": lab64,
        "hsv64": hsv64,
        "lum_u8": lum_u8,
        "lum_clahe": lum_clahe,
        "norm_in32": norm_in32,
        "loc_norm_32": loc_norm_32,
    }


def prepare_view_a(
    img_sanitized: np.ndarray,
    mean_v: float,
    contrast_spread: float,
    lap_var: float,
    sigma_noise: float,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """Produce View A dark-lifted, noise-gated 48x48 and inner 32x32 buffers."""
    cleaned = sensitive_clean_occlusions(img_sanitized, cfg)
    src = cleaned
    if mean_v < cfg.va_dark_lift_v:
        g_lift = float(np.clip(np.log(0.45) / np.log(max(mean_v, 6.0) / 255.0), 0.40, 0.85))
        src = np.clip(255.0 * np.power(cleaned.astype(np.float32) / 255.0, g_lift), 0, 255).astype(np.uint8)

    w96 = cv2.resize(pad_to_square(src), (96, 96), interpolation=cv2.INTER_AREA)
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(w96, cv2.COLOR_BGR2LAB))
    enh96 = cv2.cvtColor(
        cv2.merge([cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch), a_ch, b_ch]),
        cv2.COLOR_LAB2BGR,
    )
    if sigma_noise > cfg.noise_sigma_thresh:
        lab_w = cv2.cvtColor(enh96, cv2.COLOR_BGR2LAB)
        lab_w[:, :, 1] = cv2.GaussianBlur(lab_w[:, :, 1], (3, 3), 0.9)
        lab_w[:, :, 2] = cv2.GaussianBlur(lab_w[:, :, 2], (3, 3), 0.9)
        enh96 = cv2.cvtColor(lab_w, cv2.COLOR_LAB2BGR)

    g96 = cv2.cvtColor(enh96, cv2.COLOR_BGR2GRAY)
    if sigma_noise > cfg.noise_sigma_thresh:
        g96_final = cv2.bilateralFilter(g96, d=5, sigmaColor=75, sigmaSpace=60)
    else:
        g96_smooth = cv2.bilateralFilter(g96, d=5, sigmaColor=50, sigmaSpace=50)
        amt = 0.70 if (lap_var < 150.0 or contrast_spread < 100.0) else 0.50
        g96_final = cv2.addWeighted(g96_smooth, 1.0 + amt, cv2.GaussianBlur(g96_smooth, (5, 5), 1.5), -amt, 0)

    bgr48 = cv2.resize(enh96, (48, 48), interpolation=cv2.INTER_AREA)
    return {
        "bgr48": bgr48,
        "gray48": cv2.resize(g96_final, (48, 48), interpolation=cv2.INTER_AREA),
        "hsv48": cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV),
        "inner_gray32": crop_center_and_resize(g96_final, 0.60, 32),
        "inner_bgr32": crop_center_and_resize(enh96, 0.60, 32),
    }


def prepare_view_c(img_sanitized: np.ndarray, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Produce View C 48x48 damped gray-world + Lab CLAHE + adaptive unsharp buffers."""
    h, w = img_sanitized.shape[:2]
    sz = cfg.vc_size
    interp = cv2.INTER_AREA if (w > sz or h > sz) else cv2.INTER_CUBIC
    img_f = cv2.resize(img_sanitized, (sz, sz), interpolation=interp).astype(np.float32)

    avgs = [float(np.mean(img_f[:, :, c])) + 1e-6 for c in range(3)]
    avg_gray = sum(avgs) / 3.0
    for c, a in enumerate(avgs):
        img_f[:, :, c] *= float(np.clip(avg_gray / a, 0.80, 1.25))
    wb = np.clip(img_f, 0, 255).astype(np.uint8)

    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(wb, cv2.COLOR_BGR2LAB))
    l_eq = cv2.createCLAHE(clipLimit=cfg.vc_clahe_clip, tileGridSize=(cfg.vc_clahe_grid, cfg.vc_clahe_grid)).apply(l_ch)
    clahe_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    denoised = cv2.bilateralFilter(clahe_bgr, d=5, sigmaColor=50, sigmaSpace=50)
    lap_var = float(cv2.Laplacian(cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    amt = cfg.vc_unsharp_amount * 1.5 if lap_var < cfg.vc_blur_lap_thresh else cfg.vc_unsharp_amount
    sharp_bgr = cv2.addWeighted(denoised, 1.0 + amt, cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.2), -amt, 0)
    return {
        "bgr48": sharp_bgr,
        "gray48": cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2GRAY),
    }


def prepare_view_p4(img_sanitized: np.ndarray) -> Dict[str, np.ndarray]:
    """Produce 64x64 BGR, Multi-Scale Retinex, and Local-Z gain-normalized buffers (View P4)."""
    h, w = img_sanitized.shape[:2]
    interp = cv2.INTER_AREA if (h >= 64 and w >= 64) else cv2.INTER_LINEAR
    bgr64 = cv2.resize(img_sanitized, (64, 64), interpolation=interp)
    g64 = cv2.cvtColor(bgr64, cv2.COLOR_BGR2GRAY).astype(np.float32)

    log_g = np.log(g64 + 4.0)
    msr = (
        (log_g - cv2.GaussianBlur(log_g, (0, 0), 2.5))
        + (log_g - cv2.GaussianBlur(log_g, (0, 0), 6.0))
        + (log_g - cv2.GaussianBlur(log_g, (0, 0), 14.0))
    ) / 3.0
    p_lo, p_hi = np.percentile(msr, (2.0, 98.0))
    msr_u8 = np.clip((msr - p_lo) * (255.0 / max(p_hi - p_lo, 1e-4)), 0, 255).astype(np.uint8)

    mu = cv2.GaussianBlur(g64, (13, 13), 4.0)
    var = cv2.GaussianBlur((g64 - mu) ** 2, (13, 13), 4.0)
    sd = np.sqrt(np.maximum(var, 0.0) + 9.0)
    zloc = np.clip((g64 - mu) / sd, -3.0, 3.0)
    zloc_u8 = np.clip((zloc + 3.0) * (255.0 / 6.0), 0, 255).astype(np.uint8)
    return {"bgr64": bgr64, "msr_u8": msr_u8, "zloc_u8": zloc_u8}


def generate_tta_views(img_bgr: np.ndarray) -> List[np.ndarray]:
    """Generate 4 deterministic BORDER_REPLICATE TTA views (crop, sharpen, +/-3% x-shift)."""
    h, w = img_bgr.shape[:2]
    dy, dx = max(1, int(h * 0.04)), max(1, int(w * 0.04))
    crop = img_bgr[dy:h - dy, dx:w - dx]
    if crop.size == 0:
        crop = img_bgr

    sharp = cv2.addWeighted(img_bgr, 1.35, cv2.GaussianBlur(img_bgr, (3, 3), 1.0), -0.35, 0)
    sx = max(1, int(round(w * 0.03)))
    shift_l = cv2.warpAffine(img_bgr, np.float32([[1, 0, -sx], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    shift_r = cv2.warpAffine(img_bgr, np.float32([[1, 0, sx], [0, 1, 0]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    return [crop, sharp, shift_l, shift_r]

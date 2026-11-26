"""
Multi-View Classical Image Preprocessing Pipeline (SuperFusion v2)
==================================================================
Step 0 (Sensor Sanitizer):
  - Conditional dark horizontal scanline repair + selective 3x3 median S&P fix
    (leaves pristine signs bit-identical while recovering sensor dropouts).

Produces THREE orthogonal classical visual views:
  1. View B (Momo/Placebo 64x64 + Local High-Pass Core `loc_norm_32`):
     - Surgical Telea (S>=110) -> selective neutral WB -> [p2, p98] stretch ->
       extended adaptive gamma ([0.32, 2.2]) -> CLAHE -> glare/bokeh-immune
       high-pass core `128 + 2.2*(crop32 - GaussianBlur(15x15))`.
  2. View A (Upgraded Ayesh Dark-Lifted + Noise-Aware 96->48/32):
     - Sensitive foliage/graffiti Telea (Hue 36-88, S>=42, V>=24; magenta S>=52) ->
       dark lift when mean_v < 58 -> square pad -> 96x96 CLAHE -> Immerkaer
       noise-gated bilateral / unsharp -> 48x48 & inner 32x32.
  3. View C (Hema Inner-Norm 48x48 + Inner 24x24):
     - Damped Gray-World [0.80, 1.25] -> Lab CLAHE(2.5, 4x4) -> bilateral ->
       Laplacian-adaptive unsharp -> 48x48 (preserving inner NORM_MINMAX extraction).
"""

from typing import Dict, List

import cv2
import numpy as np

from src.config import PipelineConfig
from src.quality import compute_noise_sigma


def clean_sensor_and_scanlines(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Repair periodic dark horizontal scanlines and isolated salt-and-pepper spikes."""
    out = img_bgr
    h, w = out.shape[:2]
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if h >= 12 and w >= 8:
        rm = np.mean(gray.astype(np.float32), axis=1)
        nb_min = np.minimum(rm[:-2], rm[2:])
        dark_idx = np.where((rm[1:-1] < cfg.scanline_dark_ratio * nb_min) & (nb_min > 12.0))[0] + 1
        if max(3, int(0.10 * h)) <= len(dark_idx) <= int(0.45 * h):
            out = out.copy()
            nb_avg = 0.5 * (out[dark_idx - 1].astype(np.float32) + out[dark_idx + 1].astype(np.float32))
            for pos, r in enumerate(dark_idx):
                if rm[r] < 8.0:
                    out[r] = np.clip(nb_avg[pos], 0, 255).astype(np.uint8)
                else:
                    scale = min(3.5, float(0.5 * (rm[r - 1] + rm[r + 1])) / max(float(rm[r]), 1.0))
                    repaired = out[r].astype(np.float32) * scale
                    out[r] = np.clip(0.6 * repaired + 0.4 * nb_avg[pos], 0, 255).astype(np.uint8)
            gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if min(h, w) >= 12:
        med3 = cv2.medianBlur(gray, 3)
        diff = np.abs(gray.astype(np.int16) - med3.astype(np.int16))
        imp = (diff > 55) & ((gray > 220) | (gray < 35))
        if float(np.mean(imp)) >= cfg.impulse_min_frac:
            if out is img_bgr:
                out = out.copy()
            med_bgr = cv2.medianBlur(out, 3)
            out[imp] = med_bgr[imp]

    return out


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
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    occ_mask = cv2.dilate(occ_mask, kernel, iterations=1)
    return cv2.inpaint(img_bgr, occ_mask, 3, cv2.INPAINT_TELEA)


def sensitive_clean_occlusions(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Central-ROI foliage & graffiti Telea suppression (View A, catches blurred green leaves)."""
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
    roi_area = max(float((cy1 - cy0) * (cx1 - cx0)), 1.0)
    frac = float(np.count_nonzero(clean_bad)) / roi_area
    if cfg.va_telea_min_ratio <= frac <= cfg.va_telea_max_ratio:
        mask = cv2.dilate(bad if frac > 0.05 else clean_bad, k3, iterations=1)
        return cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)
    return img_bgr


def apply_neutral_white_balance(img_bgr: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Correct strong color casts using neutral pixels (low S, high V)."""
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


def extract_center_crop(img: np.ndarray, ratio: float, out_size: int) -> np.ndarray:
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
    """View B Lab L-channel stretch, noise-aware bilateral, extended gamma, and CLAHE."""
    lum = lab_64[:, :, 0].astype(np.float32)
    if sigma_noise > cfg.noise_sigma_thresh:
        lum = cv2.bilateralFilter(lum.astype(np.uint8), d=5, sigmaColor=55, sigmaSpace=55).astype(np.float32)

    p_low, p_high = np.percentile(lum, cfg.stretch_percentiles)
    if p_high > p_low:
        lum = np.clip((lum - p_low) * (255.0 / (p_high - p_low)), 0, 255)

    cur_mean = float(np.mean(lum))
    if abs(cur_mean - 128.0) > cfg.gamma_gate_delta and 4.0 < cur_mean < 251.0:
        gamma = float(np.clip(np.log(cfg.gamma_target) / np.log(cur_mean / 255.0), 0.32, 2.2))
        lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)

    lum_u8 = lum.astype(np.uint8)
    if force_clahe_clip > 0.0:
        lum_u8 = cv2.createCLAHE(
            clipLimit=force_clahe_clip, tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size)
        ).apply(lum_u8)
    elif contrast_spread < spread_thresh:
        lum_u8 = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit, tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size)
        ).apply(lum_u8)
    return lum_u8


def preprocess_view_b(
    img_clean_strict: np.ndarray,
    contrast_spread: float,
    spread_thresh: float,
    sigma_noise: float,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """View B: Surgical Neutral-WB + 64x64 Luminance Normalization + Local High-Pass Core."""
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
    lum_clahe = normalize_luminance(lab64, contrast_spread, spread_thresh, sigma_noise, cfg, force_clahe_clip=2.0)

    margin = int(cfg.target_size * 0.20)
    norm_in32 = cv2.resize(
        lum_u8[margin:cfg.target_size - margin, margin:cfg.target_size - margin],
        (32, 32),
        interpolation=cv2.INTER_AREA,
    )
    bg32 = cv2.GaussianBlur(norm_in32.astype(np.float32), (15, 15), 4.0)
    loc_norm_32 = np.clip(128.0 + 2.2 * (norm_in32.astype(np.float32) - bg32), 0, 255).astype(np.uint8)

    return {
        "res64": res64_col,
        "lab64": lab64,
        "hsv64": hsv64,
        "lum_u8": lum_u8,
        "lum_clahe": lum_clahe,
        "norm_in32": norm_in32,
        "loc_norm_32": loc_norm_32,
    }


def preprocess_view_a(
    img_sanitized: np.ndarray,
    mean_v: float,
    contrast_spread: float,
    lap_var: float,
    sigma_noise: float,
    cfg: PipelineConfig,
) -> Dict[str, np.ndarray]:
    """View A (Upgraded Ayesh): Sensitive-Telea + Dark-Lift + Noise-Gated 96->48/32."""
    cleaned = sensitive_clean_occlusions(img_sanitized, cfg)
    src = cleaned
    if mean_v < cfg.va_dark_lift_v:
        g_lift = float(np.clip(np.log(0.45) / np.log(max(mean_v, 6.0) / 255.0), 0.40, 0.85))
        src = np.clip(255.0 * np.power(cleaned.astype(np.float32) / 255.0, g_lift), 0, 255).astype(np.uint8)

    sq = pad_to_square(src)
    w96 = cv2.resize(sq, (96, 96), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(w96, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
    enh96 = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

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
        amount = 0.70 if (lap_var < 150.0 or contrast_spread < 100.0) else 0.50
        g96_blur = cv2.GaussianBlur(g96_smooth, (5, 5), 1.5)
        g96_final = cv2.addWeighted(g96_smooth, 1.0 + amount, g96_blur, -amount, 0)

    bgr48 = cv2.resize(enh96, (48, 48), interpolation=cv2.INTER_AREA)
    gray48 = cv2.resize(g96_final, (48, 48), interpolation=cv2.INTER_AREA)
    hsv48 = cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV)
    inner_gray32 = extract_center_crop(g96_final, 0.60, 32)
    inner_bgr32 = extract_center_crop(enh96, 0.60, 32)
    return {
        "bgr48": bgr48,
        "gray48": gray48,
        "hsv48": hsv48,
        "inner_gray32": inner_gray32,
        "inner_bgr32": inner_bgr32,
    }


def preprocess_view_c(img_sanitized: np.ndarray, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """View C (Hema): 48x48 Damped Gray-World + Lab CLAHE + Bilateral + Adaptive Unsharp."""
    h, w = img_sanitized.shape[:2]
    sz = cfg.vc_size
    interp = cv2.INTER_AREA if (w > sz or h > sz) else cv2.INTER_CUBIC
    res = cv2.resize(img_sanitized, (sz, sz), interpolation=interp)

    img_f = res.astype(np.float32)
    avg_b = float(np.mean(img_f[:, :, 0])) + 1e-6
    avg_g = float(np.mean(img_f[:, :, 1])) + 1e-6
    avg_r = float(np.mean(img_f[:, :, 2])) + 1e-6
    avg_gray = (avg_b + avg_g + avg_r) / 3.0
    img_f[:, :, 0] *= float(np.clip(avg_gray / avg_b, 0.80, 1.25))
    img_f[:, :, 1] *= float(np.clip(avg_gray / avg_g, 0.80, 1.25))
    img_f[:, :, 2] *= float(np.clip(avg_gray / avg_r, 0.80, 1.25))
    wb = np.clip(img_f, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(wb, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = cv2.createCLAHE(
        clipLimit=cfg.vc_clahe_clip, tileGridSize=(cfg.vc_clahe_grid, cfg.vc_clahe_grid)
    ).apply(l_ch)
    clahe_bgr = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    denoised = cv2.bilateralFilter(clahe_bgr, d=5, sigmaColor=50, sigmaSpace=50)
    gray_d = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray_d, cv2.CV_64F).var())
    amount = cfg.vc_unsharp_amount * 1.5 if lap_var < cfg.vc_blur_lap_thresh else cfg.vc_unsharp_amount
    blur = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.2)
    sharp_bgr = cv2.addWeighted(denoised, 1.0 + amount, blur, -amount, 0)
    return {
        "bgr48": sharp_bgr,
        "gray48": cv2.cvtColor(sharp_bgr, cv2.COLOR_BGR2GRAY),
    }


def generate_tta_views(img_bgr: np.ndarray) -> List[np.ndarray]:
    """Generate 4 deterministic BORDER_REPLICATE TTA views (crop, unsharp, +/-3% shift)."""
    h, w = img_bgr.shape[:2]
    dy = max(1, int(h * 0.04))
    dx = max(1, int(w * 0.04))
    crop = img_bgr[dy:h - dy, dx:w - dx]
    if crop.size == 0:
        crop = img_bgr

    blur = cv2.GaussianBlur(img_bgr, (3, 3), 1.0)
    sharp = cv2.addWeighted(img_bgr, 1.35, blur, -0.35, 0)

    sx = max(1, int(round(w * 0.03)))
    m_left = np.float32([[1, 0, -sx], [0, 1, 0]])
    m_right = np.float32([[1, 0, sx], [0, 1, 0]])
    shift_left = cv2.warpAffine(img_bgr, m_left, (w, h), borderMode=cv2.BORDER_REPLICATE)
    shift_right = cv2.warpAffine(img_bgr, m_right, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return [crop, sharp, shift_left, shift_right]

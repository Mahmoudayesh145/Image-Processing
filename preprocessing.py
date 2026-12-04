"""
model3/preprocessing.py
================================================================================
Advanced Classical Preprocessing Pipeline for Model 3 (Pure OpenCV + NumPy).
Core Steps:
  1. Safe image loading (Unicode / Arabic paths).
  2. Sensor corruption sanitization (periodic dark scanline repair & salt-and-pepper removal).
  3. Surgical non-sign occlusion suppression & Telea inpainting (detects green foliage
     including motion-blurred green edges & magenta graffiti inside the central ROI).
  4. Dark-sign luminance lift + noise-aware bilateral/unsharp buffers (View A: 48x48 & 32x32).
  5. Color-balanced gray-world normalization + [p2, p98] percentile contrast stretch
     + wide adaptive gamma + local high-pass core (View B/C: 64x64 & 32x32).
"""

import pathlib
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

_LAP_NOISE_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


# ==============================================================================
# 1. SAFE IMAGE LOADING
# ==============================================================================
def load_image(path: str) -> Optional[np.ndarray]:
    """
    Loads an image safely from disk as 3-channel BGR uint8.
    Guarantees zero crashes on Windows paths containing non-ASCII / Arabic text.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    file_bytes = np.fromfile(str(p), dtype=np.uint8)
    if file_bytes.size == 0:
        return None
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


# ==============================================================================
# 2. OPTIONAL SIGN LOCALIZATION (HSV COLOR DETECTION)
# ==============================================================================
def localize_sign(image_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Finds the bounding box (x, y, w, h) of a traffic sign using HSV color masks.
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, np.array([0, 50, 40]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 50, 40]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(red1, red2)

    mask_blue = cv2.inRange(hsv, np.array([100, 50, 40]), np.array([135, 255, 255]))
    combined_mask = cv2.bitwise_or(mask_red, mask_blue)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_area = 0.0

    total_area = float(h * w)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(bw * bh)
        aspect = float(bw) / float(bh) if bh > 0 else 0.0

        if 0.15 <= (area / total_area) <= 0.95 and 0.70 <= aspect <= 1.40:
            if area > best_area:
                best_area = area
                best_box = (x, y, bw, bh)

    return best_box


# ==============================================================================
# 2.4. SENSOR SCANLINE & IMPULSE NOISE SANITIZER
# ==============================================================================
def clean_sensor_and_scanlines(image_bgr: np.ndarray) -> np.ndarray:
    """
    Surgically repairs periodic dark horizontal scanlines and isolated salt-and-pepper spikes.
    Strictly conditional so pristine signs remain bit-identical.
    """
    out = image_bgr
    h, w = out.shape[:2]
    g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if h >= 12 and w >= 8:
        rm = np.mean(g.astype(np.float32), axis=1)
        nb_min = np.minimum(rm[:-2], rm[2:])
        dark_idx = np.where((rm[1:-1] < 0.68 * nb_min) & (nb_min > 12.0))[0] + 1
        if max(3, int(0.10 * h)) <= len(dark_idx) <= int(0.45 * h):
            out = out.copy()
            nb_avg = 0.5 * (out[dark_idx - 1].astype(np.float32) + out[dark_idx + 1].astype(np.float32))
            for idx_pos, r in enumerate(dark_idx):
                if rm[r] < 8.0:
                    out[r] = np.clip(nb_avg[idx_pos], 0, 255).astype(np.uint8)
                else:
                    scale = min(3.5, float(0.5 * (rm[r - 1] + rm[r + 1])) / max(float(rm[r]), 1.0))
                    repaired = out[r].astype(np.float32) * scale
                    out[r] = np.clip(0.6 * repaired + 0.4 * nb_avg[idx_pos], 0, 255).astype(np.uint8)
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)

    if min(h, w) >= 12:
        med3 = cv2.medianBlur(g, 3)
        diff = np.abs(g.astype(np.int16) - med3.astype(np.int16))
        imp = (diff > 55) & ((g > 220) | (g < 35))
        if float(np.mean(imp)) >= 0.025:
            if out is image_bgr:
                out = out.copy()
            med_bgr = cv2.medianBlur(out, 3)
            out[imp] = med_bgr[imp]

    return out


# ==============================================================================
# 2.5. SURGICAL NON-SIGN OCCLUSION SUPPRESSION & INPAINTING (TELEA CV)
# ==============================================================================
def clean_occlusions(image_bgr: np.ndarray) -> np.ndarray:
    """
    Surgically suppresses invasive non-sign occlusions (green/cyan foliage, including
    slightly desaturated motion-blurred green leaves, plus magenta graffiti) using Telea inpainting.
    Requires >= 2.5% contiguous occlusion within the central ROI so clean signs remain crisp.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    inv1 = cv2.inRange(hsv, np.array([36, 42, 24]), np.array([88, 255, 255]))
    inv2 = cv2.inRange(hsv, np.array([135, 52, 28]), np.array([166, 255, 255]))
    bad = cv2.bitwise_or(inv1, inv2)

    cy0, cy1 = int(h * 0.11), max(int(h * 0.89), 1)
    cx0, cx1 = int(w * 0.11), max(int(w * 0.89), 1)
    roi_bad = np.zeros_like(bad)
    roi_bad[cy0:cy1, cx0:cx1] = bad[cy0:cy1, cx0:cx1]

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_bad = cv2.morphologyEx(roi_bad, cv2.MORPH_OPEN, k3) if min(h, w) >= 24 else roi_bad
    roi_area = max(float((cy1 - cy0) * (cx1 - cx0)), 1.0)
    frac = np.count_nonzero(clean_bad) / roi_area

    if frac >= 0.025:
        mask = cv2.dilate(bad if frac > 0.05 else clean_bad, k3, iterations=1)
        return cv2.inpaint(image_bgr, mask, 3, cv2.INPAINT_TELEA)
    return image_bgr


# ==============================================================================
# 2.6. GRAY-WORLD COLOR BALANCE (LIGHTING CAST CORRECTION)
# ==============================================================================
def color_balance_gray_world(
    image_bgr: np.ndarray,
    s_max: int = 65,
    v_min: int = 40,
    alpha: float = 0.5,
) -> np.ndarray:
    """Corrects heavy blue/yellow dusk or sodium lighting casts using achromatic neutral pixels."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s_mask = (hsv[:, :, 1] <= s_max) & (hsv[:, :, 2] >= v_min)
    if np.count_nonzero(s_mask) >= 20:
        b_m = float(np.mean(image_bgr[:, :, 0][s_mask]))
        g_m = float(np.mean(image_bgr[:, :, 1][s_mask]))
        r_m = float(np.mean(image_bgr[:, :, 2][s_mask]))
        gt = (b_m + g_m + r_m) / 3.0
        if gt >= 10.0:
            max_dev = max(abs(b_m - gt), abs(g_m - gt), abs(r_m - gt)) / gt
            if max_dev >= 0.10:
                gb = float(np.clip(1.0 + alpha * ((gt / max(b_m, 1.0)) - 1.0), 0.7, 1.4))
                gg = float(np.clip(1.0 + alpha * ((gt / max(g_m, 1.0)) - 1.0), 0.7, 1.4))
                gr = float(np.clip(1.0 + alpha * ((gt / max(r_m, 1.0)) - 1.0), 0.7, 1.4))
                bal = image_bgr.astype(np.float32)
                bal[:, :, 0] *= gb
                bal[:, :, 1] *= gg
                bal[:, :, 2] *= gr
                return np.clip(bal, 0, 255).astype(np.uint8)
    return image_bgr


# ==============================================================================
# 3. ASPECT-RATIO PRESERVING LETTERBOX PADDING
# ==============================================================================
def pad_to_square(image: np.ndarray) -> np.ndarray:
    """Pads non-square images symmetrically using replicated border pixels."""
    h, w = image.shape[:2]
    if h == w:
        return image

    if h < w:
        pad_top = (w - h) // 2
        pad_bottom = w - h - pad_top
        return cv2.copyMakeBorder(image, pad_top, pad_bottom, 0, 0, cv2.BORDER_REPLICATE)
    else:
        pad_left = (h - w) // 2
        pad_right = h - w - pad_left
        return cv2.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv2.BORDER_REPLICATE)


# ==============================================================================
# 4. CONTRAST EQUALIZATION (CLAHE ON LAB L-CHANNEL)
# ==============================================================================
def apply_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Applies CLAHE on the Lightness (L) channel in LAB color space."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


# ==============================================================================
# 5. EDGE-PRESERVING BILATERAL FILTERING & UNSHARP MASKING
# ==============================================================================
def apply_bilateral_filter(image_gray: np.ndarray, sigma_color: float = 50.0, sigma_space: float = 50.0) -> np.ndarray:
    """Smooths flat sensor noise while keeping digit and sign edges sharp."""
    return cv2.bilateralFilter(image_gray, d=5, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_unsharp_mask(image_gray: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """Sharpens character contours using classical unsharp masking."""
    if amount <= 0.0:
        return image_gray
    blurred = cv2.GaussianBlur(image_gray, (5, 5), 1.5)
    return cv2.addWeighted(image_gray, 1.0 + amount, blurred, -amount, 0)


# ==============================================================================
# 6. INNER DIGIT / SYMBOL ROI EXTRACTION
# ==============================================================================
def extract_inner_roi(image: np.ndarray, crop_ratio: float = 0.60, size: int = 32) -> np.ndarray:
    """Crops the central region of the image where digits and pictograms live."""
    h, w = image.shape[:2]
    crop_h, crop_w = max(1, int(h * crop_ratio)), max(1, int(w * crop_ratio))
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2
    crop = image[y0:y0 + crop_h, x0:x0 + crop_w]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# ==============================================================================
# 7. MASTER PREPROCESSING PIPELINE
# ==============================================================================
def preprocess_image(image_bgr: np.ndarray, use_localization: bool = False) -> Dict[str, np.ndarray]:
    """
    Full preprocessing pipeline producing complementary representations for Model 3:
      1. Sanitization: Scanlines, salt-and-pepper spikes, foliage/graffiti Telea inpainting
      2. View A: Dark-lifted & noise-aware aspect-preserving 96x96 -> 48x48 / 32x32 CLAHE buffers
      3. View B/C: Color-balanced 64x64 + [p2, p98] stretched gamma luminance + local high-pass 32x32 core
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

    sanitized_bgr = clean_sensor_and_scanlines(image_bgr)
    current_bgr = clean_occlusions(sanitized_bgr)
    if use_localization:
        box = localize_sign(current_bgr)
        if box is not None:
            x, y, bw, bh = box
            current_bgr = current_bgr[y:y + bh, x:x + bw]

    h_o, w_o = current_bgr.shape[:2]
    gray_o = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)
    hsv_o = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2HSV)

    # Noise & quality profiling (Immerkaer 3x3 estimator)
    sigma_noise = float(
        np.sum(np.abs(cv2.filter2D(gray_o.astype(np.float32), cv2.CV_32F, _LAP_NOISE_K)))
        * np.sqrt(0.5 * np.pi)
        / (6.0 * max(1, (w_o - 2) * (h_o - 2)))
    )
    p5, p95 = np.percentile(gray_o, [5, 95])
    contrast_spread = float(p95 - p5)
    lap_var = float(cv2.Laplacian(gray_o, cv2.CV_64F).var())
    mean_v = float(np.mean(hsv_o[:, :, 2]))

    raw_quality = np.array([
        mean_v / 255.0,
        float(np.mean(hsv_o[:, :, 1])) / 255.0,
        contrast_spread / 255.0,
        float(np.log(max(lap_var, 1e-4))) / 10.0,
        float(np.log(max(min(h_o, w_o), 1))) / 6.0,
    ], dtype=np.float32)

    # --- View A: Dark-lifted & noise-aware aspect-preserving letterbox buffers ---
    view_a_src = current_bgr
    if mean_v < 58.0:
        g_lift = float(np.clip(np.log(0.45) / np.log(max(mean_v, 6.0) / 255.0), 0.40, 0.85))
        view_a_src = np.clip(255.0 * np.power(current_bgr.astype(np.float32) / 255.0, g_lift), 0, 255).astype(np.uint8)

    img_sq = pad_to_square(view_a_src)
    work_bgr = cv2.resize(img_sq, (96, 96), interpolation=cv2.INTER_AREA)
    work_enhanced = apply_clahe(work_bgr, clip_limit=2.0)

    if sigma_noise > 14.0:
        lab_w = cv2.cvtColor(work_enhanced, cv2.COLOR_BGR2LAB)
        lab_w[:, :, 1] = cv2.GaussianBlur(lab_w[:, :, 1], (3, 3), 0.9)
        lab_w[:, :, 2] = cv2.GaussianBlur(lab_w[:, :, 2], (3, 3), 0.9)
        work_enhanced = cv2.cvtColor(lab_w, cv2.COLOR_LAB2BGR)

    work_gray_raw = cv2.cvtColor(work_enhanced, cv2.COLOR_BGR2GRAY)
    if sigma_noise > 14.0:
        work_gray_final = apply_bilateral_filter(work_gray_raw, sigma_color=75.0, sigma_space=60.0)
    elif lap_var < 150.0 or contrast_spread < 100.0:
        work_gray_smooth = apply_bilateral_filter(work_gray_raw)
        work_gray_final = apply_unsharp_mask(work_gray_smooth, amount=0.70)
    else:
        work_gray_smooth = apply_bilateral_filter(work_gray_raw)
        work_gray_final = apply_unsharp_mask(work_gray_smooth, amount=0.50)

    bgr_48 = cv2.resize(work_enhanced, (48, 48), interpolation=cv2.INTER_AREA)
    gray_48 = cv2.resize(work_gray_final, (48, 48), interpolation=cv2.INTER_AREA)
    hsv_48 = cv2.cvtColor(bgr_48, cv2.COLOR_BGR2HSV)

    inner_gray_32 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=32)
    inner_bgr_32 = extract_inner_roi(work_enhanced, crop_ratio=0.60, size=32)

    v_channel_96 = np.max(work_enhanced, axis=2).astype(np.uint8)
    inner_v_64 = extract_inner_roi(v_channel_96, crop_ratio=0.60, size=64)
    inner_gray_64 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=64)
    inner_bgr_64 = extract_inner_roi(work_enhanced, crop_ratio=0.60, size=64)

    # --- View B & C: Color-Balanced Adaptive Contrast Luminance + High-Pass Core ---
    bal_bgr = color_balance_gray_world(current_bgr)
    interp = cv2.INTER_AREA if (h_o >= 64 and w_o >= 64) else cv2.INTER_LINEAR
    res64 = cv2.resize(bal_bgr, (64, 64), interpolation=interp)
    lab_64 = cv2.cvtColor(res64, cv2.COLOR_BGR2LAB)
    if sigma_noise > 14.0:
        lab_64[:, :, 1] = cv2.GaussianBlur(lab_64[:, :, 1], (3, 3), 0.8)
        lab_64[:, :, 2] = cv2.GaussianBlur(lab_64[:, :, 2], (3, 3), 0.8)
        res64_col = cv2.cvtColor(lab_64, cv2.COLOR_LAB2BGR)
        hsv_64 = cv2.cvtColor(res64_col, cv2.COLOR_BGR2HSV)
    else:
        res64_col = res64
        hsv_64 = cv2.cvtColor(res64, cv2.COLOR_BGR2HSV)

    lum = lab_64[:, :, 0].astype(np.float32)
    if sigma_noise > 14.0:
        lum = cv2.bilateralFilter(lum.astype(np.uint8), d=5, sigmaColor=55, sigmaSpace=55).astype(np.float32)

    p2, p98 = np.percentile(lum, [2, 98])
    if p98 > p2:
        lum = np.clip((lum - p2) * (255.0 / (p98 - p2)), 0, 255)
    cur_m = float(np.mean(lum))
    if abs(cur_m - 128.0) > 35.0 and 4.0 < cur_m < 251.0:
        gamma = float(np.clip(np.log(0.47) / np.log(cur_m / 255.0), 0.32, 2.2))
        lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)
    norm_lum_64 = lum.astype(np.uint8)
    norm_lum_64_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(norm_lum_64)
    if contrast_spread < 110.0:
        norm_lum_64 = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(norm_lum_64)

    margin = int(64 * 0.20)
    norm_inner_lum_32 = cv2.resize(
        norm_lum_64[margin:64 - margin, margin:64 - margin],
        (32, 32),
        interpolation=cv2.INTER_AREA,
    )

    bg32 = cv2.GaussianBlur(norm_inner_lum_32.astype(np.float32), (15, 15), 4.0)
    loc_norm_32 = np.clip(128.0 + 2.2 * (norm_inner_lum_32.astype(np.float32) - bg32), 0, 255).astype(np.uint8)

    return {
        "bgr": bgr_48,
        "gray": gray_48,
        "hsv": hsv_48,
        "inner_gray": inner_gray_32,
        "inner_bgr": inner_bgr_32,
        "inner_v_hr": inner_v_64,
        "inner_gray_hr": inner_gray_64,
        "inner_bgr_hr": inner_bgr_64,
        "inner_roi_gray": inner_gray_32,
        "inner_roi_bgr": inner_bgr_32,
        "inner_roi_v_hr": inner_v_64,
        "inner_roi_gray_hr": inner_gray_64,
        "norm_lum_64": norm_lum_64,
        "norm_lum_64_clahe": norm_lum_64_clahe,
        "norm_inner_lum_32": norm_inner_lum_32,
        "loc_norm_32": loc_norm_32,
        "res64_col": res64_col,
        "lab_64": lab_64,
        "hsv_64": hsv_64,
        "raw_quality": raw_quality,
    }

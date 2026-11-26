"""
model3/features.py
================================================================================
Model 3 Standalone Feature Pipeline & Multi-Branch Specialist Ensemble (7,876 Dimensions).
Completely self-contained: Pure OpenCV, NumPy, and scikit-learn (Zero skimage, zero model1/2).

Feature Layout (7,876 dims total):
  --- Primary Multi-Class Space (0 : 3998, 13 equalized groups) ---
  View A (Dark-Lifted Aspect-Preserving CLAHE, 1,400 dims):
    G1:  hog_global      (900 dims)  - 48x48 sign shape (circle vs triangle)
    G2:  hog_roi         (324 dims)  - 32x32 inner symbol gradients
    G5:  color_hist      (128 dims)  - 2D Hue-Saturation histograms
    G6:  color_ratio     (12 dims)   - Lighting-robust Red/Blue/White/Black zone ratios
    G7:  shape_mask      (26 dims)   - Morphological circularity & Hu moments
    G8:  edge_density    (10 dims)   - 3x3 grid Canny edge density

  View B (Color-Balanced, [p2, p98] Stretched, Wide-Gamma + Local High-Pass, 2,598 dims):
    G9:  hog_norm_64     (1,764 dims) - 64x64 normalized luminance HOG
    G10: hog_norm_32     (324 dims)   - 32x32 normalized inner ROI HOG
    G11: lab_hsv_grid    (108 dims)   - 6x6 CIE LAB (a, b) + HSV Saturation grid
    G12: concentric_cues (13 dims)    - Inner/ring/corner L/a/b/S chromatic & contrast cues
    G13: raw_quality     (5 dims)     - Brightness, saturation, spread, sharpness, scale
    G17: hp_hog_32       (324 dims)   - 32x32 glare/shadow/box-immune high-pass HOG
    G18: radial_quad_occ (60 dims)    - Mid/Outer ring chromaticity, 4-quad annulus & flat-box cues

  --- Stage-2 Binary '20 vs 30' Digit Specialist Space (3998 : 7876, 3,878 dims) ---
    G14: hog_digit_4x4   (1,764 dims) - Fine 4x4-cell cv2 HOG across 32x32 inner ROI
    G15: hog_left_4x4    (756 dims)   - Fine 4x4-cell cv2 HOG on left digit (16x32)
    G16: digit_otsu_geom (133 dims)   - Otsu ink projections (112) + 4x4 zoning & stroke gaps (21)
    G19: hp_core_hog     (324 dims)   - High-pass core HOG (glare-immune)
    G20: hp_left_4x4     (756 dims)   - Fine 4x4 HOG on high-pass left digit window [0:18 -> 16x32]
    G21: hp_digit_geom   (145 dims)   - High-pass threshold projections + shifted/right-COM asymmetries

Classifier (Model3DualSpecialistPipeline):
  - Branch A (Digit/Scale 5-Class RBF+LR Specialist)
  - Branch B (Stress/Occlusion/Weather 5-Class RBF+LR Specialist)
  - Branch T (HistGB + Pruned ExtraTrees Semantic+PCA Occlusion Specialist)
  - Branch C (Stage-2 Binary '20 vs 30' Equalized RBF+LR Specialist)
  - Branch CT (Stage-2 Binary '20 vs 30' HistGB Tree Specialist)
================================================================================
"""

from typing import Dict, List, Optional
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

PRIMARY_GROUP_DIMS = [900, 324, 128, 12, 26, 10, 1764, 324, 108, 13, 5, 324, 60]  # 3,998 dims
GROUP_DIMS = PRIMARY_GROUP_DIMS
PRIMARY_DIM = sum(PRIMARY_GROUP_DIMS)  # 3,998

DIGIT_GROUP_DIMS = [1764, 756, 133, 324, 756, 145]  # 3,878 dims
DIGIT_DIM = sum(DIGIT_GROUP_DIMS)  # 3,878
TOTAL_DIM = PRIMARY_DIM + DIGIT_DIM  # 7,876

_HOG_DESCRIPTORS: Dict[str, cv2.HOGDescriptor] = {}


def _get_hogs() -> Dict[str, cv2.HOGDescriptor]:
    if not _HOG_DESCRIPTORS:
        _HOG_DESCRIPTORS["g48"] = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["g64"] = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["i32"] = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["d32_4"] = cv2.HOGDescriptor((32, 32), (8, 8), (4, 4), (4, 4), 9)
        _HOG_DESCRIPTORS["d16_4"] = cv2.HOGDescriptor((16, 32), (8, 8), (4, 4), (4, 4), 9)
    return _HOG_DESCRIPTORS


# Concentric & quadrant zone masks on 64x64 grid
_Y64, _X64 = np.ogrid[:64, :64]
_R64 = np.sqrt((_X64 - 31.5) ** 2 + (_Y64 - 31.5) ** 2) / 32.0
_M_INNER = _R64 < 0.55
_M_RING = (_R64 >= 0.70) & (_R64 <= 0.95)
_M_CORNERS = np.zeros((64, 64), dtype=bool)
_M_CORNERS[:8, :8] = True
_M_CORNERS[:8, -8:] = True
_M_CORNERS[-8:, :8] = True
_M_CORNERS[-8:, -8:] = True

_M_CORE = _R64 < 0.38
_M_MIDRING = (_R64 >= 0.40) & (_R64 <= 0.68)
_M_OUTRING = (_R64 > 0.68) & (_R64 <= 0.94)
_M_ANNULUS = (_R64 >= 0.48) & (_R64 <= 0.94)
_Q_TL = _M_ANNULUS & (_Y64 < 32) & (_X64 < 32)
_Q_TR = _M_ANNULUS & (_Y64 < 32) & (_X64 >= 32)
_Q_BL = _M_ANNULUS & (_Y64 >= 32) & (_X64 < 32)
_Q_BR = _M_ANNULUS & (_Y64 >= 32) & (_X64 >= 32)
_TOP_H = np.zeros((64, 64), dtype=bool); _TOP_H[:32, :] = True
_BOT_H = ~_TOP_H
_LEFT_H = np.zeros((64, 64), dtype=bool); _LEFT_H[:, :32] = True
_RIGHT_H = ~_LEFT_H


def cast_sv_precision(est, to_dtype):
    """Safely converts SVM support vectors & dual coefs for compact rest storage or float64 inference."""
    if est is None:
        return
    if hasattr(est, "support_vectors_"):
        est.support_vectors_ = est.support_vectors_.astype(to_dtype)
    if hasattr(est, "dual_coef_"):
        est.dual_coef_ = est.dual_coef_.astype(to_dtype)
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            cast_sv_precision(cc.estimator, to_dtype)
    if hasattr(est, "named_estimators_"):
        for sub in est.named_estimators_.values():
            cast_sv_precision(sub, to_dtype)
    if hasattr(est, "estimators_"):
        for sub in est.estimators_:
            cast_sv_precision(sub, to_dtype)
    if hasattr(est, "named_steps"):
        for step in est.named_steps.values():
            cast_sv_precision(step, to_dtype)


# ==============================================================================
# VIEW A EXTRACTORS (G1, G2, G5, G6, G7, G8 -> 1,400 dims)
# ==============================================================================
def extract_hog_global(gray_48: np.ndarray) -> np.ndarray:
    """Dalal-Triggs HOG on 48x48 aspect-padded grayscale image (900 dims)."""
    return _get_hogs()["g48"].compute(gray_48).flatten().astype(np.float32)


def extract_hog_roi(inner_gray_32: np.ndarray) -> np.ndarray:
    """HOG on 32x32 center symbol crop (324 dims)."""
    return _get_hogs()["i32"].compute(inner_gray_32).flatten().astype(np.float32)


def extract_color_hist(hsv_48: np.ndarray, inner_bgr_32: np.ndarray) -> np.ndarray:
    """V-normalized 2D Hue-Saturation histograms for global 48x48 + inner 32x32 ROI (128 dims)."""
    v_glob = hsv_48[:, :, 2].astype(np.float32)
    p5, p95 = np.percentile(v_glob, [5, 95])
    v_norm_g = np.clip((v_glob - p5) * 255.0 / max(p95 - p5, 1.0), 0, 255).astype(np.uint8)
    mask_global = (v_norm_g >= 30).astype(np.uint8) * 255
    hist_global = cv2.calcHist(
        [hsv_48], [0, 1], mask_global if np.any(mask_global > 0) else None, [16, 4], [0, 180, 0, 256]
    ).flatten().astype(np.float32)
    hist_global /= (np.sum(hist_global) + 1e-6)

    inner_hsv = cv2.cvtColor(inner_bgr_32, cv2.COLOR_BGR2HSV)
    v_inner = inner_hsv[:, :, 2].astype(np.float32)
    p5_in, p95_in = np.percentile(v_inner, [5, 95])
    v_norm_in = np.clip((v_inner - p5_in) * 255.0 / max(p95_in - p5_in, 1.0), 0, 255).astype(np.uint8)
    mask_inner = (v_norm_in >= 30).astype(np.uint8) * 255
    hist_inner = cv2.calcHist(
        [inner_hsv], [0, 1], mask_inner if np.any(mask_inner > 0) else None, [16, 4], [0, 180, 0, 256]
    ).flatten().astype(np.float32)
    hist_inner /= (np.sum(hist_inner) + 1e-6)

    return np.hstack([hist_global, hist_inner])


def extract_color_ratio(hsv_48: np.ndarray, bgr_48: Optional[np.ndarray] = None) -> np.ndarray:
    """Lighting-robust Red/Blue/White/Black proportions across 3 concentric zones (12 dims)."""
    h, w = hsv_48.shape[:2]
    s_chan = hsv_48[:, :, 1]
    v_chan = hsv_48[:, :, 2].astype(np.float32)

    p5, p95 = np.percentile(v_chan, [5, 95])
    v_norm = np.clip((v_chan - p5) * 255.0 / max(p95 - p5, 1.0), 0, 255).astype(np.uint8)

    if bgr_48 is not None:
        b_c = bgr_48[:, :, 0].astype(np.int16)
        r_c = bgr_48[:, :, 2].astype(np.int16)
        mask_blue = (hsv_48[:, :, 0] >= 98) & (hsv_48[:, :, 0] <= 138) & (s_chan >= 25) & (b_c > r_c + 8)
        red1 = (hsv_48[:, :, 0] <= 12) & (s_chan >= 30) & (r_c > b_c + 8)
        red2 = (hsv_48[:, :, 0] >= 165) & (s_chan >= 30) & (r_c > b_c + 8)
        mask_red = red1 | red2
    else:
        mask_blue = (hsv_48[:, :, 0] >= 98) & (hsv_48[:, :, 0] <= 138) & (s_chan >= 35) & (v_norm >= 30)
        red1 = cv2.inRange(hsv_48, np.array([0, 40, 30], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
        red2 = cv2.inRange(hsv_48, np.array([165, 40, 30], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
        mask_red = cv2.bitwise_or(red1, red2) > 0

    mask_white = (s_chan < 45) & (v_norm >= 120)
    mask_black = v_norm < 50

    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    outer_mask = ~center_mask

    ratios = []
    for zone in [np.ones((h, w), dtype=bool), center_mask, outer_mask]:
        z_size = float(np.count_nonzero(zone))
        ratios.append(float(np.count_nonzero(mask_red & zone)) / z_size)
        ratios.append(float(np.count_nonzero(mask_blue & zone)) / z_size)
        ratios.append(float(np.count_nonzero(mask_white & zone)) / z_size)
        ratios.append(float(np.count_nonzero(mask_black & zone)) / z_size)

    return np.array(ratios, dtype=np.float32)


def _contour_feats(mask: np.ndarray) -> np.ndarray:
    total_area = float(mask.shape[0] * mask.shape[1])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(13, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 1.0:
        return np.zeros(13, dtype=np.float32)

    perim = float(cv2.arcLength(c, True))
    _, _, bw, bh = cv2.boundingRect(c)
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) if hull is not None else area

    area_frac = area / total_area
    circularity = (4.0 * np.pi * area) / (perim * perim + 1e-6)
    solidity = area / (hull_area + 1e-6)
    extent = area / (float(bw * bh) + 1e-6)
    aspect_ratio = float(bw) / (float(bh) + 1e-6)
    vertices = float(len(cv2.approxPolyDP(c, 0.02 * perim, True)))

    moments = cv2.moments(mask, binaryImage=True)
    raw_hu = cv2.HuMoments(moments).flatten()
    log_hu = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in raw_hu]

    return np.array([area_frac, circularity, solidity, extent, aspect_ratio, vertices] + log_hu, dtype=np.float32)


def extract_shape_mask(hsv_48: np.ndarray) -> np.ndarray:
    """Contour circularity & Hu moments on Red+Blue union and Red mask (26 dims)."""
    red1 = cv2.inRange(hsv_48, np.array([0, 50, 40], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(hsv_48, np.array([165, 50, 40], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    mask_red = cv2.bitwise_or(red1, red2)

    mask_blue = cv2.inRange(hsv_48, np.array([100, 50, 40], dtype=np.uint8), np.array([135, 255, 255], dtype=np.uint8))
    mask_union = cv2.bitwise_or(mask_red, mask_blue)
    return np.hstack([_contour_feats(mask_union), _contour_feats(mask_red)])


def extract_edge_density(gray_48: np.ndarray) -> np.ndarray:
    """Canny edge density across 3x3 grid + global mean (10 dims)."""
    edges = cv2.Canny(gray_48, 50, 150) > 0
    h, w = gray_48.shape[:2]
    ch, cw = h // 3, w // 3
    densities = [float(np.mean(edges[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw])) for r in range(3) for c in range(3)]
    densities.append(float(np.mean(edges)))
    return np.array(densities, dtype=np.float32)


def extract_radial_quad_occlusion(pre: Dict[str, np.ndarray]) -> np.ndarray:
    """Radial ring/core color + 4-quadrant annulus + flat-box & gradient complexity cues (60 dims)."""
    res64 = pre["res64_col"]
    lab_64 = pre["lab_64"]
    hsv_64 = pre["hsv_64"]
    lum64 = pre["norm_lum_64"]

    Lf = lab_64[:, :, 0].astype(np.float32) / 255.0
    af = lab_64[:, :, 1].astype(np.float32) / 255.0
    bf = lab_64[:, :, 2].astype(np.float32) / 255.0
    sf = hsv_64[:, :, 1].astype(np.float32) / 255.0

    h_c = hsv_64[:, :, 0]
    s_c = hsv_64[:, :, 1]
    b_c = res64[:, :, 0].astype(np.int16)
    r_c = res64[:, :, 2].astype(np.int16)
    red_m = ((h_c <= 12) | (h_c >= 165)) & (s_c >= 28) & (r_c > b_c + 6)
    blue_m = (h_c >= 98) & (h_c <= 138) & (s_c >= 25) & (b_c > r_c + 6)
    white_m = (s_c < 48) & (lum64 >= 135)

    feats = []
    for mask in (_M_CORE, _M_MIDRING, _M_OUTRING):
        feats.extend([
            float(np.mean(Lf[mask])),
            float(np.mean(af[mask])),
            float(np.mean(bf[mask])),
            float(np.mean(sf[mask])),
            float(np.mean(red_m[mask])),
            float(np.mean(blue_m[mask])),
            float(np.mean(white_m[mask])),
        ])

    for qm in (_Q_TL, _Q_TR, _Q_BL, _Q_BR):
        feats.extend([
            float(np.mean(af[qm])),
            float(np.mean(bf[qm])),
            float(np.mean(sf[qm])),
            float(np.mean(red_m[qm])),
            float(np.mean(blue_m[qm])),
        ])

    k3 = np.ones((3, 3), np.uint8)
    loc_range = cv2.dilate(lum64, k3) - cv2.erode(lum64, k3)
    flat_m = loc_range < 8
    gx = cv2.Sobel(lum64, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum64, cv2.CV_32F, 0, 1, ksize=3)
    gmag = (np.abs(gx) + np.abs(gy)) / 255.0

    for zm in (_M_CORE, _M_MIDRING, _TOP_H, _BOT_H, _LEFT_H, _RIGHT_H):
        feats.append(float(np.mean(flat_m[zm])))
        feats.append(float(np.mean(gmag[zm])))
        feats.append(float(np.std(lum64[zm])) / 128.0)

    core_g = float(np.mean(gmag[_M_CORE]))
    mid_g = float(np.mean(gmag[_M_MIDRING]))
    feats.append(core_g / max(mid_g, 0.05))
    return np.array(feats, dtype=np.float32)


def _extract_digit_geom(bin_img: np.ndarray) -> np.ndarray:
    ink = (bin_img > 0).astype(np.float32)
    h_proj = np.sum(ink, axis=1) / 32.0
    v_proj = np.sum(ink, axis=0) / 32.0
    ink_l = ink[:, :16]
    h_proj_l = np.sum(ink_l, axis=1) / 16.0
    v_proj_l = np.sum(ink_l, axis=0) / 32.0
    zoning_l = [float(np.mean(ink_l[r * 8:(r + 1) * 8, c * 4:(c + 1) * 4])) for r in range(4) for c in range(4)]
    bot_left = float(np.mean(ink_l[22:30, 0:12]))
    mid_left_gap = float(np.mean(ink_l[15:23, 0:7]))
    top_left = float(np.mean(ink_l[2:10, 0:10]))
    top_right = float(np.mean(ink_l[2:10, 8:16]))
    total_ink_l = float(np.mean(ink_l))
    return np.concatenate([
        h_proj, v_proj, h_proj_l, v_proj_l,
        np.array(zoning_l + [bot_left, mid_left_gap, top_left, top_right, total_ink_l], dtype=np.float32)
    ]).astype(np.float32)


# ==============================================================================
# VIEW B & C EXTRACTORS
# ==============================================================================
def extract_norm_view_features(pre: Dict[str, np.ndarray]):
    """Extracts Primary View-B (G9..G13, G17, G18) and Stage-2 fine digit groups (G14..G16, G19..G21)."""
    hogs = _get_hogs()
    norm_lum_64 = pre["norm_lum_64"]
    crop_32 = pre["norm_inner_lum_32"]
    loc_32 = pre["loc_norm_32"]
    lab_64 = pre["lab_64"]
    hsv_64 = pre["hsv_64"]

    g9 = hogs["g64"].compute(norm_lum_64).flatten().astype(np.float32)   # 1764
    g10 = hogs["i32"].compute(crop_32).flatten().astype(np.float32)      # 324

    a_g = cv2.resize(lab_64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b_g = cv2.resize(lab_64[:, :, 2], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    s_g = cv2.resize(hsv_64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    g11 = np.concatenate([a_g.ravel(), b_g.ravel(), s_g.ravel()]).astype(np.float32)  # 108

    Lf = lab_64[:, :, 0].astype(np.float32) / 255.0
    af = lab_64[:, :, 1].astype(np.float32) / 255.0
    bf = lab_64[:, :, 2].astype(np.float32) / 255.0
    sf = hsv_64[:, :, 1].astype(np.float32) / 255.0

    def zstats(mask: np.ndarray) -> List[float]:
        return [float(np.mean(Lf[mask])), float(np.mean(af[mask])), float(np.mean(bf[mask])), float(np.mean(sf[mask]))]

    g12 = np.array(
        zstats(_M_INNER) + zstats(_M_RING) + zstats(_M_CORNERS) +
        [float(np.mean(Lf[_M_CORNERS]) / max(float(np.mean(Lf[_M_INNER])), 0.01))],
        dtype=np.float32,
    )  # 13
    g13 = pre["raw_quality"].astype(np.float32)  # 5

    g17 = hogs["i32"].compute(loc_32).flatten().astype(np.float32)  # 324
    g18 = extract_radial_quad_occlusion(pre)                        # 60

    # Stage-2 Binary '20 vs 30' Fine-Scale Digit Features (3,878 dims)
    g14 = hogs["d32_4"].compute(crop_32).flatten().astype(np.float32)          # 1764
    g15 = hogs["d16_4"].compute(crop_32[:, :16]).flatten().astype(np.float32)   # 756
    _, bin_otsu = cv2.threshold(crop_32, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    g16 = _extract_digit_geom(bin_otsu)                                        # 133

    g19 = g17  # 324
    loc_left_18 = cv2.resize(loc_32[:, :18], (16, 32), interpolation=cv2.INTER_AREA)
    g20 = hogs["d16_4"].compute(loc_left_18).flatten().astype(np.float32)      # 756
    _, bin_loc = cv2.threshold(loc_32, 102, 255, cv2.THRESH_BINARY_INV)
    g21_base = _extract_digit_geom(bin_loc)                                    # 133

    ink_loc = (bin_loc > 0).astype(np.float32)
    ink_shift = ink_loc[:, 4:20]
    ink_right = ink_loc[:, 16:]
    xs_r = np.arange(16, dtype=np.float32)[np.newaxis, :]
    r_mass = float(np.sum(ink_right))
    r_com = float(np.sum(ink_right * xs_r) / max(r_mass, 1.0)) / 16.0
    extra_12 = np.array([
        float(np.mean(ink_loc[:16, :16])),
        float(np.mean(ink_loc[16:, :16])),
        float(np.mean(ink_loc[22:30, :14])),
        float(np.mean(ink_loc[12:20, :8])),
        float(np.mean(ink_loc[2:10, 2:14])),
        float(np.mean(ink_shift[22:30, :12])),
        float(np.mean(ink_shift[12:20, :8])),
        float(np.mean(ink_shift[:16, :])),
        float(np.mean(ink_shift[16:, :])),
        r_com,
        r_mass / (16.0 * 32.0),
        float(np.sum(ink_loc[:16, :16]) / max(float(np.sum(ink_loc[:, :16])), 1.0)),
    ], dtype=np.float32)
    g21 = np.hstack([g21_base, extra_12]).astype(np.float32)  # 145

    return g9, g10, g11, g12, g13, g17, g18, g14, g15, g16, g19, g20, g21


# ==============================================================================
# MASTER CANONICAL EXTRACTOR (7,876 dims)
# ==============================================================================
def extract_features_10groups(pre: Dict[str, np.ndarray]) -> np.ndarray:
    """Extracts the full canonical 7,876-dimensional feature vector [Primary 3,998 | Digit 3,878]."""
    g1 = extract_hog_global(pre["gray"])                    # 900
    g2 = extract_hog_roi(pre["inner_gray"])                 # 324
    g5 = extract_color_hist(pre["hsv"], pre["inner_bgr"])   # 128
    g6 = extract_color_ratio(pre["hsv"], pre.get("bgr"))    # 12
    g7 = extract_shape_mask(pre["hsv"])                     # 26
    g8 = extract_edge_density(pre["gray"])                  # 10
    g9, g10, g11, g12, g13, g17, g18, g14, g15, g16, g19, g20, g21 = extract_norm_view_features(pre)

    vec = np.hstack([
        g1, g2, g5, g6, g7, g8, g9, g10, g11, g12, g13, g17, g18,
        g14, g15, g16, g19, g20, g21,
    ]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


extract_features_model3 = extract_features_10groups


# ==============================================================================
# FEATURE GROUP EQUALIZATION & CLIPPING TRANSFORMERS
# ==============================================================================
class GroupScaleTransformer(BaseEstimator, TransformerMixin):
    """Scales feature groups by group_boost / sqrt(D_group) with optional outlier soft clipping."""

    def __init__(self, group_dims=None, group_boosts=None, soft_clip: float = 0.0):
        self.group_dims = group_dims if group_dims is not None else PRIMARY_GROUP_DIMS
        self.group_boosts = group_boosts
        self.soft_clip = float(soft_clip)
        weights = []
        for idx, d in enumerate(self.group_dims):
            b = 1.0 if self.group_boosts is None else float(self.group_boosts[idx])
            weights.extend([b / np.sqrt(d)] * d)
        self.weights_ = np.array(weights, dtype=np.float32)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.soft_clip > 0.0:
            X = (self.soft_clip * np.tanh(X / self.soft_clip)).astype(np.float32)
        return (X * self.weights_).astype(np.float32)


def _split_primary_sem_hog(X_prim: np.ndarray):
    sem = np.hstack([
        X_prim[:, 1224:1400],  # G5, G6, G7, G8 (176)
        X_prim[:, 3488:3614],  # G11, G12, G13 (126)
        X_prim[:, 3938:3998],  # G18 radial/quad/occlusion (60)
    ]).astype(np.float32)
    hog = np.hstack([
        X_prim[:, 0:1224],     # G1+G2 (1224)
        X_prim[:, 1400:3488],  # G9+G10 (2088)
        X_prim[:, 3614:3938],  # G17 (324)
    ]).astype(np.float32)
    return sem, hog


class TreeSemanticBranch(BaseEstimator):
    """Compact HistGradientBoosting + Pruned ExtraTrees specialist on semantic cues + PCA(HOG)."""

    def __init__(self, n_pca: int = 96):
        self.n_pca = n_pca

    def fit(self, X_prim: np.ndarray, y: np.ndarray):
        X_sem, X_hog = _split_primary_sem_hog(X_prim)
        self.hog_scaler_ = StandardScaler()
        self.pca_ = PCA(n_components=self.n_pca, random_state=42)
        H_pca = self.pca_.fit_transform(self.hog_scaler_.fit_transform(X_hog))
        X_compact = np.hstack([X_sem, H_pca]).astype(np.float32)

        self.hgb_ = HistGradientBoostingClassifier(
            max_iter=240,
            learning_rate=0.08,
            max_depth=6,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ).fit(X_compact, y)
        self.et_ = ExtraTreesClassifier(
            n_estimators=150,
            max_depth=16,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ).fit(X_compact, y)
        return self

    def predict_proba(self, X_prim: np.ndarray) -> np.ndarray:
        X_sem, X_hog = _split_primary_sem_hog(X_prim)
        H_pca = self.pca_.transform(self.hog_scaler_.transform(X_hog))
        X_compact = np.hstack([X_sem, H_pca]).astype(np.float32)
        return 0.70 * self.hgb_.predict_proba(X_compact) + 0.30 * self.et_.predict_proba(X_compact)


class SpeedTreeBranch(BaseEstimator):
    """Ultra-compact HistGradientBoosting Stage-2 '20 vs 30' specialist on stroke geometry + PCA(HOG)."""

    def __init__(self, n_pca: int = 80):
        self.n_pca = n_pca

    def _make_feats(self, X_dig: np.ndarray, fit: bool = False) -> np.ndarray:
        X_geom = np.hstack([X_dig[:, 2520:2653], X_dig[:, 3733:3878]]).astype(np.float32)
        X_hog = np.hstack([X_dig[:, 0:2520], X_dig[:, 2653:3733]]).astype(np.float32)
        if fit:
            self.sc_ = StandardScaler()
            self.pca_ = PCA(n_components=self.n_pca, random_state=42)
            H_p = self.pca_.fit_transform(self.sc_.fit_transform(X_hog))
        else:
            H_p = self.pca_.transform(self.sc_.transform(X_hog))
        return np.hstack([X_geom, H_p]).astype(np.float32)

    def fit(self, X_dig: np.ndarray, y: np.ndarray):
        Xc = self._make_feats(X_dig, fit=True)
        self.hgb_ = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.07,
            max_depth=6,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=42,
        ).fit(Xc, y)
        return self

    def predict_proba(self, X_dig: np.ndarray) -> np.ndarray:
        Xc = self._make_feats(X_dig, fit=False)
        return self.hgb_.predict_proba(Xc)


# ==============================================================================
# MODEL 3 UNIFIED MULTI-BRANCH SPECIALIST ENSEMBLE
# ==============================================================================
class Model3DualSpecialistPipeline(BaseEstimator, ClassifierMixin):
    """
    Unified Multi-Branch Ensemble for Model 3:
      1. branch_digit: Clean/Scale/White-Balance 5-class RBF+LR Specialist
      2. branch_weather: Heavy Stress/Occlusion/Weather 5-class RBF+LR Specialist
      3. branch_tree: Compact HistGB+ExtraTrees Semantic+PCA Occlusion Specialist
      4. branch_speed01: Stage-2 Binary '20 vs 30' Equalized RBF+LR Specialist
      5. branch_speed_tree: Stage-2 Binary '20 vs 30' HistGB Tree Specialist
    """

    def __init__(
        self,
        branch_digit=None,
        branch_weather=None,
        branch_speed01=None,
        branch_tree=None,
        branch_speed_tree=None,
        weights_digit=None,
        weight_tree: float = 0.30,
        speed_tree_weight: float = 0.15,
        speed_alpha: float = 0.65,
        speed_thresh: float = 0.42,
        primary_dim: int = PRIMARY_DIM,
        model1=None,
        model2=None,
    ):
        self.branch_digit = branch_digit if branch_digit is not None else model1
        self.branch_weather = branch_weather if branch_weather is not None else model2
        self.branch_tree = branch_tree
        self.branch_speed01 = branch_speed01
        self.branch_speed_tree = branch_speed_tree
        self.model1 = self.branch_digit
        self.model2 = self.branch_weather
        default_w = np.array([0.21428572] * 5, dtype=np.float32)
        self.weights_digit = default_w if weights_digit is None else np.array(weights_digit, dtype=np.float32)
        self.weight_tree = float(weight_tree)
        self.speed_tree_weight = float(speed_tree_weight)
        self.speed_alpha = float(speed_alpha)
        self.speed_thresh = float(speed_thresh)
        self.primary_dim = int(primary_dim)
        self.classes_ = np.array([0, 1, 2, 3, 4])

    def __setstate__(self, state):
        self.__dict__.update(state)
        for bname in ("branch_digit", "branch_weather", "branch_speed01", "model1", "model2"):
            cast_sv_precision(getattr(self, bname, None), np.float64)

    def _get_digit_estimator(self):
        return getattr(self, "branch_digit", None) or getattr(self, "model1", None)

    def _get_weather_estimator(self):
        return getattr(self, "branch_weather", None) or getattr(self, "model2", None)

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        p_dim = getattr(self, "primary_dim", PRIMARY_DIM)

        if X.shape[1] >= TOTAL_DIM:
            X_prim = X[:, :p_dim]
            X_dig = X[:, p_dim:p_dim + DIGIT_DIM]
        else:
            X_prim = X
            X_dig = None

        est_d = self._get_digit_estimator()
        est_w = self._get_weather_estimator()
        est_t = getattr(self, "branch_tree", None)

        p_digit = est_d.predict_proba(X_prim)
        p_weather = est_w.predict_proba(X_prim)
        w = getattr(self, "weights_digit", np.array([0.22] * 5, dtype=np.float32))
        w_t = float(getattr(self, "weight_tree", 0.25)) if est_t is not None else 0.0

        # Combine SVM specialists while integrating TreeSemanticBranch occlusion-immune votes
        p_svm = w * p_digit + (1.0 - w) * p_weather
        if est_t is not None and w_t > 0.0:
            p_tree = est_t.predict_proba(X_prim)
            blended = (1.0 - w_t) * p_svm + w_t * p_tree
        else:
            blended = p_svm
        blended = blended / np.maximum(np.sum(blended, axis=1, keepdims=True), 1e-8)

        # Stage-2 Binary '20 vs 30' Refinement whenever Stage 1 predicts a Speed Sign (0 or 1)
        est_s = getattr(self, "branch_speed01", None)
        if est_s is not None and X_dig is not None:
            top_c = np.argmax(blended, axis=1)
            is01 = (top_c == 0) | (top_c == 1)
            if np.any(is01):
                s01 = blended[is01, 0] + blended[is01, 1]
                p_cond0 = blended[is01, 0] / np.maximum(s01, 1e-6)
                p_spec0 = est_s.predict_proba(X_dig[is01])[:, 0]

                est_st = getattr(self, "branch_speed_tree", None)
                w_st = float(getattr(self, "speed_tree_weight", 0.20))
                if est_st is not None and w_st > 0.0:
                    p_st0 = est_st.predict_proba(X_dig[is01])[:, 0]
                    p_spec0 = (1.0 - w_st) * p_spec0 + w_st * p_st0

                alpha = float(getattr(self, "speed_alpha", 0.62))
                thresh = float(getattr(self, "speed_thresh", 0.45))
                p_mix0 = alpha * p_spec0 + (1.0 - alpha) * p_cond0
                p_cal0 = np.where(
                    p_mix0 >= thresh,
                    0.50 + 0.50 * (p_mix0 - thresh) / max(1.0 - thresh, 1e-6),
                    0.50 * p_mix0 / max(thresh, 1e-6),
                )
                blended = blended.copy()
                blended[is01, 0] = s01 * p_cal0
                blended[is01, 1] = s01 * (1.0 - p_cal0)

        return blended

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


Model3HybridEnsemble = Model3DualSpecialistPipeline

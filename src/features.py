"""
Unified Multi-View Classical Feature Extraction (Athena)
======================================================
Every feature group lives in a small, single-purpose function, producing a
100% OpenCV 4+5 & scikit-image safe dictionary covering 4 orthogonal views + plug-in hooks:
  1. View B  (64x64 Normalized Luminance + High-Pass + Adaptive Digits + Inner12 Chromaticity)
  2. View A  (48x48 & 32x32 Dark-Lifted Noise-Aware Buffers)
  3. View C  (48x48 & Inner 24x24 NORM_MINMAX Hellinger Buffers)
  4. View P4 (Multi-Scale Retinex + Local-Z + Anti-Glare Chroma + Gabor + Polar-DT + ULBP + Ring-Aligned)
  5. CUSTOM_FEATURE_HOOKS: register new extractor callables cleanly for Dec 12 extensions.
"""

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

from src.config import PipelineConfig
from src.preprocess import (
    clean_sensor_artifacts,
    prepare_view_a,
    prepare_view_b,
    prepare_view_c,
    prepare_view_p4,
    strict_clean_occlusions,
)
from src.quality import compute_noise_sigma, compute_raw_quality

# Registry of custom feature group extractors: fn(img_sanitized_bgr, views_dict) -> 1D float32 array
CUSTOM_FEATURE_HOOKS: Dict[str, Callable[[np.ndarray, Dict[str, Dict[str, np.ndarray]]], np.ndarray]] = {}


_Y64, _X64 = np.ogrid[:64, :64]
_R64 = np.sqrt((_X64 - 31.5) ** 2 + (_Y64 - 31.5) ** 2) / 32.0
_M_INNER64 = _R64 < 0.55
_M_IN58 = _R64 < 0.58
_M_RING64 = (_R64 >= 0.70) & (_R64 <= 0.95)
_M_CORNERS64 = np.zeros((64, 64), dtype=bool)
_M_CORNERS64[:8, :8] = _M_CORNERS64[:8, -8:] = _M_CORNERS64[-8:, :8] = _M_CORNERS64[-8:, -8:] = True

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

_M_IN_L = _M_IN58 & (_X64 < 31.5)
_M_IN_R = _M_IN58 & (_X64 >= 31.5)
_M_IN_T = _M_IN58 & (_Y64 < 31.5)
_M_IN_B = _M_IN58 & (_Y64 >= 31.5)
_M_BOT_BAR = np.zeros((64, 64), dtype=bool); _M_BOT_BAR[46:58, 14:50] = True
_M_TOP_APEX = np.zeros((64, 64), dtype=bool); _M_TOP_APEX[6:18, 24:40] = True
_M_MID_SIDES = np.zeros((64, 64), dtype=bool); _M_MID_SIDES[24:40, 4:14] = True; _M_MID_SIDES[24:40, 50:60] = True
_M_TOP_CORN = np.zeros((64, 64), dtype=bool); _M_TOP_CORN[2:18, 2:16] = True; _M_TOP_CORN[2:18, 48:62] = True
_M_BOT_CORN = np.zeros((64, 64), dtype=bool); _M_BOT_CORN[46:62, 2:16] = True; _M_BOT_CORN[46:62, 48:62] = True

_THETA_P4 = np.linspace(0, 2 * np.pi, 36, endpoint=False, dtype=np.float32)
_RADII_P4 = np.linspace(0.15, 0.92, 8, dtype=np.float32)
_POLAR_X_P4 = (31.5 + 31.5 * np.outer(_RADII_P4, np.cos(_THETA_P4))).astype(np.float32)
_POLAR_Y_P4 = (31.5 + 31.5 * np.outer(_RADII_P4, np.sin(_THETA_P4))).astype(np.float32)
_CORNERS_P4 = np.zeros((64, 64), dtype=bool)
_CORNERS_P4[:7, :7] = _CORNERS_P4[:7, -7:] = _CORNERS_P4[-7:, :7] = _CORNERS_P4[-7:, -7:] = True

_GABOR_BANK_P4 = []
for _lam in (3.5, 6.0, 10.0):
    for _th in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0):
        _gk = cv2.getGaborKernel((11, 11), sigma=0.5 * _lam, theta=_th, lambd=_lam, gamma=0.65, psi=0.0, ktype=cv2.CV_32F)
        _gk -= float(np.mean(_gk))
        _GABOR_BANK_P4.append((_gk / (float(np.sum(np.abs(_gk))) + 1e-6)).astype(np.float32))


def hog_features(img: np.ndarray, cell_px: int = 8) -> np.ndarray:
    """Compute L2-Hys HOG descriptor vector safely across OpenCV versions."""
    return hog(
        img,
        orientations=9,
        pixels_per_cell=(cell_px, cell_px),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        transform_sqrt=False,
        feature_vector=True,
    ).astype(np.float32)


def hellinger_power_map(mat: np.ndarray) -> np.ndarray:
    """Apply signed square-root power map to dampen intensity spikes."""
    return np.sign(mat) * np.sqrt(np.abs(mat) + 1e-8)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization."""
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    return mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)


def compute_prototype_cosine(mat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Cosine similarity of rows against class prototype centroids."""
    x_norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True).T + 1e-8
    return (mat @ centroids.T) / (x_norms * c_norms)


def safe_otsu_binary_inv(crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interior-masked Otsu threshold ignoring dark border barrier cutouts."""
    valid = crop > 4
    vfrac = float(np.mean(valid))
    if 0.20 <= vfrac <= 0.85 and int(np.count_nonzero(valid)) >= 64:
        vals = crop[valid]
        lo, hi = float(np.min(vals)), float(np.max(vals))
        norm = np.zeros_like(crop, dtype=np.uint8)
        if hi > lo:
            norm[valid] = np.clip((crop[valid].astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        thr_val, _ = cv2.threshold(norm[valid], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bin_inv = np.zeros_like(crop, dtype=np.uint8)
        bin_inv[valid] = (norm[valid] <= thr_val).astype(np.uint8)
        return bin_inv, norm

    norm = cv2.normalize(crop, None, 0, 255, cv2.NORM_MINMAX)
    _, bin_inv = cv2.threshold(norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bin_inv.astype(np.uint8), norm


def extract_digit_geometry(bin_img: np.ndarray) -> np.ndarray:
    """Compute ink projections, 4x4 left-digit zoning, and stroke-gap ratios (133 dims)."""
    ink = (bin_img > 0).astype(np.float32)
    h_proj = np.sum(ink, axis=1) / 32.0
    v_proj = np.sum(ink, axis=0) / 32.0
    ink_l = ink[:, :16]
    h_proj_l = np.sum(ink_l, axis=1) / 16.0
    v_proj_l = np.sum(ink_l, axis=0) / 32.0
    zoning_l = [float(np.mean(ink_l[r * 8:(r + 1) * 8, c * 4:(c + 1) * 4])) for r in range(4) for c in range(4)]
    cues = [
        float(np.mean(ink_l[22:30, 0:12])),
        float(np.mean(ink_l[15:23, 0:7])),
        float(np.mean(ink_l[2:10, 0:10])),
        float(np.mean(ink_l[2:10, 8:16])),
        float(np.mean(ink_l)),
    ]
    return np.concatenate([h_proj, v_proj, h_proj_l, v_proj_l, np.array(zoning_l + cues, dtype=np.float32)]).astype(np.float32)


def contour_shape_stats(mask: np.ndarray) -> np.ndarray:
    """Extract 13 contour geometry and log-Hu shape statistics from a binary mask."""
    total_area = float(mask.shape[0] * mask.shape[1])
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros(13, dtype=np.float32)
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < 1.0:
        return np.zeros(13, dtype=np.float32)
    perim = float(cv2.arcLength(c, True))
    _, _, bw, bh = cv2.boundingRect(c)
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) if hull is not None else area
    raw_hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).flatten()
    log_hu = [-np.sign(hv) * np.log10(abs(hv) + 1e-10) for hv in raw_hu]
    return np.array([
        area / total_area,
        (4.0 * np.pi * area) / (perim * perim + 1e-6),
        area / (hull_area + 1e-6),
        area / (float(bw * bh) + 1e-6),
        float(bw) / (float(bh) + 1e-6),
        float(len(cv2.approxPolyDP(c, 0.02 * perim, True))),
    ] + log_hu, dtype=np.float32)


def extract_vb_color_zones(vb: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 6x6 LAB/HSV grid (108 dims) and concentric L/a/b/S cues (13 dims)."""
    lab64, hsv64 = vb["lab64"], vb["hsv64"]
    b_c = np.concatenate([
        cv2.resize(lab64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0,
        cv2.resize(lab64[:, :, 2], (6, 6), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0,
        cv2.resize(hsv64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0,
    ]).astype(np.float32)

    Lf = lab64[:, :, 0].astype(np.float32) / 255.0
    af = lab64[:, :, 1].astype(np.float32) / 255.0
    bf = lab64[:, :, 2].astype(np.float32) / 255.0
    sf = hsv64[:, :, 1].astype(np.float32) / 255.0
    vals = []
    for mask in (_M_INNER64, _M_RING64, _M_CORNERS64):
        vals.extend([float(np.mean(Lf[mask])), float(np.mean(af[mask])), float(np.mean(bf[mask])), float(np.mean(sf[mask]))])
    vals.append(float(np.mean(Lf[_M_CORNERS64])) / max(float(np.mean(Lf[_M_INNER64])), 0.01))
    return b_c, np.array(vals, dtype=np.float32)


def extract_vb_radial_occlusion(vb: Dict[str, np.ndarray]) -> np.ndarray:
    """Extract radial rings, 4 quadrants, flat-box fraction, and gradient complexity (60 dims)."""
    res64, lab64, hsv64, lum_u8 = vb["res64"], vb["lab64"], vb["hsv64"], vb["lum_u8"]
    Lf = lab64[:, :, 0].astype(np.float32) / 255.0
    af = lab64[:, :, 1].astype(np.float32) / 255.0
    bf = lab64[:, :, 2].astype(np.float32) / 255.0
    sf = hsv64[:, :, 1].astype(np.float32) / 255.0

    bf_c, rf_c = res64[:, :, 0].astype(np.int16), res64[:, :, 2].astype(np.int16)
    hc64, sc64 = hsv64[:, :, 0], hsv64[:, :, 1]
    red_r = ((hc64 <= 12) | (hc64 >= 165)) & (sc64 >= 28) & (rf_c > bf_c + 6)
    blue_r = (hc64 >= 98) & (hc64 <= 138) & (sc64 >= 25) & (bf_c > rf_c + 6)
    white_r = (sc64 < 48) & (lum_u8 >= 135)

    feats: List[float] = []
    for mask in (_M_CORE, _M_MIDRING, _M_OUTRING):
        feats.extend([
            float(np.mean(Lf[mask])), float(np.mean(af[mask])), float(np.mean(bf[mask])), float(np.mean(sf[mask])),
            float(np.mean(red_r[mask])), float(np.mean(blue_r[mask])), float(np.mean(white_r[mask])),
        ])
    for qm in (_Q_TL, _Q_TR, _Q_BL, _Q_BR):
        feats.extend([
            float(np.mean(af[qm])), float(np.mean(bf[qm])), float(np.mean(sf[qm])),
            float(np.mean(red_r[qm])), float(np.mean(blue_r[qm])),
        ])

    loc_range = cv2.dilate(lum_u8, np.ones((3, 3), np.uint8)) - cv2.erode(lum_u8, np.ones((3, 3), np.uint8))
    flat_m = loc_range < 8
    gmag = (np.abs(cv2.Sobel(lum_u8, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(lum_u8, cv2.CV_32F, 0, 1, ksize=3))) / 255.0
    for zm in (_M_CORE, _M_MIDRING, _TOP_H, _BOT_H, _LEFT_H, _RIGHT_H):
        feats.extend([float(np.mean(flat_m[zm])), float(np.mean(gmag[zm])), float(np.std(lum_u8[zm])) / 128.0])
    feats.append(float(np.mean(gmag[_M_CORE])) / max(float(np.mean(gmag[_M_MIDRING])), 0.05))
    return np.array(feats, dtype=np.float32)


def extract_vb_sem_shape_asym(vb: Dict[str, np.ndarray]) -> np.ndarray:
    """Cast-robust R/B excess, triangle-vs-circle border, and left-right asymmetries (39 dims)."""
    res64, lab64, hsv64, lum_u8 = vb["res64"], vb["lab64"], vb["hsv64"], vb["lum_u8"]
    bf, gf, rf = [res64[:, :, c].astype(np.float32) for c in range(3)]
    rgb_sum = bf + gf + rf + 15.0
    r_exc = (rf - np.maximum(gf, bf)) / rgb_sum
    b_exc = (bf - np.maximum(gf, rf)) / rgb_sum
    rb_diff = (rf - bf) / rgb_sum
    a_c = (lab64[:, :, 1].astype(np.float32) - 128.0) / 128.0
    b_c = (lab64[:, :, 2].astype(np.float32) - 128.0) / 128.0
    s_n = hsv64[:, :, 1].astype(np.float32) / 255.0
    v_n = hsv64[:, :, 2].astype(np.float32) / 255.0

    blue_m = (b_exc > 0.02) & (s_n > 0.10) & (v_n > 0.06)
    red_m = (r_exc > 0.02) & (s_n > 0.10) & (v_n > 0.06)
    num_l, _, stats, _ = cv2.connectedComponentsWithStats(blue_m.astype(np.uint8), connectivity=8)
    largest_blue = float(stats[1:, cv2.CC_STAT_AREA].max() / 4096.0) if num_l > 1 else 0.0

    sign_m = cv2.morphologyEx(((red_m | blue_m).astype(np.uint8)) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(sign_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        area, perim = float(cv2.contourArea(cnt)), float(cv2.arcLength(cnt, True))
        circ = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
        n_verts = float(len(cv2.approxPolyDP(cnt, 0.04 * perim, True))) / 10.0 if perim > 1e-3 else 0.0
        hull_a = float(cv2.contourArea(cv2.convexHull(cnt)))
        solid = (area / hull_a) if hull_a > 1e-3 else 0.0
        tb_ratio = float(np.mean(sign_m[34:54, :] > 0)) - float(np.mean(sign_m[12:32, :] > 0))
    else:
        circ, n_verts, solid, tb_ratio = 0.0, 0.0, 0.0, 0.0

    gx = np.abs(cv2.Sobel(lum_u8, cv2.CV_32F, 1, 0, ksize=3)) / 255.0
    gy = np.abs(cv2.Sobel(lum_u8, cv2.CV_32F, 0, 1, ksize=3)) / 255.0
    in_med = float(np.median(lum_u8[_M_IN58].astype(np.float32)))
    dark_in = (lum_u8.astype(np.float32) < (in_med * 0.72)) & _M_IN58

    return np.array([
        largest_blue, float(np.mean(blue_m)), float(np.mean(b_exc[_M_IN58])), float(np.mean(rb_diff[_M_IN58])),
        float(np.mean(b_exc[_M_RING64])), float(np.mean(rb_diff[_M_RING64])),
        float(np.mean(red_m[_M_IN58])), float(np.mean(red_m[_M_IN_L]) - np.mean(red_m[_M_IN_R])),
        float(np.mean(r_exc[_M_IN_L])), float(np.mean(r_exc[_M_IN_R])), float(np.mean(r_exc[_M_IN_L]) - np.mean(r_exc[_M_IN_R])),
        float(np.mean(a_c[_M_IN_L]) - np.mean(a_c[_M_IN_R])), float(np.mean(b_c[_M_IN_L]) - np.mean(b_c[_M_IN_R])),
        float(np.mean(dark_in[_M_IN_L]) - np.mean(dark_in[_M_IN_R])),
        float(np.mean(lum_u8[_M_IN_L]) - np.mean(lum_u8[_M_IN_R])) / 255.0,
        float(np.mean(lum_u8[_M_IN_T]) - np.mean(lum_u8[_M_IN_B])) / 255.0,
        float(np.mean(r_exc[_M_BOT_BAR])), float(np.mean(r_exc[_M_TOP_APEX])), float(np.mean(r_exc[_M_MID_SIDES])),
        float(np.mean(r_exc[_M_BOT_BAR]) - np.mean(r_exc[_M_MID_SIDES])),
        float(np.mean(red_m[_M_BOT_BAR])), float(np.mean(red_m[_M_TOP_APEX])), float(np.mean(red_m[_M_MID_SIDES])),
        float(np.mean(r_exc[_M_RING64]) - np.mean(r_exc[_M_MID_SIDES])),
        float(np.mean(lum_u8[_M_TOP_CORN]) / 255.0), float(np.mean(lum_u8[_M_BOT_CORN]) / 255.0),
        float(np.mean(lum_u8[_M_TOP_CORN]) - np.mean(lum_u8[_M_BOT_CORN])) / 255.0,
        float(np.mean(lum_u8[_M_BOT_BAR]) / 255.0),
        float(np.mean(gy[_M_BOT_BAR])), float(np.mean(gx[_M_MID_SIDES])),
        float(np.mean(gy[_M_BOT_BAR]) - np.mean(gx[_M_MID_SIDES])),
        circ, n_verts, solid, tb_ratio,
        float(np.mean(b_exc[_M_TOP_CORN])), float(np.mean(b_exc[_M_BOT_BAR])),
        float(np.mean(r_exc[_M_TOP_CORN])), float(np.mean(r_exc[_M_BOT_CORN])),
    ], dtype=np.float32)


def extract_vb_concentric_canny_hu(vb: Dict[str, np.ndarray]) -> np.ndarray:
    """Concentric inner/outer HSV+LAB Hellinger hist, 3-scale Canny grid, and Hu moments (153 dims)."""
    res64, lab64, hsv64, lum_u8 = vb["res64"], vb["lab64"], vb["hsv64"], vb["lum_u8"]
    inner_m = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(inner_m, (32, 32), int(64 * 0.29), 255, -1)
    outer_m = cv2.bitwise_not(inner_m)

    hist_feats = []
    for mask in (outer_m, inner_m):
        for img_src, ch, bins, rng in (
            (hsv64, 0, 16, [0, 180]), (hsv64, 1, 8, [0, 256]), (hsv64, 2, 8, [0, 256]),
            (lab64, 1, 12, [0, 256]), (lab64, 2, 12, [0, 256]),
        ):
            hv = cv2.calcHist([img_src], [ch], mask, [bins], rng).flatten()
            hist_feats.append(np.sqrt(np.maximum(hv / (np.sum(hv) + 1e-6), 0.0)))

    edge_feats = []
    blurred = cv2.GaussianBlur(lum_u8, (3, 3), 0.7)
    for lo, hi in ((40, 110), (70, 165), (100, 220)):
        edges = cv2.Canny(blurred, lo, hi).astype(np.float32) / 255.0
        for r in range(3):
            r0, r1 = (r * 64) // 3, ((r + 1) * 64) // 3
            for c in range(3):
                c0, c1 = (c * 64) // 3, ((c + 1) * 64) // 3
                edge_feats.append(float(np.mean(edges[r0:r1, c0:c1])))

    hu_g = cv2.HuMoments(cv2.moments(cv2.cvtColor(res64, cv2.COLOR_BGR2GRAY))).flatten()
    hu_g = -np.sign(hu_g) * np.log10(np.abs(hu_g) + 1e-12)
    red_m_u8 = cv2.bitwise_or(cv2.inRange(hsv64, (0, 45, 35), (15, 255, 255)), cv2.inRange(hsv64, (162, 45, 35), (180, 255, 255)))
    hu_r = cv2.HuMoments(cv2.moments(red_m_u8)).flatten()
    hu_r = -np.sign(hu_r) * np.log10(np.abs(hu_r) + 1e-12)
    return np.concatenate([
        np.concatenate(hist_feats), np.array(edge_feats, dtype=np.float32),
        hu_g.astype(np.float32), hu_r.astype(np.float32),
    ]).astype(np.float32)


def extract_vb_digit_loop_topo(vb: Dict[str, np.ndarray]) -> np.ndarray:
    """Occlusion-safe digit zoning, right '0' loop hole contrast, and CCOMP counts (144 dims)."""
    bin_inv, inner_norm = safe_otsu_binary_inv(vb["lum_u8"][16:48, 16:48])
    bin_f = bin_inv.astype(np.float32)
    zoned_g = cv2.resize(inner_norm, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0
    zoned_b = cv2.resize(bin_f, (8, 8), interpolation=cv2.INTER_AREA).flatten()
    left_d, right_d = bin_f[3:29, 2:17], bin_f[3:29, 16:30]

    q_tl, q_tr = float(np.mean(left_d[:9, :7])), float(np.mean(left_d[:9, 7:]))
    q_ml, q_mr = float(np.mean(left_d[9:17, :7])), float(np.mean(left_d[9:17, 7:]))
    q_bl, q_br = float(np.mean(left_d[17:, :7])), float(np.mean(left_d[17:, 7:]))
    r_hole = float(np.mean(right_d[8:18, 4:10]))
    r_ring = float(np.sum(right_d) - np.sum(right_d[8:18, 4:10])) / float(max(right_d.size - 60, 1))

    _, hierarchy = cv2.findContours(bin_inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n_outer, n_holes = 0, 0
    if hierarchy is not None:
        for hn in hierarchy[0]:
            if hn[3] == -1:
                n_outer += 1
            else:
                n_holes += 1

    struct = np.array([
        q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
        q_bl - q_br, q_bl - q_tl, q_mr - q_ml,
        r_hole, r_ring, r_ring - r_hole,
        min(n_outer, 6) / 6.0, min(n_holes, 4) / 4.0,
        float(np.mean(np.abs(np.diff(bin_f[10:22, :], axis=1)))),
        float(np.mean(bin_f[:16, :]) - np.mean(bin_f[16:, :])),
    ], dtype=np.float32)
    return np.concatenate([zoned_g.astype(np.float32), zoned_b.astype(np.float32), struct]).astype(np.float32)


def extract_vb_highpass_digits(vb: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Glare-immune high-pass left digit 4x4 HOG (756) + shifted/COM binary geometry (145)."""
    loc_32 = vb["loc_norm_32"]
    b_hpl16 = hog_features(cv2.resize(loc_32[:, :18], (16, 32), interpolation=cv2.INTER_AREA), cell_px=4)
    _, bin_loc = cv2.threshold(loc_32, 102, 255, cv2.THRESH_BINARY_INV)
    g21_base = extract_digit_geometry(bin_loc)
    ink_loc = (bin_loc > 0).astype(np.float32)
    ink_shift, ink_right = ink_loc[:, 4:20], ink_loc[:, 16:]
    xs_r = np.arange(16, dtype=np.float32)[np.newaxis, :]
    r_mass = float(np.sum(ink_right))
    extra = np.array([
        float(np.mean(ink_loc[:16, :16])), float(np.mean(ink_loc[16:, :16])),
        float(np.mean(ink_loc[22:30, :14])), float(np.mean(ink_loc[12:20, :8])),
        float(np.mean(ink_loc[2:10, 2:14])), float(np.mean(ink_shift[22:30, :12])),
        float(np.mean(ink_shift[12:20, :8])), float(np.mean(ink_shift[:16, :])),
        float(np.mean(ink_shift[16:, :])),
        float(np.sum(ink_right * xs_r) / max(r_mass, 1.0)) / 16.0,
        r_mass / 512.0,
        float(np.sum(ink_loc[:16, :16]) / max(float(np.sum(ink_loc[:, :16])), 1.0)),
    ], dtype=np.float32)
    return b_hpl16, np.hstack([g21_base, extra]).astype(np.float32)


def extract_vb_adaptive_digits(vb: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Tight [14:50, 12:52] adaptive Gaussian digit HOG (756), bitmap/geom (254), and B_F2."""
    crop_32, lum_u8, lum_clahe = vb["norm_in32"], vb["lum_u8"], vb["lum_clahe"]
    d_tight = cv2.resize(lum_u8[14:50, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    d_adap = cv2.adaptiveThreshold(d_tight, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    d_tight_c = cv2.resize(lum_clahe[14:50, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    d_adap_c = cv2.adaptiveThreshold(d_tight_c, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)

    adap_hog = hog_features(cv2.resize(d_adap[:, :18], (16, 32), interpolation=cv2.INTER_AREA), cell_px=4)
    low1 = cv2.resize(d_adap[:, :18], (8, 12), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    low2 = cv2.resize(d_adap_c[:, :18], (8, 12), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    ink_d = (d_adap > 0).astype(np.float32)[:, :18]
    q_f = np.array([float(np.mean(ink_d[r * 8:(r + 1) * 8, c * 6:(c + 1) * 6])) for r in range(4) for c in range(3)], dtype=np.float32)
    adap_geom = np.concatenate([low1, low2, np.sum(ink_d, axis=1) / 18.0, np.sum(ink_d, axis=0) / 32.0, q_f]).astype(np.float32)

    b_c32, _ = safe_otsu_binary_inv(crop_32)
    b_f2 = np.concatenate([
        hog_features(crop_32[:, :16], cell_px=4),
        hog_features(crop_32, cell_px=4),
        extract_digit_geometry(b_c32)[:112],
        hog_features(d_tight[:, :18], cell_px=4),
        adap_hog,
        hog_features(d_tight, cell_px=6),
        adap_geom,
    ]).astype(np.float32)
    return {"B_adap_hog": adap_hog, "B_adap_geom": adap_geom, "B_F2": b_f2}


def extract_vb_inner12_chrom(
    vb: Dict[str, np.ndarray],
    b_g39: np.ndarray,
    b_c: np.ndarray,
    b_a2: np.ndarray,
    raw_q: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Tight [12:52, 12:52] Lab a* 4x4 HOG (1764), r_exc/a*/L profiles (288), and B_F12."""
    inner_bgr = cv2.resize(vb["res64"][12:52, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    a_in_32 = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    l_in_32 = cv2.resize(vb["lum_u8"][12:52, 12:52], (32, 32), interpolation=cv2.INTER_AREA)

    hog_a = hog_features(a_in_32, cell_px=4)
    hog_l = hog_features(l_in_32, cell_px=4)

    ibf, igf, irf = [inner_bgr[:, :, c].astype(np.float32) for c in range(3)]
    r_exc_in = (irf - np.maximum(igf, ibf)) / (ibf + igf + irf + 15.0)
    a_norm_in = (a_in_32.astype(np.float32) - 128.0) / 128.0
    l_n_in = l_in_32.astype(np.float32) / 255.0

    prof = np.concatenate([
        np.mean(a_norm_in, axis=0), np.mean(r_exc_in, axis=0), np.mean(l_n_in, axis=0),
        cv2.resize(r_exc_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(a_norm_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(l_n_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
    ]).astype(np.float32)

    b_f12 = np.concatenate([hog_a, hog_l, prof, b_g39, b_c, b_a2, raw_q]).astype(np.float32)
    return {"B_in12_hog": hog_a, "B_in12_prof": prof, "B_F12": b_f12}


def extract_view_b_all(vb: Dict[str, np.ndarray], raw_q: np.ndarray) -> Dict[str, np.ndarray]:
    """Assemble all View B feature branches by calling single-purpose helpers."""
    b_a = hog_features(vb["lum_u8"], cell_px=8)
    b_a2 = hog_features(vb["norm_in32"], cell_px=8)
    b_hp32 = hog_features(vb["loc_norm_32"], cell_px=8)
    a_32 = cv2.resize(vb["lab64"][:, :, 1], (32, 32), interpolation=cv2.INTER_AREA)
    b_32 = cv2.resize(vb["lab64"][:, :, 2], (32, 32), interpolation=cv2.INTER_AREA)
    b_h = np.concatenate([hog_features(a_32, cell_px=8), hog_features(b_32, cell_px=8)]).astype(np.float32)

    b_c, b_d = extract_vb_color_zones(vb)
    b_rad60 = extract_vb_radial_occlusion(vb)
    b_g39 = extract_vb_sem_shape_asym(vb)
    b_mce = extract_vb_concentric_canny_hu(vb)
    b_mdt = extract_vb_digit_loop_topo(vb)
    b_hpl16, b_hp_geom = extract_vb_highpass_digits(vb)

    out = {
        "B_A": b_a, "B_A2": b_a2, "B_hp32": b_hp32, "B_H": b_h,
        "B_C": b_c, "B_D": b_d, "B_E": raw_q, "B_rad60": b_rad60,
        "B_G39": b_g39, "B_Mce": b_mce, "B_Mdt": b_mdt,
        "B_hpL16": b_hpl16, "B_hp_geom": b_hp_geom,
    }
    out.update(extract_vb_adaptive_digits(vb))
    out.update(extract_vb_inner12_chrom(vb, b_g39, b_c, b_a2, raw_q))
    return out


def extract_view_a_all(va: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract View A HOGs, lighting-calibrated color ratios, contour shape, edges, and digits."""
    bgr48, gray48, hsv48 = va["bgr48"], va["gray48"], va["hsv48"]
    in_gray32, in_bgr32 = va["inner_gray32"], va["inner_bgr32"]

    a_hog48 = hog_features(gray48, cell_px=8)
    a_hog32 = hog_features(in_gray32, cell_px=8)

    def _norm_mask(v_arr: np.ndarray) -> np.ndarray:
        lo, hi = np.percentile(v_arr.astype(np.float32), [5, 95])
        vn = np.clip((v_arr.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
        return vn, (vn >= 30).astype(np.uint8) * 255

    vg_n, mg = _norm_mask(hsv48[:, :, 2])
    ihsv = cv2.cvtColor(in_bgr32, cv2.COLOR_BGR2HSV)
    _, mi = _norm_mask(ihsv[:, :, 2])
    hg = cv2.calcHist([hsv48], [0, 1], mg if np.any(mg > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    hi = cv2.calcHist([ihsv], [0, 1], mi if np.any(mi > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    a_colhist = np.hstack([hg / (np.sum(hg) + 1e-6), hi / (np.sum(hi) + 1e-6)])

    s_c, b_c, r_c = hsv48[:, :, 1], bgr48[:, :, 0].astype(np.int16), bgr48[:, :, 2].astype(np.int16)
    m_blue = (hsv48[:, :, 0] >= 98) & (hsv48[:, :, 0] <= 138) & (s_c >= 25) & (b_c > r_c + 8)
    m_red = ((hsv48[:, :, 0] <= 12) | (hsv48[:, :, 0] >= 165)) & (s_c >= 30) & (r_c > b_c + 8)
    m_white, m_black = (s_c < 45) & (vg_n >= 120), vg_n < 50
    c_mask = np.zeros((48, 48), dtype=bool); c_mask[12:36, 12:36] = True
    ratios = []
    for zone in (np.ones((48, 48), dtype=bool), c_mask, ~c_mask):
        zs = float(np.count_nonzero(zone))
        ratios.extend([float(np.count_nonzero(m & zone)) / zs for m in (m_red, m_blue, m_white, m_black)])
    a_colratio = np.array(ratios, dtype=np.float32)

    mr_u = cv2.bitwise_or(cv2.inRange(hsv48, (0, 50, 40), (10, 255, 255)), cv2.inRange(hsv48, (165, 50, 40), (179, 255, 255)))
    mb_u = cv2.inRange(hsv48, (100, 50, 40), (135, 255, 255))
    a_shape = np.hstack([contour_shape_stats(cv2.bitwise_or(mr_u, mb_u)), contour_shape_stats(mr_u)])

    edges = cv2.Canny(gray48, 50, 150) > 0
    a_edge = np.array([float(np.mean(edges[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16])) for r in range(3) for c in range(3)] + [float(np.mean(edges))], dtype=np.float32)

    b_a32, _ = safe_otsu_binary_inv(in_gray32)
    return {
        "A_hog48": a_hog48, "A_hog32": a_hog32,
        "A_colhist": a_colhist, "A_colratio": a_colratio,
        "A_shape": a_shape, "A_edge": a_edge,
        "A_dig32": hog_features(in_gray32, cell_px=4),
        "A_digL16": hog_features(in_gray32[:, :16], cell_px=4),
        "A_dig_geom": extract_digit_geometry(b_a32),
    }


def extract_view_c_all(vc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract View C 48x48 + inner 24x24 NORM_MINMAX occlusion-resilient features."""
    bgr48, gray48 = vc["bgr48"], vc["gray48"]
    inner_s = (slice(12, 36), slice(12, 36))
    hsv = cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr48, cv2.COLOR_BGR2LAB)

    inner_m = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(inner_m, (24, 24), int(48 * 0.29), 255, -1)
    col_feats = []
    for mask in (cv2.bitwise_not(inner_m), inner_m):
        for img_src, ch, bins, rng in ((hsv, 0, 18, [0, 180]), (hsv, 1, 8, [0, 256]), (hsv, 2, 8, [0, 256]), (lab, 1, 12, [0, 256]), (lab, 2, 12, [0, 256])):
            hv = cv2.calcHist([img_src], [ch], mask, [bins], rng).flatten()
            col_feats.append(np.sqrt(np.maximum(hv / (np.sum(hv) + 1e-6), 0.0)))

    red_m = cv2.bitwise_or(cv2.inRange(hsv, (0, 45, 35), (15, 255, 255)), cv2.inRange(hsv, (162, 45, 35), (180, 255, 255)))
    orange_m = cv2.bitwise_or(cv2.inRange(hsv, (0, 35, 35), (24, 255, 255)), cv2.inRange(hsv, (162, 45, 35), (180, 255, 255)))
    blue_m = cv2.inRange(hsv, (95, 50, 40), (138, 255, 255))
    white_m = cv2.inRange(hsv, (0, 0, 130), (180, 75, 255))
    in_lab, in_hsv, in_or = lab[inner_s].astype(np.float32), hsv[inner_s].astype(np.float32), orange_m[inner_s]
    tot_px, in_px = float(48 * 48), float(24 * 24)
    top_r, bot_r = np.sum(red_m[:24, :] > 0) / (tot_px / 2.0), np.sum(red_m[24:, :] > 0) / (tot_px / 2.0)
    l_or, r_or = float(np.mean(in_or[:, :12] > 0)), float(np.mean(in_or[:, 12:] > 0))
    chrom = np.array([
        np.sum(red_m > 0) / tot_px, np.sum(blue_m > 0) / tot_px, np.sum(white_m > 0) / tot_px,
        np.sum(red_m[inner_s] > 0) / in_px, np.sum(in_or > 0) / in_px,
        np.sum(blue_m[inner_s] > 0) / in_px, np.sum(white_m[inner_s] > 0) / in_px,
        top_r, bot_r, top_r - bot_r, l_or, r_or, r_or - l_or,
        (np.mean(in_lab[:, 12:, 1]) - np.mean(in_lab[:, :12, 1])) / 128.0,
        (np.mean(in_lab[:, 12:, 2]) - np.mean(in_lab[:, :12, 2])) / 128.0,
        (np.mean(in_hsv[:, 12:, 1]) - np.mean(in_hsv[:, :12, 1])) / 255.0,
        np.max(in_lab[:, 12:, 1]) / 255.0, np.percentile(in_lab[:, 12:, 1], 85) / 255.0,
    ], dtype=np.float32)
    hu_g = -np.sign(cv2.HuMoments(cv2.moments(gray48)).flatten()) * np.log10(np.abs(cv2.HuMoments(cv2.moments(gray48)).flatten()) + 1e-12)
    hu_r = -np.sign(cv2.HuMoments(cv2.moments(red_m)).flatten()) * np.log10(np.abs(cv2.HuMoments(cv2.moments(red_m)).flatten()) + 1e-12)

    inner_norm = cv2.normalize(gray48[inner_s], None, 0, 255, cv2.NORM_MINMAX)
    _, bin_inv = cv2.threshold(inner_norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_f = bin_inv.astype(np.float32)
    ld, rd = bin_f[2:22, 1:13], bin_f[2:22, 12:23]
    q_tl, q_tr = float(np.mean(ld[:7, :6])), float(np.mean(ld[:7, 6:]))
    q_ml, q_mr = float(np.mean(ld[7:13, :6])), float(np.mean(ld[7:13, 6:]))
    q_bl, q_br = float(np.mean(ld[13:, :6])), float(np.mean(ld[13:, 6:]))
    rch = float(np.mean(rd[6:14, 3:8]))
    ror = float(np.sum(rd) - np.sum(rd[6:14, 3:8])) / float(max(rd.size - 40, 1))
    _, hierarchy = cv2.findContours(bin_inv.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    no = sum(1 for hn in (hierarchy[0] if hierarchy is not None else ()) if hn[3] == -1)
    nh = sum(1 for hn in (hierarchy[0] if hierarchy is not None else ()) if hn[3] != -1)

    c_digit = np.concatenate([
        cv2.resize(inner_norm, (8, 8), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0,
        cv2.resize(bin_f, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        np.mean(ld, axis=1), np.mean(ld, axis=0), np.mean(rd, axis=1), np.mean(rd, axis=0),
        np.array([
            q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
            q_bl - q_br, q_bl - q_tl, q_mr - q_ml, rch, ror, ror - rch,
            min(no, 6) / 6.0, min(nh, 4) / 4.0,
            float(np.mean(np.abs(np.diff(bin_f[8:16, :], axis=1)))),
            float(np.mean(bin_f[:12, :]) - np.mean(bin_f[12:, :])),
        ], dtype=np.float32),
    ]).astype(np.float32)

    return {
        "C_hog48": hog_features(gray48, cell_px=8),
        "C_hog24": hog_features(gray48[inner_s], cell_px=4),
        "C_col": np.concatenate(col_feats).astype(np.float32),
        "C_sem": np.concatenate([chrom, hu_g.astype(np.float32), hu_r.astype(np.float32)]).astype(np.float32),
        "C_hogL": hog_features(inner_norm[:, :16], cell_px=4),
        "C_digit": c_digit,
    }


def extract_p4_retinex_zloc(msr_u8: np.ndarray, zloc_u8: np.ndarray) -> np.ndarray:
    """Multi-Scale Retinex + Local-Z HOG pyramid & 10x10 central polarity grid (2,224 dims)."""
    msr48 = cv2.resize(msr_u8, (48, 48), interpolation=cv2.INTER_AREA)
    z48 = cv2.resize(zloc_u8, (48, 48), interpolation=cv2.INTER_AREA)
    z_in32 = cv2.resize(zloc_u8[12:52, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    z_grid = (cv2.resize(zloc_u8[10:54, 10:54], (10, 10), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()
    return np.concatenate([
        hog_features(msr48, cell_px=8),
        hog_features(z48, cell_px=8),
        hog_features(z_in32, cell_px=8),
        z_grid,
    ]).astype(np.float32)


def extract_p4_antiglare_chroma(bgr64: np.ndarray, zloc_u8: np.ndarray) -> np.ndarray:
    """Corner-subtracted, MAD-normalized opponent color cues & opponent (B-R) HOG (460 dims)."""
    f = bgr64.astype(np.float32)
    b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    denom = b + g + r + 24.0
    opp_rb = (b - r) / denom
    opp_rg = (r - g) / denom
    opp_yb = (2.0 * b - r - g) / denom

    feats: List[np.ndarray] = []
    for ch in (opp_rb, opp_rg, opp_yb):
        rel = ch - float(np.median(ch[_CORNERS_P4]))
        mad = float(np.percentile(np.abs(rel - np.median(rel)), 90)) + 0.015
        norm = np.clip(rel / mad, -3.5, 3.5)
        feats.append(cv2.resize(norm, (6, 6), interpolation=cv2.INTER_AREA).ravel())
        feats.append(np.array([
            float(np.mean(norm[_R64 < 0.28])),
            float(np.mean(norm[(_R64 >= 0.28) & (_R64 < 0.56)])),
            float(np.mean(norm[(_R64 >= 0.56) & (_R64 < 0.90)])),
            float(np.mean(norm[(_R64 < 0.55) & (_X64 < 31.5)])),
            float(np.mean(norm[(_R64 < 0.55) & (_X64 >= 31.5)])),
            float(np.mean(norm[(_R64 < 0.55) & (_Y64 < 31.5)])),
            float(np.mean(norm[(_R64 < 0.55) & (_Y64 >= 31.5)])),
            float(np.mean(norm[16:48, 26:38])) - float(np.mean(norm[16:48, 12:24])),
        ], dtype=np.float32))

    rb_rel = opp_rb - float(np.median(opp_rb[_CORNERS_P4]))
    rb_mad = float(np.percentile(np.abs(rb_rel - np.median(rb_rel)), 90)) + 0.015
    rb_u8 = np.clip((rb_rel / rb_mad + 3.0) * (255.0 / 6.0), 0, 255).astype(np.uint8)
    zf = zloc_u8.astype(np.float32) / 255.0
    pol = np.array([
        float(np.mean(zf[_R64 < 0.25])) - float(np.mean(zf[(_R64 >= 0.25) & (_R64 < 0.58)])),
        float(np.mean(zf[14:50, 27:37])) - float(np.mean(zf[14:50, 14:26])),
        float(np.mean(zf[14:50, 27:37])) - float(np.mean(zf[14:50, 38:50])),
        float(np.mean(zf[24:46, 12:30])) - float(np.mean(zf[24:46, 34:52])),
    ], dtype=np.float32)
    feats.append(hog_features(cv2.resize(rb_u8, (32, 32), interpolation=cv2.INTER_AREA), cell_px=8))
    feats.append(pol)
    return np.concatenate(feats).astype(np.float32)


def extract_p4_gabor_bank(zloc_u8: np.ndarray) -> np.ndarray:
    """12-filter multi-scale orientation Gabor stroke response over 4x4 grid (220 dims)."""
    zf = zloc_u8.astype(np.float32) / 255.0
    out: List[np.ndarray] = []
    orient_e = np.zeros(4, dtype=np.float32)
    for idx, kern in enumerate(_GABOR_BANK_P4):
        resp = np.abs(cv2.filter2D(zf, cv2.CV_32F, kern))
        core = resp[12:52, 12:52]
        out.append(cv2.resize(resp, (4, 4), interpolation=cv2.INTER_AREA).ravel())
        out.append(np.array([float(np.mean(core)), float(np.std(core))], dtype=np.float32))
        orient_e[idx % 4] += float(np.mean(core))
    orient_e = orient_e / max(float(np.sum(orient_e)), 1e-6)
    out.append(orient_e)
    return np.concatenate(out).astype(np.float32)


def extract_p4_polar_and_dt(zloc_u8: np.ndarray) -> np.ndarray:
    """Polar angular FFT harmonics & Euclidean Edge Distance Transform (256 dims)."""
    polar = cv2.remap(zloc_u8.astype(np.float32) / 255.0, _POLAR_X_P4, _POLAR_Y_P4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    outer_w, inner_w = polar[5:, :].mean(axis=0), polar[1:5, :].mean(axis=0)
    fft_out = np.abs(np.fft.rfft(outer_w - np.mean(outer_w)))[1:9]
    fft_in = np.abs(np.fft.rfft(inner_w - np.mean(inner_w)))[1:9]
    edges = cv2.Canny(zloc_u8, 60, 150)
    dt_norm = np.clip(cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3) / 12.0, 0.0, 1.0)
    return np.concatenate([
        fft_out,
        fft_in,
        cv2.resize(polar, (12, 4), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(dt_norm, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(edges.astype(np.float32) / 255.0, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(dt_norm[12:52, 12:52], (8, 8), interpolation=cv2.INTER_AREA).ravel(),
    ]).astype(np.float32)


def extract_p4_ulbp(zloc_u8: np.ndarray) -> np.ndarray:
    """Illumination-invariant Uniform LBP at R=1 & inner R=2 over 4x4 grids (320 dims)."""
    lbp1 = local_binary_pattern(cv2.resize(zloc_u8, (48, 48), interpolation=cv2.INTER_AREA), P=8, R=1, method="uniform").astype(np.int32)
    lbp2 = local_binary_pattern(cv2.resize(zloc_u8[10:54, 10:54], (40, 40), interpolation=cv2.INTER_AREA), P=8, R=2, method="uniform").astype(np.int32)
    feats: List[np.ndarray] = []
    for lbp, sz in ((lbp1, 48), (lbp2, 40)):
        step = sz // 4
        for r in range(4):
            for c in range(4):
                patch = lbp[r * step:(r + 1) * step, c * step:(c + 1) * step].ravel()
                h = np.bincount(np.clip(patch, 0, 9), minlength=10).astype(np.float32)
                feats.append(h / max(float(h.sum()), 1.0))
    return np.concatenate(feats).astype(np.float32)


def extract_p4_ring_aligned_hog(bgr64: np.ndarray, zloc_u8: np.ndarray) -> np.ndarray:
    """Chromatic-ring + gradient centroid alignment tight crop HOG & grid (964 dims)."""
    f = bgr64.astype(np.float32)
    chroma = np.abs(f[:, :, 2] - f[:, :, 1]) + np.abs(f[:, :, 0] - f[:, :, 2])
    gx = cv2.Sobel(zloc_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(zloc_u8, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    sal = (chroma / max(float(np.max(chroma)), 1.0)) * 0.6 + (grad / max(float(np.max(grad)), 1.0)) * 0.4
    w_map = np.where((_R64 >= 0.35) & (_R64 <= 0.92), sal, 0.0)
    tot = float(np.sum(w_map))
    if tot > 1e-4:
        dx = float(np.clip(float(np.sum(_X64 * w_map)) / tot - 31.5, -7.0, 7.0))
        dy = float(np.clip(float(np.sum(_Y64 * w_map)) / tot - 31.5, -7.0, 7.0))
    else:
        dx, dy = 0.0, 0.0
    z_shift = cv2.warpAffine(zloc_u8, np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]), (64, 64), borderMode=cv2.BORDER_REPLICATE)
    z_tight = cv2.resize(z_shift[6:58, 6:58], (48, 48), interpolation=cv2.INTER_AREA)
    g_t = (cv2.resize(z_shift[10:54, 10:54], (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0).ravel()
    return np.concatenate([hog_features(z_tight, cell_px=8), g_t]).astype(np.float32)


def extract_view_p4_all(vp4: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Extract all 6 View P4 Peregrine Retinex/Chroma/Gabor/Polar-DT/ULBP/Ring feature groups."""
    bgr64, msr_u8, zloc_u8 = vp4["bgr64"], vp4["msr_u8"], vp4["zloc_u8"]
    return {
        "F1_ret_z": extract_p4_retinex_zloc(msr_u8, zloc_u8),
        "F2_chroma": extract_p4_antiglare_chroma(bgr64, zloc_u8),
        "F3_gabor": extract_p4_gabor_bank(zloc_u8),
        "F4_pol_dt": extract_p4_polar_and_dt(zloc_u8),
        "F5_ulbp": extract_p4_ulbp(zloc_u8),
        "F7_ring": extract_p4_ring_aligned_hog(bgr64, zloc_u8),
    }


def extract_all_features(img_bgr: np.ndarray, spread_thresh: float, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Run all four orthogonal preprocessing views and extract clean float32 feature groups."""
    img_san = clean_sensor_artifacts(img_bgr, cfg)
    raw_q = compute_raw_quality(img_san)
    sigma_noise = compute_noise_sigma(cv2.cvtColor(img_san, cv2.COLOR_BGR2GRAY))

    vb = prepare_view_b(strict_clean_occlusions(img_san, cfg), float(raw_q[2]), spread_thresh, sigma_noise, cfg)
    va = prepare_view_a(img_san, float(raw_q[0]), float(raw_q[2]), float(np.exp(float(raw_q[3]))), sigma_noise, cfg)
    vc = prepare_view_c(img_san, cfg)
    vp4 = prepare_view_p4(img_san)

    out: Dict[str, np.ndarray] = {}
    out.update(extract_view_b_all(vb, raw_q))
    out.update(extract_view_a_all(va))
    out.update(extract_view_c_all(vc))
    out.update(extract_view_p4_all(vp4))
    if CUSTOM_FEATURE_HOOKS:
        views = {"vb": vb, "va": va, "vc": vc, "vp4": vp4}
        for name, hook_fn in CUSTOM_FEATURE_HOOKS.items():
            out[name] = np.asarray(hook_fn(img_san, views), dtype=np.float32).ravel()
    for k in list(out.keys()):
        out[k] = np.nan_to_num(out[k].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def transform_weighted_branches(
    branches: Dict[str, np.ndarray],
    scalers: dict,
    weights: Dict[str, float],
    hellinger_keys: Iterable[str] = (),
) -> np.ndarray:
    """Apply optional Hellinger mapping, standardization, and branch weighting."""
    h_set = set(hellinger_keys)
    parts = []
    for k, w in weights.items():
        arr = branches[k].reshape(1, -1) if branches[k].ndim == 1 else branches[k]
        if k in h_set:
            arr = hellinger_power_map(arr)
        parts.append(scalers[k].transform(arr) * w)
    return np.hstack(parts).astype(np.float32)


def transform_group_scaled(
    branches: Dict[str, np.ndarray],
    scaler,
    keys: Iterable[str],
    boosts: Optional[Iterable[float]] = None,
    soft_clip: float = 0.0,
) -> np.ndarray:
    """Standardize groups, apply smooth tanh outlier clipping, and equalize by boost / sqrt(D)."""
    parts, weights = [], []
    boost_list = list(boosts) if boosts is not None else None
    for idx, k in enumerate(keys):
        arr = branches[k].reshape(1, -1) if branches[k].ndim == 1 else branches[k]
        parts.append(arr)
        b = 1.0 if boost_list is None else float(boost_list[idx])
        weights.extend([b / np.sqrt(arr.shape[1])] * arr.shape[1])
    mat = scaler.transform(np.hstack(parts)).astype(np.float32)
    if soft_clip > 0.0:
        mat = (soft_clip * np.tanh(mat / soft_clip)).astype(np.float32)
    return (mat * np.array(weights, dtype=np.float32)).astype(np.float32)


def transform_hema_subspaces(
    branches: Dict[str, np.ndarray],
    cfg: PipelineConfig,
    vc_scaler,
    pca_full,
    pca_inner,
    lda_sup,
    centroids: np.ndarray,
    inner_tail_dim: int,
) -> tuple:
    """Project View C features onto PCA, supervised LDA, and cosine prototype margins."""
    mat = np.hstack([branches[k].reshape(1, -1) if branches[k].ndim == 1 else branches[k] for k in cfg.vc_keys])
    x_sc = vc_scaler.transform(hellinger_power_map(mat.astype(np.float64)))
    x_in = x_sc[:, -inner_tail_dim:]
    cos_full = compute_prototype_cosine(x_sc, centroids)
    cos_in = compute_prototype_cosine(x_in, centroids[:, -inner_tail_dim:])
    proto = np.hstack([
        cos_full * 3.0,
        cos_in * 4.0,
        (cos_in[:, 0] - cos_in[:, 1]).reshape(-1, 1) * 5.0,
        (cos_in[:, 1] - cos_in[:, 2]).reshape(-1, 1) * 5.0,
    ])
    x_lda = lda_sup.decision_function(x_sc) * 0.5
    return (
        np.hstack([pca_full.transform(x_sc), x_lda, proto]).astype(np.float32),
        np.hstack([pca_inner.transform(x_in), x_lda, proto]).astype(np.float32),
    )

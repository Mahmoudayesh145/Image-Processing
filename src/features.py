"""
Unified Multi-View Classical Feature Extraction (OpenCV 5.0 + skimage safe)
===========================================================================
Combines complementary multi-view representations:
  1. View B (Surgical 64x64 + Local High-Pass Core + Radial Occlusion Cues):
     - B_A (1764), B_A2 (324), B_C (108), B_D (13), B_E (5 raw_quality)
     - B_G (31), B_H (648), B_Mce (153), B_Mdt (144, occlusion-safe interior Otsu)
     - B_hp32 (324), B_rad60 (60), B_hpL16 (756), B_hp_geom (145)
     - B_F2 (4974), B_F12 (4284)
  2. View A (Upgraded Ayesh Dark-Lift + Noise-Gated 96->48/32):
     - A_hog48 (900), A_hog32 (324), A_colhist (128), A_colratio (12),
       A_shape (26), A_edge (10)
     - A_dig32 (1764), A_digL16 (756), A_dig_geom (133)
  3. View C (Hema Inner-24x24 NORM_MINMAX + Hellinger/PCA/LDA/Proto):
     - C_hog48 (900), C_hog24 (900), C_col (116), C_sem (32), C_hogL (540), C_digit (207)
"""

from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from skimage.feature import hog

from src.config import PipelineConfig
from src.preprocess import (
    clean_sensor_and_scanlines,
    preprocess_view_a,
    preprocess_view_b,
    preprocess_view_c,
    strict_clean_occlusions,
)
from src.quality import compute_noise_sigma, compute_raw_quality


_Y64, _X64 = np.ogrid[:64, :64]
_R64 = np.sqrt((_X64 - 31.5) ** 2 + (_Y64 - 31.5) ** 2) / 32.0
_M_INNER64 = _R64 < 0.55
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
_TOP_H = np.zeros((64, 64), dtype=bool)
_TOP_H[:32, :] = True
_BOT_H = ~_TOP_H
_LEFT_H = np.zeros((64, 64), dtype=bool)
_LEFT_H[:, :32] = True
_RIGHT_H = ~_LEFT_H


def _hog_vec(img: np.ndarray, cell_px: int = 8) -> np.ndarray:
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
    """Signed square-root Hellinger transform dampening contrast/glare spikes."""
    return np.sign(mat) * np.sqrt(np.abs(mat) + 1e-8)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    return mat / norms


def compute_prototype_cosine(mat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    x_norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True).T + 1e-8
    return (mat @ centroids.T) / (x_norms * c_norms)


def _safe_otsu_binary_inv(crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interior-masked Otsu threshold ignoring dark border barrier pixels."""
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


def _extract_digit_geom(bin_img: np.ndarray) -> np.ndarray:
    """Horizontal/vertical projections + 4x4 left-digit zoning & stroke gap ratios (133 dims)."""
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
        np.array(zoning_l + [bot_left, mid_left_gap, top_left, top_right, total_ink_l], dtype=np.float32),
    ]).astype(np.float32)


def _extract_view_b_features(vb: Dict[str, np.ndarray], raw_q: np.ndarray, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    res64 = vb["res64"]
    lab64 = vb["lab64"]
    hsv64 = vb["hsv64"]
    lum_u8 = vb["lum_u8"]
    lum_clahe = vb["lum_clahe"]
    crop_32 = vb["norm_in32"]
    loc_32 = vb["loc_norm_32"]

    b_a = _hog_vec(lum_u8, cell_px=8)   # 1764
    b_a2 = _hog_vec(crop_32, cell_px=8)  # 324
    b_hp32 = _hog_vec(loc_32, cell_px=8)  # 324

    a_grid = cv2.resize(lab64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b_grid = cv2.resize(lab64[:, :, 2], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    s_grid = cv2.resize(hsv64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b_c = np.concatenate([a_grid.ravel(), b_grid.ravel(), s_grid.ravel()]).astype(np.float32)  # 108

    Lf = lab64[:, :, 0].astype(np.float32)
    af = lab64[:, :, 1].astype(np.float32)
    bf_lab = lab64[:, :, 2].astype(np.float32)
    sf = hsv64[:, :, 1].astype(np.float32)

    def _zstats(mask: np.ndarray) -> List[float]:
        return [
            float(np.mean(Lf[mask])) / 255.0,
            float(np.mean(af[mask])) / 255.0,
            float(np.mean(bf_lab[mask])) / 255.0,
            float(np.mean(sf[mask])) / 255.0,
        ]

    b_d = np.array(
        _zstats(_M_INNER64) + _zstats(_M_RING64) + _zstats(_M_CORNERS64) +
        [float(np.mean(Lf[_M_CORNERS64]) / max(float(np.mean(Lf[_M_INNER64])), 1.0))],
        dtype=np.float32,
    )  # 13

    # Radial/quadrant/flat-box occlusion cues (60 dims)
    bf_c, gf_c, rf_c = res64[:, :, 0].astype(np.int16), res64[:, :, 1].astype(np.int16), res64[:, :, 2].astype(np.int16)
    hc64, sc64 = hsv64[:, :, 0], hsv64[:, :, 1]
    red_r = ((hc64 <= 12) | (hc64 >= 165)) & (sc64 >= 28) & (rf_c > bf_c + 6)
    blue_r = (hc64 >= 98) & (hc64 <= 138) & (sc64 >= 25) & (bf_c > rf_c + 6)
    white_r = (sc64 < 48) & (lum_u8 >= 135)

    rad_feats: List[float] = []
    for mask in (_M_CORE, _M_MIDRING, _M_OUTRING):
        rad_feats.extend([
            float(np.mean(Lf[mask])) / 255.0,
            float(np.mean(af[mask])) / 255.0,
            float(np.mean(bf_lab[mask])) / 255.0,
            float(np.mean(sf[mask])) / 255.0,
            float(np.mean(red_r[mask])),
            float(np.mean(blue_r[mask])),
            float(np.mean(white_r[mask])),
        ])
    for qm in (_Q_TL, _Q_TR, _Q_BL, _Q_BR):
        rad_feats.extend([
            float(np.mean(af[qm])) / 255.0,
            float(np.mean(bf_lab[qm])) / 255.0,
            float(np.mean(sf[qm])) / 255.0,
            float(np.mean(red_r[qm])),
            float(np.mean(blue_r[qm])),
        ])
    k3 = np.ones((3, 3), np.uint8)
    loc_range = cv2.dilate(lum_u8, k3) - cv2.erode(lum_u8, k3)
    flat_m = loc_range < 8
    gx = cv2.Sobel(lum_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lum_u8, cv2.CV_32F, 0, 1, ksize=3)
    gmag = (np.abs(gx) + np.abs(gy)) / 255.0
    for zm in (_M_CORE, _M_MIDRING, _TOP_H, _BOT_H, _LEFT_H, _RIGHT_H):
        rad_feats.extend([
            float(np.mean(flat_m[zm])),
            float(np.mean(gmag[zm])),
            float(np.std(lum_u8[zm])) / 128.0,
        ])
    rad_feats.append(float(np.mean(gmag[_M_CORE])) / max(float(np.mean(gmag[_M_MIDRING])), 0.05))
    b_rad60 = np.array(rad_feats, dtype=np.float32)  # 60

    # Semantic cues G (31)
    bf, gf, rf = res64[:, :, 0].astype(np.float32), res64[:, :, 1].astype(np.float32), res64[:, :, 2].astype(np.float32)
    rgb_sum = bf + gf + rf + 15.0
    r_exc = (rf - np.maximum(gf, bf)) / rgb_sum
    b_exc = (bf - np.maximum(gf, rf)) / rgb_sum
    rb_diff = (rf - bf) / rgb_sum
    lab_a_c = (af - 128.0) / 128.0
    lab_b_c = (bf_lab - 128.0) / 128.0
    v_f = hsv64[:, :, 2].astype(np.float32) / 255.0
    s_n = sf / 255.0

    m_in58 = _R64 < 0.58
    m_in_left = m_in58 & (_X64 < 31.5)
    m_in_right = m_in58 & (_X64 >= 31.5)
    m_in_top = m_in58 & (_Y64 < 31.5)
    m_in_bot = m_in58 & (_Y64 >= 31.5)
    m_bot_bar = np.zeros((64, 64), dtype=bool)
    m_bot_bar[46:58, 14:50] = True
    m_top_apex = np.zeros((64, 64), dtype=bool)
    m_top_apex[6:18, 24:40] = True
    m_mid_sides = np.zeros((64, 64), dtype=bool)
    m_mid_sides[24:40, 4:14] = True
    m_mid_sides[24:40, 50:60] = True

    blue_m = (b_exc > 0.03) & (s_n > 0.12) & (v_f > 0.08)
    red_m = (r_exc > 0.03) & (s_n > 0.12) & (v_f > 0.08)
    in_med = float(np.median(lum_u8[m_in58].astype(np.float32)))
    dark_in = (lum_u8.astype(np.float32) < (in_med * 0.72)) & m_in58

    num_l, _, stats, _ = cv2.connectedComponentsWithStats(blue_m.astype(np.uint8), connectivity=8)
    largest_blue = float(stats[1:, cv2.CC_STAT_AREA].max() / 4096.0) if num_l > 1 else 0.0

    sign_m = cv2.morphologyEx(((red_m | blue_m).astype(np.uint8)) * 255, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(sign_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        area = float(cv2.contourArea(cnt))
        perim = float(cv2.arcLength(cnt, True))
        circ = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-3 else 0.0
        n_verts = float(len(cv2.approxPolyDP(cnt, 0.04 * perim, True))) / 10.0 if perim > 1e-3 else 0.0
        hull_a = float(cv2.contourArea(cv2.convexHull(cnt)))
        solid = (area / hull_a) if hull_a > 1e-3 else 0.0
        tb_ratio = float(np.mean(sign_m[34:54, :] > 0)) - float(np.mean(sign_m[12:32, :] > 0))
    else:
        circ, n_verts, solid, tb_ratio = 0.0, 0.0, 0.0, 0.0

    b_g = np.array([
        largest_blue, float(np.mean(blue_m)), float(np.mean(b_exc[m_in58])), float(np.mean(rb_diff[m_in58])),
        float(np.mean(b_exc[_M_RING64])), float(np.mean(rb_diff[_M_RING64])),
        float(np.mean(red_m[m_in58])),
        float(np.mean(red_m[m_in_left])), float(np.mean(red_m[m_in_right])),
        float(np.mean(red_m[m_in_left]) - np.mean(red_m[m_in_right])),
        float(np.mean(r_exc[m_in_left])), float(np.mean(r_exc[m_in_right])),
        float(np.mean(r_exc[m_in_left]) - np.mean(r_exc[m_in_right])),
        float(np.mean(lab_a_c[m_in_left]) - np.mean(lab_a_c[m_in_right])),
        float(np.mean(lab_b_c[m_in_left]) - np.mean(lab_b_c[m_in_right])),
        float(np.mean(dark_in[m_in_left]) - np.mean(dark_in[m_in_right])),
        float(np.mean(lum_u8[m_in_left]) - np.mean(lum_u8[m_in_right])) / 255.0,
        float(np.mean(lum_u8[m_in_top]) - np.mean(lum_u8[m_in_bot])) / 255.0,
        float(np.mean(r_exc[m_bot_bar])), float(np.mean(r_exc[m_top_apex])), float(np.mean(r_exc[m_mid_sides])),
        float(np.mean(red_m[m_bot_bar])), float(np.mean(red_m[m_top_apex])), float(np.mean(red_m[m_mid_sides])),
        float(np.mean(r_exc[_M_RING64]) - np.mean(r_exc[m_mid_sides])),
        float(np.mean(lum_u8[_M_CORNERS64]) / 255.0),
        float(np.mean(lum_u8[m_bot_bar]) / 255.0),
        circ, n_verts, solid, tb_ratio,
    ], dtype=np.float32)  # 31

    a_32 = cv2.resize(lab64[:, :, 1], (32, 32), interpolation=cv2.INTER_AREA)
    b_32 = cv2.resize(lab64[:, :, 2], (32, 32), interpolation=cv2.INTER_AREA)
    b_h = np.concatenate([_hog_vec(a_32, cell_px=8), _hog_vec(b_32, cell_px=8)]).astype(np.float32)  # 648

    # Concentric color/edge/Hu M_ce (153)
    inner_m = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(inner_m, (32, 32), int(64 * 0.29), 255, -1)
    outer_m = cv2.bitwise_not(inner_m)
    hist_feats = []
    for mask in (outer_m, inner_m):
        for img_src, ch, bins, rng in (
            (hsv64, 0, 16, [0, 180]),
            (hsv64, 1, 8, [0, 256]),
            (hsv64, 2, 8, [0, 256]),
            (lab64, 1, 12, [0, 256]),
            (lab64, 2, 12, [0, 256]),
        ):
            hv = cv2.calcHist([img_src], [ch], mask, [bins], rng).flatten()
            l1 = hv / (np.sum(hv) + 1e-6)
            hist_feats.append(np.sqrt(np.maximum(l1, 0.0)))

    edge_feats = []
    blurred = cv2.GaussianBlur(lum_u8, (3, 3), 0.7)
    for lo, hi in ((40, 110), (70, 165), (100, 220)):
        edges = cv2.Canny(blurred, lo, hi).astype(np.float32) / 255.0
        for r in range(3):
            r0, r1 = (r * 64) // 3, ((r + 1) * 64) // 3
            for c in range(3):
                c0, c1 = (c * 64) // 3, ((c + 1) * 64) // 3
                edge_feats.append(float(np.mean(edges[r0:r1, c0:c1])))

    gray64 = cv2.cvtColor(res64, cv2.COLOR_BGR2GRAY)
    hu_g = cv2.HuMoments(cv2.moments(gray64)).flatten()
    hu_g = -np.sign(hu_g) * np.log10(np.abs(hu_g) + 1e-12)
    red_m_u8 = cv2.bitwise_or(
        cv2.inRange(hsv64, (0, 45, 35), (15, 255, 255)),
        cv2.inRange(hsv64, (162, 45, 35), (180, 255, 255)),
    )
    hu_r = cv2.HuMoments(cv2.moments(red_m_u8)).flatten()
    hu_r = -np.sign(hu_r) * np.log10(np.abs(hu_r) + 1e-12)
    b_mce = np.concatenate([
        np.concatenate(hist_feats),
        np.array(edge_feats, dtype=np.float32),
        hu_g.astype(np.float32),
        hu_r.astype(np.float32),
    ]).astype(np.float32)  # 153

    # Occlusion-safe Digit topology & zoning M_dt (144)
    inner_u8 = lum_u8[16:48, 16:48]
    bin_inv, inner_norm = _safe_otsu_binary_inv(inner_u8)
    bin_f = bin_inv.astype(np.float32)
    zoned_g = cv2.resize(inner_norm, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0
    zoned_b = cv2.resize(bin_f, (8, 8), interpolation=cv2.INTER_AREA).flatten()
    left_d = bin_f[3:29, 2:17]
    right_d = bin_f[3:29, 16:30]

    q_tl = float(np.mean(left_d[:9, :7]))
    q_tr = float(np.mean(left_d[:9, 7:]))
    q_ml = float(np.mean(left_d[9:17, :7]))
    q_mr = float(np.mean(left_d[9:17, 7:]))
    q_bl = float(np.mean(left_d[17:, :7]))
    q_br = float(np.mean(left_d[17:, 7:]))
    r_center_hole = float(np.mean(right_d[8:18, 4:10]))
    r_outer_ring = float(np.sum(right_d) - np.sum(right_d[8:18, 4:10])) / float(max(right_d.size - 60, 1))
    zero_loop_score = r_outer_ring - r_center_hole

    _, hierarchy = cv2.findContours(bin_inv, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    n_outer, n_holes = 0, 0
    if hierarchy is not None:
        for hn in hierarchy[0]:
            if hn[3] == -1:
                n_outer += 1
            else:
                n_holes += 1

    horiz_trans = float(np.mean(np.abs(np.diff(bin_f[10:22, :], axis=1))))
    struct_cues = np.array([
        q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
        q_bl - q_br, q_bl - q_tl, q_mr - q_ml,
        r_center_hole, r_outer_ring, zero_loop_score,
        min(n_outer, 6) / 6.0, min(n_holes, 4) / 4.0,
        horiz_trans,
        float(np.mean(bin_f[:16, :]) - np.mean(bin_f[16:, :])),
    ], dtype=np.float32)
    b_mdt = np.concatenate([zoned_g.astype(np.float32), zoned_b.astype(np.float32), struct_cues]).astype(np.float32)  # 144

    # High-pass glare-immune left digit HOG + binary shifted/COM geometry (Ayesh G20+G21)
    loc_left_18 = cv2.resize(loc_32[:, :18], (16, 32), interpolation=cv2.INTER_AREA)
    b_hpl16 = _hog_vec(loc_left_18, cell_px=4)  # 756
    _, bin_loc = cv2.threshold(loc_32, 102, 255, cv2.THRESH_BINARY_INV)
    g21_base = _extract_digit_geom(bin_loc)  # 133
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
    b_hp_geom = np.hstack([g21_base, extra_12]).astype(np.float32)  # 145

    # Specialist F2 on View B (4974)
    hog_left = _hog_vec(crop_32[:, :16], cell_px=4)
    hog_core = _hog_vec(crop_32, cell_px=4)
    b_c32, _ = _safe_otsu_binary_inv(crop_32)
    feat_f = _extract_digit_geom(b_c32)
    feat_f_full = np.concatenate([hog_left, hog_core, feat_f[:112]]).astype(np.float32)

    d_tight = cv2.resize(lum_u8[14:50, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    d_adap = cv2.adaptiveThreshold(d_tight, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    d_tight_c = cv2.resize(lum_clahe[14:50, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    d_adap_c = cv2.adaptiveThreshold(d_tight_c, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    hog_dt_raw = _hog_vec(d_tight[:, :18], cell_px=4)
    hog_dt_adap = _hog_vec(d_adap[:, :18], cell_px=4)
    hog_dt_full = _hog_vec(d_tight, cell_px=6)
    lowres_d1 = cv2.resize(d_adap[:, :18], (8, 12), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    lowres_d2 = cv2.resize(d_adap_c[:, :18], (8, 12), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0
    ink_d = (d_adap > 0).astype(np.float32)[:, :18]
    h_p = np.sum(ink_d, axis=1) / 18.0
    v_p = np.sum(ink_d, axis=0) / 32.0
    q_feats = np.array([
        float(np.mean(ink_d[rr * 8:(rr + 1) * 8, cc * 6:(cc + 1) * 6]))
        for rr in range(4) for cc in range(3)
    ], dtype=np.float32)
    b_f2 = np.concatenate([
        feat_f_full, hog_dt_raw, hog_dt_adap, hog_dt_full, lowres_d1, lowres_d2, h_p, v_p, q_feats,
    ]).astype(np.float32)

    # Specialist F12 on View B (4284)
    inner_bgr = cv2.resize(res64[12:52, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    inner_lab = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2LAB)
    a_in_32 = inner_lab[:, :, 1]
    l_norm_32 = cv2.resize(lum_u8[12:52, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    hog_a_fine = _hog_vec(a_in_32, cell_px=4)
    hog_l_norm = _hog_vec(l_norm_32, cell_px=4)
    ibf, igf, irf = [inner_bgr[:, :, c].astype(np.float32) for c in range(3)]
    ir_sum = ibf + igf + irf + 15.0
    r_exc_in = (irf - np.maximum(igf, ibf)) / ir_sum
    a_norm_in = (a_in_32.astype(np.float32) - 128.0) / 128.0
    l_n_in = l_norm_32.astype(np.float32) / 255.0
    b_f12 = np.concatenate([
        hog_a_fine, hog_l_norm,
        np.mean(a_norm_in, axis=0), np.mean(r_exc_in, axis=0), np.mean(l_n_in, axis=0),
        cv2.resize(r_exc_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(a_norm_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(l_n_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        b_g, b_c, b_a2, raw_q,
    ]).astype(np.float32)

    return {
        "B_A": b_a,
        "B_A2": b_a2,
        "B_hp32": b_hp32,
        "B_C": b_c,
        "B_D": b_d,
        "B_E": raw_q,
        "B_G": b_g,
        "B_H": b_h,
        "B_rad60": b_rad60,
        "B_Mce": b_mce,
        "B_Mdt": b_mdt,
        "B_hpL16": b_hpl16,
        "B_hp_geom": b_hp_geom,
        "B_F2": b_f2,
        "B_F12": b_f12,
    }


def _contour_feats(mask: np.ndarray) -> np.ndarray:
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
    moments = cv2.moments(mask, binaryImage=True)
    raw_hu = cv2.HuMoments(moments).flatten()
    log_hu = [-np.sign(hv) * np.log10(abs(hv) + 1e-10) for hv in raw_hu]
    return np.array([
        area / total_area,
        (4.0 * np.pi * area) / (perim * perim + 1e-6),
        area / (hull_area + 1e-6),
        area / (float(bw * bh) + 1e-6),
        float(bw) / (float(bh) + 1e-6),
        float(len(cv2.approxPolyDP(c, 0.02 * perim, True))),
    ] + log_hu, dtype=np.float32)


def _extract_view_a_features(va: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    bgr48 = va["bgr48"]
    gray48 = va["gray48"]
    hsv48 = va["hsv48"]
    inner_gray32 = va["inner_gray32"]
    inner_bgr32 = va["inner_bgr32"]

    a_hog48 = _hog_vec(gray48, cell_px=8)       # 900
    a_hog32 = _hog_vec(inner_gray32, cell_px=8)  # 324

    vg = hsv48[:, :, 2].astype(np.float32)
    p5g, p95g = np.percentile(vg, [5, 95])
    vg_n = np.clip((vg - p5g) * 255.0 / max(p95g - p5g, 1.0), 0, 255).astype(np.uint8)
    mg = (vg_n >= 30).astype(np.uint8) * 255
    hg = cv2.calcHist([hsv48], [0, 1], mg if np.any(mg > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    hg /= (np.sum(hg) + 1e-6)

    ihsv = cv2.cvtColor(inner_bgr32, cv2.COLOR_BGR2HSV)
    vi = ihsv[:, :, 2].astype(np.float32)
    p5i, p95i = np.percentile(vi, [5, 95])
    vi_n = np.clip((vi - p5i) * 255.0 / max(p95i - p5i, 1.0), 0, 255).astype(np.uint8)
    mi = (vi_n >= 30).astype(np.uint8) * 255
    hi = cv2.calcHist([ihsv], [0, 1], mi if np.any(mi > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    hi /= (np.sum(hi) + 1e-6)
    a_colhist = np.hstack([hg, hi])  # 128

    s_c = hsv48[:, :, 1]
    b_c = bgr48[:, :, 0].astype(np.int16)
    r_c = bgr48[:, :, 2].astype(np.int16)
    m_blue = (hsv48[:, :, 0] >= 98) & (hsv48[:, :, 0] <= 138) & (s_c >= 25) & (b_c > r_c + 8)
    m_red = (((hsv48[:, :, 0] <= 12) | (hsv48[:, :, 0] >= 165)) & (s_c >= 30) & (r_c > b_c + 8))
    m_white = (s_c < 45) & (vg_n >= 120)
    m_black = vg_n < 50
    c_mask = np.zeros((48, 48), dtype=bool)
    c_mask[12:36, 12:36] = True
    ratios = []
    for zone in (np.ones((48, 48), dtype=bool), c_mask, ~c_mask):
        zs = float(np.count_nonzero(zone))
        ratios.extend([
            float(np.count_nonzero(m_red & zone)) / zs,
            float(np.count_nonzero(m_blue & zone)) / zs,
            float(np.count_nonzero(m_white & zone)) / zs,
            float(np.count_nonzero(m_black & zone)) / zs,
        ])
    a_colratio = np.array(ratios, dtype=np.float32)  # 12

    mr1 = cv2.inRange(hsv48, (0, 50, 40), (10, 255, 255))
    mr2 = cv2.inRange(hsv48, (165, 50, 40), (179, 255, 255))
    mr_u = cv2.bitwise_or(mr1, mr2)
    mb_u = cv2.inRange(hsv48, (100, 50, 40), (135, 255, 255))
    a_shape = np.hstack([_contour_feats(cv2.bitwise_or(mr_u, mb_u)), _contour_feats(mr_u)])  # 26

    edges = cv2.Canny(gray48, 50, 150) > 0
    a_edge = np.array(
        [float(np.mean(edges[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16])) for r in range(3) for c in range(3)]
        + [float(np.mean(edges))],
        dtype=np.float32,
    )  # 10

    a_dig32 = _hog_vec(inner_gray32, cell_px=4)           # 1764
    a_digL16 = _hog_vec(inner_gray32[:, :16], cell_px=4)   # 756
    b_a32, _ = _safe_otsu_binary_inv(inner_gray32)
    a_dig_geom = _extract_digit_geom(b_a32)                # 133

    return {
        "A_hog48": a_hog48,
        "A_hog32": a_hog32,
        "A_colhist": a_colhist,
        "A_colratio": a_colratio,
        "A_shape": a_shape,
        "A_edge": a_edge,
        "A_dig32": a_dig32,
        "A_digL16": a_digL16,
        "A_dig_geom": a_dig_geom,
    }


def _extract_view_c_features(vc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    bgr48 = vc["bgr48"]
    gray48 = vc["gray48"]
    inner_s = (slice(12, 36), slice(12, 36))

    c_hog48 = _hog_vec(gray48, cell_px=8)            # 900
    c_hog24 = _hog_vec(gray48[inner_s], cell_px=4)   # 900

    hsv = cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr48, cv2.COLOR_BGR2LAB)

    inner_m = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(inner_m, (24, 24), int(48 * 0.29), 255, -1)
    outer_m = cv2.bitwise_not(inner_m)
    col_feats = []
    for mask in (outer_m, inner_m):
        for img_src, ch, bins, rng in (
            (hsv, 0, 18, [0, 180]),
            (hsv, 1, 8, [0, 256]),
            (hsv, 2, 8, [0, 256]),
            (lab, 1, 12, [0, 256]),
            (lab, 2, 12, [0, 256]),
        ):
            hv = cv2.calcHist([img_src], [ch], mask, [bins], rng).flatten()
            l1 = hv / (np.sum(hv) + 1e-6)
            col_feats.append(np.sqrt(np.maximum(l1, 0.0)))
    c_col = np.concatenate(col_feats).astype(np.float32)  # 116

    red_m = cv2.bitwise_or(cv2.inRange(hsv, (0, 45, 35), (15, 255, 255)), cv2.inRange(hsv, (162, 45, 35), (180, 255, 255)))
    orange_m = cv2.bitwise_or(cv2.inRange(hsv, (0, 35, 35), (24, 255, 255)), cv2.inRange(hsv, (162, 45, 35), (180, 255, 255)))
    blue_m = cv2.inRange(hsv, (95, 50, 40), (138, 255, 255))
    white_m = cv2.inRange(hsv, (0, 0, 130), (180, 75, 255))

    in_lab = lab[inner_s].astype(np.float32)
    in_hsv = hsv[inner_s].astype(np.float32)
    in_orange = orange_m[inner_s]
    tot_px = float(48 * 48)
    in_px = float(24 * 24)
    top_r = np.sum(red_m[:24, :] > 0) / (tot_px / 2.0)
    bot_r = np.sum(red_m[24:, :] > 0) / (tot_px / 2.0)
    l_or = float(np.mean(in_orange[:, :12] > 0))
    r_or = float(np.mean(in_orange[:, 12:] > 0))

    chrom = np.array([
        np.sum(red_m > 0) / tot_px,
        np.sum(blue_m > 0) / tot_px,
        np.sum(white_m > 0) / tot_px,
        np.sum(red_m[inner_s] > 0) / in_px,
        np.sum(in_orange > 0) / in_px,
        np.sum(blue_m[inner_s] > 0) / in_px,
        np.sum(white_m[inner_s] > 0) / in_px,
        top_r, bot_r, top_r - bot_r,
        l_or, r_or, r_or - l_or,
        (np.mean(in_lab[:, 12:, 1]) - np.mean(in_lab[:, :12, 1])) / 128.0,
        (np.mean(in_lab[:, 12:, 2]) - np.mean(in_lab[:, :12, 2])) / 128.0,
        (np.mean(in_hsv[:, 12:, 1]) - np.mean(in_hsv[:, :12, 1])) / 255.0,
        np.max(in_lab[:, 12:, 1]) / 255.0,
        np.percentile(in_lab[:, 12:, 1], 85) / 255.0,
    ], dtype=np.float32)
    hu_g = cv2.HuMoments(cv2.moments(gray48)).flatten()
    hu_g = -np.sign(hu_g) * np.log10(np.abs(hu_g) + 1e-12)
    hu_r = cv2.HuMoments(cv2.moments(red_m)).flatten()
    hu_r = -np.sign(hu_r) * np.log10(np.abs(hu_r) + 1e-12)
    c_sem = np.concatenate([chrom, hu_g.astype(np.float32), hu_r.astype(np.float32)]).astype(np.float32)  # 32

    inner24 = gray48[inner_s]
    inner_norm = cv2.normalize(inner24, None, 0, 255, cv2.NORM_MINMAX)
    c_hogL = _hog_vec(inner_norm[:, :16], cell_px=4)  # 540
    _, bin_inv = cv2.threshold(inner_norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_f = bin_inv.astype(np.float32)
    zoned_g = cv2.resize(inner_norm, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0
    zoned_b = cv2.resize(bin_f, (8, 8), interpolation=cv2.INTER_AREA).flatten()
    ld = bin_f[2:22, 1:13]
    rd = bin_f[2:22, 12:23]

    q_tl, q_tr = float(np.mean(ld[:7, :6])), float(np.mean(ld[:7, 6:]))
    q_ml, q_mr = float(np.mean(ld[7:13, :6])), float(np.mean(ld[7:13, 6:]))
    q_bl, q_br = float(np.mean(ld[13:, :6])), float(np.mean(ld[13:, 6:]))
    rch = float(np.mean(rd[6:14, 3:8]))
    ror = float(np.sum(rd) - np.sum(rd[6:14, 3:8])) / float(max(rd.size - 40, 1))
    _, hierarchy = cv2.findContours(bin_inv.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    no, nh = 0, 0
    if hierarchy is not None:
        for hn in hierarchy[0]:
            if hn[3] == -1:
                no += 1
            else:
                nh += 1

    struct = np.array([
        q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
        q_bl - q_br, q_bl - q_tl, q_mr - q_ml,
        rch, ror, ror - rch,
        min(no, 6) / 6.0, min(nh, 4) / 4.0,
        float(np.mean(np.abs(np.diff(bin_f[8:16, :], axis=1)))),
        float(np.mean(bin_f[:12, :]) - np.mean(bin_f[12:, :])),
    ], dtype=np.float32)
    c_digit = np.concatenate([
        zoned_g.astype(np.float32), zoned_b.astype(np.float32),
        np.mean(ld, axis=1), np.mean(ld, axis=0),
        np.mean(rd, axis=1), np.mean(rd, axis=0),
        struct,
    ]).astype(np.float32)

    return {
        "C_hog48": c_hog48,
        "C_hog24": c_hog24,
        "C_col": c_col,
        "C_sem": c_sem,
        "C_hogL": c_hogL,
        "C_digit": c_digit,
    }


def extract_all_branches(img_bgr: np.ndarray, spread_thresh: float, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Master 3-view feature extraction returning clean float32 feature dictionary."""
    img_san = clean_sensor_and_scanlines(img_bgr, cfg)
    raw_q = compute_raw_quality(img_san)
    mean_v = float(raw_q[0])
    contrast_spread = float(raw_q[2])
    lap_var = float(np.exp(float(raw_q[3])))
    sigma_noise = compute_noise_sigma(cv2.cvtColor(img_san, cv2.COLOR_BGR2GRAY))

    img_clean_strict = strict_clean_occlusions(img_san, cfg)
    vb = preprocess_view_b(img_clean_strict, contrast_spread, spread_thresh, sigma_noise, cfg)
    va = preprocess_view_a(img_san, mean_v, contrast_spread, lap_var, sigma_noise, cfg)
    vc = preprocess_view_c(img_san, cfg)

    out: Dict[str, np.ndarray] = {}
    out.update(_extract_view_b_features(vb, raw_q, cfg))
    out.update(_extract_view_a_features(va))
    out.update(_extract_view_c_features(vc))

    for k in list(out.keys()):
        out[k] = np.nan_to_num(out[k].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return out


def transform_weighted_branches(
    branches: Dict[str, np.ndarray],
    scalers: dict,
    weights: Dict[str, float],
    hellinger_keys: Iterable[str] = (),
) -> np.ndarray:
    h_set = set(hellinger_keys)
    parts = []
    for k, w in weights.items():
        arr = branches[k]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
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
    """Standardize + optional tanh soft-clipping + boost/sqrt(D_group) equalization."""
    parts = []
    weights = []
    boost_list = list(boosts) if boosts is not None else None
    for idx, k in enumerate(keys):
        arr = branches[k]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        parts.append(arr)
        d = arr.shape[1]
        b = 1.0 if boost_list is None else float(boost_list[idx])
        weights.extend([b / np.sqrt(d)] * d)
    mat = scaler.transform(np.hstack(parts)).astype(np.float32)
    if soft_clip > 0.0:
        mat = (soft_clip * np.tanh(mat / soft_clip)).astype(np.float32)
    w_vec = np.array(weights, dtype=np.float32)
    return (mat * w_vec).astype(np.float32)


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
    """Hema Hellinger -> StandardScaler -> PCA(full/inner) + LDA + Prototype Cosines."""
    mat = np.hstack([
        branches[k].reshape(1, -1) if branches[k].ndim == 1 else branches[k]
        for k in cfg.vc_keys
    ])
    x_hell = hellinger_power_map(mat.astype(np.float64))
    x_sc = vc_scaler.transform(x_hell)

    x_in = x_sc[:, -inner_tail_dim:]
    c_in = centroids[:, -inner_tail_dim:]
    cos_full = compute_prototype_cosine(x_sc, centroids)
    cos_in = compute_prototype_cosine(x_in, c_in)
    d01 = (cos_in[:, 0] - cos_in[:, 1]).reshape(-1, 1) * 5.0
    d12 = (cos_in[:, 1] - cos_in[:, 2]).reshape(-1, 1) * 5.0
    proto = np.hstack([cos_full * 3.0, cos_in * 4.0, d01, d12])

    x_lda = lda_sup.decision_function(x_sc) * 0.5
    x_full = np.hstack([pca_full.transform(x_sc), x_lda, proto]).astype(np.float32)
    x_in_sub = np.hstack([pca_inner.transform(x_in), x_lda, proto]).astype(np.float32)
    return x_full, x_in_sub

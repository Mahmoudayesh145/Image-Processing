"""
Stage 8 & Stage 11: Multi-Branch Classical Feature Extraction
=============================================================
Primary branches (2,893 dims total):
  - A  (1764): Global HOG on normalized luminance (overall sign geometry & glyphs)
  - A2  (324): Inner-ROI HOG on central 60% crop (isolates digits from border clutter)
  - C   (108): 6x6 soft spatial grid of Lab a*, Lab b*, and HSV Saturation
  - D    (13): Concentric geometric zones (inner disc, outer ring, 4 corners)
  - E     (5): Raw Stage-2 quality vector (brightness, saturation, spread, sharpness, size)
  - G    (31): Semantic asymmetry, cast-robust color excess, & triangle-vs-circle contour cues
  - H   (648): Chromaticity HOG on Lab a* & Lab b* (ignores grayscale occlusion & shadows)

Cascade specialist branches:
  - F2 (4974): High-resolution 0-vs-1 ("20 vs 30") digit HOG + Otsu/adaptive binary topology
  - F12(4284): Fine 1-vs-2 ("30 vs No Heavy Trucks") inner Lab a* + normalized-L HOG & asymmetry
"""

from typing import Dict

import cv2
import numpy as np
from skimage.feature import hog

from src.config import PipelineConfig
from src.preprocess import preprocess_image
from src.quality import compute_raw_quality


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


def extract_all_branches(img_bgr: np.ndarray, spread_thresh: float, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Extract all primary and specialist feature branches for a single sanitized BGR image."""
    raw_q = compute_raw_quality(img_bgr)
    contrast_spread = float(raw_q[2])
    prep = preprocess_image(img_bgr, contrast_spread, spread_thresh, cfg)

    res64 = prep["res64"]
    lab64 = prep["lab64"]
    hsv64 = prep["hsv64"]
    lum_u8 = prep["lum_u8"]
    lum_clahe = prep["lum_clahe"]

    # --- Branch A: Global HOG (1764) ---
    feat_A = _hog_vec(lum_u8, cell_px=8)

    # --- Branch A2: Inner-ROI HOG (324) ---
    margin = int(cfg.target_size * 0.20)  # 12 px -> central 40x40
    crop = lum_u8[margin:cfg.target_size - margin, margin:cfg.target_size - margin]
    crop_32 = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
    feat_A2 = _hog_vec(crop_32, cell_px=8)

    # --- Branch C: Soft Color Grid (108) ---
    a_grid = cv2.resize(lab64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    b_grid = cv2.resize(lab64[:, :, 2], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    s_grid = cv2.resize(hsv64[:, :, 1], (6, 6), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    feat_C = np.concatenate([a_grid.ravel(), b_grid.ravel(), s_grid.ravel()]).astype(np.float32)

    # --- Branch D: Concentric Geometric Cues (13) ---
    L_f = lab64[:, :, 0].astype(np.float32)
    a_f = lab64[:, :, 1].astype(np.float32)
    b_f = lab64[:, :, 2].astype(np.float32)
    s_f = hsv64[:, :, 1].astype(np.float32)

    y, x = np.ogrid[:64, :64]
    rad = np.sqrt((x - 31.5) ** 2 + (y - 31.5) ** 2) / 32.0
    m_inner = rad < 0.55
    m_ring = (rad >= 0.70) & (rad <= 0.95)
    m_corners = np.zeros((64, 64), dtype=bool)
    m_corners[:8, :8] = m_corners[:8, -8:] = m_corners[-8:, :8] = m_corners[-8:, -8:] = True

    def z_stats(mask: np.ndarray) -> list:
        return [
            float(np.mean(L_f[mask])) / 255.0,
            float(np.mean(a_f[mask])) / 255.0,
            float(np.mean(b_f[mask])) / 255.0,
            float(np.mean(s_f[mask])) / 255.0,
        ]

    feat_D = np.array(
        z_stats(m_inner) + z_stats(m_ring) + z_stats(m_corners) +
        [float(np.mean(L_f[m_corners]) / max(np.mean(L_f[m_inner]), 1.0))],
        dtype=np.float32,
    )

    # --- Branch G: Semantic Asymmetry, Cast-Robust Color & Triangle-vs-Circle Cues (31) ---
    bf, gf, rf = res64[:, :, 0].astype(np.float32), res64[:, :, 1].astype(np.float32), res64[:, :, 2].astype(np.float32)
    rgb_sum = bf + gf + rf + 15.0
    r_exc = (rf - np.maximum(gf, bf)) / rgb_sum
    b_exc = (bf - np.maximum(gf, rf)) / rgb_sum
    rb_diff = (rf - bf) / rgb_sum
    lab_a_c = (a_f - 128.0) / 128.0
    lab_b_c = (b_f - 128.0) / 128.0
    v_f = hsv64[:, :, 2].astype(np.float32) / 255.0
    s_n = s_f / 255.0

    m_in58 = rad < 0.58
    m_in_left = m_in58 & (x < 31.5)
    m_in_right = m_in58 & (x >= 31.5)
    m_in_top = m_in58 & (y < 31.5)
    m_in_bot = m_in58 & (y >= 31.5)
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

    feat_G = np.array([
        largest_blue, float(np.mean(blue_m)), float(np.mean(b_exc[m_in58])), float(np.mean(rb_diff[m_in58])),
        float(np.mean(b_exc[m_ring])), float(np.mean(rb_diff[m_ring])),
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
        float(np.mean(r_exc[m_ring]) - np.mean(r_exc[m_mid_sides])),
        float(np.mean(lum_u8[m_corners]) / 255.0),
        float(np.mean(lum_u8[m_bot_bar]) / 255.0),
        circ, n_verts, solid, tb_ratio,
    ], dtype=np.float32)

    # --- Branch H: Chromaticity HOG on Lab a* & Lab b* (648) ---
    a_32 = cv2.resize(lab64[:, :, 1], (32, 32), interpolation=cv2.INTER_AREA)
    b_32 = cv2.resize(lab64[:, :, 2], (32, 32), interpolation=cv2.INTER_AREA)
    feat_H = np.concatenate([_hog_vec(a_32, cell_px=8), _hog_vec(b_32, cell_px=8)]).astype(np.float32)

    # --- Branch F2: 0-vs-1 ("20 vs 30") Specialist Features (4974) ---
    left_half = crop_32[:, :16]
    hog_left = _hog_vec(left_half, cell_px=4)
    hog_core = _hog_vec(crop_32, cell_px=4)
    _, binary = cv2.threshold(crop_32, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary > 0).astype(np.float32)
    h_proj = np.sum(ink, axis=1) / 32.0
    v_proj = np.sum(ink, axis=0) / 32.0
    ink_left = ink[:, :16]
    h_proj_l = np.sum(ink_left, axis=1) / 16.0
    v_proj_l = np.sum(ink_left, axis=0) / 32.0
    feat_F = np.concatenate([hog_left, hog_core, h_proj, v_proj, h_proj_l, v_proj_l]).astype(np.float32)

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
    feat_F2 = np.concatenate([
        feat_F, hog_dt_raw, hog_dt_adap, hog_dt_full, lowres_d1, lowres_d2, h_p, v_p, q_feats
    ]).astype(np.float32)

    # --- Branch F12: 1-vs-2 ("30 vs No Heavy Trucks") Specialist Features (4297) ---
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

    h_prof_a = np.mean(a_norm_in, axis=0)
    h_prof_r = np.mean(r_exc_in, axis=0)
    h_prof_l = np.mean(l_n_in, axis=0)
    grid_r = cv2.resize(r_exc_in, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    grid_a = cv2.resize(a_norm_in, (8, 8), interpolation=cv2.INTER_AREA).ravel()
    grid_l = cv2.resize(l_n_in, (8, 8), interpolation=cv2.INTER_AREA).ravel()

    feat_F12 = np.concatenate([
        hog_a_fine, hog_l_norm, h_prof_a, h_prof_r, h_prof_l,
        grid_r, grid_a, grid_l, feat_G, feat_C, feat_A2, raw_q
    ]).astype(np.float32)

    return {
        "A": feat_A,
        "A2": feat_A2,
        "C": feat_C,
        "D": feat_D,
        "E": raw_q,
        "G": feat_G,
        "H": feat_H,
        "F2": feat_F2,
        "F12": feat_F12,
    }


def transform_weighted_branches(
    branches: Dict[str, np.ndarray],
    scalers: dict,
    weights: Dict[str, float],
) -> np.ndarray:
    """Standardize and weight a set of feature branches into a concatenated matrix."""
    parts = []
    for key, w in weights.items():
        arr = branches[key]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        parts.append(scalers[key].transform(arr) * w)
    return np.hstack(parts)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization after standardization."""
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    return mat / norms

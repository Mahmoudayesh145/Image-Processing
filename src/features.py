"""
Stage 8, Stage 11 & Complementary Branch Feature Extraction + Shared Transforms
==============================================================================
Primary branches (2,893 dims total, OpenCV 5.0 + skimage safe):
  - A  (1764): Global HOG on normalized luminance
  - A2  (324): Inner-ROI HOG on central 60% crop
  - C   (108): 6x6 soft spatial grid of Lab a*, Lab b*, and HSV Saturation
  - D    (13): Concentric geometric zones (inner disc, outer ring, 4 corners)
  - E     (5): Raw Stage-2 quality vector
  - G    (31): Semantic asymmetry, cast-robust color excess, & triangle-vs-circle contour cues
  - H   (648): Chromaticity HOG on Lab a* & Lab b*

Complementary multi-branch additions (from cross-branch synthesis):
  - M_ce (153): Concentric Hellinger HSV/LAB histograms (112) + 3-scale 3x3 Canny edge density (27) + Hu moments (14)
  - M_dt (144): Inner 8x8 gray+Otsu zoning (128) + '0' loop / '2'-vs-'3' quadrant / CCOMP hole topology (16)

Cascade specialist branches:
  - F2 (4974): High-res 0-vs-1 ("20 vs 30") digit HOG + Otsu/adaptive binary topology
  - F12(4284): Fine 1-vs-2 ("30 vs No Heavy Trucks") inner Lab a* + normalized-L HOG & asymmetry
"""

from typing import Dict, Iterable

import cv2
import numpy as np
from skimage.feature import hog

from src.config import PipelineConfig
from src.preprocess import preprocess_image, strict_clean_occlusions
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


def hellinger_power_map(mat: np.ndarray) -> np.ndarray:
    """Signed square-root Hellinger mapping dampening contrast/glare spikes."""
    return np.sign(mat) * np.sqrt(np.abs(mat) + 1e-8)


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization after standardization."""
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-6)
    return mat / norms


def compute_prototype_cosine(mat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between rows of `mat` and class `centroids`."""
    x_norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True).T + 1e-8
    return (mat @ centroids.T) / (x_norms * c_norms)


def transform_primary_branches(
    branches: Dict[str, np.ndarray],
    scalers: dict,
    weights: Dict[str, float],
    hellinger_keys: Iterable[str] = (),
) -> np.ndarray:
    """Apply optional Hellinger mapping, standardize, weight, and horizontally stack branches."""
    h_set = set(hellinger_keys)
    parts = []
    for key, w in weights.items():
        arr = branches[key]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if key in h_set:
            arr = hellinger_power_map(arr)
        parts.append(scalers[key].transform(arr) * w)
    return np.hstack(parts)


def transform_semantic_matrix(
    branches: Dict[str, np.ndarray],
    sem_scalers: dict,
    sem_keys: Iterable[str],
    X_prim_hl: np.ndarray,
    lda,
    centroids: np.ndarray,
) -> np.ndarray:
    """Build rich tree matrix combining semantic cues, LDA posteriors, and prototype cosines."""
    sem_parts = []
    for key in sem_keys:
        arr = branches[key]
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        sem_parts.append(sem_scalers[key].transform(arr))
    lda_probs = lda.predict_proba(X_prim_hl)
    proto_cos = compute_prototype_cosine(X_prim_hl, centroids)
    return np.hstack(sem_parts + [lda_probs, proto_cos])


def _extract_complementary_branches(res64: np.ndarray, lab64: np.ndarray, hsv64: np.ndarray, lum_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract concentric HSV/LAB histograms + Canny grid (`M_ce`) and digit loop topology (`M_dt`)."""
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
    red_m = cv2.bitwise_or(
        cv2.inRange(hsv64, (0, 45, 35), (15, 255, 255)),
        cv2.inRange(hsv64, (162, 45, 35), (180, 255, 255)),
    )
    hu_r = cv2.HuMoments(cv2.moments(red_m)).flatten()
    hu_r = -np.sign(hu_r) * np.log10(np.abs(hu_r) + 1e-12)

    m_ce = np.concatenate([
        np.concatenate(hist_feats),
        np.array(edge_feats, dtype=np.float32),
        hu_g.astype(np.float32),
        hu_r.astype(np.float32),
    ]).astype(np.float32)

    # Digit loop topology & zoning on central 32x32
    inner = lum_u8[16:48, 16:48]
    inner_norm = cv2.normalize(inner, None, 0, 255, cv2.NORM_MINMAX)
    _, bin_inv = cv2.threshold(inner_norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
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

    _, hierarchy = cv2.findContours(bin_inv.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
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

    m_dt = np.concatenate([
        zoned_g.astype(np.float32),
        zoned_b.astype(np.float32),
        struct_cues,
    ]).astype(np.float32)

    return {
        "M_ce": np.nan_to_num(m_ce, nan=0.0, posinf=0.0, neginf=0.0),
        "M_dt": np.nan_to_num(m_dt, nan=0.0, posinf=0.0, neginf=0.0),
    }


def extract_all_branches(img_bgr: np.ndarray, spread_thresh: float, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Extract all primary, complementary (`M_ce`, `M_dt`), and specialist feature branches."""
    img_clean = strict_clean_occlusions(img_bgr, cfg)
    raw_q = compute_raw_quality(img_clean)
    contrast_spread = float(raw_q[2])
    prep = preprocess_image(img_clean, contrast_spread, spread_thresh, cfg)

    res64 = prep["res64"]
    lab64 = prep["lab64"]
    hsv64 = prep["hsv64"]
    lum_u8 = prep["lum_u8"]
    lum_clahe = prep["lum_clahe"]

    # --- Branch A: Global HOG (1764) ---
    feat_A = _hog_vec(lum_u8, cell_px=8)

    # --- Branch A2: Inner-ROI HOG (324) ---
    margin = int(cfg.target_size * 0.20)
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

    # --- Branch F12: 1-vs-2 ("30 vs No Heavy Trucks") Specialist Features (4284) ---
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

    out = {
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
    out.update(_extract_complementary_branches(res64, lab64, hsv64, lum_u8))
    return out

"""Lean feature extraction for M0 Updated: computes ONLY the 18 feature
groups the main model + digit specialist read.

The original extract_used_features (src/features.py) computes 40 groups /
28,003 dims per image; M0 Updated uses 18 groups / 10,771 dims. The other
22 groups (17,232 dims) were computed and discarded on every image.
This module runs the identical computations for the used groups only, so
feature rows are bit-identical to the original pipeline (verified by a
group-order guard against the training cache) while skipping the dead
work. Scores are therefore unchanged by construction.
"""
from typing import Dict

import cv2
import numpy as np

from src.config import PipelineConfig
from src.features import (contour_shape_stats, extract_digit_geometry,
                          extract_p4_antiglare_chroma,
                          extract_p4_polar_and_dt, extract_p4_retinex_zloc,
                          extract_p4_ring_aligned_hog,
                          extract_tri36_features,
                          extract_vb_highpass_digits, hog_features,
                          safe_otsu_binary_inv)
from src.preprocess import (clean_sensor_artifacts, prepare_view_a,
                            prepare_view_b, prepare_view_c, prepare_view_p4,
                            strict_clean_occlusions)
from src.quality import compute_noise_sigma, compute_raw_quality

USED_GROUPS = [
    # main model (R + D)
    "F1_ret_z", "F2_chroma", "F7_ring", "B_hp32", "C_hog48", "C_col",
    "A_colratio", "A_shape", "F4_pol_dt",
    "C_digit", "C_hogL", "C_hog24", "B_in12_hog", "B_in12_prof",
    # digit specialist extras
    "B_hpL16", "B_hp_geom", "A_digL16", "A_dig_geom",
    # triangle (3 vs 6) specialist extra
    "T_tri36",
]


def _view_b_used(vb: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    b_hp32 = hog_features(vb["loc_norm_32"], cell_px=8)
    b_hpl16, b_hp_geom = extract_vb_highpass_digits(vb)

    inner_bgr = cv2.resize(vb["res64"][12:52, 12:52], (32, 32),
                           interpolation=cv2.INTER_AREA)
    a_in_32 = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2LAB)[:, :, 1]
    l_in_32 = cv2.resize(vb["lum_u8"][12:52, 12:52], (32, 32),
                         interpolation=cv2.INTER_AREA)
    hog_a = hog_features(a_in_32, cell_px=4)

    ibf, igf, irf = [inner_bgr[:, :, c].astype(np.float32) for c in range(3)]
    r_exc_in = (irf - np.maximum(igf, ibf)) / (ibf + igf + irf + 15.0)
    a_norm_in = (a_in_32.astype(np.float32) - 128.0) / 128.0
    l_n_in = l_in_32.astype(np.float32) / 255.0
    prof = np.concatenate([
        np.mean(a_norm_in, axis=0), np.mean(r_exc_in, axis=0),
        np.mean(l_n_in, axis=0),
        cv2.resize(r_exc_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(a_norm_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        cv2.resize(l_n_in, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
    ]).astype(np.float32)

    return {"B_hp32": b_hp32, "B_hpL16": b_hpl16, "B_hp_geom": b_hp_geom,
            "B_in12_hog": hog_a, "B_in12_prof": prof}


def _view_a_used(va: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    bgr48, hsv48 = va["bgr48"], va["hsv48"]
    in_gray32 = va["inner_gray32"]

    def _norm_mask(v_arr: np.ndarray):
        lo, hi = np.percentile(v_arr.astype(np.float32), [5, 95])
        vn = np.clip((v_arr.astype(np.float32) - lo) * 255.0
                     / max(hi - lo, 1.0), 0, 255).astype(np.uint8)
        return vn, (vn >= 30).astype(np.uint8) * 255

    vg_n, _mg = _norm_mask(hsv48[:, :, 2])
    s_c = hsv48[:, :, 1]
    b_c = bgr48[:, :, 0].astype(np.int16)
    r_c = bgr48[:, :, 2].astype(np.int16)
    m_blue = (hsv48[:, :, 0] >= 98) & (hsv48[:, :, 0] <= 138) \
        & (s_c >= 25) & (b_c > r_c + 8)
    m_red = ((hsv48[:, :, 0] <= 12) | (hsv48[:, :, 0] >= 165)) \
        & (s_c >= 30) & (r_c > b_c + 8)
    m_white, m_black = (s_c < 45) & (vg_n >= 120), vg_n < 50
    c_mask = np.zeros((48, 48), dtype=bool)
    c_mask[12:36, 12:36] = True
    ratios = []
    for zone in (np.ones((48, 48), dtype=bool), c_mask, ~c_mask):
        zs = float(np.count_nonzero(zone))
        ratios.extend([float(np.count_nonzero(m & zone)) / zs
                       for m in (m_red, m_blue, m_white, m_black)])
    a_colratio = np.array(ratios, dtype=np.float32)

    mr_u = cv2.bitwise_or(
        cv2.inRange(hsv48, (0, 50, 40), (10, 255, 255)),
        cv2.inRange(hsv48, (165, 50, 40), (179, 255, 255)))
    mb_u = cv2.inRange(hsv48, (100, 50, 40), (135, 255, 255))
    a_shape = np.hstack([contour_shape_stats(cv2.bitwise_or(mr_u, mb_u)),
                         contour_shape_stats(mr_u)])

    b_a32, _ = safe_otsu_binary_inv(in_gray32)
    return {"A_colratio": a_colratio, "A_shape": a_shape,
            "A_digL16": hog_features(in_gray32[:, :16], cell_px=4),
            "A_dig_geom": extract_digit_geometry(b_a32)}


def _view_c_used(vc: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    bgr48, gray48 = vc["bgr48"], vc["gray48"]
    inner_s = (slice(12, 36), slice(12, 36))
    hsv = cv2.cvtColor(bgr48, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr48, cv2.COLOR_BGR2LAB)

    inner_m = np.zeros((48, 48), dtype=np.uint8)
    cv2.circle(inner_m, (24, 24), int(48 * 0.29), 255, -1)
    col_feats = []
    for mask in (cv2.bitwise_not(inner_m), inner_m):
        for img_src, ch, bins, rng in ((hsv, 0, 18, [0, 180]),
                                       (hsv, 1, 8, [0, 256]),
                                       (hsv, 2, 8, [0, 256]),
                                       (lab, 1, 12, [0, 256]),
                                       (lab, 2, 12, [0, 256])):
            hv = cv2.calcHist([img_src], [ch], mask, [bins], rng).flatten()
            col_feats.append(np.sqrt(np.maximum(hv / (np.sum(hv) + 1e-6), 0.0)))

    inner_norm = cv2.normalize(gray48[inner_s], None, 0, 255,
                               cv2.NORM_MINMAX)
    _, bin_inv = cv2.threshold(inner_norm, 0, 1,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bin_f = bin_inv.astype(np.float32)
    ld, rd = bin_f[2:22, 1:13], bin_f[2:22, 12:23]
    q_tl, q_tr = float(np.mean(ld[:7, :6])), float(np.mean(ld[:7, 6:]))
    q_ml, q_mr = float(np.mean(ld[7:13, :6])), float(np.mean(ld[7:13, 6:]))
    q_bl, q_br = float(np.mean(ld[13:, :6])), float(np.mean(ld[13:, 6:]))
    rch = float(np.mean(rd[6:14, 3:8]))
    ror = float(np.sum(rd) - np.sum(rd[6:14, 3:8])) \
        / float(max(rd.size - 40, 1))
    _, hierarchy = cv2.findContours(bin_inv.astype(np.uint8),
                                    cv2.RETR_CCOMP,
                                    cv2.CHAIN_APPROX_SIMPLE)
    no = sum(1 for hn in (hierarchy[0] if hierarchy is not None else ())
             if hn[3] == -1)
    nh = sum(1 for hn in (hierarchy[0] if hierarchy is not None else ())
             if hn[3] != -1)
    c_digit = np.concatenate([
        cv2.resize(inner_norm, (8, 8),
                   interpolation=cv2.INTER_AREA).ravel().astype(np.float32)
        / 255.0,
        cv2.resize(bin_f, (8, 8), interpolation=cv2.INTER_AREA).ravel(),
        np.mean(ld, axis=1), np.mean(ld, axis=0),
        np.mean(rd, axis=1), np.mean(rd, axis=0),
        np.array([
            q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
            q_bl - q_br, q_bl - q_tl, q_mr - q_ml, rch, ror, ror - rch,
            min(no, 6) / 6.0, min(nh, 4) / 4.0,
            float(np.mean(np.abs(np.diff(bin_f[8:16, :], axis=1)))),
            float(np.mean(bin_f[:12, :]) - np.mean(bin_f[12:, :])),
        ], dtype=np.float32),
    ]).astype(np.float32)

    return {"C_hog48": hog_features(gray48, cell_px=8),
            "C_hog24": hog_features(gray48[inner_s], cell_px=4),
            "C_col": np.concatenate(col_feats).astype(np.float32),
            "C_hogL": hog_features(inner_norm[:, :16], cell_px=4),
            "C_digit": c_digit}


def _view_p4_used(vp4: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    bgr64, msr_u8, zloc_u8 = vp4["bgr64"], vp4["msr_u8"], vp4["zloc_u8"]
    return {
        "F1_ret_z": extract_p4_retinex_zloc(msr_u8, zloc_u8),
        "F2_chroma": extract_p4_antiglare_chroma(bgr64, zloc_u8),
        "F4_pol_dt": extract_p4_polar_and_dt(zloc_u8),
        "F7_ring": extract_p4_ring_aligned_hog(bgr64, zloc_u8),
    }


def extract_used_features(img_bgr: np.ndarray, spread_thresh: float,
                          cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Same view preparation as extract_used_features; only the 18 used
    feature groups are computed and returned."""
    img_san = clean_sensor_artifacts(img_bgr, cfg)
    raw_q = compute_raw_quality(img_san)
    sigma_noise = compute_noise_sigma(
        cv2.cvtColor(img_san, cv2.COLOR_BGR2GRAY))

    vb = prepare_view_b(strict_clean_occlusions(img_san, cfg),
                        float(raw_q[2]), spread_thresh, sigma_noise, cfg)
    va = prepare_view_a(img_san, float(raw_q[0]), float(raw_q[2]),
                        float(np.exp(float(raw_q[3]))), sigma_noise, cfg)
    vc = prepare_view_c(img_san, cfg)
    vp4 = prepare_view_p4(img_san)

    out: Dict[str, np.ndarray] = {}
    out.update(_view_b_used(vb))
    out.update(_view_a_used(va))
    out.update(_view_c_used(vc))
    out.update(_view_p4_used(vp4))
    out["T_tri36"] = extract_tri36_features(vb, vc, vp4)
    for k in list(out.keys()):
        out[k] = np.nan_to_num(out[k].astype(np.float32),
                               nan=0.0, posinf=0.0, neginf=0.0)
    return out

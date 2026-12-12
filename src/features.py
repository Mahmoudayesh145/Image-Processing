"""
Multi-view classical feature extraction helpers
===============================================
Single-purpose helpers for the feature groups M0 Updated uses, across
four preprocessing views (A, B, C, P4). src/lean_features.py assembles
the 18 used groups from these helpers.
"""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.feature import hog

_Y64, _X64 = np.ogrid[:64, :64]
_R64 = np.sqrt((_X64 - 31.5) ** 2 + (_Y64 - 31.5) ** 2) / 32.0

_THETA_P4 = np.linspace(0, 2 * np.pi, 36, endpoint=False, dtype=np.float32)
_RADII_P4 = np.linspace(0.15, 0.92, 8, dtype=np.float32)
_POLAR_X_P4 = (31.5 + 31.5 * np.outer(_RADII_P4, np.cos(_THETA_P4))).astype(np.float32)
_POLAR_Y_P4 = (31.5 + 31.5 * np.outer(_RADII_P4, np.sin(_THETA_P4))).astype(np.float32)
_CORNERS_P4 = np.zeros((64, 64), dtype=bool)
_CORNERS_P4[:7, :7] = _CORNERS_P4[:7, -7:] = _CORNERS_P4[-7:, :7] = _CORNERS_P4[-7:, -7:] = True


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


def extract_tri36_features(
    vb: Dict[str, np.ndarray],
    vc: Dict[str, np.ndarray],
    vp4: Dict[str, np.ndarray],
) -> np.ndarray:
    """Triangle-interior vertical-vs-horizontal & lower-band features for Class 3 vs 6 (1,626 dims)."""
    zloc = vp4["zloc_u8"]
    z_tri = cv2.resize(zloc[14:54, 12:52], (32, 32), interpolation=cv2.INTER_AREA)
    z_tri24 = cv2.resize(zloc[14:54, 12:52], (24, 24), interpolation=cv2.INTER_AREA)
    dark_z = np.clip((128.0 - z_tri.astype(np.float32)) / 128.0, 0.0, 1.0)
    gx_z = np.abs(cv2.Sobel(z_tri, cv2.CV_32F, 1, 0, ksize=3)) / 255.0
    gy_z = np.abs(cv2.Sobel(z_tri, cv2.CV_32F, 0, 1, ksize=3)) / 255.0

    loc32 = vb["loc_norm_32"]
    dark_hp = np.clip((128.0 - loc32.astype(np.float32)) / 128.0, 0.0, 1.0)
    loc24 = cv2.resize(loc32[4:31, 3:29], (24, 24), interpolation=cv2.INTER_AREA)

    vc_tri = cv2.resize(vc["gray48"][10:42, 8:40], (24, 24), interpolation=cv2.INTER_AREA)
    vc_norm = cv2.normalize(vc_tri, None, 0, 255, cv2.NORM_MINMAX)
    dark_vc = 1.0 - (vc_norm.astype(np.float32) / 255.0)

    g4_dark_z = cv2.resize(dark_z, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    g4_dark_hp = cv2.resize(dark_hp, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    g4_gx = cv2.resize(gx_z, (4, 4), interpolation=cv2.INTER_AREA).ravel()
    g4_gy = cv2.resize(gy_z, (4, 4), interpolation=cv2.INTER_AREA).ravel()

    upper_core_d = float(np.mean(dark_z[6:18, 11:21]))
    lower_band_d = float(np.mean(dark_z[20:29, 6:26]))
    upper_core_gx = float(np.mean(gx_z[6:18, 11:21]))
    lower_band_gy = float(np.mean(gy_z[20:29, 6:26]))
    dip_c = float(np.mean(dark_z[18:27, 13:19]))
    humps_lr = 0.5 * (float(np.mean(dark_z[18:27, 6:13])) + float(np.mean(dark_z[18:27, 19:26])))
    cues = np.array([
        upper_core_d, lower_band_d, upper_core_d - lower_band_d,
        upper_core_gx, lower_band_gy, upper_core_gx - lower_band_gy,
        dip_c, humps_lr, humps_lr - dip_c,
        float(np.mean(dark_hp[6:18, 11:21])) - float(np.mean(dark_hp[20:29, 6:26])),
    ], dtype=np.float32)

    return np.concatenate([
        hog_features(z_tri, cell_px=8),
        hog_features(z_tri24, cell_px=6),
        hog_features(loc24, cell_px=6),
        hog_features(vc_norm, cell_px=6),
        dark_z.mean(axis=1),
        dark_z.mean(axis=0),
        dark_z[:, 11:21].mean(axis=1),
        dark_z[19:29, :].mean(axis=0),
        dark_hp[:, 11:21].mean(axis=1),
        dark_hp[19:29, :].mean(axis=0),
        dark_vc[:, 8:16].mean(axis=1),
        dark_vc[14:22, :].mean(axis=0),
        g4_dark_z, g4_dark_hp, g4_gx, g4_gy, g4_gx - g4_gy,
        cues,
    ]).astype(np.float32)



"""
model3/features.py
================================================================================
Model 3 Standalone Feature Pipeline & 3-Branch Specialist Ensemble (6,267 Dimensions).
Completely self-contained: Pure OpenCV, NumPy, and scikit-learn (Zero skimage, zero model1/2).

Feature Layout (6,267 dims total):
  --- Primary Multi-Class Space (0 : 3614, 11 equalized groups) ---
  View A (Aspect-Preserving CLAHE, 1,400 dims):
    G1:  hog_global      (900 dims)  - 48x48 sign shape (circle vs triangle)
    G2:  hog_roi         (324 dims)  - 32x32 inner symbol gradients
    G5:  color_hist      (128 dims)  - 2D Hue-Saturation histograms
    G6:  color_ratio     (12 dims)   - Lighting-robust Red/Blue/White/Black zone ratios
    G7:  shape_mask      (26 dims)   - Morphological circularity & Hu moments
    G8:  edge_density    (10 dims)   - 3x3 grid Canny edge density

  View B (Color-Balanced, [p2, p98] Stretched, Adaptive Gamma Luminance, 2,214 dims):
    G9:  hog_norm_64     (1,764 dims) - 64x64 normalized luminance HOG
    G10: hog_norm_32     (324 dims)   - 32x32 normalized inner ROI HOG
    G11: lab_hsv_grid    (108 dims)   - 6x6 CIE LAB (a, b) + HSV Saturation grid
    G12: concentric_cues (13 dims)    - Inner/ring/corner L/a/b/S chromatic & contrast cues
    G13: raw_quality     (5 dims)     - Brightness, saturation, spread, sharpness, scale

  --- Stage-2 Binary '20 vs 30' Digit Specialist Space (3614 : 6267, 2,653 dims) ---
    G14: hog_digit_4x4   (1,764 dims) - Fine 4x4-cell cv2 HOG across 32x32 inner ROI
    G15: hog_left_4x4    (756 dims)   - Fine 4x4-cell cv2 HOG on left digit (16x32)
    G16: digit_otsu_geom (133 dims)   - Row/Col Otsu ink projections (112) + 4x4 zoning & stroke gaps (21)

Classifier (Model3DualSpecialistPipeline):
  - Branch A (Digit/Scale 5-Class Specialist): Original + clean/scale/white-balance jitter
  - Branch B (Stress/Occlusion 5-Class Specialist): Original + balanced foliage/buildings/graffiti/weather
  - Branch C (Stage-2 Binary '20 vs 30' Specialist): Refines speed predictions on G14..G16
================================================================================
"""

from typing import Dict, List, Optional
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

PRIMARY_GROUP_DIMS = [900, 324, 128, 12, 26, 10, 1764, 324, 108, 13, 5]  # 3,614 dims
GROUP_DIMS = PRIMARY_GROUP_DIMS  # Canonical alias
PRIMARY_DIM = sum(PRIMARY_GROUP_DIMS)  # 3,614
DIGIT_DIM = 2653  # 1764 + 756 + 133
TOTAL_DIM = PRIMARY_DIM + DIGIT_DIM  # 6,267

# Lazily initialized per-process OpenCV HOG descriptors (safe for joblib multi-core pickling)
_HOG_DESCRIPTORS: Dict[str, cv2.HOGDescriptor] = {}


def _get_hogs() -> Dict[str, cv2.HOGDescriptor]:
    if not _HOG_DESCRIPTORS:
        _HOG_DESCRIPTORS["g48"] = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["g64"] = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["i32"] = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
        _HOG_DESCRIPTORS["d32_4"] = cv2.HOGDescriptor((32, 32), (8, 8), (4, 4), (4, 4), 9)
        _HOG_DESCRIPTORS["d16_4"] = cv2.HOGDescriptor((16, 32), (8, 8), (4, 4), (4, 4), 9)
    return _HOG_DESCRIPTORS


# Concentric zone masks on 64x64 grid
_Y64, _X64 = np.ogrid[:64, :64]
_R64 = np.sqrt((_X64 - 31.5) ** 2 + (_Y64 - 31.5) ** 2) / 32.0
_M_INNER = _R64 < 0.55
_M_RING = (_R64 >= 0.70) & (_R64 <= 0.95)
_M_CORNERS = np.zeros((64, 64), dtype=bool)
_M_CORNERS[:8, :8] = True
_M_CORNERS[:8, -8:] = True
_M_CORNERS[-8:, :8] = True
_M_CORNERS[-8:, -8:] = True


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
    hist_global = cv2.calcHist([hsv_48], [0, 1], mask_global if np.any(mask_global > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    hist_global /= (np.sum(hist_global) + 1e-6)

    inner_hsv = cv2.cvtColor(inner_bgr_32, cv2.COLOR_BGR2HSV)
    v_inner = inner_hsv[:, :, 2].astype(np.float32)
    p5_in, p95_in = np.percentile(v_inner, [5, 95])
    v_norm_in = np.clip((v_inner - p5_in) * 255.0 / max(p95_in - p5_in, 1.0), 0, 255).astype(np.uint8)
    mask_inner = (v_norm_in >= 30).astype(np.uint8) * 255
    hist_inner = cv2.calcHist([inner_hsv], [0, 1], mask_inner if np.any(mask_inner > 0) else None, [16, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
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


# ==============================================================================
# VIEW B & C EXTRACTORS (Normalized Luminance + Fine 4x4 Digit Specialist)
# ==============================================================================
def extract_norm_view_features(pre: Dict[str, np.ndarray]):
    """Extracts G9..G13 (2,214 dims) and Stage-2 fine digit features G14..G16 (2,653 dims)."""
    hogs = _get_hogs()
    norm_lum_64 = pre["norm_lum_64"]
    crop_32 = pre["norm_inner_lum_32"]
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

    # Stage-2 Binary '20 vs 30' Fine-Scale Digit Features (2,653 dims)
    g14 = hogs["d32_4"].compute(crop_32).flatten().astype(np.float32)            # 1764
    g15 = hogs["d16_4"].compute(crop_32[:, :16]).flatten().astype(np.float32)     # 756

    _, binary = cv2.threshold(crop_32, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = (binary > 0).astype(np.float32)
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
    g16 = np.concatenate([
        h_proj, v_proj, h_proj_l, v_proj_l,
        np.array(zoning_l + [bot_left, mid_left_gap, top_left, top_right, total_ink_l], dtype=np.float32)
    ]).astype(np.float32)  # 133

    return g9, g10, g11, g12, g13, g14, g15, g16


# ==============================================================================
# MASTER CANONICAL EXTRACTOR (6,267 dims)
# ==============================================================================
def extract_features_10groups(pre: Dict[str, np.ndarray]) -> np.ndarray:
    """Extracts the full canonical 6,267-dimensional feature vector [Primary 3,614 | Digit 2,653]."""
    g1 = extract_hog_global(pre["gray"])                    # 900
    g2 = extract_hog_roi(pre["inner_gray"])                 # 324
    g5 = extract_color_hist(pre["hsv"], pre["inner_bgr"])   # 128
    g6 = extract_color_ratio(pre["hsv"], pre.get("bgr"))    # 12
    g7 = extract_shape_mask(pre["hsv"])                     # 26
    g8 = extract_edge_density(pre["gray"])                  # 10
    g9, g10, g11, g12, g13, g14, g15, g16 = extract_norm_view_features(pre)

    vec = np.hstack([g1, g2, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15, g16]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


extract_features_model3 = extract_features_10groups


# ==============================================================================
# FEATURE GROUP EQUALIZATION TRANSFORMER
# ==============================================================================
class GroupScaleTransformer(BaseEstimator, TransformerMixin):
    """Scales each primary feature group by 1 / sqrt(D_group) for balanced kernel distances."""

    def __init__(self, group_dims=None):
        self.group_dims = group_dims if group_dims is not None else PRIMARY_GROUP_DIMS
        weights = []
        for d in self.group_dims:
            weights.extend([1.0 / np.sqrt(d)] * d)
        self.weights_ = np.array(weights, dtype=np.float32)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X * self.weights_


# ==============================================================================
# MODEL 3 UNIFIED 3-BRANCH SPECIALIST ENSEMBLE
# ==============================================================================
class Model3DualSpecialistPipeline(BaseEstimator, ClassifierMixin):
    """
    Unified 3-Branch Ensemble for Model 3:
      1. branch_digit: Clean/Scale/White-Balance 5-class Specialist
      2. branch_weather: Heavy Stress/Foliage/Building/Graffiti/Weather 5-class Specialist
      3. branch_speed01: Stage-2 Binary '20 vs 30' Fine-Scale Digit Specialist (G14..G16)
    """

    def __init__(
        self,
        branch_digit=None,
        branch_weather=None,
        branch_speed01=None,
        weights_digit=None,
        speed_alpha: float = 0.60,
        speed_thresh: float = 0.38,
        primary_dim: int = PRIMARY_DIM,
        model1=None,
        model2=None,
    ):
        self.branch_digit = branch_digit if branch_digit is not None else model1
        self.branch_weather = branch_weather if branch_weather is not None else model2
        self.branch_speed01 = branch_speed01
        self.model1 = self.branch_digit
        self.model2 = self.branch_weather
        default_w = np.array([0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)
        self.weights_digit = default_w if weights_digit is None else np.array(weights_digit, dtype=np.float32)
        self.speed_alpha = float(speed_alpha)
        self.speed_thresh = float(speed_thresh)
        self.primary_dim = int(primary_dim)
        self.classes_ = np.array([0, 1, 2, 3, 4])

    def _get_digit_estimator(self):
        return getattr(self, "branch_digit", None) or getattr(self, "model1", None)

    def _get_weather_estimator(self):
        return getattr(self, "branch_weather", None) or getattr(self, "model2", None)

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        p_dim = getattr(self, "primary_dim", PRIMARY_DIM)

        # Support both full (N, 6267) vectors and legacy (N, 2262) vectors seamlessly
        if X.shape[1] >= TOTAL_DIM:
            X_prim = X[:, :p_dim]
            X_dig = X[:, p_dim:p_dim + DIGIT_DIM]
        else:
            X_prim = X
            X_dig = None

        est_d = self._get_digit_estimator()
        est_w = self._get_weather_estimator()
        p_digit = est_d.predict_proba(X_prim)
        p_weather = est_w.predict_proba(X_prim)
        w = getattr(self, "weights_digit", np.array([0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32))
        blended = w * p_digit + (1.0 - w) * p_weather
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
                alpha = float(getattr(self, "speed_alpha", 0.60))
                thresh = float(getattr(self, "speed_thresh", 0.38))
                p_mix0 = alpha * p_spec0 + (1.0 - alpha) * p_cond0
                # Shift calibrated probability around thresh -> 0.50 pivot for clean argmax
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

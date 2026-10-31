"""
model3/features.py
================================================================================
Model 3 Standalone Feature Pipeline & Dual-Specialist Ensemble (2,262 Dimensions).
Completely self-contained: Zero imports from model1 or model2.

Contains ALL 8 Active Feature Groups:
  G1: hog_global   (900 dims) - 48x48 sign shape (circle vs triangle)
  G2: hog_roi      (324 dims) - 32x32 center symbol gradients
  G3: digit_left   (809 dims) - HOG + Zoning + Projections on left digit ('2' vs '3')
  G4: digit_full   (53 dims)  - Full ROI zoning and mass across both digits
  G5: color_hist   (128 dims) - 2D Hue-Saturation histograms
  G6: color_ratio  (12 dims)  - Red, Blue, White, Black ratios across 3 zones
  G7: shape_mask   (26 dims)  - Morphological circularity & Hu moments
  G8: edge_density (10 dims)  - 3x3 grid Canny edge density
Total Feature Dimensions: 2,262 dims.

Classifier:
  Model3DualSpecialistPipeline:
    - Branch A: Digit-Geometry Specialist (RBF-SVM calibrated for digit curves)
    - Branch B: Weather-Environmental Specialist (Soft-Voting RBF + LR for weather/occlusion)
    - Unified via Class-Conditioned Probabilistic Synthesis:
        P_final(c) = w[c] * P_digit(c) + (1 - w[c]) * P_weather(c)
        w = [0.10, 1.00, 0.30, 0.30, 0.80]
================================================================================
"""

from typing import Dict, List, Optional
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


# ==============================================================================
# G1: GLOBAL HOG (48x48) -> 900 dims
# ==============================================================================
def extract_hog_global(gray_48: np.ndarray) -> np.ndarray:
    """
    Computes Dalal-Triggs HOG on the global 48x48 grayscale image.
    Parameters: winSize=(48,48), blockSize=(16,16), blockStride=(8,8), cellSize=(8,8), nbins=9.
    Total: 25 blocks (5x5) * 4 cells * 9 bins = 900 dimensions.
    Why: Distinguishes circular signs (classes 0, 1, 2, 4) from the priority triangle (class 3).
    """
    hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
    return hog.compute(gray_48).flatten().astype(np.float32)


# ==============================================================================
# G2: INNER ROI HOG (32x32) -> 324 dims
# ==============================================================================
def extract_hog_roi(inner_gray_32: np.ndarray) -> np.ndarray:
    """
    Computes HOG on the 32x32 center symbol crop.
    Parameters: winSize=(32,32), blockSize=(16,16), blockStride=(8,8), cellSize=(8,8), nbins=9.
    Total: 9 blocks (3x3) * 4 cells * 9 bins = 324 dimensions.
    Why: Captures internal pictogram structure (truck silhouette in Class 2, arrow in Class 4).
    """
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    return hog.compute(inner_gray_32).flatten().astype(np.float32)


# ==============================================================================
# G3: DIGIT LEFT (Targeting '2' vs '3') -> 809 dims
# ==============================================================================
def extract_digit_left(inner_v_64: np.ndarray) -> np.ndarray:
    """
    Specialized features targeting the FIRST digit ('2' vs '3').
    Operates on the left half of the 64x64 inner crop (size: 32 width x 64 height).
    Total: 756 + 16 + 32 + 5 = 809 dimensions.
    """
    left_crop = inner_v_64[:, :32]

    # (a) HOG on left digit: 3 horiz * 7 vert = 21 blocks * 4 cells * 9 bins = 756 dims
    hog = cv2.HOGDescriptor((32, 64), (16, 16), (8, 8), (8, 8), 9)
    hog_feats = hog.compute(left_crop).flatten().astype(np.float32)

    # (b) Inverted Otsu binarization
    _, binary = cv2.threshold(left_crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    total_ink = float(np.sum(binary))

    # (c) 4x4 Spatial Zoning (16 dims)
    zoning = []
    for r in range(4):
        for c in range(4):
            tile = binary[r * 16:(r + 1) * 16, c * 8:(c + 1) * 8]
            zoning.append(float(np.mean(tile)))
    zoning_feats = np.array(zoning, dtype=np.float32)

    # (d) Projection profiles (32 dims)
    row_sums = np.sum(binary, axis=1).astype(np.float32)
    col_sums = np.sum(binary, axis=0).astype(np.float32)
    target_x = np.linspace(0, 1, 16)
    row_proj = np.interp(target_x, np.linspace(0, 1, 64), row_sums) / (total_ink + 1e-6)
    col_proj = np.interp(target_x, np.linspace(0, 1, 32), col_sums) / (total_ink + 1e-6)

    # (e) Connected component geometry (5 dims)
    ink_fraction = total_ink / float(binary.size)
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] > 1e-5:
        cx = float(moments["m10"] / moments["m00"]) / 32.0
        cy = float(moments["m01"] / moments["m00"]) / 64.0
    else:
        cx, cy = 0.5, 0.5

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))
        w_box = float(stats[largest_idx, cv2.CC_STAT_WIDTH])
        h_box = float(stats[largest_idx, cv2.CC_STAT_HEIGHT])
        aspect_ratio = w_box / (h_box + 1e-6)
        cc_fraction = float(stats[largest_idx, cv2.CC_STAT_AREA]) / float(binary.size)
    else:
        aspect_ratio, cc_fraction = 0.0, 0.0

    geom_feats = np.array([ink_fraction, cx, cy, aspect_ratio, cc_fraction], dtype=np.float32)
    return np.hstack([hog_feats, zoning_feats, row_proj.astype(np.float32), col_proj.astype(np.float32), geom_feats])


# ==============================================================================
# G4: DIGIT FULL (Dual-Digit Geometry) -> 53 dims
# ==============================================================================
def extract_digit_full(inner_v_64: np.ndarray) -> np.ndarray:
    """
    Computes zoning and projections across the FULL 32x32 inner ROI.
    Captures the two-character layout ("20" vs "30"), valley, and total mass (53 dims).
    """
    std_32 = cv2.resize(inner_v_64, (32, 32), interpolation=cv2.INTER_AREA)
    _, binary = cv2.threshold(std_32, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    total_ink = float(np.sum(binary))

    zoning = []
    for r in range(4):
        for c in range(4):
            tile = binary[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8]
            zoning.append(float(np.mean(tile)))
    zoning_feats = np.array(zoning, dtype=np.float32)

    row_sums = np.sum(binary, axis=1).astype(np.float32)
    col_sums = np.sum(binary, axis=0).astype(np.float32)
    target_x = np.linspace(0, 1, 16)
    row_proj = np.interp(target_x, np.linspace(0, 1, 32), row_sums) / (total_ink + 1e-6)
    col_proj = np.interp(target_x, np.linspace(0, 1, 32), col_sums) / (total_ink + 1e-6)

    ink_fraction = total_ink / float(binary.size)
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] > 1e-5:
        cx = float(moments["m10"] / moments["m00"]) / 32.0
        cy = float(moments["m01"] / moments["m00"]) / 32.0
    else:
        cx, cy = 0.5, 0.5

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_idx = 1 + int(np.argmax(areas))
        aspect_ratio = float(stats[largest_idx, cv2.CC_STAT_WIDTH]) / (float(stats[largest_idx, cv2.CC_STAT_HEIGHT]) + 1e-6)
        cc_fraction = float(stats[largest_idx, cv2.CC_STAT_AREA]) / float(binary.size)
    else:
        aspect_ratio, cc_fraction = 0.0, 0.0

    geom = np.array([ink_fraction, cx, cy, aspect_ratio, cc_fraction], dtype=np.float32)
    return np.hstack([zoning_feats, row_proj.astype(np.float32), col_proj.astype(np.float32), geom])


# ==============================================================================
# G5: COLOR HISTOGRAMS (HSV Space) -> 128 dims
# ==============================================================================
def extract_color_hist(hsv_48: np.ndarray, inner_bgr_32: np.ndarray) -> np.ndarray:
    """
    Computes 2D Hue-Saturation histograms (16 Hue x 4 Sat = 64 dims each):
      - Global 48x48 (64 dims)
      - Inner 32x32 center ROI (64 dims)
    Total: 128 dimensions.
    """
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


# ==============================================================================
# G6: COLOR RATIO (Lighting-Robust Zonal Pigment Proportions) -> 12 dims
# ==============================================================================
def extract_color_ratio(hsv_48: np.ndarray, bgr_48: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Measures proportions of 4 pigments (Red, Blue, White, Black) across 3 concentric zones:
      Zone 1: Global full canvas
      Zone 2: Center 50% x 50%
      Zone 3: Outer border ring
    Total: 4 * 3 = 12 dimensions.
    """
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


# ==============================================================================
# G7: SHAPE MASK & HU MOMENTS -> 26 dims
# ==============================================================================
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
    red1 = cv2.inRange(hsv_48, np.array([0, 50, 40], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(hsv_48, np.array([165, 50, 40], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    mask_red = cv2.bitwise_or(red1, red2)

    mask_blue = cv2.inRange(hsv_48, np.array([100, 50, 40], dtype=np.uint8), np.array([135, 255, 255], dtype=np.uint8))
    mask_union = cv2.bitwise_or(mask_red, mask_blue)

    feats_union = _contour_feats(mask_union)
    feats_red = _contour_feats(mask_red)
    return np.hstack([feats_union, feats_red])


# ==============================================================================
# G8: EDGE DENSITY -> 10 dims
# ==============================================================================
def extract_edge_density(gray_48: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray_48, 50, 150) > 0
    h, w = gray_48.shape[:2]
    ch, cw = h // 3, w // 3

    densities = []
    for r in range(3):
        for c in range(3):
            cell = edges[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            densities.append(float(np.mean(cell)))

    densities.append(float(np.mean(edges)))
    return np.array(densities, dtype=np.float32)


# ==============================================================================
# MASTER CANONICAL EXTRACTOR (2,262 dims)
# ==============================================================================
GROUP_DIMS = [900, 324, 809, 53, 128, 12, 26, 10]


def extract_features_10groups(pre: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Extracts the full canonical 2,262-dimensional feature vector across all 8 active groups.
    """
    g1 = extract_hog_global(pre["gray"])                       # 900 dims
    g2 = extract_hog_roi(pre["inner_gray"])                     # 324 dims
    g3 = extract_digit_left(pre["inner_v_hr"])                  # 809 dims
    g4 = extract_digit_full(pre["inner_v_hr"])                  # 53 dims
    g5 = extract_color_hist(pre["hsv"], pre["inner_bgr"])       # 128 dims
    g6 = extract_color_ratio(pre["hsv"], pre.get("bgr"))       # 12 dims
    g7 = extract_shape_mask(pre["hsv"])                         # 26 dims
    g8 = extract_edge_density(pre["gray"])                      # 10 dims

    vec = np.hstack([g1, g2, g3, g4, g5, g6, g7, g8]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# Backward-compatible alias
extract_features_model3 = extract_features_10groups


# ==============================================================================
# FEATURE GROUP EQUALIZATION TRANSFORMER
# ==============================================================================
class GroupScaleTransformer(BaseEstimator, TransformerMixin):
    """
    Scales each feature group by 1 / sqrt(D_group) so that all 8 groups contribute
    equally to Euclidean distance metrics.
    """
    def __init__(self, group_dims=None):
        self.group_dims = group_dims if group_dims is not None else GROUP_DIMS
        weights = []
        for d in self.group_dims:
            weights.extend([1.0 / np.sqrt(d)] * d)
        self.weights_ = np.array(weights, dtype=np.float32)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X * self.weights_


# ==============================================================================
# MODEL 3 DUAL-SPECIALIST PIPELINE CLASSIFIER
# ==============================================================================
class Model3DualSpecialistPipeline(BaseEstimator, ClassifierMixin):
    """
    Unified Dual-Specialist Ensemble for Model 3.
    Contains two dedicated internal estimators:
      1. branch_digit: Specialist on fine digit stroke boundaries (Speed 20 vs 30).
      2. branch_weather: Specialist on environmental robustness (rain, occlusions, shadows).
    
    Fuses predictions through class-conditioned probability synthesis:
      w = [0.10, 1.00, 0.30, 0.30, 0.80]
      P_final(c) = w[c] * P_digit(c) + (1 - w[c]) * P_weather(c)
    """
    def __init__(self, branch_digit=None, branch_weather=None, weights_digit=None, model1=None, model2=None):
        self.branch_digit = branch_digit if branch_digit is not None else model1
        self.branch_weather = branch_weather if branch_weather is not None else model2
        self.model1 = self.branch_digit
        self.model2 = self.branch_weather
        self.weights_digit = np.array([0.10, 1.00, 0.30, 0.30, 0.80], dtype=np.float32) if weights_digit is None else np.array(weights_digit, dtype=np.float32)
        self.classes_ = np.array([0, 1, 2, 3, 4])

    def _get_digit_estimator(self):
        return getattr(self, "branch_digit", None) or getattr(self, "model1", None)

    def _get_weather_estimator(self):
        return getattr(self, "branch_weather", None) or getattr(self, "model2", None)

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        est_d = self._get_digit_estimator()
        est_w = self._get_weather_estimator()
        p_digit = est_d.predict_proba(X)
        p_weather = est_w.predict_proba(X)
        w = getattr(self, "weights_digit", None)
        if w is None:
            w = getattr(self, "weights_m1", np.array([0.10, 1.00, 0.30, 0.30, 0.80]))
        blended = w * p_digit + (1.0 - w) * p_weather
        return blended / np.sum(blended, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


# Legacy alias so existing pickles load seamlessly
Model3HybridEnsemble = Model3DualSpecialistPipeline

"""
model3/features.py
================================================================================
Advanced Classical Feature Extraction Pipeline for Model 3 (2,292 Dimensions).
Builds upon Model 2 by adding three specialized, physics-based descriptors:
  G1:  hog_global        (900 dims) - 48x48 Global Dalal-Triggs HOG
  G2:  hog_roi           (324 dims) - 32x32 Inner ROI symbol gradients
  G3:  digit_left        (809 dims) - 64x32 Left digit HOG + projections
  G4:  digit_full        (53 dims)  - Full symbol zoning density matrix
  G5:  color_hist        (128 dims) - 2D Hue-Saturation histograms
  G6:  color_ratio       (12 dims)  - Concentric 3-zone color balance
  G7:  shape_mask        (26 dims)  - Morphological shape contours
  G8:  edge_density      (10 dims)  - Spatial Canny edge distribution
  --- NEW ADVANCED DISCRIMINATIVE GROUPS FOR MODEL 3 ---
  G9:  digit_typography  (20 dims)  - Otsu Hu Moments, notch depth, & baseline projection ('2' vs '3')
  G10: inner_chrominance (4 dims)   - Central red car detector (stops Class 2 -> Class 1 confusion!)
  G11: corner_geometry   (6 dims)   - Harris & Shi-Tomasi corners (separates trucks from digits)

Total Dimensions: 2,262 + 20 + 4 + 6 = 2,292 dimensions.
100% Classical OpenCV & NumPy | Zero deep learning | Zero scikit-image.
"""

from typing import Dict, List, Optional
import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


# ==============================================================================
# G1: GLOBAL HOG (48x48) -> 900 dims
# ==============================================================================
def extract_hog_global(gray_48: np.ndarray) -> np.ndarray:
    """Computes standard Dalal-Triggs HOG on global 48x48 grayscale image."""
    hog = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
    return hog.compute(gray_48).flatten().astype(np.float32)


# ==============================================================================
# G2: INNER ROI HOG (32x32) -> 324 dims
# ==============================================================================
def extract_hog_roi(inner_gray_32: np.ndarray) -> np.ndarray:
    """Computes HOG on 32x32 center symbol crop."""
    hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)
    return hog.compute(inner_gray_32).flatten().astype(np.float32)


# ==============================================================================
# G3: DIGIT LEFT (Targeting '2' vs '3') -> 809 dims
# ==============================================================================
def extract_digit_left(inner_v_64: np.ndarray) -> np.ndarray:
    """Specialized features targeting the first digit on left half of 64x64 inner crop."""
    left_crop = inner_v_64[:, :32]

    # HOG on left digit: 21 blocks * 4 cells * 9 bins = 756 dims
    hog = cv2.HOGDescriptor((32, 64), (16, 16), (8, 8), (8, 8), 9)
    hog_feats = hog.compute(left_crop).flatten().astype(np.float32)

    # Inverted Otsu binarization
    _, binary = cv2.threshold(left_crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    total_ink = float(np.sum(binary))

    # 4x4 Spatial Zoning (16 dims)
    zoning = []
    for r in range(4):
        for c in range(4):
            tile = binary[r * 16:(r + 1) * 16, c * 8:(c + 1) * 8]
            zoning.append(float(np.mean(tile)))
    zoning_feats = np.array(zoning, dtype=np.float32)

    # Projection profiles (32 dims)
    row_sums = np.sum(binary, axis=1).astype(np.float32)
    col_sums = np.sum(binary, axis=0).astype(np.float32)

    target_x = np.linspace(0, 1, 16)
    row_proj = np.interp(target_x, np.linspace(0, 1, 64), row_sums) / (total_ink + 1e-6)
    col_proj = np.interp(target_x, np.linspace(0, 1, 32), col_sums) / (total_ink + 1e-6)

    # Geometry (5 dims)
    ink_fraction = total_ink / float(binary.size)
    moments = cv2.moments(binary, binaryImage=True)
    if moments["m00"] > 1e-5:
        cx = float(moments["m10"] / moments["m00"]) / 32.0
        cy = float(moments["m01"] / moments["m00"]) / 64.0
    else:
        cx, cy = 0.5, 0.5

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    if num_labels > 1:
        largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        comp_w = stats[largest_idx, cv2.CC_STAT_WIDTH]
        comp_h = stats[largest_idx, cv2.CC_STAT_HEIGHT]
        aspect_ratio = float(comp_w) / max(comp_h, 1)
        area_frac = float(stats[largest_idx, cv2.CC_STAT_AREA]) / float(binary.size)
    else:
        aspect_ratio, area_frac = 0.5, 0.0

    geom_feats = np.array([ink_fraction, cx, cy, aspect_ratio, area_frac], dtype=np.float32)
    return np.hstack([hog_feats, zoning_feats, row_proj, col_proj, geom_feats])


# ==============================================================================
# G4: DIGIT FULL ROI ZONING -> 53 dims
# ==============================================================================
def extract_digit_full(inner_v_64: np.ndarray) -> np.ndarray:
    """Full-ROI zoning, cross-digit projection, and connected component count."""
    _, binary = cv2.threshold(inner_v_64, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    total_ink = float(np.sum(binary))

    # 4x4 Zoning (16 dims)
    zoning = []
    for r in range(4):
        for c in range(4):
            tile = binary[r * 16:(r + 1) * 16, c * 16:(c + 1) * 16]
            zoning.append(float(np.mean(tile)))
    zoning_feats = np.array(zoning, dtype=np.float32)

    # 16-point Row and Column projections (32 dims)
    row_sums = np.sum(binary, axis=1).astype(np.float32)
    col_sums = np.sum(binary, axis=0).astype(np.float32)
    target_x = np.linspace(0, 1, 16)
    row_proj = np.interp(target_x, np.linspace(0, 1, 64), row_sums) / (total_ink + 1e-6)
    col_proj = np.interp(target_x, np.linspace(0, 1, 64), col_sums) / (total_ink + 1e-6)

    # Geometry (5 dims)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    comp_count = float(num_labels - 1)
    if num_labels > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        top2 = np.argsort(areas)[-2:]
        gap = float(abs(centroids[top2[0], 0] - centroids[top2[1], 0])) / 64.0
        r_l_ratio = float(areas[top2[1]]) / max(float(areas[top2[0]]), 1.0)
    else:
        gap = 0.5
        r_l_ratio = 1.0
    ink_frac = total_ink / float(binary.size)
    geom_feats = np.array([comp_count, gap, r_l_ratio, ink_frac, float(num_labels > 1)], dtype=np.float32)
    return np.hstack([zoning_feats, row_proj, col_proj, geom_feats])


# ==============================================================================
# G5: COLOR HISTOGRAM (HSV 2D) -> 128 dims
# ==============================================================================
def extract_color_hist(hsv_48: np.ndarray, inner_bgr_32: np.ndarray) -> np.ndarray:
    """2D Hue-Saturation histograms capturing global and inner color distribution."""
    hist_global = cv2.calcHist([hsv_48], [0, 1], None, [8, 8], [0, 180, 0, 256])
    cv2.normalize(hist_global, hist_global, 1.0, 0.0, cv2.NORM_L1)

    inner_hsv = cv2.cvtColor(inner_bgr_32, cv2.COLOR_BGR2HSV)
    hist_inner = cv2.calcHist([inner_hsv], [0, 1], None, [8, 8], [0, 180, 0, 256])
    cv2.normalize(hist_inner, hist_inner, 1.0, 0.0, cv2.NORM_L1)

    return np.hstack([hist_global.flatten(), hist_inner.flatten()]).astype(np.float32)


# ==============================================================================
# G6: CALIBRATED COLOR RATIOS -> 12 dims
# ==============================================================================
def extract_color_ratio(hsv_48: np.ndarray, bgr_48: Optional[np.ndarray] = None) -> np.ndarray:
    """Color coverage across 3 concentric geometric regions: Outer Rim, Middle Ring, Inner Core."""
    H = hsv_48[:, :, 0]
    S = hsv_48[:, :, 1]
    V = hsv_48[:, :, 2]

    # Clean color masks
    is_red = (((H <= 10) | (H >= 165)) & (S >= 50) & (V >= 40)).astype(np.float32)
    is_blue = ((H >= 100) & (H <= 135) & (S >= 50) & (V >= 40)).astype(np.float32)
    is_white = ((S < 40) & (V >= 160)).astype(np.float32)
    is_black = ((V < 50)).astype(np.float32)

    # 3 Concentric regions
    yy, xx = np.indices((48, 48))
    r_sq = (xx - 23.5) ** 2 + (yy - 23.5) ** 2
    outer_rim = (r_sq >= (24 * 0.70) ** 2) & (r_sq <= 24 ** 2)
    middle_ring = (r_sq >= (24 * 0.40) ** 2) & (r_sq < (24 * 0.70) ** 2)
    inner_core = r_sq < (24 * 0.40) ** 2

    ratios = []
    for region in [outer_rim, middle_ring, inner_core]:
        ratios.extend([
            float(np.mean(is_red[region])),
            float(np.mean(is_blue[region])),
            float(np.mean(is_white[region])),
            float(np.mean(is_black[region])),
        ])
    return np.array(ratios, dtype=np.float32)


# ==============================================================================
# G7: MORPHOLOGICAL SHAPE MASKS -> 26 dims
# ==============================================================================
def _contour_feats(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.zeros(13, dtype=np.float32)

    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    total_area = float(mask.size)

    area_frac = float(area / total_area)
    circularity = float(4.0 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0
    hull = cv2.convexHull(c)
    hull_area = cv2.contourArea(hull)
    solidity = float(area / hull_area) if hull_area > 0 else 0.0

    x, y, w, h = cv2.boundingRect(c)
    extent = float(area / (w * h)) if (w * h) > 0 else 0.0
    aspect_ratio = float(w) / max(h, 1)

    approx = cv2.approxPolyDP(c, 0.04 * perimeter, True)
    vertices = float(len(approx))

    moments = cv2.moments(mask, binaryImage=True)
    raw_hu = cv2.HuMoments(moments).flatten()
    log_hu = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in raw_hu]

    return np.array([area_frac, circularity, solidity, extent, aspect_ratio, vertices] + log_hu, dtype=np.float32)


def extract_shape_mask(hsv_48: np.ndarray) -> np.ndarray:
    """Extracts 13 contour descriptors on Union mask and 13 on Red mask."""
    red1 = cv2.inRange(hsv_48, np.array([0, 50, 40], dtype=np.uint8), np.array([10, 255, 255], dtype=np.uint8))
    red2 = cv2.inRange(hsv_48, np.array([165, 50, 40], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    mask_red = cv2.bitwise_or(red1, red2)

    mask_blue = cv2.inRange(hsv_48, np.array([100, 50, 40], dtype=np.uint8), np.array([135, 255, 255], dtype=np.uint8))
    mask_union = cv2.bitwise_or(mask_red, mask_blue)

    feats_union = _contour_feats(mask_union)
    feats_red = _contour_feats(mask_red)
    return np.hstack([feats_union, feats_red])


# ==============================================================================
# G8: CANNY EDGE DENSITY -> 10 dims
# ==============================================================================
def extract_edge_density(gray_48: np.ndarray) -> np.ndarray:
    """Canny edge density across a 3x3 grid (9 dims) + global edge density (1 dim)."""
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
# G9: INNER DIGIT TYPOGRAPHY & HU MOMENTS -> 20 dims (NEW FOR MODEL 3)
# ==============================================================================
def extract_digit_typography(inner_v_64: np.ndarray) -> np.ndarray:
    """
    Discriminative shape descriptors targeting '2' vs '3':
      - 7 Invariant Hu moments of the binarized glyph.
      - Horizontal notch penetration (the indentation of '3' vs solid diagonal of '2').
      - Bottom baseline stroke density (the flat horizontal bar of '2').
      - 10 horizontal slice profiles.
    Total: 7 + 3 + 10 = 20 dimensions.
    """
    left_crop = inner_v_64[:, :32]
    _, bin_inv = cv2.threshold(left_crop, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 7 Log Hu moments
    moments = cv2.moments(bin_inv, binaryImage=True)
    raw_hu = cv2.HuMoments(moments).flatten()
    log_hu = [-np.sign(h) * np.log10(abs(h) + 1e-10) for h in raw_hu]

    # Specific typographic structural measurements:
    # 1. Middle notch (row 24 to 40, col 10 to 22) -> High in '2', empty notch in '3'
    mid_notch = float(np.mean(bin_inv[24:40, 10:22]))
    # 2. Base stroke (row 48 to 60, col 4 to 28) -> Strong flat bar in '2', curved loop in '3'
    base_stroke = float(np.mean(bin_inv[48:60, 4:28]))
    # 3. Top hook (row 4 to 16, col 6 to 26)
    top_hook = float(np.mean(bin_inv[4:16, 6:26]))

    # 10 Horizontal slice profiles
    h_slices = [float(np.mean(bin_inv[r * 6:(r + 1) * 6, :])) for r in range(10)]

    return np.array(log_hu + [mid_notch, base_stroke, top_hook] + h_slices, dtype=np.float32)


# ==============================================================================
# G10: INNER CHROMINANCE DESCRIPTOR (RED CAR DETECTOR) -> 4 dims (NEW FOR MODEL 3)
# ==============================================================================
def extract_inner_chrominance(inner_bgr: np.ndarray) -> np.ndarray:
    """
    Directly eliminates Class 2 (No Trucks) vs Class 1 (Speed 30) confusion!
    In Zeichen 277 (No Trucks), the car on the left is RED.
    In Speed 20 and Speed 30, the inner disk contains ZERO red pixels!
    """
    h, w = inner_bgr.shape[:2]
    b, g, r = cv2.split(inner_bgr.astype(np.float32))

    # Strict red chromatic condition
    red_mask = (r > 110) & (r > 1.35 * g) & (r > 1.35 * b)
    left_red = float(np.mean(red_mask[:, :w // 2]))
    total_red = float(np.mean(red_mask))
    red_intensity_ratio = float(np.mean(r) / (np.mean(g) + np.mean(b) + 1e-5))

    hsv = cv2.cvtColor(inner_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    is_pure_red = ((h_ch <= 10) | (h_ch >= 170)) & (s_ch >= 60)
    red_sat_ratio = float(np.mean(is_pure_red[:, :w // 2]))

    return np.array([left_red, total_red, red_intensity_ratio, red_sat_ratio], dtype=np.float32)


# ==============================================================================
# G11: CORNER GEOMETRY (HARRIS & SHI-TOMASI) -> 6 dims (NEW FOR MODEL 3)
# ==============================================================================
def extract_corner_geometry(inner_gray: np.ndarray) -> np.ndarray:
    """
    Classical Corner Detection (Harris / Shi-Tomasi) from Lecture 6/7 & Lab 12:
    Trucks and cars consist of rigid rectangular edges with 90° corners (14-22 corners).
    Speed limit numerals consist of smooth continuous elliptical curves (2-5 corners).
    """
    corners = cv2.goodFeaturesToTrack(inner_gray, maxCorners=30, qualityLevel=0.08, minDistance=3)
    total_corners = float(len(corners)) if corners is not None else 0.0
    h, w = inner_gray.shape[:2]
    left_c, right_c = 0.0, 0.0
    if corners is not None:
        for pt in corners:
            x, y = pt.ravel()
            if x < w / 2:
                left_c += 1.0
            else:
                right_c += 1.0

    right_ratio = right_c / max(total_corners, 1.0)
    harris = cv2.cornerHarris(inner_gray, blockSize=2, ksize=3, k=0.04)
    mean_harris = float(np.mean(np.maximum(harris, 0)))
    max_harris = float(np.max(harris))

    return np.array([total_corners, left_c, right_c, right_ratio, mean_harris, max_harris], dtype=np.float32)


# ==============================================================================
# MASTER EXTRACTOR (Combines all 11 groups -> 2,292 dims)
# ==============================================================================
def extract_features_model3(pre: Dict[str, np.ndarray]) -> np.ndarray:
    """Extracts the full canonical 2,292-dimensional feature vector across all 11 groups."""
    g1 = extract_hog_global(pre["gray"])                                     # 900 dims
    g2 = extract_hog_roi(pre["inner_gray"])                                   # 324 dims
    g3 = extract_digit_left(pre["inner_v_hr"])                                # 809 dims
    g4 = extract_digit_full(pre["inner_v_hr"])                                # 53 dims
    g5 = extract_color_hist(pre["hsv"], pre["inner_bgr"])                     # 128 dims
    g6 = extract_color_ratio(pre["hsv"], pre.get("bgr"))                     # 12 dims
    g7 = extract_shape_mask(pre["hsv"])                                       # 26 dims
    g8 = extract_edge_density(pre["gray"])                                    # 10 dims
    g9 = extract_digit_typography(pre["inner_v_hr"])                          # 20 dims
    g10 = extract_inner_chrominance(pre["inner_bgr"])                         # 4 dims
    g11 = extract_corner_geometry(pre["inner_gray"])                          # 6 dims

    vec = np.hstack([g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11]).astype(np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


# ==============================================================================
# FEATURE GROUP EQUALIZATION TRANSFORMER (Pickle-Safe & Portable)
# ==============================================================================
GROUP_DIMS_M3 = [900, 324, 809, 53, 128, 12, 26, 10, 20, 4, 6]  # 2,292 dims


class GroupScaleTransformerM3(BaseEstimator, TransformerMixin):
    """
    Scales each feature group by 1 / sqrt(D_group) so that all 11 groups contribute
    proportionally to the Euclidean distance in the RBF kernel.
    """
    def __init__(self, group_dims=None):
        self.group_dims = group_dims if group_dims is not None else GROUP_DIMS_M3
        weights = []
        for d in self.group_dims:
            weights.extend([1.0 / np.sqrt(d)] * d)
        self.weights_ = np.array(weights, dtype=np.float32)

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X * self.weights_


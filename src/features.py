"""
src/features.py — High-Accuracy Multi-Modal Classical Feature Extraction.
Combines:
1. Global HOG (48x48, 8x8 cells) -> Outer sign geometry (900 dims).
2. Inner Core HOG (24x24, 4x4 cells) -> Full inner symbol/digits (900 dims).
3. Dedicated Left-Digit HOG (24x16 left-inner crop, 4x4 cells) -> Zooms directly on '2' vs '3' (360 dims)!
4. Concentric HSV & CIE LAB Color Histograms (116 dims).
5. Semantic Truck/Triangle/Blue Cues & Inner Digit Zoning/Topology (238 dims).
Total: 2,514 features.
"""

import cv2
import numpy as np
from src.config import (
    INNER_ROI_SLICE,
    GLOBAL_HOG_PARAMS,
    INNER_HOG_PARAMS,
    HSV_H_BINS,
    HSV_S_BINS,
    HSV_V_BINS,
)
from src.preprocessing import clean_and_normalize_image


def _build_hog(params: dict) -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=params["win_size"],
        _blockSize=params["block_size"],
        _blockStride=params["block_stride"],
        _cellSize=params["cell_size"],
        _nbins=params["nbins"],
    )


_GLOBAL_HOG = _build_hog(GLOBAL_HOG_PARAMS)  # 900 features
_INNER_HOG = _build_hog(INNER_HOG_PARAMS)    # 900 features

# Dedicated HOG for the 16x24 (width=16, height=24) LEFT-DIGIT region ('2' vs '3')
_LEFT_DIGIT_HOG = _build_hog({
    "win_size": (16, 24),
    "block_size": (8, 8),
    "block_stride": (4, 4),
    "cell_size": (4, 4),
    "nbins": 9,
})  # 360 features


def extract_concentric_color_features(img_bgr: np.ndarray) -> np.ndarray:
    """Computes Hellinger-normalized HSV and CIE LAB histograms for Outer Ring vs Inner Core."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    inner_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(inner_mask, (w // 2, h // 2), int(min(h, w) * 0.29), 255, -1)
    outer_mask = cv2.bitwise_not(inner_mask)

    feats = []
    for mask in (outer_mask, inner_mask):
        h_hist = cv2.calcHist([hsv], [0], mask, [HSV_H_BINS], [0, 180]).flatten()
        s_hist = cv2.calcHist([hsv], [1], mask, [HSV_S_BINS], [0, 256]).flatten()
        v_hist = cv2.calcHist([hsv], [2], mask, [HSV_V_BINS], [0, 256]).flatten()
        a_hist = cv2.calcHist([lab], [1], mask, [12], [0, 256]).flatten()
        b_hist = cv2.calcHist([lab], [2], mask, [12], [0, 256]).flatten()

        for hist in (h_hist, s_hist, v_hist, a_hist, b_hist):
            l1_norm = hist / (np.sum(hist) + 1e-6)
            feats.append(np.sqrt(np.maximum(l1_norm, 0.0)))

    return np.concatenate(feats)


def extract_semantic_color_and_truck_discriminators(img_bgr: np.ndarray, gray_img: np.ndarray) -> np.ndarray:
    """Separates Class 1 ('30') vs Class 2 ('No Heavy Trucks'), Class 3 (Triangle), and Class 4 (Blue)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    red_mask1 = cv2.inRange(hsv, (0, 45, 35), (15, 255, 255))
    red_mask2 = cv2.inRange(hsv, (162, 45, 35), (180, 255, 255))
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)

    orange_red_mask = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 35, 35), (24, 255, 255)),
        red_mask2,
    )

    blue_mask = cv2.inRange(hsv, (95, 50, 40), (138, 255, 255))
    white_mask = cv2.inRange(hsv, (0, 0, 130), (180, 75, 255))

    inner_red = red_mask[INNER_ROI_SLICE]
    inner_orange = orange_red_mask[INNER_ROI_SLICE]
    inner_blue = blue_mask[INNER_ROI_SLICE]
    inner_white = white_mask[INNER_ROI_SLICE]

    inner_lab = lab[INNER_ROI_SLICE]
    inner_hsv = hsv[INNER_ROI_SLICE].astype(np.float32)

    left_a = inner_lab[:, :12, 1]
    right_a = inner_lab[:, 12:, 1]
    left_b = inner_lab[:, :12, 2]
    right_b = inner_lab[:, 12:, 2]
    left_s = inner_hsv[:, :12, 1]
    right_s = inner_hsv[:, 12:, 1]

    left_orange_ratio = np.mean(inner_orange[:, :12] > 0)
    right_orange_ratio = np.mean(inner_orange[:, 12:] > 0)

    total_px = float(img_bgr.shape[0] * img_bgr.shape[1])
    inner_px = float(inner_red.size)

    top_red = np.sum(red_mask[:24, :] > 0) / (total_px / 2.0)
    bot_red = np.sum(red_mask[24:, :] > 0) / (total_px / 2.0)

    chromatic_cues = np.array([
        np.sum(red_mask > 0) / total_px,
        np.sum(blue_mask > 0) / total_px,
        np.sum(white_mask > 0) / total_px,
        np.sum(inner_red > 0) / inner_px,
        np.sum(inner_orange > 0) / inner_px,
        np.sum(inner_blue > 0) / inner_px,
        np.sum(inner_white > 0) / inner_px,
        top_red,
        bot_red,
        top_red - bot_red,
        left_orange_ratio,
        right_orange_ratio,
        right_orange_ratio - left_orange_ratio,
        (np.mean(right_a) - np.mean(left_a)) / 128.0,
        (np.mean(right_b) - np.mean(left_b)) / 128.0,
        (np.mean(right_s) - np.mean(left_s)) / 255.0,
        np.max(right_a) / 255.0,
        np.percentile(right_a, 85) / 255.0,
    ], dtype=np.float32)

    hu_gray = cv2.HuMoments(cv2.moments(gray_img)).flatten()
    hu_gray = -np.sign(hu_gray) * np.log10(np.abs(hu_gray) + 1e-12)

    hu_red = cv2.HuMoments(cv2.moments(red_mask)).flatten()
    hu_red = -np.sign(hu_red) * np.log10(np.abs(hu_red) + 1e-12)

    return np.concatenate([chromatic_cues, hu_gray, hu_red])


def extract_inner_digit_and_topology_features(gray_img: np.ndarray) -> np.ndarray:
    """
    Extracts Dedicated Left-Digit HOG ('2' vs '3'), 8x8 Spatial Zoning,
    Left/Right Projections, and '0' Loop Topology.
    """
    inner = gray_img[INNER_ROI_SLICE]  # 24x24
    inner_norm = cv2.normalize(inner, None, 0, 255, cv2.NORM_MINMAX)

    # 1. Dedicated HOG on the left 16 columns (24x16) of the inner ROI where '2' vs '3' sits!
    left_crop_gray = inner_norm[:, :16]  # height=24, width=16
    left_digit_hog = _LEFT_DIGIT_HOG.compute(left_crop_gray).flatten()  # 360 features

    _, binary_inv = cv2.threshold(
        inner_norm, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    binary_float = binary_inv.astype(np.float32)

    zoned_gray = cv2.resize(inner_norm, (8, 8), interpolation=cv2.INTER_AREA).flatten() / 255.0
    zoned_bin = cv2.resize(binary_float, (8, 8), interpolation=cv2.INTER_AREA).flatten()

    left_digit = binary_float[2:22, 1:13]   # 20x12
    right_digit = binary_float[2:22, 12:23]  # 20x11

    horiz_proj_left = np.mean(left_digit, axis=1)
    vert_proj_left = np.mean(left_digit, axis=0)
    horiz_proj_right = np.mean(right_digit, axis=1)
    vert_proj_right = np.mean(right_digit, axis=0)

    q_tl = np.mean(left_digit[:7, :6])
    q_tr = np.mean(left_digit[:7, 6:])
    q_ml = np.mean(left_digit[7:13, :6])
    q_mr = np.mean(left_digit[7:13, 6:])
    q_bl = np.mean(left_digit[13:, :6])
    q_br = np.mean(left_digit[13:, 6:])

    r_center_hole = np.mean(right_digit[6:14, 3:8])
    r_outer_ring = (np.sum(right_digit) - np.sum(right_digit[6:14, 3:8])) / float(
        right_digit.size - 40
    )
    zero_loop_score = r_outer_ring - r_center_hole

    _, hierarchy = cv2.findContours(
        binary_inv.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    n_outer_blobs = 0
    n_inner_holes = 0
    if hierarchy is not None:
        for h_node in hierarchy[0]:
            if h_node[3] == -1:
                n_outer_blobs += 1
            else:
                n_inner_holes += 1

    mid_band = binary_float[8:16, :]
    horiz_transitions = np.mean(np.abs(np.diff(mid_band, axis=1)))

    structural_cues = np.array([
        q_tl, q_tr, q_ml, q_mr, q_bl, q_br,
        q_bl - q_br,
        q_bl - q_tl,
        q_mr - q_ml,
        r_center_hole,
        r_outer_ring,
        zero_loop_score,
        min(n_outer_blobs, 6) / 6.0,
        min(n_inner_holes, 4) / 4.0,
        horiz_transitions,
        np.mean(binary_float[:12, :]) - np.mean(binary_float[12:, :]),
    ], dtype=np.float32)

    return np.concatenate([
        left_digit_hog,
        zoned_gray,
        zoned_bin,
        horiz_proj_left,
        vert_proj_left,
        horiz_proj_right,
        vert_proj_right,
        structural_cues,
    ])


def extract_features_from_image(img_bgr: np.ndarray) -> np.ndarray:
    """
    Master feature extraction entry point.
    Returns raw concatenated features so StandardScaler(with_std=True) in train.py
    gives full variance to every inner digit pixel, projection bin, and color channel.
    """
    cleaned_bgr = clean_and_normalize_image(img_bgr)
    gray = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)

    f_global_hog = _GLOBAL_HOG.compute(gray).flatten()
    f_inner_hog = _INNER_HOG.compute(gray[INNER_ROI_SLICE]).flatten()
    f_color = extract_concentric_color_features(cleaned_bgr)
    f_sem = extract_semantic_color_and_truck_discriminators(cleaned_bgr, gray)
    f_digit = extract_inner_digit_and_topology_features(gray)

    feature_vector = np.concatenate([
        f_global_hog,
        f_inner_hog,
        f_color,
        f_sem,
        f_digit,
    ]).astype(np.float32)
    return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)
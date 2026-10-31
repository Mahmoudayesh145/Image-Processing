"""
model3/preprocessing.py
================================================================================
Advanced Classical Preprocessing Pipeline for Model 3.
All professional techniques from Model 2 plus optimized buffers for:
  1. Safe image loading (Unicode / Arabic paths).
  2. Aspect-preserving symmetric letterbox padding.
  3. High-resolution 96x96 working canvas.
  4. CLAHE contrast equalization on LAB L-channel.
  5. Bilateral edge-preserving smoothing.
  6. High-pass unsharp masking for digit sharpness.
  7. Multi-scale inner ROI extraction (32x32 & 64x64 buffers in BGR, Gray, V-channel).
"""

import pathlib
from typing import Dict, Optional, Tuple
import cv2
import numpy as np


# ==============================================================================
# 1. SAFE IMAGE LOADING
# ==============================================================================
def load_image(path: str) -> Optional[np.ndarray]:
    """
    Loads an image safely from disk as 3-channel BGR uint8.
    Guarantees zero crashes on Windows paths containing non-ASCII / Arabic text.
    """
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    file_bytes = np.fromfile(str(p), dtype=np.uint8)
    if file_bytes.size == 0:
        return None
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img


# ==============================================================================
# 2. OPTIONAL SIGN LOCALIZATION (HSV COLOR DETECTION)
# ==============================================================================
def localize_sign(image_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Finds the bounding box (x, y, w, h) of a traffic sign using HSV color masks.
    """
    h, w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Red hue wraps around 0 and 180 in OpenCV HSV
    red1 = cv2.inRange(hsv, np.array([0, 50, 40]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([165, 50, 40]), np.array([180, 255, 255]))
    mask_red = cv2.bitwise_or(red1, red2)

    # Blue hue for mandatory signs (Class 4: Go Straight)
    mask_blue = cv2.inRange(hsv, np.array([100, 50, 40]), np.array([135, 255, 255]))
    combined_mask = cv2.bitwise_or(mask_red, mask_blue)

    # Morphological close to bridge dashed sign borders
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    best_area = 0.0

    total_area = float(h * w)
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        area = float(bw * bh)
        aspect = float(bw) / float(bh) if bh > 0 else 0.0

        if 0.15 <= (area / total_area) <= 0.95 and 0.70 <= aspect <= 1.40:
            if area > best_area:
                best_area = area
                best_box = (x, y, bw, bh)

    return best_box


# ==============================================================================
# 3. ASPECT-RATIO PRESERVING LETTERBOX PADDING
# ==============================================================================
def pad_to_square(image: np.ndarray) -> np.ndarray:
    """
    Pads non-square images symmetrically using replicated border pixels.
    """
    h, w = image.shape[:2]
    if h == w:
        return image

    if h < w:
        pad_top = (w - h) // 2
        pad_bottom = w - h - pad_top
        return cv2.copyMakeBorder(image, pad_top, pad_bottom, 0, 0, cv2.BORDER_REPLICATE)
    else:
        pad_left = (h - w) // 2
        pad_right = h - w - pad_left
        return cv2.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv2.BORDER_REPLICATE)


# ==============================================================================
# 4. CONTRAST EQUALIZATION (CLAHE ON LAB L-CHANNEL)
# ==============================================================================
def apply_clahe(image_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """
    Applies CLAHE on the Lightness (L) channel in LAB color space.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)

    return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2BGR)


# ==============================================================================
# 5. EDGE-PRESERVING BILATERAL FILTERING
# ==============================================================================
def apply_bilateral_filter(image_gray: np.ndarray) -> np.ndarray:
    """
    Smooths flat sensor noise while keeping digit and sign edges sharp.
    """
    return cv2.bilateralFilter(image_gray, d=5, sigmaColor=50, sigmaSpace=50)


# ==============================================================================
# 6. HIGH-PASS UNSHARP MASKING
# ==============================================================================
def apply_unsharp_mask(image_gray: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """
    Sharpens character contours using classical unsharp masking.
    """
    blurred = cv2.GaussianBlur(image_gray, (5, 5), 1.5)
    return cv2.addWeighted(image_gray, 1.0 + amount, blurred, -amount, 0)


# ==============================================================================
# 7. INNER DIGIT / SYMBOL ROI EXTRACTION
# ==============================================================================
def extract_inner_roi(image: np.ndarray, crop_ratio: float = 0.60, size: int = 32) -> np.ndarray:
    """
    Crops the central 60% of the image where digits and pictograms live.
    Uses cv2.INTER_AREA interpolation for clean, anti-aliased downsampling.
    """
    h, w = image.shape[:2]
    crop_h, crop_w = int(h * crop_ratio), int(w * crop_ratio)
    y0 = (h - crop_h) // 2
    x0 = (w - crop_w) // 2

    crop = image[y0:y0 + crop_h, x0:x0 + crop_w]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


# ==============================================================================
# 8. MASTER PREPROCESSING PIPELINE
# ==============================================================================
def preprocess_image(image_bgr: np.ndarray, use_localization: bool = False) -> Dict[str, np.ndarray]:
    """
    Full preprocessing pipeline producing standardized buffers for Model 3.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

    current_bgr = image_bgr
    if use_localization:
        box = localize_sign(current_bgr)
        if box is not None:
            x, y, bw, bh = box
            current_bgr = current_bgr[y:y + bh, x:x + bw]

    # Aspect-preserving letterbox padding to square
    img_sq = pad_to_square(current_bgr)

    # 96x96 high-resolution working canvas
    work_bgr = cv2.resize(img_sq, (96, 96), interpolation=cv2.INTER_AREA)

    # LAB CLAHE contrast normalization
    work_enhanced = apply_clahe(work_bgr, clip_limit=2.0)

    # Bilateral smoothing
    work_gray_raw = cv2.cvtColor(work_enhanced, cv2.COLOR_BGR2GRAY)
    work_gray_smooth = apply_bilateral_filter(work_gray_raw)

    # Unsharp masking for character stroke sharpness
    work_gray_final = apply_unsharp_mask(work_gray_smooth, amount=0.5)

    # Standard global 48x48 representations
    bgr_48 = cv2.resize(work_enhanced, (48, 48), interpolation=cv2.INTER_AREA)
    gray_48 = cv2.resize(work_gray_final, (48, 48), interpolation=cv2.INTER_AREA)
    hsv_48 = cv2.cvtColor(bgr_48, cv2.COLOR_BGR2HSV)

    # Inner symbol crops
    inner_gray_32 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=32)
    inner_bgr_32 = extract_inner_roi(work_enhanced, crop_ratio=0.60, size=32)

    # High-resolution 64x64 crops on V-channel and Gray
    v_channel_96 = np.max(work_enhanced, axis=2).astype(np.uint8)
    inner_v_64 = extract_inner_roi(v_channel_96, crop_ratio=0.60, size=64)
    inner_gray_64 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=64)
    inner_bgr_64 = extract_inner_roi(work_enhanced, crop_ratio=0.60, size=64)

    return {
        "bgr": bgr_48,
        "gray": gray_48,
        "hsv": hsv_48,
        "inner_gray": inner_gray_32,
        "inner_bgr": inner_bgr_32,
        "inner_v_hr": inner_v_64,
        "inner_gray_hr": inner_gray_64,
        "inner_bgr_hr": inner_bgr_64,
        "inner_roi_gray": inner_gray_32,
        "inner_roi_bgr": inner_bgr_32,
        "inner_roi_v_hr": inner_v_64,
        "inner_roi_gray_hr": inner_gray_64,
    }


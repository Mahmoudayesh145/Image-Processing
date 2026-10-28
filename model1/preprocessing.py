"""
Student-Friendly Preprocessing Pipeline (Version 3).
All professional techniques from src/preprocessing.py written in simple, readable code.
Every line uses standard OpenCV/NumPy that can be defended line-by-line in an oral exam.

Core Steps:
  1. load_image: Safely loads BGR images from non-ASCII/Arabic Windows paths.
  2. localize_sign: Optional classical HSV color detector for sign bounding boxes.
  3. pad_to_square: Letterbox padding with replicated border to preserve 1:1 aspect ratio.
  4. High-Res Working Canvas (96x96): Enhances details before cropping inner glyphs.
  5. apply_clahe: Equalizes contrast on LAB L-channel (fixes shadows without color shifts).
  6. apply_bilateral_filter: Edge-preserving smoothing (denoises without blurring edges).
  7. apply_unsharp_mask: Sharpens high-frequency gradients on digit contours.
  8. extract_inner_roi: Extracts 32x32 symbol crops and 64x64 V-channel digit crops.
"""

from typing import Dict, Optional, Tuple
import pathlib
import cv2
import numpy as np


# ==============================================================================
# 1. SAFE IMAGE LOADING
# ==============================================================================
def load_image(path: str) -> Optional[np.ndarray]:
    """
    Loads an image safely from disk as 3-channel BGR uint8.
    Why: Standard cv2.imread fails on Windows paths containing non-ASCII or Arabic text.
    np.fromfile + cv2.imdecode reads raw bytes first, guaranteeing zero crashes.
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
    Why: Red masks capture speed limit & truck borders; Blue mask captures mandatory signs.
    Morphology closes small gaps, and we select the largest contour with aspect ratio ~ 1.0.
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

        # Sign must occupy reasonable frame area and have near-square aspect ratio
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
    Why: Traffic signs are circles or equilateral triangles. Direct resizing
    stretches the geometry and distorts HOG gradient orientations.
    Replicating border pixels avoids creating artificial sharp edges.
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
    Why: Equalizes harsh shadows and glare without altering chromatic colors (A and B).
    Standard RGB histogram equalization causes severe unnatural color shifts.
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
    Why: Standard Gaussian blur softens character edges. Bilateral filtering weights
    both spatial distance and intensity differences, preserving edge boundaries.
    """
    return cv2.bilateralFilter(image_gray, d=5, sigmaColor=50, sigmaSpace=50)


# ==============================================================================
# 6. HIGH-PASS UNSHARP MASKING
# ==============================================================================
def apply_unsharp_mask(image_gray: np.ndarray, amount: float = 0.5) -> np.ndarray:
    """
    Sharpens character contours using classical unsharp masking:
      Sharpened = Original + amount * (Original - GaussianBlur)
    Why: Restores high-frequency edge gradients blurred by low-resolution cameras.
    Makes the delicate loop differences in '2' vs '3' much sharper.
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
    Why: Removes the outer border ring so features focus on the inner characters.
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
    Full student-friendly preprocessing pipeline.
    Combines all professional techniques in a clear, linear flow:
      1. Optional sign localization
      2. Aspect-preserving letterbox padding
      3. 96x96 high-resolution working canvas
      4. LAB CLAHE contrast enhancement
      5. Bilateral edge-preserving denoising
      6. Unsharp masking to crisp up character edges
      7. Dual spatial outputs (global 48x48 + inner 32x32 & 64x64 ROIs)

    Returns dictionary with all required buffers:
      - 'bgr': 48x48 color image
      - 'gray': 48x48 denoised & sharpened grayscale
      - 'hsv': 48x48 HSV image for color histograms
      - 'inner_gray': 32x32 center symbol crop
      - 'inner_bgr': 32x32 center color crop
      - 'inner_v_hr': 64x64 high-resolution Value channel crop (stops red border ring leakage!)
    """
    # 0. Safety check & channel normalization (Gray / BGRA -> BGR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or invalid.")
    if image_bgr.ndim == 2:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.ndim == 3 and image_bgr.shape[2] == 4:
        image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)

    # 1. Optional Sign Localization
    current_bgr = image_bgr
    if use_localization:
        box = localize_sign(current_bgr)
        if box is not None:
            x, y, bw, bh = box
            current_bgr = current_bgr[y:y + bh, x:x + bw]

    # 2. Aspect-preserving padding to make square
    img_sq = pad_to_square(current_bgr)

    # 3. High-Resolution Working Canvas (96x96)
    # Processing at 96x96 preserves fine digit stroke details for the inner crops
    work_bgr = cv2.resize(img_sq, (96, 96), interpolation=cv2.INTER_AREA)

    # 4. Enhance contrast with CLAHE on LAB L-channel
    work_enhanced = apply_clahe(work_bgr, clip_limit=2.0)

    # 5. Convert to Grayscale & Bilateral Denoising
    work_gray_raw = cv2.cvtColor(work_enhanced, cv2.COLOR_BGR2GRAY)
    work_gray_smooth = apply_bilateral_filter(work_gray_raw)

    # 6. Sharpen character edges with Unsharp Masking
    work_gray_final = apply_unsharp_mask(work_gray_smooth, amount=0.5)

    # 7. Global 48x48 canonical representations (INTER_AREA for clean decimation)
    bgr_48 = cv2.resize(work_enhanced, (48, 48), interpolation=cv2.INTER_AREA)
    gray_48 = cv2.resize(work_gray_final, (48, 48), interpolation=cv2.INTER_AREA)
    # Compute HSV directly on canonical 48x48 BGR to prevent circular hue distortion
    hsv_48 = cv2.cvtColor(bgr_48, cv2.COLOR_BGR2HSV)

    # 8. Inner 32x32 symbol crops (derived from high-res 96x96 buffer)
    inner_gray_32 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=32)
    inner_bgr_32 = extract_inner_roi(work_enhanced, crop_ratio=0.60, size=32)

    # 9. High-resolution 64x64 center crop on the V (Value/Brightness) channel
    # In HSV: V = max(R, G, B). Red border ring (255, 0, 0) and white disc both have V=255.
    # Black digits have V <= 50. This isolates the digits and completely ignores the red border!
    v_channel_96 = np.max(work_enhanced, axis=2).astype(np.uint8)
    inner_v_64 = extract_inner_roi(v_channel_96, crop_ratio=0.60, size=64)
    inner_gray_64 = extract_inner_roi(work_gray_final, crop_ratio=0.60, size=64)

    return {
        "bgr": bgr_48,
        "gray": gray_48,
        "hsv": hsv_48,
        "inner_gray": inner_gray_32,
        "inner_bgr": inner_bgr_32,
        "inner_v_hr": inner_v_64,
        # Full aliases for 100% interoperability with professional src/features.py
        "inner_roi_gray": inner_gray_32,
        "inner_roi_bgr": inner_bgr_32,
        "inner_roi_v_hr": inner_v_64,
        "inner_roi_gray_hr": inner_gray_64,
    }

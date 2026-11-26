"""
preprocessing.py — Model 3 Classical Preprocessing Pipeline (Root Entry Point).
================================================================================
Re-exports all preprocessing routines from model3.preprocessing:
  - load_image: Unicode/Arabic path safe loader (np.fromfile + cv2.imdecode)
  - clean_sensor_and_scanlines: Periodic scanline & isolated salt-and-pepper repair
  - clean_occlusions: Surgical HSV foliage & magenta graffiti Telea inpainting
  - color_balance_gray_world: Chromatic lighting cast neutralization
  - pad_to_square: Aspect-ratio preserving symmetric border padding
  - preprocess_image: Canonical noise-aware multi-view & high-pass buffer generator
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.preprocessing import *
from model3.preprocessing import (
    load_image,
    localize_sign,
    clean_sensor_and_scanlines,
    clean_occlusions,
    color_balance_gray_world,
    pad_to_square,
    apply_clahe,
    apply_bilateral_filter,
    apply_unsharp_mask,
    extract_inner_roi,
    preprocess_image,
)

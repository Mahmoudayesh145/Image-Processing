"""
preprocessing.py — Model 3 Classical Preprocessing Pipeline (Root Entry Point).
================================================================================
Re-exports all preprocessing routines from model3.preprocessing:
  - load_image: Unicode/Arabic path safe loader (np.fromfile + cv2.imdecode)
  - surgical_inpaint_leaves_and_graffiti: Fast Marching Method (Telea) foliage/graffiti inpainting
  - letterbox_aspect: Aspect-ratio preserving reflection-padded letterboxing
  - illumination_normalize_64: Gray-world + percentile contrast stretch + adaptive gamma
  - preprocess_image: Canonical multi-view buffer generator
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
    preprocess_image,
    surgical_inpaint_leaves_and_graffiti,
    letterbox_aspect,
    illumination_normalize_64,
)

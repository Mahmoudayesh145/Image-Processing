"""
augment_dataset.py — Model 3 Dual-Regime Augmentation Generator (Root Entry Point).
================================================================================
Generates training-set-isolated mild scale/jitter and heavy physical stress augmentations.
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.augment_dataset import *
from model3.augment_dataset import build_and_cache_augmented_dataset

if __name__ == "__main__":
    build_and_cache_augmented_dataset(force=True)

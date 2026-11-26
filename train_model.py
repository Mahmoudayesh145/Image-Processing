"""
train_model.py — Model 3 Training & Calibration Pipeline (Root Entry Point).
================================================================================
Direct root execution:
  python train_model.py

Trains and exports the 5-branch 7,876-D Model 3 specialist ensemble on CPU (< 80 MB).
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.train_model import (
    train_model3,
    make_primary_specialist,
    make_speed_specialist,
    make_tree_primary_specialist,
    make_tree_speed_specialist,
)

if __name__ == "__main__":
    train_model3()

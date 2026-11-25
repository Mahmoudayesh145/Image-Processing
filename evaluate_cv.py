"""
evaluate_cv.py — Model 3 Leak-Free 5-Fold Stratified Cross-Validation (Root Entry Point).
================================================================================
Direct root execution:
  python evaluate_cv.py
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.evaluate_cv import *
from model3.evaluate_cv import run_cv_evaluation

if __name__ == "__main__":
    run_cv_evaluation()

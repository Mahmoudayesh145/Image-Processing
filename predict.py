"""
predict.py — Official Autograder Entry Point for Traffic Sign Recognition (Model 3).
================================================================================
Autograder Submission Contract (Section 5.3):
  python predict.py --input-dir <path to test images> --output-csv predictions.csv

Processes all .png files using Model 3 (7,876-Dimensional 5-Branch Multi-View Specialist Pipeline).
Completely self-contained: Pure OpenCV (cv2) and scikit-learn (zero deep learning, zero skimage).
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.predict import main

if __name__ == "__main__":
    main()

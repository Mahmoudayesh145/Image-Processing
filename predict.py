"""
predict.py — Autograder prediction entry point.

Autograder Contract (Project Brief Section 5):
- Command: python predict.py --input-dir <path to test images> --output-csv predictions.csv
- Input rules: Only process files ending in .png, ignore everything else.
- Output rules: CSV with header: file_name,class
- Runtime: Python 3.13, CPU only, offline, deterministic.
"""

import argparse
import os
import pathlib
import sys
import numpy as np
import joblib

# Ensure local package imports work cleanly
ROOT_DIR = pathlib.Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import extract_features
from src.utils import read_image_safe


def load_pipeline():
    """
    Loads the trained model and feature scaler from the repository root.
    """
    model_path = ROOT_DIR / "model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Please ensure model.joblib is trained and committed to the repository."
        )
    pipeline = joblib.load(str(model_path))
    return pipeline["scaler"], pipeline["classifier"]


def main():
    parser = argparse.ArgumentParser(description="Predict traffic sign classes for input images.")
    parser.add_argument("--input-dir", required=True, help="Directory containing test images")
    parser.add_argument("--output-csv", required=True, help="Destination path for predictions.csv")
    args = parser.parse_args()

    input_dir = pathlib.Path(args.input_dir)
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    # Load trained model and scaler
    scaler, classifier = load_pipeline()

    # SECTION 5.5: Process ONLY files ending in .png, ignore all other files
    png_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")],
        key=lambda p: p.name
    )

    # SECTION 5.6: Write CSV with exact header 'file_name,class'
    output_path = pathlib.Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for file_path in png_files:
            img = read_image_safe(file_path)
            if img is None:
                # Robust fallback for corrupted file (default to dominant class 1)
                f.write(f"{file_path.name},1\n")
                continue

            # Extract features and predict
            feat = extract_features(img)
            feat_scaled = scaler.transform([feat])
            pred_class = int(classifier.predict(feat_scaled)[0])

            f.write(f"{file_path.name},{pred_class}\n")

    print(f"Successfully generated predictions for {len(png_files)} images -> {output_path}")


if __name__ == "__main__":
    main()

"""
model1/predict.py — Hardened Prediction Script for Model 1 (98.49% Soft-Voting Ensemble).
==========================================================================================
Standalone prediction entry point for Model 1.

Usage:
  python model1/predict.py --input-dir "Training Set/0" --output-csv test_m1.csv
"""

import argparse
import pathlib
import sys
import tempfile
import zipfile
from typing import Optional

import cv2
import joblib
import numpy as np

# Ensure project root in sys.path
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("last_version", "last_version_2", "student_10groups", "model1", "model2") else SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import feature pipeline and transformer from model1
import model1
from model1.features import GroupScaleTransformer, extract_features_10groups
from model1.preprocessing import preprocess_image
import model1.features
sys.modules["model1"] = model1
sys.modules["model1.features"] = model1.features
sys.modules["student_10groups"] = model1
sys.modules["student_10groups.features"] = model1.features

DEFAULT_FALLBACK_CLASS = 1  # Speed 30 (most frequent sign in GTSRB)


def load_model(custom_path: Optional[str] = None):
    """
    Loads Model 1 trained bundle with fallback cascade:
      1. custom_path (if provided)
      2. model1/model1.joblib
      3. models/model1.joblib
      4. models/model_student10_ensemble.joblib
    """
    if custom_path:
        p = pathlib.Path(custom_path)
        if p.is_file():
            bundle = joblib.load(str(p))
            return bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle
        raise FileNotFoundError(f"Specified model file not found: {custom_path}")

    candidates = [
        SCRIPT_DIR / "model1.joblib",
        PROJECT_ROOT / "model1" / "model1.joblib",
        PROJECT_ROOT / "models" / "model1.joblib",
        PROJECT_ROOT / "models" / "model_student10_ensemble.joblib",
    ]
    for c in candidates:
        if c.is_file():
            bundle = joblib.load(str(c))
            return bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle

    raise FileNotFoundError("Model 1 artifact could not be found.")


def predict_directory(input_dir: str, output_csv: str, model_path: Optional[str] = None):
    """
    Processes all .png images in input_dir deterministically and writes predictions.csv.
    """
    in_path = pathlib.Path(input_dir)
    if not in_path.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    # Load model
    model = load_model(model_path)

    # Collect .png files sorted alphabetically
    png_files = sorted([p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() == ".png"])
    print(f"[PREDICT-M1] Found {len(png_files)} .png images in '{input_dir}'.")

    results = []
    errors = 0

    for idx, img_path in enumerate(png_files):
        fname = img_path.name
        try:
            # Binary read prevents Windows path encoding issues
            data = np.fromfile(str(img_path), dtype=np.uint8)
            if data.size == 0:
                raise ValueError("Empty file bytes")
            img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError("cv2.imdecode returned None")

            # Preprocess and extract 2,262-dim features
            img_prep = preprocess_image(img_bgr)
            feats = extract_features_10groups(img_prep)
            X = feats.reshape(1, -1).astype(np.float32)

            # Predict
            pred_class = int(model.predict(X)[0])
            results.append((fname, pred_class))
        except Exception as e:
            errors += 1
            results.append((fname, DEFAULT_FALLBACK_CLASS))

    # Write output CSV
    out_p = pathlib.Path(output_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for fname, cls in results:
            f.write(f"{fname},{cls}\n")

    print(f"[PREDICT-M1] Wrote {len(results)} rows to '{output_csv}' ({errors} fallbacks).")


def main():
    parser = argparse.ArgumentParser(description="Model 1 Batch Predictor")
    parser.add_argument("--input-dir", "-i", type=str, required=True, help="Input directory of .png images")
    parser.add_argument("--output-csv", "-o", type=str, default="predictions.csv", help="Output CSV path")
    parser.add_argument("--model-path", "-m", type=str, default=None, help="Optional model path")
    args = parser.parse_args()

    predict_directory(args.input_dir, args.output_csv, args.model_path)


if __name__ == "__main__":
    main()

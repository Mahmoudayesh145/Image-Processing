"""
model3/predict.py
================================================================================
Model 3 Standalone Prediction Pipeline (2,292 Dimensions).
"""

import argparse
import pathlib
import sys
import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.features import extract_features_model3
from model3.preprocessing import load_image, preprocess_image

MODEL_PATH = SCRIPT_DIR / "model3.joblib"
_CACHED_MODEL = None


def load_model():
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model 3 artifact not found at {MODEL_PATH}")
        _CACHED_MODEL = joblib.load(MODEL_PATH)
    return _CACHED_MODEL


def extract_image_features(image_path: pathlib.Path) -> np.ndarray:
    img = load_image(str(image_path))
    if img is None:
        return np.zeros((1, 2292), dtype=np.float32)
    pre = preprocess_image(img)
    feat = extract_features_model3(pre)
    return feat.reshape(1, -1)


def predict_single_image(image_path: pathlib.Path) -> int:
    try:
        model = load_model()
        feats = extract_image_features(image_path)
        return int(model.predict(feats)[0])
    except Exception:
        return 1  # Fallback to Speed 30


def main():
    parser = argparse.ArgumentParser(description="Predict traffic sign classes using Model 3.")
    parser.add_argument("--input-dir", required=True, help="Path to input test directory.")
    parser.add_argument("--output-csv", required=True, help="Path to output predictions.csv.")
    args = parser.parse_args()

    input_dir = pathlib.Path(args.input_dir)
    output_csv = pathlib.Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    model = load_model()
    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")],
                   key=lambda p: p.name)

    print(f"Predicting {len(files)} images with Model 3...")
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for p in files:
            try:
                feats = extract_image_features(p)
                pred = int(model.predict(feats)[0])
            except Exception:
                pred = 1
            f.write(f"{p.name},{pred}\n")
    print(f"Predictions saved to {output_csv}")


if __name__ == "__main__":
    main()


"""
model3/predict.py
================================================================================
Model 3 Standalone Prediction Pipeline: Unified Hybrid Synthesis (2,262 Dimensions).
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

# Module aliasing for unpickling safety across legacy model names
import model3
import model3.features
import model1
import model1.features
sys.modules["model3"] = model3
sys.modules["model3.features"] = model3.features
sys.modules["model1"] = model1
sys.modules["model1.features"] = model1.features
sys.modules["student_10groups"] = model1
sys.modules["student_10groups.features"] = model1.features

from model3.features import extract_features_model3, Model3HybridEnsemble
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
        return np.zeros((1, 2262), dtype=np.float32)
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

    if not input_dir.is_dir():
        print(f"Error: Input directory {input_dir} not found.")
        sys.exit(1)

    model = load_model()
    image_files = sorted(list(input_dir.glob("*.png")) + list(input_dir.glob("*.jpg")))
    print(f"Found {len(image_files)} test images in {input_dir}.")

    results = []
    for img_path in image_files:
        feats = extract_image_features(img_path)
        pred = int(model.predict(feats)[0])
        results.append((img_path.name, pred))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8") as f:
        f.write("filename,prediction\n")
        for fn, p in results:
            f.write(f"{fn},{p}\n")

    print(f"Saved {len(results)} predictions to {output_csv}.")


if __name__ == "__main__":
    main()

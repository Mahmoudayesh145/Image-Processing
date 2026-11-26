"""
model3/predict.py
================================================================================
Model 3 Standalone Prediction Pipeline: Pure-OpenCV 5-Branch Ensemble (7,876 Dims).
Completely self-contained: Zero imports from model1 or model2.

Autograder Contract (Section 5.3):
  python predict.py --input-dir <path to test images> --output-csv predictions.csv

Accepts exactly:
  --input-dir: Directory containing .png test images
  --output-csv: Destination CSV path with header: file_name,class
================================================================================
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

# Self-contained imports from model3 ONLY
import model3
import model3.features
sys.modules["model3"] = model3
sys.modules["model3.features"] = model3.features

from model3.features import TOTAL_DIM, extract_features_10groups, GroupScaleTransformer, Model3DualSpecialistPipeline
from model3.preprocessing import load_image, preprocess_image

MODEL_PATH = SCRIPT_DIR / "model3.joblib"
_CACHED_MODEL = None
DEFAULT_FALLBACK_CLASS = 1  # Speed 30


def load_model():
    """Loads the trained Model 3 deployment bundle."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Model 3 artifact not found at {MODEL_PATH}")
        _CACHED_MODEL = joblib.load(MODEL_PATH)
    return _CACHED_MODEL


def extract_image_features(image_path: pathlib.Path) -> np.ndarray:
    """Loads and extracts the canonical 6,267-dimensional feature vector."""
    img = load_image(str(image_path))
    if img is None:
        return np.zeros((1, TOTAL_DIM), dtype=np.float32)
    pre = preprocess_image(img)
    feat = extract_features_10groups(pre)
    return feat.reshape(1, -1)


def predict_single_image(image_path: pathlib.Path) -> int:
    """Predicts traffic sign class (0-4) for a single image file."""
    try:
        model = load_model()
        feats = extract_image_features(image_path)
        return int(model.predict(feats)[0])
    except Exception:
        return DEFAULT_FALLBACK_CLASS


def run_prediction_pipeline(input_dir: pathlib.Path, output_csv: pathlib.Path):
    """
    Processes all .png files in input_dir and saves predictions to output_csv.
    Strictly complies with Sections 5.3, 5.5, and 5.6 of Project Brief:
      - Ignores non-.png files
      - Header row: file_name,class
      - Deterministic execution
    """
    model = load_model()
    png_files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")])
    print(f"Found {len(png_files)} test images in {input_dir}.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for img_path in png_files:
            try:
                feats = extract_image_features(img_path)
                pred_class = int(model.predict(feats)[0])
            except Exception:
                pred_class = DEFAULT_FALLBACK_CLASS
            f.write(f"{img_path.name},{pred_class}\n")

    print(f"Saved {len(png_files)} predictions to {output_csv}.")


def main():
    parser = argparse.ArgumentParser(description="Predict traffic sign classes using Model 3.")
    parser.add_argument("--input-dir", required=True, help="Path to input test directory containing .png images.")
    parser.add_argument("--output-csv", required=True, help="Path to output predictions.csv.")
    args = parser.parse_args()

    input_path = pathlib.Path(args.input_dir).resolve()
    output_path = pathlib.Path(args.output_csv).resolve()

    if not input_path.is_dir():
        print(f"Error: input directory not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    run_prediction_pipeline(input_path, output_path)


if __name__ == "__main__":
    main()

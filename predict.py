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
import importlib.util
import pathlib
import sys
import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent

# This checkout may contain the contents of the ``model3`` package directly
# (features.py, preprocessing.py, and __init__.py at the project root). Create
# the package under its canonical name so joblib can resolve the module paths
# stored in model3.joblib (for example, ``model3.features``).
if "model3" not in sys.modules:
    package_init = SCRIPT_DIR / "__init__.py"
    package_spec = importlib.util.spec_from_file_location(
        "model3",
        package_init,
        submodule_search_locations=[str(SCRIPT_DIR)],
    )
    if package_spec is None or package_spec.loader is None:
        raise ImportError(f"Could not initialize model3 package from {SCRIPT_DIR}")
    model3 = importlib.util.module_from_spec(package_spec)
    sys.modules["model3"] = model3
    package_spec.loader.exec_module(model3)

import model3.features
import model3.preprocessing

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
        model = joblib.load(MODEL_PATH)
        # Avoid per-call joblib worker dispatch overhead in single-CPU/non-root containers
        branch_tree = getattr(model, "branch_tree", None)
        et_est = getattr(branch_tree, "et_", None)
        if et_est is not None and hasattr(et_est, "n_jobs"):
            et_est.n_jobs = 1
        _CACHED_MODEL = model
    return _CACHED_MODEL


def extract_image_features_or_none(image_path: pathlib.Path):
    """Loads an image and extracts its 7,876-dimensional feature vector, or None if unreadable."""
    img = load_image(str(image_path))
    if img is None:
        return None
    pre = preprocess_image(img)
    return extract_features_10groups(pre)


def extract_image_features(image_path: pathlib.Path) -> np.ndarray:
    """Loads and extracts the canonical 7,876-dimensional feature vector."""
    feat = extract_image_features_or_none(image_path)
    if feat is None:
        return np.zeros((1, TOTAL_DIM), dtype=np.float32)
    return feat.reshape(1, -1)


def predict_single_image(image_path: pathlib.Path) -> int:
    """Predicts traffic sign class (0-4) for a single image file."""
    try:
        model = load_model()
        feat = extract_image_features_or_none(image_path)
        if feat is None:
            return DEFAULT_FALLBACK_CLASS
        return int(model.predict(feat.reshape(1, -1))[0])
    except Exception:
        return DEFAULT_FALLBACK_CLASS


def run_prediction_pipeline(input_dir: pathlib.Path, output_csv: pathlib.Path):
    """
    Processes all .png files in input_dir and saves predictions to output_csv.
    Strictly complies with Sections 5.3, 5.5, and 5.6 of Project Brief:
      - Ignores non-.png files
      - Header row: file_name,class
      - Deterministic execution with fallback Class 1 on unreadable/corrupt images
    """
    model = load_model()
    png_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.name.lower().endswith(".png")],
        key=lambda p: p.name,
    )
    print(f"Found {len(png_files)} test images in {input_dir}.")

    preds = [DEFAULT_FALLBACK_CLASS] * len(png_files)
    valid_indices = []
    valid_feats = []
    for idx, img_path in enumerate(png_files):
        try:
            feat = extract_image_features_or_none(img_path)
            if feat is not None and feat.shape == (TOTAL_DIM,):
                valid_indices.append(idx)
                valid_feats.append(feat)
        except Exception:
            preds[idx] = DEFAULT_FALLBACK_CLASS

    batch_size = 128
    for start in range(0, len(valid_indices), batch_size):
        b_idx = valid_indices[start:start + batch_size]
        b_x = np.vstack(valid_feats[start:start + batch_size])
        try:
            b_preds = model.predict(b_x)
            for pos, lbl in zip(b_idx, b_preds):
                preds[pos] = int(lbl)
        except Exception:
            for pos, feat in zip(b_idx, valid_feats[start:start + batch_size]):
                try:
                    preds[pos] = int(model.predict(feat.reshape(1, -1))[0])
                except Exception:
                    preds[pos] = DEFAULT_FALLBACK_CLASS

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for img_path, pred_class in zip(png_files, preds):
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

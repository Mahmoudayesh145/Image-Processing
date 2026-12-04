"""
predict.py — Official Autograder Entry Point for Traffic Sign Recognition (Model 3).
================================================================================
Autograder Contract (Section 5.3):
  python predict.py --input-dir <path to test images> --output-csv predictions.csv

Accepts exactly:
  --input-dir: Directory containing test images (.png, .jpg, etc.)
  --output-csv: Destination CSV path with header: file_name,class
================================================================================
"""

import argparse
import pathlib
import sys
import types
import cv2
import joblib
import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

# Dynamic module registration for pickle unpickling compatibility
import features
import preprocessing

m3 = types.ModuleType("model3")
m3.features = features
m3.preprocessing = preprocessing
sys.modules["model3"] = m3
sys.modules["model3.features"] = features
sys.modules["model3.preprocessing"] = preprocessing

from features import TOTAL_DIM, extract_features_10groups, GroupScaleTransformer, Model3DualSpecialistPipeline
from preprocessing import load_image, preprocess_image

_CACHED_MODEL = None
DEFAULT_FALLBACK_CLASS = 1  # Speed 30 (most frequent traffic sign class)


def find_model_path() -> pathlib.Path:
    """Finds the trained model artifact."""
    candidates = [
        SCRIPT_DIR / "model3.joblib",
        SCRIPT_DIR / "model.joblib",
        SCRIPT_DIR / "model3" / "model3.joblib",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Model artifact not found in candidates: {[str(c) for c in candidates]}")


def load_model():
    """Loads the trained Model 3 deployment bundle."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        model_path = find_model_path()
        model = joblib.load(model_path)
        # Avoid per-call joblib worker dispatch overhead in single-CPU/non-root containers
        branch_tree = getattr(model, "branch_tree", None)
        et_est = getattr(branch_tree, "et_", None)
        if et_est is not None and hasattr(et_est, "n_jobs"):
            et_est.n_jobs = 1
        _CACHED_MODEL = model
    return _CACHED_MODEL


def extract_image_features_or_none(image_path: pathlib.Path):
    """Loads an image and extracts its 11,922-dimensional feature vector, or None if unreadable."""
    try:
        img = load_image(str(image_path))
        if img is None:
            return None
        pre = preprocess_image(img)
        return extract_features_10groups(pre)
    except Exception:
        return None


def run_prediction_pipeline(input_dir: pathlib.Path, output_csv: pathlib.Path):
    """
    Processes all image files in input_dir and saves predictions to output_csv.
    Strictly complies with Sections 5.3, 5.5, and 5.6 of Project Brief:
      - Valid image extensions: .png, .jpg, .jpeg, .bmp, .tif, .tiff, .webp
      - Header row: file_name,class
      - Deterministic execution with fallback Class 1 on unreadable/corrupt images
    """
    model = load_model()

    valid_exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    image_files = sorted(
        [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts],
        key=lambda p: p.name,
    )

    print(f"Found {len(image_files)} test images in {input_dir}.")

    preds = [DEFAULT_FALLBACK_CLASS] * len(image_files)
    valid_indices = []
    valid_feats = []

    for idx, img_path in enumerate(image_files):
        try:
            feat = extract_image_features_or_none(img_path)
            if feat is not None and feat.shape == (TOTAL_DIM,):
                valid_indices.append(idx)
                valid_feats.append(feat)
        except Exception:
            preds[idx] = DEFAULT_FALLBACK_CLASS

    batch_size = 128
    for start in range(0, len(valid_indices), batch_size):
        b_idx = valid_indices[start : start + batch_size]
        b_x = np.vstack(valid_feats[start : start + batch_size])
        try:
            b_preds = model.predict(b_x)
            for pos, lbl in zip(b_idx, b_preds):
                preds[pos] = int(lbl)
        except Exception:
            for pos, feat in zip(b_idx, valid_feats[start : start + batch_size]):
                try:
                    preds[pos] = int(model.predict(feat.reshape(1, -1))[0])
                except Exception:
                    preds[pos] = DEFAULT_FALLBACK_CLASS

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for img_path, pred_class in zip(image_files, preds):
            f.write(f"{img_path.name},{pred_class}\n")

    print(f"Saved {len(image_files)} predictions to {output_csv}.")


def main():
    parser = argparse.ArgumentParser(description="Predict traffic sign classes using Model 3.")
    parser.add_argument("--input-dir", required=True, help="Path to input test directory containing images.")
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

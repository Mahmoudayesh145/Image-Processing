"""
predict.py — Final Hardened Prediction Script (Task 8).
========================================================
Official autograder entry point for Traffic Sign Recognition.

Key Requirements Enforced:
  1. Entry point: python predict.py --input-dir <dir> --output-csv predictions.csv
  2. Processes ONLY files ending in .png (case-insensitive .png).
  3. Output header: file_name,class (one row per png, filename only, integer label 0-4).
  4. Fully deterministic: sorted filenames, deterministic preprocessing & feature extraction.
  5. Robust error handling: try/except per image writes fallback class 1 (Speed 30)
     for corrupt/unreadable files, ensuring complete CSV with zero missing rows.
  6. Clean relative paths; optional --model-path with working default.
  7. Dependencies strictly pinned to numpy, cv2, sklearn, joblib.

Usage:
  python predict.py --input-dir "Test Set" --output-csv predictions.csv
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
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("last_version", "student_10groups") else SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Import feature pipeline and transformer with cross-version compatibility
try:
    import model2
    from model2.features import GroupScaleTransformer, extract_features_10groups
    from model2.preprocessing import preprocess_image
    import model2.features
    sys.modules["model2"] = model2
    sys.modules["model2.features"] = model2.features
    sys.modules["last_version_2"] = model2
    sys.modules["last_version_2.features"] = model2.features
    sys.modules["last_version"] = model2
    sys.modules["last_version.features"] = model2.features
except ImportError:
    from last_version.features import GroupScaleTransformer, extract_features_10groups
    from last_version.preprocessing import preprocess_image

# Alias model1 for pickled pipelines
try:
    import model1
    import model1.features
    sys.modules["model1"] = model1
    sys.modules["model1.features"] = model1.features
    sys.modules["student_10groups"] = model1
    sys.modules["student_10groups.features"] = model1.features
except ImportError:
    pass

DEFAULT_FALLBACK_CLASS = 1  # Speed 30 (most frequent sign in GTSRB)


def load_model(custom_path: Optional[str] = None):
    """
    Loads trained model bundle with fallback cascade:
      1. custom_path (if provided)
      2. models/model2.joblib (Champion leak-free CV model)
      3. model2/model2.joblib
      4. models/model_student10.joblib
      5. models/model1.joblib (Model 1 98.49% ensemble)
      6. root model.zip (for autograder zip submissions)
    """
    # 1. Custom path
    if custom_path:
        p = pathlib.Path(custom_path)
        if p.is_file():
            bundle = joblib.load(str(p))
            return bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle
        raise FileNotFoundError(f"Specified model file not found: {custom_path}")

    # 2. Default model path
    candidates = [
        PROJECT_ROOT / "models" / "model2.joblib",
        PROJECT_ROOT / "model2" / "model2.joblib",
        PROJECT_ROOT / "models" / "model_student10.joblib",
        PROJECT_ROOT / "models" / "model_student10_last_version_2.joblib",
        PROJECT_ROOT / "models" / "model1.joblib",
        PROJECT_ROOT / "model1" / "model1.joblib",
        PROJECT_ROOT / "models" / "model_student10_ensemble.joblib",
        SCRIPT_DIR / "models" / "model_student10.joblib",
    ]
    for c in candidates:
        if c.is_file():
            bundle = joblib.load(str(c))
            return bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle

    # 3. Model.zip fallback
    zipped = PROJECT_ROOT / "model.zip"
    if zipped.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            with zipfile.ZipFile(zipped) as zf:
                zf.extractall(tmp)
            found = [p for p in pathlib.Path(tmp).rglob("*")
                     if p.is_file() and p.suffix in (".joblib", ".pkl") and "__MACOSX" not in p.parts]
            if found:
                found.sort(key=lambda p: (len(p.parts), p.name))
                bundle = joblib.load(str(found[0]))
                return bundle["pipeline"] if isinstance(bundle, dict) and "pipeline" in bundle else bundle

    raise FileNotFoundError("Could not find a valid model bundle in models/ or model.zip!")


def extract_image_features(image_path: pathlib.Path) -> Optional[np.ndarray]:
    """Safely loads and extracts 2,262-dimensional feature vector."""
    # Binary read prevents Windows path encoding issues
    data = np.fromfile(str(image_path), dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None

    pre = preprocess_image(img)
    feat = extract_features_10groups(pre)
    return feat.reshape(1, -1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Predict traffic sign classes from a directory of images.")
    parser.add_argument("--input-dir", required=True, help="Path to input directory containing .png images.")
    parser.add_argument("--output-csv", required=True, help="Path to write the predictions.csv file.")
    parser.add_argument("--model-path", default=None, help="Optional path to model file (.joblib).")
    args = parser.parse_args()

    input_dir = pathlib.Path(args.input_dir)
    output_csv = pathlib.Path(args.output_csv)

    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    # Load model
    model = load_model(args.model_path)

    # Process ONLY .png files, sorted alphabetically for determinism
    png_files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"])

    # Ensure parent output directory exists
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    success_count = 0
    fallback_count = 0

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")

        for p in png_files:
            try:
                feat = extract_image_features(p)
                if feat is not None:
                    pred = int(model.predict(feat)[0])
                    success_count += 1
                else:
                    pred = DEFAULT_FALLBACK_CLASS
                    fallback_count += 1
            except Exception:
                # Never crash the autograder: fallback on unreadable/corrupt files
                pred = DEFAULT_FALLBACK_CLASS
                fallback_count += 1

            f.write(f"{p.name},{pred}\n")

    print(f"[OK] Wrote {len(png_files)} predictions to {output_csv}")
    print(f"     Classified: {success_count} | Fallbacks: {fallback_count}")


if __name__ == "__main__":
    main()
"""
predict.py — Autograder Entry Point for Traffic Sign Recognition
================================================================
Usage:
    python predict.py --input-dir <path to test images> --output-csv predictions.csv

Contract:
- Accepts exactly --input-dir and --output-csv.
- Processes only files ending in .png (sorted by file name).
- Outputs CSV with exact header `file_name,class` and integer labels 0..4.
- Zero-crash guarantee: wraps every image in try/except with majority-class fallback.
- Deterministic, CPU-only, offline, relative-path loading.
"""

import argparse
import pathlib
import sys

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.cascade import load_models, predict_image
from src.config import FALLBACK_CLASS
from src.sanitize import list_png_files, load_and_sanitize_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict traffic sign classes for .png images.")
    parser.add_argument("--input-dir", required=True, help="Directory containing test images (.png)")
    parser.add_argument("--output-csv", required=True, help="Output CSV path (file_name,class)")
    args = parser.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"Input directory not found: {in_dir}"

    bundle = load_models(SCRIPT_DIR / "models")
    fallback_class = int(bundle["meta"]["cfg"].fallback_class) if "meta" in bundle else FALLBACK_CLASS

    png_files = list_png_files(in_dir)
    out_path = pathlib.Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for img_path in png_files:
            label = fallback_class
            try:
                img = load_and_sanitize_image(img_path)
                if img is not None:
                    label = int(predict_image(img, bundle))
            except Exception:
                label = fallback_class
            f.write(f"{img_path.name},{label}\n")

    print(f"predict.py wrote predictions for {len(png_files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()

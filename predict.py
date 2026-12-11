"""
predict.py — Autograder Entry Point for Athena Lite (Simple & Fast Classical Classifier)
========================================================================================
Usage:
    python predict.py --input-dir <path to test images> --output-csv predictions.csv

Contract (Document1_Project_Brief.pdf):
  - 100% Classical CV + ML (zero deep learning, zero neural networks).
  - Processes only .png files (sorted by file_name).
  - Outputs CSV with exact header `file_name,class`.
  - CPU-only, offline, non-root, deterministic.
"""

import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import pathlib
import sys
from typing import List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from src.config import FALLBACK_CLASS
from src.ensemble import load_models, predict_image, predict_proba_batch
from src.sanitize import list_image_files, load_and_sanitize_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict traffic sign classes for .png images (Athena Lite).")
    parser.add_argument("--input-dir", required=True, help="Directory containing test images (.png)")
    parser.add_argument("--output-csv", required=True, help="Output CSV path (file_name,class)")
    args = parser.parse_args()

    in_dir = pathlib.Path(args.input_dir)
    assert in_dir.is_dir(), f"Input directory not found: {in_dir}"

    bundle = load_models(SCRIPT_DIR / "models")
    fallback_class = int(getattr(bundle["meta"]["cfg"], "fallback_class", FALLBACK_CLASS))
    img_files = list_image_files(in_dir, extensions=(".png",), recursive=False)

    out_path = pathlib.Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunk_size = 256
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        f.write("file_name,class\n")
        for start in range(0, len(img_files), chunk_size):
            batch_paths = img_files[start:start + chunk_size]
            loaded_imgs = [load_and_sanitize_image(p) for p in batch_paths]
            valid_idx = [i for i, im in enumerate(loaded_imgs) if im is not None]
            batch_preds: List[int] = [fallback_class] * len(batch_paths)

            if valid_idx:
                valid_imgs = [loaded_imgs[i] for i in valid_idx]
                try:
                    pr_arr, _ = predict_proba_batch(valid_imgs, bundle, batch_size=chunk_size)
                    for out_pos, src_idx in enumerate(valid_idx):
                        batch_preds[src_idx] = int(pr_arr[out_pos])
                except Exception:
                    for src_idx in valid_idx:
                        try:
                            batch_preds[src_idx] = int(predict_image(loaded_imgs[src_idx], bundle))
                        except Exception:
                            batch_preds[src_idx] = fallback_class

            for p, lbl in zip(batch_paths, batch_preds):
                f.write(f"{p.name},{lbl}\n")

    print(f"predict.py wrote predictions for {len(img_files)} images -> {args.output_csv}")


if __name__ == "__main__":
    main()

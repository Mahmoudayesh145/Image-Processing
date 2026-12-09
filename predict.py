#!/usr/bin/env python3
"""V2-2+N3 @ PCA 400 standalone predictor (FIXED) - autograder contract:
    python predict.py --input-dir <dir> --output-csv predictions.csv

Differences from the previous predict.py (all are robustness fixes; the
numerical recipe is unchanged):
  1. The bundle stores the SVC support vectors / dual coefficients as
     float32 (size optimisation). sklearn's libsvm needs float64, so the
     previous script crashed on EVERY input. They are restored to float64
     right after loading.
  2. One undecodable / odd .png (e.g. macOS '._x.png' junk) no longer aborts
     the run: that file gets FALLBACK_CLASS and processing continues.
  3. Images are processed in chunks, so memory stays flat for large test sets.
  4. A CSV is always written (header + one row per .png), whatever happens.
"""
import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG))  # for `src.*`

import cv2  # noqa: E402
cv2.setNumThreads(1)
from src.config import PipelineConfig  # noqa: E402
from src.features import extract_all_features  # noqa: E402
from src.n3_features import n3_feats  # noqa: E402
from src.sanitize import load_and_sanitize_image  # noqa: E402

SPREAD = 109.30000305175781  # spread_thresh stored with the training feature cache
FALLBACK_CLASS = 1           # largest class; used only if an image cannot be processed
CHUNK = 512                  # images per batch (9,353 float32 dims each)

R = ["F1_ret_z", "F2_chroma", "F7_ring", "B_hp32", "C_hog48", "C_col",
     "A_colratio", "A_shape", "F4_pol_dt"]
D = ["C_digit", "C_hogL", "C_hog24", "B_in12_hog", "B_in12_prof"]
GROUPS = R + D  # 8,981 dims; N3 (372 dims) is appended after these


def to_float64(est):
    """Undo the float32 storage cast of the SVC (libsvm requires float64)."""
    if hasattr(est, "support_vectors_") and est.support_vectors_.dtype != np.float64:
        est.support_vectors_ = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
    if hasattr(est, "_dual_coef_") and est._dual_coef_.dtype != np.float64:
        est._dual_coef_ = np.ascontiguousarray(est._dual_coef_, dtype=np.float64)
    for name in ("_intercept_", "intercept_", "_probA", "_probB"):
        v = getattr(est, name, None)
        if isinstance(v, np.ndarray) and v.dtype != np.float64:
            try:
                setattr(est, name, np.ascontiguousarray(v, dtype=np.float64))
            except AttributeError:
                pass  # read-only property; the underlying private array is handled above


def recipe_tf(scaler, w, X):
    m = scaler.transform(X).astype(np.float32)
    m = (6.0 * np.tanh(m / 6.0)).astype(np.float32) * w
    m = np.sign(m) * np.sqrt(np.abs(m) + 1e-8)
    return (m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True),
                           1e-6)).astype(np.float32)


def feature_row(path, cfg, n_expected):
    """Return the raw 9,353-dim feature row for one file, or None on any failure."""
    try:
        im = load_and_sanitize_image(path)
        if im is None:
            return None
        feats = extract_all_features(im, SPREAD, cfg)
        row = np.hstack([feats[g] for g in GROUPS] + [n3_feats(im)]).astype(np.float32)
        if row.ndim != 1 or row.shape[0] != n_expected:
            return None
        return np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def predict_chunk(bundle, X):
    Xt = recipe_tf(bundle["scaler"], bundle["weights"], X)
    if bundle["pca"] is not None:
        Xt = bundle["pca"].transform(Xt).astype(np.float32)
    return [int(v) for v in bundle["models"]["svc"].predict(Xt)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    args = ap.parse_args()

    in_dir = Path(args.input_dir)
    files = sorted(p for p in in_dir.iterdir()
                   if p.is_file() and p.name.lower().endswith(".png"))
    preds = {p.name: FALLBACK_CLASS for p in files}  # every .png always gets a row

    try:
        bundle = joblib.load(PKG / "model.joblib")
        to_float64(bundle["models"]["svc"])
        cfg = PipelineConfig()
        n_expected = int(bundle["scaler"].n_features_in_)

        for s in range(0, len(files), CHUNK):
            batch = files[s:s + CHUNK]
            rows, ok = [], []
            for p in batch:
                r = feature_row(p, cfg, n_expected)
                if r is not None:
                    rows.append(r)
                    ok.append(p)
            if not rows:
                continue
            try:
                out = predict_chunk(bundle, np.vstack(rows))
            except Exception:
                out = []
                for p, r in zip(ok, rows):  # isolate a bad row instead of losing the chunk
                    try:
                        out.append(predict_chunk(bundle, r[None, :])[0])
                    except Exception:
                        out.append(FALLBACK_CLASS)
            for p, y in zip(ok, out):
                preds[p.name] = y if 0 <= y <= 4 else FALLBACK_CLASS
    except Exception as e:  # never leave without a CSV
        print(f"WARNING: pipeline error, using fallback labels: {e!r}", file=sys.stderr)

    with open(args.output_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, preds[p.name]])


if __name__ == "__main__":
    main()


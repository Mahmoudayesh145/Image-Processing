#!/usr/bin/env python3
"""M0 Updated standalone predictor - autograder contract:
    python predict.py --input-dir <dir> --output-csv predictions.csv

Model: V2-2+N3 @ PCA 400 main classifier (5 classes) + a digit-only
0-vs-1 specialist. The specialist only speaks when the main model's
prediction is 0 (Speed Limit 20) or 1 (Speed Limit 30): the final label
is decided by 0.5 * f01_main + 0.5 * f_specialist (positive -> class 0),
where f01_main is the main SVC's one-vs-one decision value for the
(0, 1) pair and f_specialist is the specialist's decision value signed
toward class 0. Predictions 2/3/4 pass through untouched.

The specialist uses only digit-area feature groups (N3, C_hogL, C_digit,
B_hp32, B_hpL16, B_hp_geom, A_digL16, A_dig_geom) - no colour/shape
groups - because a 20 and a 30 sign share colour and shape; only the
left digit differs. RBF SVC (C=1, class_weight="balanced"), trained on
class-0/class-1 rows only with damaged class-0 copies weighted 0.3,
PCA 150, same scaler/clip/Hellinger/L2 recipe as the main model.

Robustness (inherited from the fixed V2-2+N3 predict.py):
  1. Bundles store SVC support vectors / dual coefficients as float32
     (size optimisation). sklearn's libsvm needs float64, so they are
     restored to float64 right after loading.
  2. One undecodable / odd .png (e.g. macOS '._x.png' junk) no longer
     aborts the run: that file gets FALLBACK_CLASS and processing
     continues.
  3. Images are processed in chunks, so memory stays flat.
  4. A CSV is always written (header + one row per .png).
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
from src.lean_features import extract_used_features  # noqa: E402
from src.n3_features import n3_feats  # noqa: E402
from src.sanitize import load_and_sanitize_image  # noqa: E402

SPREAD = 109.30000305175781  # spread_thresh stored with the training feature cache
FALLBACK_CLASS = 1           # largest class; used only if an image cannot be processed
CHUNK = 512                  # images per batch

R = ["F1_ret_z", "F2_chroma", "F7_ring", "B_hp32", "C_hog48", "C_col",
     "A_colratio", "A_shape", "F4_pol_dt"]
D = ["C_digit", "C_hogL", "C_hog24", "B_in12_hog", "B_in12_prof"]
MAIN_GROUPS = R + D          # 8,981 dims; N3 (372) appended -> 9,353
SPEC_GROUPS = ["C_hogL", "C_digit", "B_hp32", "B_hpL16", "B_hp_geom",
               "A_digL16", "A_dig_geom"]  # N3 prepended -> 3,233 dims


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


def feature_rows(path, cfg, n_main, n_spec):
    """Return (main_row, spec_row) for one file, or None on any failure."""
    try:
        im = load_and_sanitize_image(path)
        if im is None:
            return None
        feats = extract_used_features(im, SPREAD, cfg)
        n3 = n3_feats(im)
        main_row = np.hstack([feats[g] for g in MAIN_GROUPS] + [n3]).astype(np.float32)
        spec_row = np.hstack([n3] + [feats[g] for g in SPEC_GROUPS]).astype(np.float32)
        if main_row.shape[0] != n_main or spec_row.shape[0] != n_spec:
            return None
        return (np.nan_to_num(main_row, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spec_row, nan=0.0, posinf=0.0, neginf=0.0))
    except Exception:
        return None


def predict_chunk(main_bundle, spec_bundle, X_main, X_spec):
    Xt = recipe_tf(main_bundle["scaler"], main_bundle["weights"], X_main)
    if main_bundle["pca"] is not None:
        Xt = main_bundle["pca"].transform(Xt).astype(np.float32)
    svc = main_bundle["models"]["svc"]
    pred = svc.predict(Xt)
    f01 = svc.decision_function(Xt)[:, 0]  # pair (0,1); >0 favours class 0

    Xs = recipe_tf(spec_bundle["scaler"], spec_bundle["weights"], X_spec)
    if spec_bundle["pca"] is not None:
        Xs = spec_bundle["pca"].transform(Xs).astype(np.float32)
    # binary SVC classes [0, 1]: decision >0 favours class 1, so negate
    spec_score0 = -spec_bundle["models"]["svc"].decision_function(Xs)

    gate = (pred == 0) | (pred == 1)
    pred = pred.copy()
    pred[gate] = np.where(0.5 * f01[gate] + 0.5 * spec_score0[gate] > 0, 0, 1)
    return [int(v) for v in pred]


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
        model_bundle = joblib.load(PKG / "model.joblib")
        main_bundle = model_bundle["main"]
        spec_bundle = model_bundle["specialist"]
        to_float64(main_bundle["models"]["svc"])
        to_float64(spec_bundle["models"]["svc"])
        cfg = PipelineConfig()
        n_main = int(main_bundle["scaler"].n_features_in_)
        n_spec = int(spec_bundle["scaler"].n_features_in_)

        for s in range(0, len(files), CHUNK):
            batch = files[s:s + CHUNK]
            main_rows, spec_rows, ok = [], [], []
            for p in batch:
                r = feature_rows(p, cfg, n_main, n_spec)
                if r is not None:
                    main_rows.append(r[0])
                    spec_rows.append(r[1])
                    ok.append(p)
            if not ok:
                continue
            try:
                out = predict_chunk(main_bundle, spec_bundle,
                                    np.vstack(main_rows), np.vstack(spec_rows))
            except Exception:
                out = []
                for i in range(len(ok)):  # isolate a bad row instead of losing the chunk
                    try:
                        out.append(predict_chunk(
                            main_bundle, spec_bundle,
                            main_rows[i][None, :], spec_rows[i][None, :])[0])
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

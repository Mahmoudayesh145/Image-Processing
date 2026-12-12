#!/usr/bin/env python3
"""Pluto Phase 2 standalone predictor (7 classes) - autograder contract:
    python predict.py --input-dir <dir> --output-csv predictions.csv

Model: V2-2+N3 @ PCA 400 main classifier (7 classes: 0..6) + two focused
binary specialists following the identical gating & blending structure:
  1. 0-vs-1 digit specialist (gated when main prediction is 0 or 1):
     blends f01_main with the left-digit specialist decision score.
  2. 3-vs-6 triangle-interior specialist (gated when main prediction is 3 or 6):
     blends f36_main with a triangle-interior specialist using luminance HOGs,
     directional gradients, and center-vs-lower-band cues (T_tri36) to separate
     Priority at Intersection (3) from Uneven Road (6) without affecting 0/1/2/4/5.

Predictions for classes 2, 4, and 5 pass through untouched from the main SVC.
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

SPREAD = 111.38999938964844  # fallback spread_thresh if absent from bundle
FALLBACK_CLASS = 1           # largest class; used only if an image cannot be processed
CHUNK = 512                  # images per batch

R = ["F1_ret_z", "F2_chroma", "F7_ring", "B_hp32", "C_hog48", "C_col",
     "A_colratio", "A_shape", "F4_pol_dt"]
D = ["C_digit", "C_hogL", "C_hog24", "B_in12_hog", "B_in12_prof"]
MAIN_GROUPS = R + D          # 8,981 dims; N3 (372) appended -> 9,353
SPEC_GROUPS = ["C_hogL", "C_digit", "B_hp32", "B_hpL16", "B_hp_geom",
               "A_digL16", "A_dig_geom"]  # N3 prepended -> 3,233 dims
SPEC36_GROUPS = ["F1_ret_z", "B_hp32", "C_hog48", "C_hog24",
                 "F7_ring", "F4_pol_dt", "T_tri36"]  # 6,286 dims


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


def _ovo_pair_index(classes: np.ndarray, a: int, b: int) -> int:
    """Return column index for one-vs-one pair (a, b) with a before b in svc.classes_."""
    cls_list = [int(c) for c in classes]
    ia, ib = cls_list.index(a), cls_list.index(b)
    if ia >= ib:
        raise ValueError(f"Expected class {a} before {b} in {cls_list}")
    n = len(cls_list)
    idx = 0
    for i in range(ia):
        idx += n - 1 - i
    return idx + (ib - ia - 1)


def feature_rows(path, cfg, spread_thresh, n_main, n_spec, n_spec36=None):
    """Return (main_row, spec_row, spec36_row) for one file, or None on any failure."""
    try:
        im = load_and_sanitize_image(path)
        if im is None:
            return None
        feats = extract_used_features(im, spread_thresh, cfg)
        n3 = n3_feats(im)
        main_row = np.hstack([feats[g] for g in MAIN_GROUPS] + [n3]).astype(np.float32)
        spec_row = np.hstack([n3] + [feats[g] for g in SPEC_GROUPS]).astype(np.float32)
        if main_row.shape[0] != n_main or spec_row.shape[0] != n_spec:
            return None
        main_row = np.nan_to_num(main_row, nan=0.0, posinf=0.0, neginf=0.0)
        spec_row = np.nan_to_num(spec_row, nan=0.0, posinf=0.0, neginf=0.0)
        if n_spec36 is not None:
            spec36_row = np.hstack([feats[g] for g in SPEC36_GROUPS]).astype(np.float32)
            if spec36_row.shape[0] != n_spec36:
                return None
            spec36_row = np.nan_to_num(spec36_row, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            spec36_row = None
        return main_row, spec_row, spec36_row
    except Exception:
        return None


def predict_chunk(main_bundle, spec_bundle, spec36_bundle, X_main, X_spec, X_spec36=None):
    Xt = recipe_tf(main_bundle["scaler"], main_bundle["weights"], X_main)
    if main_bundle["pca"] is not None:
        Xt = main_bundle["pca"].transform(Xt).astype(np.float32)
    svc = main_bundle["models"]["svc"]
    pred = svc.predict(Xt).copy()
    df_main = svc.decision_function(Xt)

    gate01 = (pred == 0) | (pred == 1)
    if np.any(gate01):
        idx01 = _ovo_pair_index(svc.classes_, 0, 1)
        f01 = df_main[gate01, idx01]  # pair (0,1); >0 favours class 0
        Xs = recipe_tf(spec_bundle["scaler"], spec_bundle["weights"], X_spec[gate01])
        if spec_bundle["pca"] is not None:
            Xs = spec_bundle["pca"].transform(Xs).astype(np.float32)
        spec_svc = spec_bundle["models"]["svc"]
        s01 = spec_svc.decision_function(Xs)
        # classes_ is [0, 1]: decision >0 favours class 1, so negate for class 0
        spec_score0 = -s01 if int(spec_svc.classes_[0]) == 0 else s01
        w01 = float(spec_bundle.get("blend_weight", 0.5))
        pred[gate01] = np.where(w01 * f01 + (1.0 - w01) * spec_score0 > 0, 0, 1)

    if spec36_bundle is not None and X_spec36 is not None:
        gate36 = (pred == 3) | (pred == 6)
        if np.any(gate36):
            idx36 = _ovo_pair_index(svc.classes_, 3, 6)
            f36 = df_main[gate36, idx36]  # pair (3,6); >0 favours class 3
            Xs36 = recipe_tf(spec36_bundle["scaler"], spec36_bundle["weights"], X_spec36[gate36])
            if spec36_bundle["pca"] is not None:
                Xs36 = spec36_bundle["pca"].transform(Xs36).astype(np.float32)
            spec36_svc = spec36_bundle["models"]["svc"]
            s36 = spec36_svc.decision_function(Xs36)
            # classes_ is [3, 6]: decision >0 favours class 6, so negate for class 3
            spec_score3 = -s36 if int(spec36_svc.classes_[0]) == 3 else s36
            w36 = float(spec36_bundle.get("blend_weight", 0.5))
            pred[gate36] = np.where(w36 * f36 + (1.0 - w36) * spec_score3 > 0, 3, 6)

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
        spec36_bundle = model_bundle.get("specialist_36")
        spread_thresh = float(model_bundle.get("spread_thresh", SPREAD))
        to_float64(main_bundle["models"]["svc"])
        to_float64(spec_bundle["models"]["svc"])
        if spec36_bundle is not None:
            to_float64(spec36_bundle["models"]["svc"])
        cfg = PipelineConfig()
        n_main = int(main_bundle["scaler"].n_features_in_)
        n_spec = int(spec_bundle["scaler"].n_features_in_)
        n_spec36 = int(spec36_bundle["scaler"].n_features_in_) if spec36_bundle is not None else None

        for s in range(0, len(files), CHUNK):
            batch = files[s:s + CHUNK]
            main_rows, spec_rows, spec36_rows, ok = [], [], [], []
            for p in batch:
                r = feature_rows(p, cfg, spread_thresh, n_main, n_spec, n_spec36)
                if r is not None:
                    main_rows.append(r[0])
                    spec_rows.append(r[1])
                    if n_spec36 is not None:
                        spec36_rows.append(r[2])
                    ok.append(p)
            if not ok:
                continue
            X_s36 = np.vstack(spec36_rows) if n_spec36 is not None else None
            try:
                out = predict_chunk(
                    main_bundle, spec_bundle, spec36_bundle,
                    np.vstack(main_rows), np.vstack(spec_rows), X_s36,
                )
            except Exception:
                out = []
                for i in range(len(ok)):  # isolate a bad row instead of losing the chunk
                    try:
                        s36_i = spec36_rows[i][None, :] if n_spec36 is not None else None
                        out.append(predict_chunk(
                            main_bundle, spec_bundle, spec36_bundle,
                            main_rows[i][None, :], spec_rows[i][None, :], s36_i)[0])
                    except Exception:
                        out.append(FALLBACK_CLASS)
            for p, y in zip(ok, out):
                preds[p.name] = y if 0 <= y <= 6 else FALLBACK_CLASS
    except Exception as e:  # never leave without a CSV
        print(f"WARNING: pipeline error, using fallback labels: {e!r}", file=sys.stderr)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, preds[p.name]])


if __name__ == "__main__":
    main()

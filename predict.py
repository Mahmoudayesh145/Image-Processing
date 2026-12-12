#!/usr/bin/env python3
"""M0 Updated standalone predictor - autograder contract:
    python predict.py --input-dir <dir> --output-csv predictions.csv

Model: Extended 7-Class V2-2+N3 @ PCA 450 main classifier (classes 0-6:
original 5 + Stop [5] + Uneven Road [6]) + digit-only 0-vs-1 specialist.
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
MAIN_GROUPS = R + D + ["B_hpL16", "B_hp_geom", "A_digL16", "A_dig_geom"]  # 10,771 + N3 (372) = 11,143 dims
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


def feature_rows(path, cfg, n_main, n_spec, main_groups=None):
    """Return (main_row, spec_row) for one file, or None on any failure."""
    try:
        im = load_and_sanitize_image(path)
        if im is None:
            return None
        feats = extract_used_features(im, SPREAD, cfg)
        n3 = n3_feats(im)
        groups_use = main_groups if main_groups is not None else (MAIN_GROUPS + ["N3"])
        main_parts = [n3 if g == "N3" else feats[g] for g in groups_use]
        main_row = np.hstack(main_parts).astype(np.float32)
        spec_row = np.hstack([n3] + [feats[g] for g in SPEC_GROUPS]).astype(np.float32)
        if main_row.shape[0] != n_main or spec_row.shape[0] != n_spec:
            return None
        return (np.nan_to_num(main_row, nan=0.0, posinf=0.0, neginf=0.0),
                np.nan_to_num(spec_row, nan=0.0, posinf=0.0, neginf=0.0))
    except Exception:
        return None


def _ovo_pair_index(classes, c_a: int, c_b: int) -> int:
    """Return column index of pairwise OVO decision favoring `c_a` over `c_b`."""
    cls = [int(c) for c in classes]
    idx = 0
    for i in range(len(cls)):
        for j in range(i + 1, len(cls)):
            if cls[i] == c_a and cls[j] == c_b:
                return idx
            idx += 1
    raise ValueError(f"Pair ({c_a}, {c_b}) not found in SVC classes {cls}")


def _slice_cols_for_groups(source_groups, target_groups):
    """Map `target_groups` into column indices within stacked `source_groups`."""
    from src.n3_features import N3_DIM
    dims = {
        "F1_ret_z": 2224, "F2_chroma": 460, "F7_ring": 964, "B_hp32": 324,
        "C_hog48": 900, "C_col": 116, "A_colratio": 12, "A_shape": 26,
        "F4_pol_dt": 256, "C_digit": 207, "C_hogL": 540, "C_hog24": 900,
        "B_in12_hog": 1764, "B_in12_prof": 288, "B_hpL16": 756,
        "B_hp_geom": 145, "A_digL16": 756, "A_dig_geom": 133, "N3": N3_DIM,
    }
    offsets = {}
    pos = 0
    for g in source_groups:
        d = dims[g]
        offsets[g] = (pos, pos + d)
        pos += d
    return np.concatenate([np.arange(*offsets[g], dtype=np.int64) for g in target_groups])


def _apply_binary_svc_specialist(pred, dec_ovo, classes, main_X, spec_bundle, c_pos: int, c_neg: int,
                                 direct_X=None, spec_cols=None):
    """Refine `pred in {c_pos, c_neg}` by blending Stage-1 OVO pair margin with binary specialist SVC."""
    if spec_bundle is None:
        return pred
    gate = (pred == c_pos) | (pred == c_neg)
    if not np.any(gate):
        return pred
    p_idx = _ovo_pair_index(classes, min(c_pos, c_neg), max(c_pos, c_neg))
    f_pair = dec_ovo[gate, p_idx]
    if c_pos > c_neg:
        f_pair = -f_pair  # ensure positive means favors c_pos

    X_sub = direct_X[gate] if direct_X is not None else main_X[gate][:, spec_cols]
    Xs = recipe_tf(spec_bundle["scaler"], spec_bundle["weights"], X_sub)
    if spec_bundle["pca"] is not None:
        Xs = spec_bundle["pca"].transform(Xs).astype(np.float32)
    sp_svc = spec_bundle["models"]["svc"]
    sp_dec = sp_svc.decision_function(Xs)
    # sklearn binary SVC classes_ is sorted [c0, c1]; decision >0 favors classes_[1]
    sp_score_pos = sp_dec if int(sp_svc.classes_[1]) == c_pos else -sp_dec

    w_sp = float(spec_bundle.get("blend_weight", 0.5))
    blended = (1.0 - w_sp) * f_pair + w_sp * sp_score_pos
    out = pred.copy()
    out[gate] = np.where(blended > 0, c_pos, c_neg)
    return out


def predict_chunk(main_bundle, spec_bundle, X_main, X_spec, spec36_bundle=None, spec36_cols=None):
    Xt = recipe_tf(main_bundle["scaler"], main_bundle["weights"], X_main)
    if main_bundle["pca"] is not None:
        Xt = main_bundle["pca"].transform(Xt).astype(np.float32)
    svc = main_bundle["models"]["svc"]
    pred = svc.predict(Xt)
    dec_ovo = svc.decision_function(Xt)

    pred = _apply_binary_svc_specialist(
        pred, dec_ovo, svc.classes_, X_main, spec_bundle, c_pos=0, c_neg=1, direct_X=X_spec
    )
    if spec36_bundle is not None and spec36_cols is not None:
        pred = _apply_binary_svc_specialist(
            pred, dec_ovo, svc.classes_, X_main, spec36_bundle, c_pos=3, c_neg=6, spec_cols=spec36_cols
        )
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
        to_float64(main_bundle["models"]["svc"])
        to_float64(spec_bundle["models"]["svc"])
        if spec36_bundle is not None:
            to_float64(spec36_bundle["models"]["svc"])
        cfg = PipelineConfig()
        main_groups = main_bundle.get("groups", MAIN_GROUPS + ["N3"])
        spec36_cols = _slice_cols_for_groups(main_groups, spec36_bundle["groups"]) if spec36_bundle is not None else None
        valid_classes = {int(c) for c in main_bundle["models"]["svc"].classes_}
        n_main = int(main_bundle["scaler"].n_features_in_)
        n_spec = int(spec_bundle["scaler"].n_features_in_)

        for s in range(0, len(files), CHUNK):
            batch = files[s:s + CHUNK]
            main_rows, spec_rows, ok = [], [], []
            for p in batch:
                r = feature_rows(p, cfg, n_main, n_spec, main_groups=main_groups)
                if r is not None:
                    main_rows.append(r[0])
                    spec_rows.append(r[1])
                    ok.append(p)
            if not ok:
                continue
            try:
                out = predict_chunk(main_bundle, spec_bundle,
                                    np.vstack(main_rows), np.vstack(spec_rows),
                                    spec36_bundle=spec36_bundle, spec36_cols=spec36_cols)
            except Exception:
                out = []
                for i in range(len(ok)):  # isolate a bad row instead of losing the chunk
                    try:
                        out.append(predict_chunk(
                            main_bundle, spec_bundle,
                            main_rows[i][None, :], spec_rows[i][None, :],
                            spec36_bundle=spec36_bundle, spec36_cols=spec36_cols)[0])
                    except Exception:
                        out.append(FALLBACK_CLASS)
            for p, y in zip(ok, out):
                preds[p.name] = y if y in valid_classes else FALLBACK_CLASS
    except Exception as e:  # never leave without a CSV
        print(f"WARNING: pipeline error, using fallback labels: {e!r}", file=sys.stderr)

    with open(args.output_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file_name", "class"])
        for p in files:
            w.writerow([p.name, preds[p.name]])


if __name__ == "__main__":
    main()

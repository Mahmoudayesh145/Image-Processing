"""
Evaluation & Stress-Test Utility
================================
Evaluates the Placebo pipeline on CV splits, per-defect subsets, and synthetic
stress tests (glare, blur, dark, color_cast, occlusion).
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src.config import PipelineConfig
from src.features import extract_all_branches
from src.quality import calibrate_quality_thresholds, classify_defect, compute_raw_quality
from src.sanitize import load_and_sanitize_image
from src.train import build_track_splits, discover_dataset, fit_pipeline_on_mask, predict_from_fitted


def apply_synthetic_defect(img_bgr: np.ndarray, defect: str, rng: np.random.Generator) -> np.ndarray:
    """Apply controlled synthetic image defects to test pipeline robustness."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    if defect == "glare":
        cx, cy = int(w * rng.uniform(0.35, 0.65)), int(h * rng.uniform(0.35, 0.65))
        rad = int(min(h, w) * rng.uniform(0.28, 0.42))
        ov = out.copy()
        cv2.circle(ov, (cx, cy), rad, (235, 235, 235), -1)
        out = cv2.addWeighted(ov, 0.55, out, 0.45, 0)
    elif defect == "blur":
        out = cv2.GaussianBlur(out, (5, 5), 1.2)
    elif defect == "dark":
        out = np.clip(np.power(out.astype(np.float32) / 255.0, 2.2) * 0.65 * 255.0, 0, 255).astype(np.uint8)
    elif defect == "color_cast":
        gains = np.array([0.65, 1.15, 1.25], dtype=np.float32).reshape(1, 1, 3)
        out = np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    elif defect == "occlusion":
        pts = np.array([
            [int(w * 0.15), int(h * 0.20)],
            [int(w * 0.55), int(h * 0.35)],
            [int(w * 0.25), int(h * 0.75)],
        ], dtype=np.int32)
        cv2.fillPoly(out, [pts], (25, 25, 25))
    return out


def main():
    ap = argparse.ArgumentParser(description="Evaluate Placebo pipeline on per-defect & synthetic stress tests.")
    ap.add_argument("--data-dir", required=True, help="Path to Training Set directory")
    args = ap.parse_args()

    cfg = PipelineConfig()
    paths, labels, groups = discover_dataset(Path(args.data_dir))
    splits = build_track_splits(labels, groups, cfg.seed)

    train_pool = (splits != "test")
    raw_q = np.array(
        Parallel(n_jobs=-1)(delayed(lambda p: compute_raw_quality(load_and_sanitize_image(p)))(p) for p in paths),
        dtype=np.float32,
    )
    q_thresh = calibrate_quality_thresholds(raw_q[train_pool])
    items = Parallel(n_jobs=-1)(
        delayed(lambda p: extract_all_branches(load_and_sanitize_image(p), q_thresh["spread_40th"], cfg))(p)
        for p in paths
    )
    branches = {k: np.array([it[k] for it in items], dtype=np.float32) for k in items[0]}

    fold0_mask = (splits == "fold_0")
    tr_mask = train_pool & (~fold0_mask)
    mdl = fit_pipeline_on_mask(branches, labels, tr_mask, cfg, q_thresh)

    # Per-defect breakdown on Fold 0 clean images
    preds_clean = predict_from_fitted(branches, fold0_mask, mdl)
    y_f0 = labels[fold0_mask]
    defects_f0 = np.array([classify_defect(q) for q in raw_q[fold0_mask]])
    print("--- Fold 0 Real-Defect Breakdown ---")
    for d in sorted(np.unique(defects_f0)):
        dm = (defects_f0 == d)
        print(f"  {d:12s} (n={dm.sum():4d}): Weighted F1={f1_score(y_f0[dm], preds_clean[dm], average='weighted', zero_division=0)*100:.2f}%")

    # Synthetic stress tests on Fold 0
    print("\n--- Fold 0 Synthetic Stress Tests ---")
    f0_paths = [p for p, m in zip(paths, fold0_mask) if m]
    for defect in ["clean", "glare", "blur", "dark", "color_cast", "occlusion"]:
        rng = np.random.default_rng(1234)
        def ext_stressed(p_path):
            im = load_and_sanitize_image(p_path)
            if defect != "clean":
                im = apply_synthetic_defect(im, defect, rng)
            return extract_all_branches(im, q_thresh["spread_40th"], cfg)
        # Sequential RNG for strict reproducibility across defect loops
        st_imgs = []
        for p_path in f0_paths:
            im = load_and_sanitize_image(p_path)
            if defect != "clean":
                im = apply_synthetic_defect(im, defect, rng)
            st_imgs.append(im)
        st_items = Parallel(n_jobs=-1)(
            delayed(lambda im: extract_all_branches(im, q_thresh["spread_40th"], cfg))(im) for im in st_imgs
        )
        st_branches = {k: np.array([it[k] for it in st_items], dtype=np.float32) for k in st_items[0]}
        st_preds = predict_from_fitted(st_branches, np.ones(len(st_imgs), dtype=bool), mdl)
        print(f"  Stress [{defect:10s}]: Weighted F1={f1_score(y_f0, st_preds, average='weighted')*100:.2f}% (Errors={(st_preds != y_f0).sum()})")


if __name__ == "__main__":
    main()

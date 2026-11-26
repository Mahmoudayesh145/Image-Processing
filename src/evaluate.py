"""
Evaluation & 9-Regime Stress-Test Utility for Placebo v2
========================================================
Evaluates Placebo v2 on Fold-0 clean/real-defect splits and 9 synthetic
camera/weather/occlusion stress tests (with Strict Telea + TTA-B).
"""

import argparse
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src.augment import STRESS_REGIMES, apply_physical_defect, generate_proportional_aug_branches
from src.cascade import predict_image
from src.config import PipelineConfig
from src.features import extract_all_branches
from src.quality import calibrate_quality_thresholds, classify_defect, compute_raw_quality
from src.sanitize import load_and_sanitize_image
from src.train import build_track_splits, discover_dataset, fit_stacked_pipeline


def main():
    ap = argparse.ArgumentParser(description="Evaluate Placebo v2 pipeline on per-defect & 9-regime stress tests.")
    ap.add_argument("--data-dir", required=True, help="Path to Training Set directory")
    args = ap.parse_args()

    cfg = PipelineConfig()
    paths, labels, groups = discover_dataset(Path(args.data_dir))
    splits = build_track_splits(labels, groups, cfg.seed)

    train_pool = (splits != "test")
    images = Parallel(n_jobs=-1, batch_size=32)(delayed(load_and_sanitize_image)(p) for p in paths)
    raw_q = np.array(
        Parallel(n_jobs=-1, batch_size=32)(delayed(compute_raw_quality)(im) for im in images),
        dtype=np.float32,
    )
    q_thresh = calibrate_quality_thresholds(raw_q[train_pool])
    items = Parallel(n_jobs=-1, batch_size=32)(
        delayed(extract_all_branches)(im, q_thresh["spread_40th"], cfg) for im in images
    )
    branches = {k: np.array([it[k] for it in items], dtype=np.float32) for k in items[0]}
    br_aug, y_aug = generate_proportional_aug_branches(images, labels, q_thresh["spread_40th"], cfg)
    aug_parent_indices = np.arange(0, len(paths), cfg.aug_stride, dtype=np.int64)

    fold0_mask = (splits == "fold_0")
    tr_mask = train_pool & (~fold0_mask)
    mdl = fit_stacked_pipeline(
        branches, labels, groups, tr_mask, cfg, q_thresh,
        br_aug=br_aug, y_aug=y_aug, aug_parent_indices=aug_parent_indices,
    )

    f0_imgs = [im for im, m in zip(images, fold0_mask) if m]
    y_f0 = labels[fold0_mask]
    preds_clean = np.array([predict_image(im, mdl) for im in f0_imgs], dtype=int)
    defects_f0 = np.array([classify_defect(q) for q in raw_q[fold0_mask]])
    print("--- Fold 0 Real-Defect Breakdown ---")
    for d in sorted(np.unique(defects_f0)):
        dm = (defects_f0 == d)
        print(f"  {d:12s} (n={dm.sum():4d}): Weighted F1={f1_score(y_f0[dm], preds_clean[dm], average='weighted', zero_division=0)*100:.2f}%")

    print("\n--- Fold 0 9-Regime Synthetic Stress Tests ---")
    for defect in STRESS_REGIMES:
        rng = np.random.default_rng(1234)
        st_imgs = [
            (im if defect == "clean" else apply_physical_defect(im, defect, rng, idx=i))
            for i, im in enumerate(f0_imgs)
        ]
        st_preds = np.array([predict_image(im, mdl) for im in st_imgs], dtype=int)
        print(f"  Stress [{defect:11s}]: Weighted F1={f1_score(y_f0, st_preds, average='weighted')*100:.2f}% (Errors={(st_preds != y_f0).sum()})")


if __name__ == "__main__":
    main()

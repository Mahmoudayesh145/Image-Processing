"""
Single-Command Reproducible Training Script
===========================================
Reads labeled class directories dynamically from --data-dir (e.g. 'Training Set/'),
computes track-grouped splits (StratifiedGroupKFold), optionally runs 5-fold CV and
locked-test verification, and trains the final Placebo ensemble + specialists on
100% of data before writing xz-compressed models into models/.

Usage:
    python -m src.train --data-dir "Training Set"
    python -m src.train --data-dir "Training Set" --eval-cv --eval-test
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import PipelineConfig
from src.features import extract_all_branches, l2_normalize_rows, transform_weighted_branches
from src.quality import calibrate_quality_thresholds, compute_raw_quality
from src.sanitize import list_png_files, load_and_sanitize_image


def discover_dataset(data_dir: Path) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Scan integer class subdirectories (0, 1, ...) and extract track IDs."""
    class_dirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    assert class_dirs, f"No numeric class directories found in {data_dir}"

    paths: List[Path] = []
    labels: List[int] = []
    groups: List[str] = []

    for c_dir in class_dirs:
        cls_id = int(c_dir.name)
        for p in list_png_files(c_dir):
            parts = p.stem.split("_")
            track_num = parts[1] if len(parts) > 1 else p.stem
            paths.append(p)
            labels.append(cls_id)
            groups.append(f"c{cls_id}_t{track_num}")

    return paths, np.array(labels, dtype=int), np.array(groups)


def build_track_splits(labels: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Reserve ~1/6 of tracks as locked test split and 5 stratified folds on the rest."""
    uniq_groups, first_idx = np.unique(groups, return_index=True)
    group_labels = labels[first_idx]

    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train_g_idx, test_g_idx = next(sgkf_test.split(uniq_groups, group_labels, groups=uniq_groups))

    group_to_split: Dict[str, str] = {}
    for g in uniq_groups[test_g_idx]:
        group_to_split[str(g)] = "test"

    tr_groups = uniq_groups[train_g_idx]
    tr_labels = group_labels[train_g_idx]
    sgkf_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_id, (_, val_g_idx) in enumerate(sgkf_5.split(tr_groups, tr_labels, groups=tr_groups)):
        for g in tr_groups[val_g_idx]:
            group_to_split[str(g)] = f"fold_{fold_id}"

    return np.array([group_to_split[str(g)] for g in groups])


def fit_pipeline_on_mask(
    branches: Dict[str, np.ndarray],
    y: np.ndarray,
    mask: np.ndarray,
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
) -> Dict:
    """Fit scalers, primary ensemble, and both specialists on a boolean subset mask."""
    y_sub = y[mask]
    sub_branches = {k: v[mask] for k, v in branches.items()}

    primary_scalers = {k: StandardScaler().fit(sub_branches[k]) for k in cfg.primary_weights}
    X_prim = transform_weighted_branches(sub_branches, primary_scalers, cfg.primary_weights)

    semantic_scalers = {k: StandardScaler().fit(sub_branches[k]) for k in cfg.semantic_weights}
    X_sem = transform_weighted_branches(sub_branches, semantic_scalers, cfg.semantic_weights)

    svm = SVC(kernel="rbf", C=cfg.primary_svm_c, gamma="scale", probability=True, cache_size=1000, random_state=cfg.seed)
    svm.fit(X_prim, y_sub)

    logreg = LogisticRegression(C=cfg.primary_logreg_c, max_iter=1000, random_state=cfg.seed)
    logreg.fit(X_prim, y_sub)

    hgb = HistGradientBoostingClassifier(
        max_iter=cfg.primary_hgb_max_iter,
        learning_rate=cfg.primary_hgb_lr,
        max_leaf_nodes=cfg.primary_hgb_max_leaf_nodes,
        random_state=cfg.seed,
    )
    hgb.fit(X_sem, y_sub)

    classes = np.array(sorted(np.unique(y_sub)), dtype=int)

    # 0-vs-1 Specialist
    spec01 = None
    scaler_f2 = None
    if 0 in classes and 1 in classes:
        m01 = (y_sub == 0) | (y_sub == 1)
        scaler_f2 = StandardScaler().fit(sub_branches["F2"][m01])
        xf2 = l2_normalize_rows(scaler_f2.transform(sub_branches["F2"][m01]))
        spec01 = SVC(
            kernel="rbf", C=cfg.spec01_c, gamma="scale", class_weight="balanced",
            probability=True, cache_size=1000, random_state=cfg.seed,
        )
        spec01.fit(xf2, y_sub[m01])

    # 1-vs-2 Specialist
    spec12 = None
    scaler_f12 = None
    if 1 in classes and 2 in classes:
        m12 = (y_sub == 1) | (y_sub == 2)
        scaler_f12 = StandardScaler().fit(sub_branches["F12"][m12])
        xf12 = l2_normalize_rows(scaler_f12.transform(sub_branches["F12"][m12]))
        spec12 = SVC(
            kernel="rbf", C=cfg.spec12_c, gamma="scale",
            probability=True, cache_size=1000, random_state=cfg.seed,
        )
        spec12.fit(xf12, y_sub[m12])

    return {
        "meta": {
            "cfg": cfg,
            "quality_thresholds": q_thresh,
            "primary_scalers": primary_scalers,
            "semantic_scalers": semantic_scalers,
            "scaler_f2": scaler_f2,
            "scaler_f12": scaler_f12,
        },
        "primary": {
            "svm": svm,
            "logreg": logreg,
            "hgb": hgb,
            "classes": classes,
        },
        "spec01": spec01,
        "spec12": spec12,
    }


def predict_from_fitted(branches: Dict[str, np.ndarray], mask: np.ndarray, model: Dict) -> np.ndarray:
    """Batch predict cascade labels on a validation/test boolean mask using fitted model dict."""
    meta = model["meta"]
    cfg: PipelineConfig = meta["cfg"]
    sub = {k: v[mask] for k, v in branches.items()}

    X_prim = transform_weighted_branches(sub, meta["primary_scalers"], cfg.primary_weights)
    X_sem = transform_weighted_branches(sub, meta["semantic_scalers"], cfg.semantic_weights)
    primary = model["primary"]
    w_svm, w_lr, w_hgb = cfg.ensemble_weights
    probs = (
        w_svm * primary["svm"].predict_proba(X_prim)
        + w_lr * primary["logreg"].predict_proba(X_prim)
        + w_hgb * primary["hgb"].predict_proba(X_sem)
    )
    classes = primary["classes"]
    preds = classes[np.argmax(probs, axis=1)].copy()

    if model["spec01"] is not None:
        xf2 = l2_normalize_rows(meta["scaler_f2"].transform(sub["F2"]))
        ps0 = model["spec01"].predict_proba(xf2)[:, 0]
        idx0 = int(np.where(classes == 0)[0][0])
        idx1 = int(np.where(classes == 1)[0][0])
        for i in range(len(preds)):
            if preds[i] in (0, 1):
                p0, p1 = float(probs[i, idx0]), float(probs[i, idx1])
                pb0 = cfg.spec01_alpha * float(ps0[i]) + (1.0 - cfg.spec01_alpha) * (p0 / max(p0 + p1, 1e-6))
                preds[i] = 0 if pb0 >= 0.50 else 1

    if model["spec12"] is not None:
        xf12 = l2_normalize_rows(meta["scaler_f12"].transform(sub["F12"]))
        ps1 = model["spec12"].predict_proba(xf12)[:, 0]
        idx1 = int(np.where(classes == 1)[0][0])
        idx2 = int(np.where(classes == 2)[0][0])
        for i in range(len(preds)):
            if preds[i] in (1, 2):
                p1, p2 = float(probs[i, idx1]), float(probs[i, idx2])
                pb1 = cfg.spec12_beta * float(ps1[i]) + (1.0 - cfg.spec12_beta) * (p1 / max(p1 + p2, 1e-6))
                preds[i] = 1 if pb1 >= 0.50 else 2

    return preds


def main():
    ap = argparse.ArgumentParser(description="Train Placebo Traffic Sign Recognition pipeline.")
    ap.add_argument("--data-dir", required=True, help="Path to Training Set directory (with class folders 0..N)")
    ap.add_argument("--models-dir", default="models", help="Output directory for compressed model artifacts")
    ap.add_argument("--eval-cv", action="store_true", help="Run 5-fold track-grouped CV evaluation")
    ap.add_argument("--eval-test", action="store_true", help="Evaluate once on the held-out ~17%% test split")
    args = ap.parse_args()

    cfg = PipelineConfig()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    paths, labels, groups = discover_dataset(data_dir)
    splits = build_track_splits(labels, groups, cfg.seed)
    print(f"Discovered {len(paths)} images across {len(np.unique(labels))} classes and {len(np.unique(groups))} tracks.")

    # Calibrate Stage-2 spread threshold strictly on training-fold pool (non-test)
    train_pool_mask = (splits != "test")
    raw_q_all = np.array(
        Parallel(n_jobs=-1)(delayed(lambda p: compute_raw_quality(load_and_sanitize_image(p)))(p) for p in paths),
        dtype=np.float32,
    )
    q_thresh_cv = calibrate_quality_thresholds(raw_q_all[train_pool_mask])
    q_thresh_full = calibrate_quality_thresholds(raw_q_all)

    if args.eval_cv or args.eval_test:
        print("Extracting feature branches for evaluation...")
        items_cv = Parallel(n_jobs=-1)(
            delayed(lambda p: extract_all_branches(load_and_sanitize_image(p), q_thresh_cv["spread_40th"], cfg))(p)
            for p in paths
        )
        branches_cv = {k: np.array([it[k] for it in items_cv], dtype=np.float32) for k in items_cv[0]}

        if args.eval_cv:
            print("\n--- 5-Fold Track-Grouped CV Evaluation ---")
            oof_preds = np.zeros(train_pool_mask.sum(), dtype=int)
            y_cv = labels[train_pool_mask]
            splits_cv = splits[train_pool_mask]
            cv_branches = {k: v[train_pool_mask] for k, v in branches_cv.items()}

            def run_fold(fold: int):
                vm = (splits_cv == f"fold_{fold}")
                mdl = fit_pipeline_on_mask(cv_branches, y_cv, ~vm, cfg, q_thresh_cv)
                return vm, predict_from_fitted(cv_branches, vm, mdl)

            fold_res = Parallel(n_jobs=5)(delayed(run_fold)(f) for f in range(5))
            fold_wf1 = []
            for vm, pr in fold_res:
                oof_preds[vm] = pr
                fold_wf1.append(f1_score(y_cv[vm], pr, average="weighted"))
            print(f"Mean Fold Weighted F1: {np.mean(fold_wf1)*100:.2f}% ± {np.std(fold_wf1)*100:.2f}%")
            print(f"OOF Weighted F1:       {f1_score(y_cv, oof_preds, average='weighted')*100:.2f}%")
            print(f"OOF Macro F1:          {f1_score(y_cv, oof_preds, average='macro')*100:.2f}%")
            print("Confusion Matrix (CV):\n", confusion_matrix(y_cv, oof_preds))

        if args.eval_test:
            print("\n--- Held-Out Locked Test Split Evaluation ---")
            test_mask = (splits == "test")
            mdl_test = fit_pipeline_on_mask(branches_cv, labels, ~test_mask, cfg, q_thresh_cv)
            preds_test = predict_from_fitted(branches_cv, test_mask, mdl_test)
            y_te = labels[test_mask]
            print(f"Locked Test Weighted F1: {f1_score(y_te, preds_test, average='weighted')*100:.2f}%")
            print(f"Locked Test Macro F1:    {f1_score(y_te, preds_test, average='macro')*100:.2f}%")
            print(f"Locked Test Accuracy:    {np.mean(y_te == preds_test)*100:.2f}% ({(y_te != preds_test).sum()} errors / {len(y_te)})")
            print("Confusion Matrix (Test):\n", confusion_matrix(y_te, preds_test))
            print(classification_report(y_te, preds_test, digits=4))

    print("\nTraining final Placebo model on 100% of data...")
    items_full = Parallel(n_jobs=-1)(
        delayed(lambda p: extract_all_branches(load_and_sanitize_image(p), q_thresh_full["spread_40th"], cfg))(p)
        for p in paths
    )
    branches_full = {k: np.array([it[k] for it in items_full], dtype=np.float32) for k in items_full[0]}

    # Update fallback class dynamically to most frequent training class
    vals, cnts = np.unique(labels, return_counts=True)
    majority_cls = int(vals[int(np.argmax(cnts))])
    cfg_final = PipelineConfig(fallback_class=majority_cls)

    full_mask = np.ones(len(paths), dtype=bool)
    final_bundle = fit_pipeline_on_mask(branches_full, labels, full_mask, cfg_final, q_thresh_full)

    joblib.dump(final_bundle["meta"], models_dir / "pipeline_config.joblib", compress=("xz", 3))
    joblib.dump(final_bundle["primary"], models_dir / "primary_model.joblib", compress=("xz", 3))
    joblib.dump(final_bundle["spec01"], models_dir / "specialist_01.joblib", compress=("xz", 3))
    joblib.dump(final_bundle["spec12"], models_dir / "specialist_12.joblib", compress=("xz", 3))

    print(f"Saved compressed models to {models_dir} in {time.time() - t0:.1f}s:")
    for fname in ["pipeline_config.joblib", "primary_model.joblib", "specialist_01.joblib", "specialist_12.joblib"]:
        fp = models_dir / fname
        print(f"  {fp.name}: {fp.stat().st_size / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()

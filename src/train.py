"""
Single-Command Reproducible Training Script (Placebo v2 Super-Model)
====================================================================
Reads labeled class directories dynamically from --data-dir (e.g. 'Training Set/'),
constructs leak-free track-grouped splits (StratifiedGroupKFold), optionally runs
5-fold CV and locked-test verification, generates proportional multi-defect training
augmentations across all classes equally, fits a 3-fold group-OOF meta-stacker,
trains the final multi-kernel + tree ensemble + multi-kernel specialists on 100% of
data, quantizes SVM support vectors to float16, and writes xz-compressed models
into models/ (each individual file < 25 MB).

Usage:
    python -m src.train --data-dir "Training Set"
    python -m src.train --data-dir "Training Set" --eval-cv --eval-test
"""

import argparse
from dataclasses import replace
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.augment import apply_physical_defect, generate_proportional_aug_branches
from src.cascade import (
    build_meta_feature_matrix,
    predict_components,
    quantize_svm_float16,
    route_hybrid_cascade,
)
from src.config import PipelineConfig
from src.features import (
    extract_all_branches,
    hellinger_power_map,
    l2_normalize_rows,
    transform_primary_branches,
    transform_semantic_matrix,
)
from src.quality import calibrate_quality_thresholds, compute_raw_quality
from src.sanitize import list_png_files, load_and_sanitize_image


def discover_dataset(data_dir: Path) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Scan integer class subdirectories (0, 1, ...) and extract physical track group IDs."""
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
    """Reserve ~1/6 of physical tracks as locked test split and 5 stratified folds on the rest."""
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


def _cal_svc(cfg: PipelineConfig, **svc_kwargs) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        SVC(**svc_kwargs), cv=cfg.svm_cal_cv, method="sigmoid", ensemble=False, n_jobs=3
    )


def fit_base_bundle(
    br_sub: Dict[str, np.ndarray],
    y_sub: np.ndarray,
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
    stacker=None,
) -> Dict:
    """Fit scalers, LDA+centroids, multi-kernel primary models, and both specialists on a branch dict."""
    classes = np.array(sorted(np.unique(y_sub)), dtype=int)

    prim_sc_raw = {k: StandardScaler().fit(br_sub[k]) for k in cfg.primary_weights}
    X_raw = transform_primary_branches(br_sub, prim_sc_raw, cfg.primary_weights)

    h_set = set(cfg.hellinger_primary_keys)
    prim_sc_hl = {
        k: StandardScaler().fit(hellinger_power_map(br_sub[k]) if k in h_set else br_sub[k])
        for k in cfg.primary_weights
    }
    X_hl = transform_primary_branches(
        br_sub, prim_sc_hl, cfg.primary_weights, hellinger_keys=cfg.hellinger_primary_keys
    )

    sem_sc = {k: StandardScaler().fit(br_sub[k]) for k in cfg.semantic_keys}
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X_hl, y_sub)
    cents = np.vstack([X_hl[y_sub == c].mean(axis=0) for c in classes]).astype(np.float64)
    X_rich = transform_semantic_matrix(br_sub, sem_sc, cfg.semantic_keys, X_hl, lda, cents)
    if hasattr(lda, "covariance_"):
        delattr(lda, "covariance_")

    svm_raw = _cal_svc(
        cfg, kernel="rbf", C=cfg.primary_svm_c, gamma="scale", cache_size=300, random_state=cfg.seed
    ).fit(X_raw, y_sub)
    svm_hl = _cal_svc(
        cfg, kernel="rbf", C=cfg.primary_svm_c, gamma="scale", cache_size=300, random_state=cfg.seed
    ).fit(X_hl, y_sub)
    poly_hl = _cal_svc(
        cfg, kernel="poly", degree=cfg.primary_poly_degree, C=cfg.primary_poly_c, coef0=1.0,
        gamma="scale", cache_size=300, random_state=cfg.seed + 1,
    ).fit(X_hl, y_sub)
    lr_raw = LogisticRegression(C=cfg.primary_logreg_c, max_iter=1000, random_state=cfg.seed).fit(X_raw, y_sub)
    hgb_rich = HistGradientBoostingClassifier(
        max_iter=cfg.primary_hgb_max_iter,
        learning_rate=cfg.primary_hgb_lr,
        max_leaf_nodes=cfg.primary_hgb_max_leaf_nodes,
        l2_regularization=cfg.primary_hgb_l2,
        random_state=cfg.seed,
    ).fit(X_rich, y_sub)

    # 0-vs-1 Specialist ("20 vs 30"): Raw F2 + Hellinger(F2 + M_dt) RBF + Poly-2
    spec01: Optional[Dict] = None
    sc_f2_raw = None
    sc_f2_hl = None
    if 0 in classes and 1 in classes:
        m01 = (y_sub == 0) | (y_sub == 1)
        sc_f2_raw = StandardScaler().fit(br_sub["F2"][m01])
        xf2_raw = l2_normalize_rows(sc_f2_raw.transform(br_sub["F2"][m01]))
        sp01_raw = _cal_svc(
            cfg, kernel="rbf", C=cfg.spec01_c, gamma="scale", class_weight="balanced",
            cache_size=250, random_state=cfg.seed,
        ).fit(xf2_raw, y_sub[m01])

        f2_hl_in = hellinger_power_map(np.hstack([br_sub["F2"][m01], br_sub["M_dt"][m01]]))
        sc_f2_hl = StandardScaler().fit(f2_hl_in)
        xf2_hl = l2_normalize_rows(sc_f2_hl.transform(f2_hl_in))
        sp01_hl = _cal_svc(
            cfg, kernel="rbf", C=cfg.spec01_c, gamma="scale", class_weight="balanced",
            cache_size=250, random_state=cfg.seed,
        ).fit(xf2_hl, y_sub[m01])
        sp01_poly = _cal_svc(
            cfg, kernel="poly", degree=2, C=cfg.spec01_poly_c, coef0=1.0, gamma="scale",
            class_weight="balanced", cache_size=250, random_state=cfg.seed + 1,
        ).fit(xf2_hl, y_sub[m01])
        spec01 = {"sp01_raw": sp01_raw, "sp01_hl": sp01_hl, "sp01_poly": sp01_poly}

    # 1-vs-2 Specialist ("30 vs No Heavy Trucks"): Hellinger(F12 + M_ce) RBF + Poly-2 + HGB
    spec12: Optional[Dict] = None
    sc_f12_hl = None
    sc_s12_hgb = None
    if 1 in classes and 2 in classes:
        m12 = (y_sub == 1) | (y_sub == 2)
        f12_hl_in = hellinger_power_map(np.hstack([br_sub["F12"][m12], br_sub["M_ce"][m12]]))
        sc_f12_hl = StandardScaler().fit(f12_hl_in)
        xf12_hl = l2_normalize_rows(sc_f12_hl.transform(f12_hl_in))
        sp12_hl = _cal_svc(
            cfg, kernel="rbf", C=cfg.spec12_c, gamma="scale", cache_size=250, random_state=cfg.seed,
        ).fit(xf12_hl, y_sub[m12])
        sp12_poly = _cal_svc(
            cfg, kernel="poly", degree=2, C=cfg.spec12_poly_c, coef0=1.0, gamma="scale",
            cache_size=250, random_state=cfg.seed + 1,
        ).fit(xf12_hl, y_sub[m12])
        sc_s12_hgb = {k: StandardScaler().fit(br_sub[k][m12]) for k in cfg.s12_hgb_keys}
        xs12_hgb = np.hstack([sc_s12_hgb[k].transform(br_sub[k][m12]) for k in cfg.s12_hgb_keys])
        sp12_hgb = HistGradientBoostingClassifier(
            max_iter=cfg.spec12_hgb_iter, learning_rate=cfg.spec12_hgb_lr, random_state=cfg.seed
        ).fit(xs12_hgb, y_sub[m12])
        spec12 = {"sp12_hl": sp12_hl, "sp12_poly": sp12_poly, "sp12_hgb": sp12_hgb}

    return {
        "meta": {
            "cfg": cfg,
            "quality_thresholds": q_thresh,
            "classes": classes,
            "prim_sc_raw": prim_sc_raw,
            "prim_sc_hl": prim_sc_hl,
            "sem_sc": sem_sc,
            "lda": lda,
            "cents": cents,
            "sc_f2_raw": sc_f2_raw,
            "sc_f2_hl": sc_f2_hl,
            "sc_f12_hl": sc_f12_hl,
            "sc_s12_hgb": sc_s12_hgb,
            "stacker": stacker,
        },
        "primary": {
            "svm_raw": svm_raw,
            "svm_hl": svm_hl,
            "poly_hl": poly_hl,
            "lr_raw": lr_raw,
            "hgb_rich": hgb_rich,
            "classes": classes,
        },
        "stacker": stacker,
        "spec01": spec01,
        "spec12": spec12,
    }


def _merge_with_aug(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    mask: np.ndarray,
    br_aug: Optional[Dict[str, np.ndarray]] = None,
    y_aug: Optional[np.ndarray] = None,
    aug_parent_indices: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    sub = {k: v[mask] for k, v in br_clean.items()}
    y_sub = y_clean[mask]
    if br_aug is None or y_aug is None or aug_parent_indices is None:
        return sub, y_sub
    allowed = np.where(mask)[0]
    amask = np.isin(aug_parent_indices, allowed)
    if not np.any(amask):
        return sub, y_sub
    merged = {k: np.vstack([sub[k], br_aug[k][amask]]) for k in sub}
    return merged, np.concatenate([y_sub, y_aug[amask]])


def fit_stacked_pipeline(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    groups_clean: np.ndarray,
    mask: np.ndarray,
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
    br_aug: Optional[Dict[str, np.ndarray]] = None,
    y_aug: Optional[np.ndarray] = None,
    aug_parent_indices: Optional[np.ndarray] = None,
) -> Dict:
    """Fit a 3-fold group-OOF LogisticRegression meta-stacker and final full-subset bundle."""
    sub_idx = np.where(mask)[0]
    y_sub_clean = y_clean[sub_idx]
    g_sub_clean = groups_clean[sub_idx]
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cfg.seed)

    oof_comps: Dict[str, Optional[np.ndarray]] = {}
    for f_i, (_, val_local) in enumerate(sgkf.split(sub_idx, y_sub_clean, g_sub_clean), start=1):
        tf = time.time()
        val_global = np.zeros(len(y_clean), dtype=bool)
        val_global[sub_idx[val_local]] = True
        tr_global = mask & (~val_global)

        br_tr, y_tr = _merge_with_aug(br_clean, y_clean, tr_global, br_aug, y_aug, aug_parent_indices)
        br_va = {k: v[val_global] for k, v in br_clean.items()}
        mdl_f = fit_base_bundle(br_tr, y_tr, cfg, q_thresh)
        comp_f = predict_components(br_va, mdl_f)
        for k, arr in comp_f.items():
            if arr is None:
                oof_comps[k] = None
            else:
                if k not in oof_comps or oof_comps[k] is None:
                    shape = (len(y_sub_clean), arr.shape[1]) if arr.ndim == 2 else (len(y_sub_clean),)
                    oof_comps[k] = np.zeros(shape, dtype=np.float32)
                oof_comps[k][val_local] = arr
        print(f"  [Meta-OOF {f_i}/3] n_train={len(y_tr)}, n_val={len(val_local)} ({time.time() - tf:.1f}s)", flush=True)

    stacker = LogisticRegression(
        C=cfg.meta_stacker_c, max_iter=1000, random_state=cfg.seed
    ).fit(build_meta_feature_matrix(oof_comps), y_sub_clean)

    br_full, y_full = _merge_with_aug(br_clean, y_clean, mask, br_aug, y_aug, aug_parent_indices)
    print(f"  [Full Fit] Fitting ensemble & specialists on {len(y_full)} samples...", flush=True)
    return fit_base_bundle(br_full, y_full, cfg, q_thresh, stacker=stacker)


def save_compressed_bundle(bundle: Dict, models_dir: Path) -> Dict[str, float]:
    """Quantize SVMs to float16 and persist modular xz-compressed artifacts (< 25 MB each)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    stale = models_dir / "primary_model.joblib"
    if stale.exists():
        stale.unlink()

    p = bundle["primary"]
    for mdl in (p["svm_raw"], p["svm_hl"], p["poly_hl"]):
        quantize_svm_float16(mdl)
    if bundle["spec01"] is not None:
        for k in ("sp01_raw", "sp01_hl", "sp01_poly"):
            quantize_svm_float16(bundle["spec01"][k])
    if bundle["spec12"] is not None:
        for k in ("sp12_hl", "sp12_poly"):
            quantize_svm_float16(bundle["spec12"][k])

    artifacts = {
        "pipeline_config.joblib": bundle["meta"],
        "primary_svm_raw.joblib": {"svm_raw": p["svm_raw"], "lr_raw": p["lr_raw"]},
        "primary_svm_hl.joblib": {"svm_hl": p["svm_hl"], "hgb_rich": p["hgb_rich"]},
        "primary_poly_hl.joblib": {"poly_hl": p["poly_hl"]},
        "specialist_01.joblib": bundle["spec01"],
        "specialist_12.joblib": bundle["spec12"],
    }
    sizes_mb: Dict[str, float] = {}
    for fname, obj in artifacts.items():
        fp = models_dir / fname
        joblib.dump(obj, fp, compress=("xz", 3))
        sizes_mb[fname] = fp.stat().st_size / (1024 * 1024)
    return sizes_mb


def main():
    ap = argparse.ArgumentParser(description="Train Placebo v2 Traffic Sign Recognition pipeline.")
    ap.add_argument("--data-dir", required=True, help="Path to Training Set directory (with class folders 0..N)")
    ap.add_argument("--models-dir", default="models", help="Output directory for compressed model artifacts")
    ap.add_argument("--eval-cv", action="store_true", help="Run 5-fold track-grouped CV evaluation")
    ap.add_argument("--eval-test", action="store_true", help="Evaluate once on the held-out ~17%% test split")
    args = ap.parse_args()

    cfg = PipelineConfig()
    data_dir = Path(args.data_dir)
    models_dir = Path(args.models_dir)

    t0 = time.time()
    paths, labels, groups = discover_dataset(data_dir)
    splits = build_track_splits(labels, groups, cfg.seed)
    print(f"Discovered {len(paths)} images across {len(np.unique(labels))} classes and {len(np.unique(groups))} tracks.")

    train_pool_mask = (splits != "test")
    images = Parallel(n_jobs=-1, batch_size=32)(delayed(load_and_sanitize_image)(p) for p in paths)
    raw_q_all = np.array(
        Parallel(n_jobs=-1, batch_size=32)(delayed(compute_raw_quality)(im) for im in images),
        dtype=np.float32,
    )
    q_thresh_cv = calibrate_quality_thresholds(raw_q_all[train_pool_mask])
    q_thresh_full = calibrate_quality_thresholds(raw_q_all)

    aug_parent_indices = np.arange(0, len(paths), cfg.aug_stride, dtype=np.int64)

    if args.eval_cv or args.eval_test:
        print("Extracting clean & proportional-augmentation features for evaluation...")
        items_cv = Parallel(n_jobs=-1, batch_size=32)(
            delayed(extract_all_branches)(im, q_thresh_cv["spread_40th"], cfg) for im in images
        )
        branches_cv = {k: np.array([it[k] for it in items_cv], dtype=np.float32) for k in items_cv[0]}
        br_aug_cv, y_aug_cv = generate_proportional_aug_branches(images, labels, q_thresh_cv["spread_40th"], cfg)

        if args.eval_cv:
            print("\n--- 5-Fold Track-Grouped CV Evaluation ---")
            oof_preds = np.zeros(train_pool_mask.sum(), dtype=int)
            cv_idx = np.where(train_pool_mask)[0]
            y_cv = labels[train_pool_mask]
            splits_cv = splits[train_pool_mask]
            fold_wf1 = []
            for fold in range(5):
                vm_full = (splits == f"fold_{fold}")
                tm_full = train_pool_mask & (~vm_full)
                mdl = fit_stacked_pipeline(
                    branches_cv, labels, groups, tm_full, cfg, q_thresh_cv,
                    br_aug=br_aug_cv, y_aug=y_aug_cv, aug_parent_indices=aug_parent_indices,
                )
                comp_v = predict_components({k: v[vm_full] for k, v in branches_cv.items()}, mdl)
                pr = route_hybrid_cascade(comp_v, mdl["primary"]["classes"], cfg, stacker=mdl["stacker"])
                vm_local = (splits_cv == f"fold_{fold}")
                oof_preds[vm_local] = pr
                fold_wf1.append(f1_score(y_cv[vm_local], pr, average="weighted"))
            print(f"Mean Fold Weighted F1: {np.mean(fold_wf1)*100:.2f}% ± {np.std(fold_wf1)*100:.2f}%")
            print(f"OOF Weighted F1:       {f1_score(y_cv, oof_preds, average='weighted')*100:.2f}%")
            print(f"OOF Macro F1:          {f1_score(y_cv, oof_preds, average='macro')*100:.2f}%")
            print("Confusion Matrix (CV):\n", confusion_matrix(y_cv, oof_preds))

        if args.eval_test:
            print("\n--- Held-Out Locked Test Split Evaluation ---")
            test_mask = (splits == "test")
            mdl_test = fit_stacked_pipeline(
                branches_cv, labels, groups, train_pool_mask, cfg, q_thresh_cv,
                br_aug=br_aug_cv, y_aug=y_aug_cv, aug_parent_indices=aug_parent_indices,
            )
            comp_te = predict_components({k: v[test_mask] for k, v in branches_cv.items()}, mdl_test)
            preds_test = route_hybrid_cascade(comp_te, mdl_test["primary"]["classes"], cfg, stacker=mdl_test["stacker"])
            y_te = labels[test_mask]
            print(f"Locked Test Weighted F1: {f1_score(y_te, preds_test, average='weighted')*100:.2f}%")
            print(f"Locked Test Macro F1:    {f1_score(y_te, preds_test, average='macro')*100:.2f}%")
            print(f"Locked Test Accuracy:    {np.mean(y_te == preds_test)*100:.2f}% ({(y_te != preds_test).sum()} errors / {len(y_te)})")
            print("Confusion Matrix (Test):\n", confusion_matrix(y_te, preds_test))
            print(classification_report(y_te, preds_test, digits=4))

    print("\nTraining final Placebo v2 production model on 100% of data...")
    items_full = Parallel(n_jobs=-1, batch_size=32)(
        delayed(extract_all_branches)(im, q_thresh_full["spread_40th"], cfg) for im in images
    )
    branches_full = {k: np.array([it[k] for it in items_full], dtype=np.float32) for k in items_full[0]}
    br_aug_full, y_aug_full = generate_proportional_aug_branches(images, labels, q_thresh_full["spread_40th"], cfg)

    vals, cnts = np.unique(labels, return_counts=True)
    majority_cls = int(vals[int(np.argmax(cnts))])
    cfg_final = replace(cfg, fallback_class=majority_cls)

    full_mask = np.ones(len(paths), dtype=bool)
    final_bundle = fit_stacked_pipeline(
        branches_full, labels, groups, full_mask, cfg_final, q_thresh_full,
        br_aug=br_aug_full, y_aug=y_aug_full, aug_parent_indices=aug_parent_indices,
    )
    sizes_mb = save_compressed_bundle(final_bundle, models_dir)

    print(f"Saved compressed Placebo v2 models to {models_dir} in {time.time() - t0:.1f}s:")
    for fname, sz in sizes_mb.items():
        print(f"  {fname:26s}: {sz:.2f} MB")


if __name__ == "__main__":
    main()

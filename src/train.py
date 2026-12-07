"""
Mockingbird Training, Leak-Free Fold-0 Validation & LZMA Packaging
=================================================================
Modes:
  --validate-fold0 : Leak-free Fold-0 Clean (1,170) + Fold-0 16-Stress (2,400) validation
                     (stores hash-keyed caches inside --cache-dir for fast re-runs).
  --eval-cv        : Full 5-fold track-grouped CV on train pool (N=5,790).
  --train-final    : Train 100%-data Mockingbird production bundle, verify pre/post LZMA
                     equivalence, and export <100MB/file compressed artifacts.
"""

import argparse
import gc
import hashlib
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.augment import STRESS_NAMES, apply_stress_variation, generate_dual_regime_aug_branches
from src.config import PipelineConfig
from src.ensemble import (
    BASE_EXPERT_NAMES,
    build_meta_feature_matrix,
    fit_mockingbird_bundle,
    load_models,
    predict_batch,
    predict_components,
    route_mockingbird_cascade,
    save_lzma_bundle,
)
from src.features import extract_all_features
from src.quality import calibrate_quality_thresholds, compute_raw_quality
from src.sanitize import list_png_files, load_and_sanitize_image


def compute_pipeline_hash(cfg: PipelineConfig) -> str:
    """Compute SHA256 digest of config and feature/augment source files for cache safety."""
    src_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(repr(asdict(cfg)).encode("utf-8"))
    for fname in ("config.py", "quality.py", "preprocess.py", "features.py", "augment.py"):
        p = src_dir / fname
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def discover_dataset(data_dir: Path) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Scan numeric class subdirectories and recover physical sign track IDs."""
    class_dirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()],
        key=lambda d: int(d.name),
    )
    assert class_dirs, f"No numeric class directories found in {data_dir}"
    paths, labels, groups = [], [], []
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
    """Build deterministic track-grouped 1/6 test holdout + 5-fold train CV splits."""
    uniq_groups, first_idx = np.unique(groups, return_index=True)
    group_labels = labels[first_idx]
    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    train_g_idx, test_g_idx = next(sgkf_test.split(uniq_groups, group_labels, groups=uniq_groups))

    group_to_split = {str(g): "test" for g in uniq_groups[test_g_idx]}
    tr_groups, tr_labels = uniq_groups[train_g_idx], group_labels[train_g_idx]
    sgkf_5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_id, (_, val_g_idx) in enumerate(sgkf_5.split(tr_groups, tr_labels, groups=tr_groups)):
        for g in tr_groups[val_g_idx]:
            group_to_split[str(g)] = f"fold_{fold_id}"
    return np.array([group_to_split[str(g)] for g in groups])


def filter_pool_by_mask(
    mask: np.ndarray,
    br_pool: Optional[Dict[str, np.ndarray]],
    y_pool: Optional[np.ndarray],
    pidx_pool: Optional[np.ndarray],
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[np.ndarray]]:
    """Filter augmented branches so no sample derived from held-out tracks leaks in."""
    if br_pool is None or y_pool is None or pidx_pool is None:
        return None, None
    allowed = np.where(mask)[0]
    keep = np.isin(pidx_pool, allowed)
    if not np.any(keep):
        return None, None
    return {k: v[keep] for k, v in br_pool.items()}, y_pool[keep]


def balance_oof_stress_subset(y_arr: np.ndarray, seed: int) -> np.ndarray:
    """Cap Class-0 synthetic stress duplicates in stacker OOF to avoid prior distortion."""
    rng = np.random.default_rng(seed)
    other_cnts = [int((y_arr == c).sum()) for c in range(1, 5) if (y_arr == c).any()]
    c0_cap = int(np.mean(other_cnts) * 0.45) if other_cnts else int((y_arr == 0).sum())
    keep_idx: List[int] = []
    for c in sorted(np.unique(y_arr)):
        ci = np.where(y_arr == c)[0]
        if c == 0 and len(ci) > c0_cap:
            ci = np.sort(rng.choice(ci, size=c0_cap, replace=False))
        keep_idx.extend(ci.tolist())
    return np.array(sorted(keep_idx), dtype=np.int64)


def fit_stacked_pipeline(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    groups_clean: np.ndarray,
    mask: np.ndarray,
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
    br_mild: Dict[str, np.ndarray],
    y_mild: np.ndarray,
    pidx_mild: np.ndarray,
    br_stress: Dict[str, np.ndarray],
    y_stress: np.ndarray,
    pidx_stress: np.ndarray,
    cache_oof_path: Optional[Path] = None,
) -> Tuple[Dict, Dict, np.ndarray]:
    """Fit 3-fold Group-OOF Stage-1 meta-stacker and final full-subset Mockingbird bundle."""
    sub_idx = np.where(mask)[0]
    y_sub_clean, g_sub_clean = y_clean[sub_idx], groups_clean[sub_idx]
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cfg.seed)

    oof_clean_comps: Dict[str, np.ndarray] = {}
    oof_stress_list: List[Dict[str, np.ndarray]] = []
    oof_stress_y: List[np.ndarray] = []

    for f_i, (_, val_local) in enumerate(sgkf.split(sub_idx, y_sub_clean, g_sub_clean), start=1):
        tf = time.time()
        val_global = np.zeros(len(y_clean), dtype=bool)
        val_global[sub_idx[val_local]] = True
        tr_global = mask & (~val_global)

        br_m_tr, y_m_tr = filter_pool_by_mask(tr_global, br_mild, y_mild, pidx_mild)
        br_s_tr, y_s_tr = filter_pool_by_mask(tr_global, br_stress, y_stress, pidx_stress)
        mdl_f = fit_mockingbird_bundle(
            {k: v[tr_global] for k, v in br_clean.items()}, y_clean[tr_global],
            br_m_tr, y_m_tr, br_s_tr, y_s_tr, cfg, q_thresh,
        )

        comp_c = predict_components({k: v[val_global] for k, v in br_clean.items()}, mdl_f)
        for k, arr in comp_c.items():
            if k not in oof_clean_comps:
                shape = (len(y_sub_clean), arr.shape[1]) if arr.ndim == 2 else (len(y_sub_clean),)
                oof_clean_comps[k] = np.zeros(shape, dtype=np.float32)
            oof_clean_comps[k][val_local] = arr

        br_s_va, y_s_va = filter_pool_by_mask(val_global, br_stress, y_stress, pidx_stress)
        if br_s_va is not None:
            oof_stress_list.append(predict_components(br_s_va, mdl_f))
            oof_stress_y.append(y_s_va)

        del mdl_f, br_m_tr, br_s_tr
        gc.collect()
        print(f"  [Mockingbird Meta-OOF {f_i}/3] n_val_clean={len(val_local)} ({time.time() - tf:.1f}s)", flush=True)

    all_keys = list(oof_clean_comps.keys())
    comb_stress = {k: np.concatenate([d[k] for d in oof_stress_list], axis=0) for k in all_keys}
    y_stress_all = np.concatenate(oof_stress_y)
    keep_s = balance_oof_stress_subset(y_stress_all, cfg.seed)
    comb_comps = {k: np.concatenate([oof_clean_comps[k], comb_stress[k][keep_s]], axis=0) for k in all_keys}
    y_stk = np.concatenate([y_sub_clean, y_stress_all[keep_s]])

    if cache_oof_path is not None:
        joblib.dump({"comb_comps": comb_comps, "y_stk": y_stk, "oof_clean": oof_clean_comps, "y_clean": y_sub_clean}, cache_oof_path, compress=1)

    stacker = LogisticRegression(C=cfg.meta_stacker_c, class_weight=None, max_iter=1500, random_state=cfg.seed).fit(
        build_meta_feature_matrix(comb_comps, include_quality=True), y_stk
    )

    br_m_full, y_m_full = filter_pool_by_mask(mask, br_mild, y_mild, pidx_mild)
    br_s_full, y_s_full = filter_pool_by_mask(mask, br_stress, y_stress, pidx_stress)
    print(f"  [Mockingbird Bundle] Fitting 9 experts + dual specialists on clean={int(mask.sum())}, mild={len(y_m_full)}, stress={len(y_s_full)}...", flush=True)
    bundle = fit_mockingbird_bundle(
        {k: v[mask] for k, v in br_clean.items()}, y_clean[mask],
        br_m_full, y_m_full, br_s_full, y_s_full, cfg, q_thresh, stacker=stacker,
    )
    return bundle, oof_clean_comps, y_sub_clean


def load_or_build_feature_cache(
    cache_path: Optional[Path],
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
    cfg_hash: str,
) -> Dict:
    """Load hash-verified feature cache or extract clean + mild + stress branches once."""
    if cache_path is not None and cache_path.is_file():
        cobj = joblib.load(cache_path)
        if cobj.get("cfg_hash") == cfg_hash:
            print(f"Loaded hash-verified cache ({cfg_hash}) from {cache_path}", flush=True)
            return cobj
        print(f"Cache hash mismatch ({cobj.get('cfg_hash')} != {cfg_hash}); rebuilding...", flush=True)

    print(f"Extracting Mockingbird multi-view branches (hash={cfg_hash})...", flush=True)
    def _extract_single(im):
        import cv2 as _cv2
        _cv2.setNumThreads(1)
        return extract_all_features(im, spread_thresh, cfg)
    items = Parallel(n_jobs=6, batch_size=32)(delayed(_extract_single)(im) for im in images)
    br_clean = {k: np.array([it[k] for it in items], dtype=np.float32) for k in items[0]}
    del items
    br_m, y_m, p_m, br_s, y_s, p_s = generate_dual_regime_aug_branches(images, labels, spread_thresh, cfg)
    cobj = {"cfg_hash": cfg_hash, "br_clean": br_clean, "br_m": br_m, "y_m": y_m, "p_m": p_m, "br_s": br_s, "y_s": y_s, "p_s": p_s}
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(cobj, cache_path, compress=1)
    return cobj


def run_fold0_validation(
    images: List[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    splits: np.ndarray,
    cfg: PipelineConfig,
    cache_dir: Optional[Path] = None,
) -> None:
    """Validate Mockingbird strictly on unseen Fold-0 tracks (clean + 16 stress regimes)."""
    train_pool = (splits != "test")
    fold0 = (splits == "fold_0")
    tr_mask = train_pool & (~fold0)

    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh = calibrate_quality_thresholds(raw_q_all[train_pool])
    cfg_hash = compute_pipeline_hash(cfg)

    cache_path = (cache_dir / f"mockingbird_cv_{cfg_hash}.joblib") if cache_dir is not None else None
    cobj = load_or_build_feature_cache(cache_path, images, labels, q_thresh["spread_40th"], cfg, cfg_hash)
    br_clean, br_m, y_m, p_m, br_s, y_s, p_s = (
        cobj["br_clean"], cobj["br_m"], cobj["y_m"], cobj["p_m"], cobj["br_s"], cobj["y_s"], cobj["p_s"]
    )

    oof_cache = (cache_dir / f"mockingbird_f0_oof_{cfg_hash}.joblib") if cache_dir is not None else None
    bundle, _, _ = fit_stacked_pipeline(br_clean, labels, groups, tr_mask, cfg, q_thresh, br_m, y_m, p_m, br_s, y_s, p_s, cache_oof_path=oof_cache)

    c_f0 = predict_components({k: v[fold0] for k, v in br_clean.items()}, bundle)
    y_f0 = labels[fold0]
    print("\n=== FOLD-0 PER-EXPERT CHECK (Unseen Tracks) ===")
    for ename in BASE_EXPERT_NAMES:
        ep = bundle["meta"]["classes"][np.argmax(c_f0[ename], axis=1)]
        print(f"  {ename:16s}: WF1={f1_score(y_f0, ep, average='weighted')*100:.2f}% | C0={f1_score(y_f0==0, ep==0)*100:.1f} | C2={f1_score(y_f0==2, ep==2)*100:.1f}")

    pr_blend, _ = route_mockingbird_cascade(c_f0, bundle["meta"]["classes"], cfg, stacker=None)
    pr_stk, _ = route_mockingbird_cascade(c_f0, bundle["meta"]["classes"], cfg, stacker=bundle["stacker"])
    f0_imgs = [im for im, m in zip(images, fold0) if m]
    pr_tta = np.array(predict_batch(f0_imgs, bundle), dtype=int)

    print("\n=== FOLD-0 CLEAN VALIDATION (Unseen Tracks) ===")
    for nm, pr in [("Weighted Primary (no TTA)", pr_blend), ("Stage-1+2 (no TTA)", pr_stk), ("Full Mockingbird + TTA", pr_tta)]:
        wf1 = f1_score(y_f0, pr, average="weighted") * 100
        mf1 = f1_score(y_f0, pr, average="macro") * 100
        acc = accuracy_score(y_f0, pr) * 100
        print(f"  {nm:30s}: WF1={wf1:.2f}% | Mac={mf1:.2f}% | Acc={acc:.2f}% | Err={int((pr!=y_f0).sum())}/{len(y_f0)}")

    print("\n=== FOLD-0 16-REGIME SYNTHETIC STRESS BENCHMARK (Unseen Tracks) ===")
    rng_bal = np.random.default_rng(777)
    bal_idx = np.array(sorted([idx for c in range(5) for idx in rng_bal.choice(np.where(y_f0 == c)[0], size=min(30, int((y_f0 == c).sum())), replace=False)]), dtype=int)
    f0_bal_imgs = [f0_imgs[i] for i in bal_idx]
    y_bal = y_f0[bal_idx]
    all_gt, all_pr = [], []
    for m_idx, name in enumerate(STRESS_NAMES):
        st_pr = np.array(predict_batch([apply_stress_variation(im, m_idx, 1234 + i) for i, im in enumerate(f0_bal_imgs)], bundle), dtype=int)
        all_gt.append(y_bal)
        all_pr.append(st_pr)
        print(f"  Stress [{name:15s}]: Acc={accuracy_score(y_bal, st_pr)*100:6.2f}% | WF1={f1_score(y_bal, st_pr, average='weighted')*100:6.2f}%")
    yg, pg = np.concatenate(all_gt), np.concatenate(all_pr)
    print(f"  ==> ALL 16 STRESS COMBINED (n={len(yg)}): Acc={accuracy_score(yg, pg)*100:.2f}% | Macro F1={f1_score(yg, pg, average='macro')*100:.2f}%")
    print("  Balanced 16-Stress Confusion Matrix:\n", confusion_matrix(yg, pg))


def train_production_bundle(
    images: List[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    cfg: PipelineConfig,
    models_dir: Path,
    cache_dir: Optional[Path] = None,
) -> None:
    """Train 100%-data Mockingbird production bundle, verify LZMA parity, and export <100MB/file."""
    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh_full = calibrate_quality_thresholds(raw_q_all)
    cfg_hash = compute_pipeline_hash(cfg)

    full_cache = (cache_dir / f"mockingbird_full_{cfg_hash}.joblib") if cache_dir is not None else None
    fc = load_or_build_feature_cache(full_cache, images, labels, q_thresh_full["spread_40th"], cfg, cfg_hash)

    vals, cnts = np.unique(labels, return_counts=True)
    cfg_final = replace(cfg, fallback_class=int(vals[int(np.argmax(cnts))]))

    full_mask = np.ones(len(images), dtype=bool)
    oof_cache = (cache_dir / f"mockingbird_full_oof_{cfg_hash}.joblib") if cache_dir is not None else None
    final_bundle, _, _ = fit_stacked_pipeline(
        fc["br_clean"], labels, groups, full_mask, cfg_final, q_thresh_full,
        fc["br_m"], fc["y_m"], fc["p_m"], fc["br_s"], fc["y_s"], fc["p_s"],
        cache_oof_path=oof_cache,
    )

    sample_idx = np.linspace(0, len(images) - 1, 200, dtype=int)
    sample_imgs = [images[i] for i in sample_idx]
    pre_preds = predict_batch(sample_imgs, final_bundle)

    sizes_mb = save_lzma_bundle(final_bundle, models_dir)
    del final_bundle
    gc.collect()
    reloaded = load_models(models_dir)
    post_preds = predict_batch(sample_imgs, reloaded)
    eq_rate = float(np.mean(np.array(pre_preds) == np.array(post_preds))) * 100.0
    print(f"\n[LZMA Verification] Pre vs Post float16+LZMA exact match (200 imgs): {eq_rate:.2f}%", flush=True)
    assert eq_rate >= 99.5, f"Unexpected LZMA parity drop: {eq_rate:.2f}%"
    for fn, sz in sorted(sizes_mb.items()):
        print(f"  {fn:28s}: {sz:6.2f} MB", flush=True)
        assert sz < 99.0, f"Artifact {fn} exceeded 99 MB limit!"
    print(f"  {'TOTAL':28s}: {sum(sizes_mb.values()):6.2f} MB", flush=True)


def run_eval_cv(
    images: List[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    splits: np.ndarray,
    cfg: PipelineConfig,
    cache_dir: Optional[Path] = None,
) -> None:
    """Run full 5-fold track-grouped CV on train pool (N=5,790)."""
    train_pool = (splits != "test")
    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh_cv = calibrate_quality_thresholds(raw_q_all[train_pool])
    cfg_hash = compute_pipeline_hash(cfg)
    cv_cache = (cache_dir / f"mockingbird_cv_{cfg_hash}.joblib") if cache_dir is not None else None
    cobj = load_or_build_feature_cache(cv_cache, images, labels, q_thresh_cv["spread_40th"], cfg, cfg_hash)

    oof_preds = np.zeros(int(train_pool.sum()), dtype=int)
    y_cv = labels[train_pool]
    splits_cv = splits[train_pool]
    fold_wf1 = []
    for fold in range(5):
        vm_full = (splits == f"fold_{fold}")
        tm_full = train_pool & (~vm_full)
        mdl, _, _ = fit_stacked_pipeline(
            cobj["br_clean"], labels, groups, tm_full, cfg, q_thresh_cv,
            cobj["br_m"], cobj["y_m"], cobj["p_m"], cobj["br_s"], cobj["y_s"], cobj["p_s"],
        )
        pr = np.array(predict_batch([im for im, m in zip(images, vm_full) if m], mdl), dtype=int)
        vm_loc = (splits_cv == f"fold_{fold}")
        oof_preds[vm_loc] = pr
        fold_wf1.append(f1_score(y_cv[vm_loc], pr, average="weighted"))
        del mdl
        gc.collect()
    print(f"Mean Fold Weighted F1: {np.mean(fold_wf1)*100:.2f}% +/- {np.std(fold_wf1)*100:.2f}%")
    print(f"OOF Weighted F1:       {f1_score(y_cv, oof_preds, average='weighted')*100:.2f}%")
    print(f"OOF Macro F1:          {f1_score(y_cv, oof_preds, average='macro')*100:.2f}%")
    print(classification_report(y_cv, oof_preds, digits=4))


def main() -> None:
    """CLI entry point for Mockingbird validation, CV, and final production training."""
    ap = argparse.ArgumentParser(description="Train and validate Mockingbird Traffic Sign Classifier.")
    ap.add_argument("--data-dir", required=True, help="Path to Training Set directory")
    ap.add_argument("--models-dir", default="models", help="Directory to save LZMA artifacts")
    ap.add_argument("--cache-dir", default="", help="Optional cache directory outside git repo")
    ap.add_argument("--validate-fold0", action="store_true", help="Run Fold-0 clean + 16-stress validation")
    ap.add_argument("--eval-cv", action="store_true", help="Run full 5-fold track-grouped CV")
    ap.add_argument("--train-final", action="store_true", help="Train final 100%-data production bundle")
    args = ap.parse_args()

    cfg = PipelineConfig()
    t0 = time.time()
    paths, labels, groups = discover_dataset(Path(args.data_dir))
    splits = build_track_splits(labels, groups, cfg.seed)
    print(f"Discovered {len(paths)} images across {len(np.unique(labels))} classes and {len(np.unique(groups))} tracks.")
    images = Parallel(n_jobs=6, batch_size=32)(delayed(load_and_sanitize_image)(p) for p in paths)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    if args.validate_fold0:
        run_fold0_validation(images, labels, groups, splits, cfg, cache_dir=cache_dir)
    if args.eval_cv:
        run_eval_cv(images, labels, groups, splits, cfg, cache_dir=cache_dir)
    if args.train_final or (not args.validate_fold0 and not args.eval_cv):
        train_production_bundle(images, labels, groups, cfg, Path(args.models_dir), cache_dir=cache_dir)
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

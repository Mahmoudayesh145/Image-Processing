"""
Athena Training, Leak-Free Fold-0 Validation, Incremental Cache & LZMA Packaging
==============================================================================
Modes:
  --validate-fold0 : Leak-free Fold-0 Clean + Fold-0 16-Stress validation
                     (stores hash-keyed caches inside --cache-dir for fast re-runs).
  --eval-cv        : Full 5-fold track-grouped CV on train pool.
  --train-final    : Train 100%-data Athena production bundle, verify pre/post LZMA
                     equivalence, and export <99MB/file compressed artifacts.

2-Hour Extension Flags:
  --profile {full,fast} : 'full' = flagship RBF-SVC; 'fast' = Nystroem+LR (<4 min).
  --reuse-cache <path>  : Reuse unchanged image features and extract ONLY new images.
  --labels-csv <path>   : Optional flat CSV (`file_name,class`) instead of numeric folders.
"""

import argparse
import csv
import gc
import hashlib
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from src.augment import (
    STRESS_NAMES,
    _majority_class,
    apply_stress_variation,
    generate_dual_regime_aug_branches,
    generate_targeted_stress_pool,
    identify_rare_classes,
)
from src.config import PipelineConfig
from src.ensemble import (
    BASE_EXPERT_NAMES,
    DEFAULT_EXPERT_WEIGHTS,
    build_meta_feature_matrix,
    fit_athena_bundle,
    load_models,
    predict_batch,
    predict_components,
    predict_proba_batch,
    route_athena_cascade,
    save_lzma_bundle,
)
from src.features import extract_all_features
from src.quality import calibrate_quality_thresholds, compute_raw_quality
from src.sanitize import list_image_files, load_and_sanitize_image

_ROUTING_AND_MODEL_ONLY_FIELDS: Set[str] = {
    "seed", "fallback_class",
    "vb_svm_c", "ay_svm_c", "ay_lr_c", "vc_svm_c",
    "et_estimators", "et_max_depth", "hgb_max_iter", "hgb_lr",
    "p4_pca_dim", "p4_comb_new_boost", "p4_svm_c", "p4_lr_c", "p4_lsvc_c",
    "sp01_vb_c", "sp01_ay_c", "sp01_vc_c", "sp01_alpha", "sp01_thresh", "sp01_trig_p0",
    "sp12_vb_c", "sp12_vc_c", "sp12_beta", "sp12_gate_margin",
    "sp42_svm_c", "sp42_lr_c", "sp42_beta", "sp42_gate_margin",
    "meta_stacker_c", "hybrid_stack_weight",
    "tta_enabled", "recursive_input_scan", "active_pillars",
    "tta_conf_thresh", "tta_margin_01", "tta_margin_12", "tta_weights", "tta_trigger_pairs",
    "model_prefix", "allowed_extensions", "train_profile", "nystroem_components",
    "extra_pair_specialists", "class_prior_multipliers", "unknown_conf_thresh", "unknown_label",
}
_AUG_ONLY_FIELDS: Set[str] = {
    "c0_mild_per_img", "other_mild_stride", "c0_stress_per_img",
    "other_stress_mod", "p4_target_c0_rep",
    "symmetric_classes", "rare_class_ratio", "extra_rare_classes",
}


def _hash_files_and_dict(payload: dict, filenames: Tuple[str, ...]) -> str:
    src_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    h.update(repr(sorted(payload.items())).encode("utf-8"))
    for fname in filenames:
        p = src_dir / fname
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def compute_raw_extract_hash(cfg: PipelineConfig) -> str:
    """Hash preprocessing and feature code/config (invariant to classifier/routing tuning)."""
    d = {k: v for k, v in asdict(cfg).items() if k not in _ROUTING_AND_MODEL_ONLY_FIELDS and k not in _AUG_ONLY_FIELDS}
    return _hash_files_and_dict(d, ("quality.py", "preprocess.py", "features.py"))


def compute_aug_hash(cfg: PipelineConfig) -> str:
    """Hash augmentation multipliers, class policies, and augment.py bytes."""
    d = {k: v for k, v in asdict(cfg).items() if k in _AUG_ONLY_FIELDS}
    return _hash_files_and_dict(d, ("augment.py",))


def compute_pipeline_hash(cfg: PipelineConfig) -> str:
    """Combined feature + augmentation hash invariant to fast/full profile and scalar tuning."""
    d = {k: v for k, v in asdict(cfg).items() if k not in _ROUTING_AND_MODEL_ONLY_FIELDS}
    return _hash_files_and_dict(d, ("quality.py", "preprocess.py", "features.py", "augment.py"))


def discover_dataset(
    data_dir: Path,
    labels_csv: Optional[Path] = None,
    extensions: Tuple[str, ...] = (".png",),
) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Scan numeric class subdirs or optional labels CSV (`file_name,class`) and extract track IDs."""
    paths: List[Path] = []
    labels: List[int] = []
    groups: List[str] = []

    if labels_csv is not None:
        exts = tuple(e.lower() for e in extensions)
        with open(labels_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            entries = sorted(
                [(str(row["file_name"]).strip(), int(row["class"])) for row in reader],
                key=lambda x: x[0],
            )
        for fname, cls_id in entries:
            p = data_dir / fname
            if p.is_file() and p.name.lower().endswith(exts):
                parts = p.stem.split("_")
                track_num = parts[1] if len(parts) > 1 else p.stem
                paths.append(p)
                labels.append(cls_id)
                groups.append(f"c{cls_id}_t{track_num}")
    else:
        class_dirs = sorted(
            [d for d in data_dir.iterdir() if d.is_dir() and d.name.isdigit()],
            key=lambda d: int(d.name),
        )
        assert class_dirs, f"No numeric class directories found in {data_dir}"
        for c_dir in class_dirs:
            cls_id = int(c_dir.name)
            for p in list_image_files(c_dir, extensions=extensions):
                parts = p.stem.split("_")
                track_num = parts[1] if len(parts) > 1 else p.stem
                paths.append(p)
                labels.append(cls_id)
                groups.append(f"c{cls_id}_t{track_num}")

    assert paths, f"No matching images ({extensions}) discovered in {data_dir}"
    return paths, np.array(labels, dtype=int), np.array(groups)


def build_track_splits(labels: np.ndarray, groups: np.ndarray, seed: int) -> np.ndarray:
    """Build deterministic track-grouped holdout + 5-fold train CV splits for arbitrary N classes."""
    uniq_groups, first_idx = np.unique(groups, return_index=True)
    group_labels = labels[first_idx]
    min_tracks = min(int(np.sum(group_labels == c)) for c in np.unique(group_labels))
    n_test = min(6, max(2, min_tracks))

    sgkf_test = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    train_g_idx, test_g_idx = next(sgkf_test.split(uniq_groups, group_labels, groups=uniq_groups))

    group_to_split = {str(g): "test" for g in uniq_groups[test_g_idx]}
    tr_groups, tr_labels = uniq_groups[train_g_idx], group_labels[train_g_idx]
    min_tr_tracks = min(int(np.sum(tr_labels == c)) for c in np.unique(tr_labels))
    n_cv = min(5, max(2, min_tr_tracks))
    sgkf_5 = StratifiedGroupKFold(n_splits=n_cv, shuffle=True, random_state=seed)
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


def balance_oof_stress_subset(y_arr: np.ndarray, seed: int, rare_classes: Optional[Set[int]] = None) -> np.ndarray:
    """Cap synthetic stress duplicates of rare classes in stacker OOF to avoid prior distortion."""
    rng = np.random.default_rng(seed)
    r_set = {0} if rare_classes is None else set(rare_classes)
    other_cnts = [int((y_arr == c).sum()) for c in np.unique(y_arr) if int(c) not in r_set and (y_arr == c).any()]
    rare_cap = int(np.mean(other_cnts) * 0.45) if other_cnts else int(len(y_arr))
    keep_idx: List[int] = []
    for c in sorted(np.unique(y_arr)):
        ci = np.where(y_arr == c)[0]
        if int(c) in r_set and len(ci) > rare_cap:
            ci = np.sort(rng.choice(ci, size=rare_cap, replace=False))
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
    br_tgt: Optional[Dict[str, np.ndarray]] = None,
    y_tgt: Optional[np.ndarray] = None,
    pidx_tgt: Optional[np.ndarray] = None,
    cache_oof_path: Optional[Path] = None,
) -> Tuple[Dict, Dict, np.ndarray]:
    """Fit optional 3-fold Group-OOF Stage-1 meta-stacker and final Peregrine bundle."""
    sub_idx = np.where(mask)[0]
    y_sub_clean, g_sub_clean = y_clean[sub_idx], groups_clean[sub_idx]
    stacker = None
    oof_clean_comps: Dict[str, np.ndarray] = {}

    if cfg.hybrid_stack_weight > 0.0:
        rare_classes = identify_rare_classes(y_sub_clean, getattr(cfg, "rare_class_ratio", 0.35), getattr(cfg, "extra_rare_classes", ()))
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cfg.seed)
        oof_stress_list: List[Dict[str, np.ndarray]] = []
        oof_stress_y: List[np.ndarray] = []

        for f_i, (_, val_local) in enumerate(sgkf.split(sub_idx, y_sub_clean, g_sub_clean), start=1):
            tf = time.time()
            val_global = np.zeros(len(y_clean), dtype=bool)
            val_global[sub_idx[val_local]] = True
            tr_global = mask & (~val_global)

            br_m_tr, y_m_tr = filter_pool_by_mask(tr_global, br_mild, y_mild, pidx_mild)
            br_s_tr, y_s_tr = filter_pool_by_mask(tr_global, br_stress, y_stress, pidx_stress)
            br_t_tr, y_t_tr = filter_pool_by_mask(tr_global, br_tgt, y_tgt, pidx_tgt)
            mdl_f = fit_athena_bundle(
                {k: v[tr_global] for k, v in br_clean.items()}, y_clean[tr_global],
                br_m_tr, y_m_tr, br_s_tr, y_s_tr, cfg, q_thresh, br_tgt=br_t_tr, y_tgt=y_t_tr,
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

            del mdl_f, br_m_tr, br_s_tr, br_t_tr
            gc.collect()
            print(f"  [Athena Meta-OOF {f_i}/3] n_val_clean={len(val_local)} ({time.time() - tf:.1f}s)", flush=True)

        all_keys = list(oof_clean_comps.keys())
        comb_stress = {k: np.concatenate([d[k] for d in oof_stress_list], axis=0) for k in all_keys}
        y_stress_all = np.concatenate(oof_stress_y)
        keep_s = balance_oof_stress_subset(y_stress_all, cfg.seed, rare_classes=rare_classes)
        comb_comps = {k: np.concatenate([oof_clean_comps[k], comb_stress[k][keep_s]], axis=0) for k in all_keys}
        y_stk = np.concatenate([y_sub_clean, y_stress_all[keep_s]])

        if cache_oof_path is not None:
            joblib.dump({"comb_comps": comb_comps, "y_stk": y_stk, "oof_clean": oof_clean_comps, "y_clean": y_sub_clean}, cache_oof_path, compress=1)

        stacker = LogisticRegression(C=cfg.meta_stacker_c, class_weight=None, max_iter=1500, random_state=cfg.seed).fit(
            build_meta_feature_matrix(comb_comps, include_quality=True), y_stk
        )

    br_m_full, y_m_full = filter_pool_by_mask(mask, br_mild, y_mild, pidx_mild)
    br_s_full, y_s_full = filter_pool_by_mask(mask, br_stress, y_stress, pidx_stress)
    br_t_full, y_t_full = filter_pool_by_mask(mask, br_tgt, y_tgt, pidx_tgt)
    print(f"  [Athena Bundle] profile={getattr(cfg, 'train_profile', 'full')} | clean={int(mask.sum())}, mild={len(y_m_full) if y_m_full is not None else 0}, stress={len(y_s_full) if y_s_full is not None else 0}, tgt={len(y_t_full) if y_t_full is not None else 0}...", flush=True)
    bundle = fit_athena_bundle(
        {k: v[mask] for k, v in br_clean.items()}, y_clean[mask],
        br_m_full, y_m_full, br_s_full, y_s_full, cfg, q_thresh,
        br_tgt=br_t_full, y_tgt=y_t_full, stacker=stacker,
    )
    return bundle, oof_clean_comps, y_sub_clean


def _extract_clean_subset(images: List[np.ndarray], indices: List[int], spread_thresh: float, cfg: PipelineConfig) -> Dict[str, np.ndarray]:
    """Extract clean branches for a list of image indices in parallel."""
    if not indices:
        return {}
    def _extract_single(im):
        import cv2 as _cv2
        _cv2.setNumThreads(1)
        return extract_all_features(im, spread_thresh, cfg)
    items = Parallel(n_jobs=6, batch_size=32)(delayed(_extract_single)(images[i]) for i in indices)
    return {k: np.array([it[k] for it in items], dtype=np.float32) for k in items[0]}


def _remap_pool_and_merge(
    prev_br: Optional[Dict[str, np.ndarray]],
    prev_y: Optional[np.ndarray],
    prev_p: Optional[np.ndarray],
    old_to_new: Dict[int, int],
    new_br: Optional[Dict[str, np.ndarray]],
    new_y: Optional[np.ndarray],
    new_p: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Slice reused augmentation rows belonging to matched parents, remap indices, and merge delta."""
    parts_br, parts_y, parts_p = [], [], []
    if prev_br and prev_y is not None and prev_p is not None and old_to_new:
        keep_mask = np.array([int(p) in old_to_new for p in prev_p], dtype=bool)
        if np.any(keep_mask):
            parts_br.append({k: v[keep_mask] for k, v in prev_br.items()})
            parts_y.append(prev_y[keep_mask])
            parts_p.append(np.array([old_to_new[int(p)] for p in prev_p[keep_mask]], dtype=np.int64))
    if new_br and new_y is not None and new_p is not None and len(new_y) > 0:
        parts_br.append(new_br)
        parts_y.append(new_y)
        parts_p.append(new_p)
    assert parts_br, "Empty merged augmentation pool"
    keys = list(parts_br[0].keys())
    return (
        {k: np.concatenate([pb[k] for pb in parts_br], axis=0) for k in keys},
        np.concatenate(parts_y, axis=0),
        np.concatenate(parts_p, axis=0),
    )


def load_or_build_feature_cache(
    cache_path: Optional[Path],
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
    cfg_hash: str,
    signatures: List[Tuple[int, str, int, int]],
    reuse_cache_path: Optional[Path] = None,
) -> Tuple[Dict, float]:
    """Load exact hash-matched cache OR incrementally reuse unchanged images from --reuse-cache."""
    raw_hash = compute_raw_extract_hash(cfg)
    aug_hash = compute_aug_hash(cfg)

    if cache_path is not None and cache_path.is_file():
        cobj = joblib.load(cache_path)
        if cobj.get("cfg_hash") == cfg_hash and len(cobj.get("br_clean", {}).get("B_A", [])) == len(images):
            print(f"Loaded hash-verified cache ({cfg_hash}) from {cache_path}", flush=True)
            return cobj, float(cobj.get("spread_thresh", spread_thresh))
        print(f"Cache mismatch ({cobj.get('cfg_hash')} != {cfg_hash}); checking reuse or rebuilding...", flush=True)

    if reuse_cache_path is not None and reuse_cache_path.is_file():
        prev = joblib.load(reuse_cache_path)
        prev_sigs = prev.get("signatures", [])
        if prev.get("raw_hash") == raw_hash and prev_sigs:
            use_spread = float(prev.get("spread_thresh", spread_thresh))
            sig_to_old = {tuple(s): i for i, s in enumerate(prev_sigs)}
            old_to_new: Dict[int, int] = {}
            matched_new_idx: List[int] = []
            matched_old_idx: List[int] = []
            delta_idx: List[int] = []
            for ni, sig in enumerate(signatures):
                if tuple(sig) in sig_to_old:
                    oi = sig_to_old[tuple(sig)]
                    old_to_new[oi] = ni
                    matched_new_idx.append(ni)
                    matched_old_idx.append(oi)
                else:
                    delta_idx.append(ni)

            print(
                f"Reusing clean features for {len(matched_new_idx)}/{len(images)} unchanged images "
                f"from {reuse_cache_path}; extracting ONLY {len(delta_idx)} new images...",
                flush=True,
            )
            prev_clean = prev["br_clean"]
            clean_keys = list(prev_clean.keys())
            br_clean = {k: np.empty((len(images), prev_clean[k].shape[1]), dtype=np.float32) for k in clean_keys}
            if matched_new_idx:
                m_new_arr = np.array(matched_new_idx, dtype=np.int64)
                m_old_arr = np.array(matched_old_idx, dtype=np.int64)
                for k in clean_keys:
                    br_clean[k][m_new_arr] = prev_clean[k][m_old_arr]
            if delta_idx:
                br_delta = _extract_clean_subset(images, delta_idx, use_spread, cfg)
                d_arr = np.array(delta_idx, dtype=np.int64)
                for k in clean_keys:
                    br_clean[k][d_arr] = br_delta[k]

            rare_classes = identify_rare_classes(labels, getattr(cfg, "rare_class_ratio", 0.35), getattr(cfg, "extra_rare_classes", ()))
            maj_cls = _majority_class(labels)
            prev_classes = {int(s[0]) for s in prev_sigs}
            prev_rare = set(prev.get("rare_classes", ()))
            if prev.get("aug_hash") == aug_hash and prev_rare == {c for c in rare_classes if c in prev_classes}:
                if delta_idx:
                    d_m, d_ym, d_pm, d_s, d_ys, d_ps = generate_dual_regime_aug_branches(
                        images, labels, use_spread, cfg, indices=delta_idx, rare_classes=rare_classes,
                    )
                    d_t, d_yt, d_pt = generate_targeted_stress_pool(
                        images, labels, use_spread, cfg, indices=delta_idx, rare_classes=rare_classes, majority_cls=maj_cls,
                    )
                else:
                    d_m, d_ym, d_pm, d_s, d_ys, d_ps, d_t, d_yt, d_pt = None, None, None, None, None, None, None, None, None
                br_m, y_m, p_m = _remap_pool_and_merge(prev["br_m"], prev["y_m"], prev["p_m"], old_to_new, d_m, d_ym, d_pm)
                br_s, y_s, p_s = _remap_pool_and_merge(prev["br_s"], prev["y_s"], prev["p_s"], old_to_new, d_s, d_ys, d_ps)
                br_t, y_t, p_t = _remap_pool_and_merge(prev["br_t"], prev["y_t"], prev["p_t"], old_to_new, d_t, d_yt, d_pt)
            else:
                br_m, y_m, p_m, br_s, y_s, p_s = generate_dual_regime_aug_branches(
                    images, labels, use_spread, cfg, rare_classes=rare_classes,
                )
                br_t, y_t, p_t = generate_targeted_stress_pool(
                    images, labels, use_spread, cfg, rare_classes=rare_classes, majority_cls=maj_cls,
                )

            cobj = {
                "cfg_hash": cfg_hash, "raw_hash": raw_hash, "aug_hash": aug_hash,
                "rare_classes": sorted(rare_classes),
                "spread_thresh": use_spread, "signatures": signatures,
                "br_clean": br_clean, "br_m": br_m, "y_m": y_m, "p_m": p_m,
                "br_s": br_s, "y_s": y_s, "p_s": p_s, "br_t": br_t, "y_t": y_t, "p_t": p_t,
            }
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(cobj, cache_path, compress=1)
            return cobj, use_spread
        print(f"Cannot reuse {reuse_cache_path} (raw_hash mismatch or missing signatures); rebuilding...", flush=True)

    print(f"Extracting Athena multi-view branches (hash={cfg_hash}, n={len(images)})...", flush=True)
    br_clean = _extract_clean_subset(images, list(range(len(images))), spread_thresh, cfg)
    rare_classes = identify_rare_classes(labels, getattr(cfg, "rare_class_ratio", 0.35), getattr(cfg, "extra_rare_classes", ()))
    maj_cls = _majority_class(labels)
    br_m, y_m, p_m, br_s, y_s, p_s = generate_dual_regime_aug_branches(
        images, labels, spread_thresh, cfg, rare_classes=rare_classes,
    )
    br_t, y_t, p_t = generate_targeted_stress_pool(
        images, labels, spread_thresh, cfg, rare_classes=rare_classes, majority_cls=maj_cls,
    )
    cobj = {
        "cfg_hash": cfg_hash, "raw_hash": raw_hash, "aug_hash": aug_hash,
        "rare_classes": sorted(rare_classes),
        "spread_thresh": float(spread_thresh), "signatures": signatures,
        "br_clean": br_clean, "br_m": br_m, "y_m": y_m, "p_m": p_m,
        "br_s": br_s, "y_s": y_s, "p_s": p_s, "br_t": br_t, "y_t": y_t, "p_t": p_t,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(cobj, cache_path, compress=1)
    return cobj, float(spread_thresh)


def run_fold0_validation(
    images: List[np.ndarray],
    labels: np.ndarray,
    groups: np.ndarray,
    splits: np.ndarray,
    cfg: PipelineConfig,
    signatures: List[Tuple[int, str, int, int]],
    cache_dir: Optional[Path] = None,
    reuse_cache_path: Optional[Path] = None,
) -> None:
    """Validate Athena strictly on unseen Fold-0 tracks (clean + 16 stress regimes)."""
    train_pool = (splits != "test")
    fold0 = (splits == "fold_0")
    tr_mask = train_pool & (~fold0)

    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh = calibrate_quality_thresholds(raw_q_all[train_pool])
    cfg_hash = compute_pipeline_hash(cfg)

    cache_path = (cache_dir / f"{cfg.model_prefix}_cv_{cfg_hash}.joblib") if cache_dir is not None else None
    cobj, used_spread = load_or_build_feature_cache(
        cache_path, images, labels, q_thresh["spread_40th"], cfg, cfg_hash, signatures, reuse_cache_path=reuse_cache_path,
    )
    q_thresh["spread_40th"] = used_spread

    oof_cache = (cache_dir / f"{cfg.model_prefix}_f0_oof_{cfg_hash}.joblib") if cache_dir is not None else None
    bundle, _, _ = fit_stacked_pipeline(
        cobj["br_clean"], labels, groups, tr_mask, cfg, q_thresh,
        cobj["br_m"], cobj["y_m"], cobj["p_m"], cobj["br_s"], cobj["y_s"], cobj["p_s"],
        br_tgt=cobj["br_t"], y_tgt=cobj["y_t"], pidx_tgt=cobj["p_t"], cache_oof_path=oof_cache,
    )

    c_f0 = predict_components({k: v[fold0] for k, v in cobj["br_clean"].items()}, bundle)
    y_f0 = labels[fold0]
    classes = bundle["meta"]["classes"]
    print("\n=== FOLD-0 PER-EXPERT CHECK (Unseen Tracks) ===")
    for ename in BASE_EXPERT_NAMES:
        ep = classes[np.argmax(c_f0[ename], axis=1)]
        cls_str = " | ".join(f"C{int(c)}={f1_score(y_f0==c, ep==c)*100:.1f}" for c in classes[:6])
        print(f"  {ename:18s}: WF1={f1_score(y_f0, ep, average='weighted')*100:.2f}% | {cls_str}")

    pr_blend, _ = route_athena_cascade(c_f0, classes, cfg, stacker=None)
    f0_imgs = [im for im, m in zip(images, fold0) if m]
    pr_tta = np.array(predict_batch(f0_imgs, bundle), dtype=int)

    print("\n=== FOLD-0 CLEAN VALIDATION (Unseen Tracks) ===")
    for nm, pr in [("Stage-1+2 Cascade (no TTA)", pr_blend), ("Full Athena + TTA", pr_tta)]:
        wf1 = f1_score(y_f0, pr, average="weighted") * 100
        mf1 = f1_score(y_f0, pr, average="macro") * 100
        acc = accuracy_score(y_f0, pr) * 100
        print(f"  {nm:30s}: WF1={wf1:.2f}% | Mac={mf1:.2f}% | Acc={acc:.2f}% | Err={int((pr!=y_f0).sum())}/{len(y_f0)}")

    print("\n=== FOLD-0 16-REGIME SYNTHETIC STRESS BENCHMARK (Unseen Tracks) ===")
    rng_bal = np.random.default_rng(777)
    bal_idx = np.array(sorted([
        idx for c in sorted(np.unique(y_f0))
        for idx in rng_bal.choice(np.where(y_f0 == c)[0], size=min(30, int((y_f0 == c).sum())), replace=False)
    ]), dtype=int)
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
    signatures: List[Tuple[int, str, int, int]],
    cache_dir: Optional[Path] = None,
    reuse_cache_path: Optional[Path] = None,
) -> None:
    """Train 100%-data Athena production bundle, verify LZMA parity, and export <99MB/file."""
    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh_full = calibrate_quality_thresholds(raw_q_all)
    cfg_hash = compute_pipeline_hash(cfg)

    full_cache = (cache_dir / f"{cfg.model_prefix}_full_{cfg_hash}.joblib") if cache_dir is not None else None
    fc, used_spread = load_or_build_feature_cache(
        full_cache, images, labels, q_thresh_full["spread_40th"], cfg, cfg_hash, signatures, reuse_cache_path=reuse_cache_path,
    )
    q_thresh_full["spread_40th"] = used_spread

    vals, cnts = np.unique(labels, return_counts=True)
    cfg_final = replace(cfg, fallback_class=int(vals[int(np.argmax(cnts))]))

    full_mask = np.ones(len(images), dtype=bool)
    oof_cache = (cache_dir / f"{cfg.model_prefix}_full_oof_{cfg_hash}.joblib") if cache_dir is not None else None
    final_bundle, _, _ = fit_stacked_pipeline(
        fc["br_clean"], labels, groups, full_mask, cfg_final, q_thresh_full,
        fc["br_m"], fc["y_m"], fc["p_m"], fc["br_s"], fc["y_s"], fc["p_s"],
        br_tgt=fc["br_t"], y_tgt=fc["y_t"], pidx_tgt=fc["p_t"], cache_oof_path=oof_cache,
    )

    sample_idx = np.linspace(0, len(images) - 1, min(200, len(images)), dtype=int)
    sample_imgs = [images[i] for i in sample_idx]
    pre_preds = predict_batch(sample_imgs, final_bundle)

    if models_dir.is_dir():
        for old_pat in ("mockingbird_*.joblib", "peregrine_*.joblib"):
            for old_f in models_dir.glob(old_pat):
                old_f.unlink()

    sizes_mb = save_lzma_bundle(final_bundle, models_dir)
    del final_bundle
    gc.collect()
    reloaded = load_models(models_dir, prefix=cfg.model_prefix)
    post_preds = predict_batch(sample_imgs, reloaded)
    eq_rate = float(np.mean(np.array(pre_preds) == np.array(post_preds))) * 100.0
    print(f"\n[LZMA Verification] Pre vs Post float16+LZMA exact match ({len(sample_imgs)} imgs): {eq_rate:.2f}%", flush=True)
    assert eq_rate >= 99.0, f"Unexpected LZMA parity drop: {eq_rate:.2f}%"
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
    signatures: List[Tuple[int, str, int, int]],
    cache_dir: Optional[Path] = None,
    reuse_cache_path: Optional[Path] = None,
) -> None:
    """Run full K-fold track-grouped CV on train pool."""
    train_pool = (splits != "test")
    raw_q_all = np.array(Parallel(n_jobs=6, batch_size=32)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    q_thresh_cv = calibrate_quality_thresholds(raw_q_all[train_pool])
    cfg_hash = compute_pipeline_hash(cfg)
    cv_cache = (cache_dir / f"{cfg.model_prefix}_cv_{cfg_hash}.joblib") if cache_dir is not None else None
    cobj, used_spread = load_or_build_feature_cache(
        cv_cache, images, labels, q_thresh_cv["spread_40th"], cfg, cfg_hash, signatures, reuse_cache_path=reuse_cache_path,
    )
    q_thresh_cv["spread_40th"] = used_spread

    oof_preds = np.zeros(int(train_pool.sum()), dtype=int)
    y_cv = labels[train_pool]
    splits_cv = splits[train_pool]
    fold_names = sorted({s for s in splits_cv if s.startswith("fold_")})
    fold_wf1 = []
    for fold_name in fold_names:
        vm_full = (splits == fold_name)
        tm_full = train_pool & (~vm_full)
        mdl, _, _ = fit_stacked_pipeline(
            cobj["br_clean"], labels, groups, tm_full, cfg, q_thresh_cv,
            cobj["br_m"], cobj["y_m"], cobj["p_m"], cobj["br_s"], cobj["y_s"], cobj["p_s"],
            br_tgt=cobj["br_t"], y_tgt=cobj["y_t"], pidx_tgt=cobj["p_t"],
        )
        pr = np.array(predict_batch([im for im, m in zip(images, vm_full) if m], mdl), dtype=int)
        vm_loc = (splits_cv == fold_name)
        oof_preds[vm_loc] = pr
        fold_wf1.append(f1_score(y_cv[vm_loc], pr, average="weighted"))
        del mdl
        gc.collect()
    print(f"Mean Fold Weighted F1: {np.mean(fold_wf1)*100:.2f}% +/- {np.std(fold_wf1)*100:.2f}%")
    print(f"OOF Weighted F1:       {f1_score(y_cv, oof_preds, average='weighted')*100:.2f}%")
    print(f"OOF Macro F1:          {f1_score(y_cv, oof_preds, average='macro')*100:.2f}%")
    print(classification_report(y_cv, oof_preds, digits=4))


def sync_meta_only(models_dir: Path, cfg: PipelineConfig) -> None:
    """Update only <prefix>_meta.joblib config & expert weights in ~2s without retraining SVMs."""
    meta_p = models_dir / f"{cfg.model_prefix}_meta.joblib"
    assert meta_p.is_file(), f"Meta artifact not found: {meta_p}"
    meta = joblib.load(meta_p)
    old_cfg = meta["cfg"]
    meta["cfg"] = replace(
        cfg,
        fallback_class=int(old_cfg.fallback_class),
        train_profile=str(getattr(old_cfg, "train_profile", cfg.train_profile)),
    )
    meta["expert_weights"] = DEFAULT_EXPERT_WEIGHTS.copy()
    joblib.dump(meta, meta_p, compress=("lzma", 6))
    print(f"Synced {meta_p} ({meta_p.stat().st_size / (1024 * 1024):.2f} MB) in 2-second config mode.")


def evaluate_directory(data_dir: Path, models_dir: Path, labels_csv: Optional[Path] = None) -> None:
    """Evaluate trained models against any labeled directory or CSV and print confidence summary."""
    t0 = time.time()
    bundle = load_models(models_dir)
    cfg = bundle["meta"]["cfg"]
    paths, labels, _ = discover_dataset(data_dir, labels_csv=labels_csv, extensions=cfg.allowed_extensions)
    raw_imgs = Parallel(n_jobs=6, batch_size=32)(delayed(load_and_sanitize_image)(p) for p in paths)
    valid = [(int(l), im) for l, im in zip(labels, raw_imgs) if im is not None]
    y_true = np.array([v[0] for v in valid], dtype=int)
    imgs = [v[1] for v in valid]

    preds, probs = predict_proba_batch(imgs, bundle)
    confs = np.max(probs, axis=1) if probs.shape[1] > 0 else np.zeros(len(y_true))
    print(f"\n=== EVAL-DIR SUMMARY ({data_dir}, N={len(y_true)}, elapsed={time.time() - t0:.1f}s) ===")
    print(f"Accuracy={accuracy_score(y_true, preds)*100:.2f}% | Weighted F1={f1_score(y_true, preds, average='weighted')*100:.2f}% | Macro F1={f1_score(y_true, preds, average='macro')*100:.2f}%")
    print("Confidence quantiles [min, p5, p10, p25, p50]:", np.round(np.percentile(confs, [0, 5, 10, 25, 50]), 4).tolist())
    print("Confusion Matrix:\n", confusion_matrix(y_true, preds))


def main() -> None:
    """CLI entry point for Athena validation, CV, quick config sync, and production training."""
    ap = argparse.ArgumentParser(description="Train and validate Athena Extensible Traffic Sign Classifier.")
    ap.add_argument("--data-dir", default="", help="Path to Training Set directory")
    ap.add_argument("--models-dir", default="models", help="Directory to save LZMA artifacts")
    ap.add_argument("--cache-dir", default="", help="Optional cache directory outside git repo")
    ap.add_argument("--reuse-cache", default="", help="Previous feature cache .joblib for incremental class additions")
    ap.add_argument("--labels-csv", default="", help="Optional labels CSV (file_name,class) for flat training dir")
    ap.add_argument("--profile", choices=("full", "fast"), default="full", help="Training speed profile (full RBF-SVC vs fast Nystroem+LR)")
    ap.add_argument("--validate-fold0", action="store_true", help="Run Fold-0 clean + 16-stress validation")
    ap.add_argument("--eval-cv", action="store_true", help="Run full track-grouped CV")
    ap.add_argument("--train-final", action="store_true", help="Train final 100%-data production bundle")
    ap.add_argument("--sync-meta", action="store_true", help="Sync updated config/weights into <prefix>_meta.joblib without retraining")
    ap.add_argument("--eval-dir", default="", help="Evaluate saved models against a labeled directory and print diagnostics")
    args = ap.parse_args()

    cfg = replace(PipelineConfig(), train_profile=args.profile)
    models_dir = Path(args.models_dir)
    if args.sync_meta:
        sync_meta_only(models_dir, cfg)
        return
    if args.eval_dir:
        l_csv = Path(args.labels_csv) if args.labels_csv else None
        evaluate_directory(Path(args.eval_dir), models_dir, labels_csv=l_csv)
        return

    assert args.data_dir, "--data-dir is required for training or CV validation"
    t0 = time.time()
    labels_csv = Path(args.labels_csv) if args.labels_csv else None
    paths, labels, groups = discover_dataset(Path(args.data_dir), labels_csv=labels_csv, extensions=cfg.allowed_extensions)
    print(f"Discovered {len(paths)} images across {len(np.unique(labels))} classes ({sorted(np.unique(labels).tolist())}) and {len(np.unique(groups))} tracks.")

    raw_imgs = Parallel(n_jobs=6, batch_size=32)(delayed(load_and_sanitize_image)(p) for p in paths)
    valid = [(p, int(lbl), grp, im) for p, lbl, grp, im in zip(paths, labels, groups, raw_imgs) if im is not None]
    assert valid, f"No valid images readable in {args.data_dir}"
    images = [im for _, _, _, im in valid]
    labels = np.array([lbl for _, lbl, _, _ in valid], dtype=int)
    groups = np.array([grp for _, _, grp, _ in valid])
    signatures = [(lbl, p.name, int(im.shape[0]), int(im.shape[1])) for p, lbl, _, im in valid]

    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    reuse_cache_path = Path(args.reuse_cache) if args.reuse_cache else None

    if args.validate_fold0 or args.eval_cv:
        splits = build_track_splits(labels, groups, cfg.seed)
        if args.validate_fold0:
            run_fold0_validation(images, labels, groups, splits, cfg, signatures, cache_dir=cache_dir, reuse_cache_path=reuse_cache_path)
        if args.eval_cv:
            run_eval_cv(images, labels, groups, splits, cfg, signatures, cache_dir=cache_dir, reuse_cache_path=reuse_cache_path)

    if args.train_final or (not args.validate_fold0 and not args.eval_cv):
        train_production_bundle(images, labels, groups, cfg, Path(args.models_dir), signatures, cache_dir=cache_dir, reuse_cache_path=reuse_cache_path)
    print(f"Completed in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

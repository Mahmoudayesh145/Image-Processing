#!/usr/bin/env python3
"""Train and cross-validate the Pluto Phase 2 (7-class) traffic sign pipeline.

Usage:
    python train.py --eval-cv
    python train.py --train-final
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
cv2.setNumThreads(1)
import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from predict import MAIN_GROUPS, SPEC36_GROUPS, SPEC_GROUPS, _ovo_pair_index, recipe_tf, to_float64
from src.augment import apply_bokeh_dark_haze_variation, apply_mild_variation, apply_stress_variation
from src.config import PipelineConfig
from src.lean_features import extract_used_features
from src.n3_features import n3_feats
from src.quality import calibrate_quality_thresholds, compute_raw_quality
from src.sanitize import load_and_sanitize_image

DEFAULT_TRAIN_DIR = Path("/home/mkh/computer/code/uni/image/Project/Image-Processing/Training Set")
DEFAULT_PHASE2_DIR = Path("/home/mkh/computer/code/uni/image/Project/Training Set phase 2")
PKG_DIR = Path(__file__).resolve().parent

BOOST_MAIN = {"F1_ret_z": 1.25, "F2_chroma": 1.25, "F7_ring": 1.25, "F4_pol_dt": 1.25}
BOOST_SPEC36 = {"T_tri36": 1.5}
TRAIN_MAIN_GROUPS = MAIN_GROUPS + ["N3"]
TRAIN_SPEC_GROUPS = ["N3"] + SPEC_GROUPS


def discover_images(data_dirs: List[Path]) -> Tuple[List[Path], np.ndarray, np.ndarray]:
    """Load sorted PNG paths, integer class labels, and track group IDs."""
    paths: List[Path] = []
    labels: List[int] = []
    groups: List[str] = []
    for root in data_dirs:
        if not root.is_dir():
            continue
        c_dirs = sorted([d for d in root.iterdir() if d.is_dir() and d.name.isdigit()], key=lambda d: int(d.name))
        for c_dir in c_dirs:
            cls = int(c_dir.name)
            for p in sorted(c_dir.glob("*.png"), key=lambda x: x.name):
                parts = p.stem.split("_")
                track = f"{cls}_{parts[0]}_{parts[1]}" if len(parts) >= 2 else f"{cls}_{p.stem}"
                paths.append(p)
                labels.append(cls)
                groups.append(track)
    return paths, np.array(labels, dtype=int), np.array(groups)


def load_basic7_selected(basic7_dir: Path, include_all: bool = False):
    """Load basic7 clean images + balanced EDA-corrupted samples per base sign."""
    meta_path = basic7_dir / "metadata.csv"
    img_dir = basic7_dir / "images"
    by_src: Dict[Tuple[int, str], List[Tuple[Path, int, str, str]]] = {}
    with open(meta_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cls = int(r["class"])
            src = r["source_file"]
            cond = r["condition"]
            p = img_dir / r["file_name"]
            if p.is_file():
                by_src.setdefault((cls, src), []).append((p, cls, cond, src))

    paths: List[Path] = []
    labels: List[int] = []
    kinds: List[str] = []
    sources: List[str] = []
    for idx_src, ((cls, src), items) in enumerate(sorted(by_src.items())):
        items = sorted(items, key=lambda x: x[0].name)
        non_clean = [it for it in items if it[2] != "clean"]
        clean_items = [it for it in items if it[2] == "clean"]
        for p, c, cond, s in clean_items:
            paths.append(p); labels.append(c); kinds.append("clean"); sources.append(s)
        if not non_clean:
            chosen = []
        elif include_all or cls in (0, 6):
            chosen = non_clean
        elif cls == 5:
            chosen = [non_clean[(idx_src + k) % len(non_clean)] for k in range(min(5, len(non_clean)))]
        elif cls == 3:
            chosen = [non_clean[(idx_src + k) % len(non_clean)] for k in range(min(4, len(non_clean)))]
        else:
            chosen = [non_clean[(idx_src + k) % len(non_clean)] for k in range(min(3, len(non_clean)))]
        for p, c, cond, s in chosen:
            paths.append(p); labels.append(c); kinds.append("stress"); sources.append(s)
    return paths, np.array(labels, dtype=int), np.array(kinds), np.array(sources)


def build_group_weights(groups: List[str], dims: Dict[str, int], boosts: Dict[str, float]) -> np.ndarray:
    parts = [np.full(dims[g], boosts.get(g, 1.0) / np.sqrt(dims[g]), dtype=np.float32) for g in groups]
    return np.concatenate(parts).astype(np.float32)


def _extract_vectors(im: np.ndarray, spread_thresh: float, cfg: PipelineConfig, need_01: bool, need_36: bool):
    cv2.setNumThreads(1)
    d = extract_used_features(im, spread_thresh, cfg)
    n3 = n3_feats(im)
    d["N3"] = n3
    m_row = np.nan_to_num(np.hstack([d[g] for g in TRAIN_MAIN_GROUPS]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    s01_row = (
        np.nan_to_num(np.hstack([d[g] for g in TRAIN_SPEC_GROUPS]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if need_01 else None
    )
    s36_row = (
        np.nan_to_num(np.hstack([d[g] for g in SPEC36_GROUPS]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if need_36 else None
    )
    return m_row, s01_row, s36_row


def _run_task(tk):
    kind, im, mode, seed, cls, spread_thresh, cfg, need_01, need_36 = tk
    if kind == "clean":
        aug = im
    elif kind == "mild":
        aug = apply_mild_variation(im, mode, seed, label=cls, symmetric_classes=cfg.symmetric_classes)
    elif kind == "stress":
        aug = apply_stress_variation(im, mode, seed)
    elif kind == "tgt":
        aug = apply_bokeh_dark_haze_variation(im, mode, seed)
    elif kind == "val_stress":
        aug = apply_stress_variation(im, mode, seed) if mode >= 0 else apply_bokeh_dark_haze_variation(im, -mode - 1, seed)
    else:
        raise ValueError(f"Unknown task kind: {kind}")
    return _extract_vectors(aug, spread_thresh, cfg, need_01, need_36)


def schedule_aug_tasks(images: List[np.ndarray], y: np.ndarray, spread_thresh: float, cfg: PipelineConfig, all_spec: bool):
    """Schedule deterministic mild, stress, and targeted augmentations per class."""
    tasks = []
    meta = []  # (orig_idx, kind, label)
    for idx, im in enumerate(images):
        c = int(y[idx])
        need_01 = all_spec or (c in (0, 1))
        need_36 = all_spec or (c in (3, 6))
        if c == 0:
            for k in range(cfg.c0_mild_per_img):
                tasks.append(("mild", im, k, 50000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "mild", c))
            for k in range(cfg.c0_stress_per_img):
                tasks.append(("stress", im, (idx * 3 + k) % 16, 90000 + idx * 20 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "stress", c))
            for k in range(cfg.p4_target_c0_rep):
                tasks.append(("tgt", im, (idx + k * 2) % 5, 190000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "tgt", c))
        elif c == 6:
            for k in range(cfg.c6_mild_per_img):
                tasks.append(("mild", im, k, 50000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "mild", c))
            for k in range(cfg.c6_stress_per_img):
                tasks.append(("stress", im, (idx * 3 + k) % 16, 90000 + idx * 20 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "stress", c))
            for k in range(cfg.c6_target_rep):
                tasks.append(("tgt", im, (idx + k * 2) % 5, 190000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "tgt", c))
        elif c == 5:
            for k in range(cfg.c5_mild_per_img):
                tasks.append(("mild", im, (idx + k) % 7, 50000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "mild", c))
            for k in range(cfg.c5_stress_per_img):
                tasks.append(("stress", im, (idx * 3 + k) % 16, 90000 + idx * 20 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "stress", c))
            for k in range(cfg.c5_target_rep):
                tasks.append(("tgt", im, (idx + k * 2) % 5, 190000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "tgt", c))
        else:
            if idx % cfg.other_mild_stride == 0:
                tasks.append(("mild", im, (idx // cfg.other_mild_stride) % 7, 50000 + idx * 10, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "mild", c))
            if idx % cfg.other_stress_mod != 2:
                tasks.append(("stress", im, idx % 16, 90000 + idx * 20, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "stress", c))
            n_rep = (1 if idx % 2 == 0 else 0) if c == 1 else 1
            for k in range(n_rep):
                tasks.append(("tgt", im, (idx + k * 2) % 5, 190000 + idx * 10 + k, c, spread_thresh, cfg, need_01, need_36))
                meta.append((idx, "tgt", c))
    return tasks, meta


def quantize_svc_float32(est: SVC) -> None:
    if hasattr(est, "support_vectors_"):
        est.support_vectors_ = est.support_vectors_.astype(np.float32)
    if hasattr(est, "_dual_coef_"):
        est._dual_coef_ = est._dual_coef_.astype(np.float32)
    for name in ("_intercept_",):
        v = getattr(est, name, None)
        if isinstance(v, np.ndarray):
            setattr(est, name, v.astype(np.float32))


def fit_models(X_m, y_m, w_main, X_01, y_01, k_01, w_spec, X_36, y_36, k_36, w_spec36, cfg: PipelineConfig):
    """Fit Main (7-class), Specialist 0v1, and Specialist 3v6 models."""
    sc_m = StandardScaler().fit(X_m)
    Xt_m = recipe_tf(sc_m, w_main, X_m)
    pca_m = PCA(n_components=400, random_state=42).fit(Xt_m)
    Xp_m = pca_m.transform(Xt_m).astype(np.float32)
    del Xt_m
    svc_m = SVC(C=8.0, class_weight="balanced", decision_function_shape="ovo", random_state=42).fit(Xp_m, y_m)
    del Xp_m

    sc_01 = StandardScaler().fit(X_01)
    Xt_01 = recipe_tf(sc_01, w_spec, X_01)
    pca_01 = PCA(n_components=150, random_state=42).fit(Xt_01)
    Xp_01 = pca_01.transform(Xt_01).astype(np.float32)
    del Xt_01
    sw_01 = np.ones(len(y_01), dtype=np.float64)
    sw_01[(y_01 == 0) & np.isin(k_01, ["stress", "tgt"])] = 0.3
    svc_01 = SVC(C=1.0, class_weight="balanced", random_state=42).fit(Xp_01, y_01, sample_weight=sw_01)
    del Xp_01

    sc_36 = StandardScaler().fit(X_36)
    Xt_36 = recipe_tf(sc_36, w_spec36, X_36)
    pca_36 = PCA(n_components=200, random_state=42).fit(Xt_36)
    Xp_36 = pca_36.transform(Xt_36).astype(np.float32)
    del Xt_36
    sw_36 = np.ones(len(y_36), dtype=np.float64)
    sw_36[(y_36 == 6) & np.isin(k_36, ["stress", "tgt"])] = 0.3
    svc_36 = SVC(C=4.0, class_weight="balanced", random_state=42).fit(Xp_36, y_36, sample_weight=sw_36)
    del Xp_36

    return {
        "main": {"scaler": sc_m, "weights": w_main, "pca": pca_m, "models": {"svc": svc_m}, "groups": TRAIN_MAIN_GROUPS},
        "specialist": {
            "scaler": sc_01, "weights": w_spec, "pca": pca_01, "models": {"svc": svc_01},
            "groups": TRAIN_SPEC_GROUPS, "routing": "blend", "blend_weight": cfg.spec01_main_weight,
            "gate": "main prediction in {0, 1}",
        },
        "specialist_36": {
            "scaler": sc_36, "weights": w_spec36, "pca": pca_36, "models": {"svc": svc_36},
            "groups": SPEC36_GROUPS, "routing": "blend", "blend_weight": cfg.spec36_main_weight,
            "gate": "main prediction in {3, 6}",
        },
    }


def run_cv(images, y, groups, spread, dims, w_main, w_spec, w_spec36, cfg: PipelineConfig, n_jobs: int):
    t0 = time.time()
    clean_res = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_run_task)(("clean", im, 0, 0, int(y[i]), spread, cfg, True, True)) for i, im in enumerate(images)
    )
    Xc_m = np.vstack([r[0] for r in clean_res]).astype(np.float32)
    Xc_01 = np.vstack([r[1] for r in clean_res]).astype(np.float32)
    Xc_36 = np.vstack([r[2] for r in clean_res]).astype(np.float32)
    del clean_res

    vs_res = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_run_task)(("val_stress", im, (i % 16) if (i % 3 != 0) else (-(i % 5) - 1), 777000 + i, int(y[i]), spread, cfg, True, True))
        for i, im in enumerate(images)
    )
    Xvs_m = np.vstack([r[0] for r in vs_res]).astype(np.float32)
    Xvs_01 = np.vstack([r[1] for r in vs_res]).astype(np.float32)
    Xvs_36 = np.vstack([r[2] for r in vs_res]).astype(np.float32)
    del vs_res
    gc.collect()
    print(f"[CV] Clean + val_stress extracted in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    tasks, meta = schedule_aug_tasks(images, y, spread, cfg, all_spec=False)
    del images
    gc.collect()
    aug_res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_run_task)(tk) for tk in tasks)
    del tasks
    aug_orig = np.array([m[0] for m in meta], dtype=int)
    aug_kind = np.array([m[1] for m in meta])
    aug_y = np.array([m[2] for m in meta], dtype=int)

    Xa_m = np.vstack([r[0] for r in aug_res]).astype(np.float32)
    m01_a = (aug_y == 0) | (aug_y == 1)
    Xa_01 = np.vstack([r[1] for r, f in zip(aug_res, m01_a) if f]).astype(np.float32)
    orig_01, kind_01, y_01_a = aug_orig[m01_a], aug_kind[m01_a], aug_y[m01_a]
    m36_a = (aug_y == 3) | (aug_y == 6)
    Xa_36 = np.vstack([r[2] for r, f in zip(aug_res, m36_a) if f]).astype(np.float32)
    orig_36, kind_36, y_36_a = aug_orig[m36_a], aug_kind[m36_a], aug_y[m36_a]
    del aug_res
    gc.collect()
    print(f"[CV] Augs ({len(aug_y)} rows) extracted in {time.time()-t1:.1f}s", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_c_base = np.zeros(len(y), dtype=int)
    oof_s_base = np.zeros(len(y), dtype=int)
    oof_c_f36 = np.zeros(len(y), dtype=np.float32)
    oof_c_s36 = np.zeros(len(y), dtype=np.float32)
    oof_s_f36 = np.zeros(len(y), dtype=np.float32)
    oof_s_s36 = np.zeros(len(y), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(Xc_m, y, groups)):
        tf0 = time.time()
        tr_set = set(tr_idx.tolist())
        am = np.isin(aug_orig, list(tr_set))
        X_tr_m = np.vstack([Xc_m[tr_idx], Xa_m[am]])
        y_tr_m = np.concatenate([y[tr_idx], aug_y[am]])

        tr01 = tr_idx[(y[tr_idx] == 0) | (y[tr_idx] == 1)]
        am01 = np.isin(orig_01, list(tr_set))
        X_tr_01 = np.vstack([Xc_01[tr01], Xa_01[am01]])
        y_tr_01 = np.concatenate([y[tr01], y_01_a[am01]])
        k_tr_01 = np.concatenate([np.full(len(tr01), "clean"), kind_01[am01]])

        tr36 = tr_idx[(y[tr_idx] == 3) | (y[tr_idx] == 6)]
        am36 = np.isin(orig_36, list(tr_set))
        X_tr_36 = np.vstack([Xc_36[tr36], Xa_36[am36]])
        y_tr_36 = np.concatenate([y[tr36], y_36_a[am36]])
        k_tr_36 = np.concatenate([np.full(len(tr36), "clean"), kind_36[am36]])

        bnd = fit_models(X_tr_m, y_tr_m, w_main, X_tr_01, y_tr_01, k_tr_01, w_spec, X_tr_36, y_tr_36, k_tr_36, w_spec36, cfg)
        del X_tr_m, X_tr_01, X_tr_36

        mb, sb, s36b = bnd["main"], bnd["specialist"], bnd["specialist_36"]
        svc_m = mb["models"]["svc"]
        idx01 = _ovo_pair_index(svc_m.classes_, 0, 1)
        idx36 = _ovo_pair_index(svc_m.classes_, 3, 6)

        for Xvm, Xv01, Xv36, out_base, out_f36, out_s36 in [
            (Xc_m[va_idx], Xc_01[va_idx], Xc_36[va_idx], oof_c_base, oof_c_f36, oof_c_s36),
            (Xvs_m[va_idx], Xvs_01[va_idx], Xvs_36[va_idx], oof_s_base, oof_s_f36, oof_s_s36),
        ]:
            Vm = mb["pca"].transform(recipe_tf(mb["scaler"], mb["weights"], Xvm)).astype(np.float32)
            pred = svc_m.predict(Vm).copy()
            df_m = svc_m.decision_function(Vm)
            g01 = (pred == 0) | (pred == 1)
            if np.any(g01):
                V01 = sb["pca"].transform(recipe_tf(sb["scaler"], sb["weights"], Xv01[g01])).astype(np.float32)
                sc0 = -sb["models"]["svc"].decision_function(V01)
                pred[g01] = np.where(0.5 * df_m[g01, idx01] + 0.5 * sc0 > 0, 0, 1)
            out_base[va_idx] = pred
            out_f36[va_idx] = df_m[:, idx36]
            V36 = s36b["pca"].transform(recipe_tf(s36b["scaler"], s36b["weights"], Xv36)).astype(np.float32)
            out_s36[va_idx] = -s36b["models"]["svc"].decision_function(V36)

        print(f"  Fold {fold} finished in {time.time()-tf0:.1f}s", flush=True)
        del bnd
        gc.collect()

    print("\n=== SPEC36 BLEND WEIGHT SWEEP (on OOF gates {3, 6}) ===")
    for w36 in (1.0, 0.75, 0.5, 0.25, 0.0):
        pc = oof_c_base.copy()
        gc36 = (pc == 3) | (pc == 6)
        pc[gc36] = np.where(w36 * oof_c_f36[gc36] + (1.0 - w36) * oof_c_s36[gc36] > 0, 3, 6)
        ps = oof_s_base.copy()
        gs36 = (ps == 3) | (ps == 6)
        ps[gs36] = np.where(w36 * oof_s_f36[gs36] + (1.0 - w36) * oof_s_s36[gs36] > 0, 3, 6)
        cmc = confusion_matrix(y, pc)
        cms = confusion_matrix(y, ps)
        print(
            f"  w36={w36:.2f} | Clean Acc={accuracy_score(y, pc)*100:.2f}% WF1={f1_score(y, pc, average='weighted')*100:.2f}% (3->6:{cmc[3,6]} 6->3:{cmc[6,3]})"
            f" | Stress Acc={accuracy_score(y, ps)*100:.2f}% WF1={f1_score(y, ps, average='weighted')*100:.2f}% (3->6:{cms[3,6]} 6->3:{cms[6,3]})",
            flush=True,
        )

    w_opt = cfg.spec36_main_weight
    for name, base, f36, s36 in [
        ("OOF Clean", oof_c_base, oof_c_f36, oof_c_s36),
        ("OOF Stress", oof_s_base, oof_s_f36, oof_s_s36),
    ]:
        yp = base.copy()
        g36 = (yp == 3) | (yp == 6)
        yp[g36] = np.where(w_opt * f36[g36] + (1.0 - w_opt) * s36[g36] > 0, 3, 6)
        print(f"\n=== {name} (w36={w_opt:.2f}) ===")
        print(f"Acc={accuracy_score(y, yp)*100:.2f}% | WF1={f1_score(y, yp, average='weighted')*100:.2f}% | MacroF1={f1_score(y, yp, average='macro')*100:.2f}%")
        print(classification_report(y, yp, digits=4))
        print("Confusion Matrix:\n", confusion_matrix(y, yp))


def train_final(images, y, spread, w_main, w_spec, w_spec36, cfg: PipelineConfig, n_jobs: int, out_path: Path, basic7_dir: Path = None):
    t0 = time.time()
    clean_res = Parallel(n_jobs=n_jobs, batch_size=32)(
        delayed(_run_task)(("clean", im, 0, 0, int(y[i]), spread, cfg, int(y[i]) in (0, 1), int(y[i]) in (3, 6)))
        for i, im in enumerate(images)
    )
    tasks, meta = schedule_aug_tasks(images, y, spread, cfg, all_spec=False)
    del images
    gc.collect()
    aug_res = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_run_task)(tk) for tk in tasks)
    del tasks

    b7_res, b7_y, b7_kind = [], np.array([], dtype=int), np.array([], dtype=str)
    if basic7_dir is not None and basic7_dir.is_dir():
        b7_paths, b7_y, b7_kind, _ = load_basic7_selected(basic7_dir, include_all=False)
        b7_imgs = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(load_and_sanitize_image)(p) for p in b7_paths)
        b7_tasks = [(im, int(c) in (0, 1), int(c) in (3, 6)) for im, c in zip(b7_imgs, b7_y)]
        b7_res = Parallel(n_jobs=n_jobs, batch_size=32)(
            delayed(lambda tk: _extract_vectors(tk[0], spread, cfg, tk[1], tk[2]))(tk) for tk in b7_tasks
        )
        del b7_imgs, b7_tasks
    print(f"[Train] Extracted {len(clean_res) + len(aug_res) + len(b7_res)} views in {time.time()-t0:.1f}s", flush=True)

    aug_kind = np.array([m[1] for m in meta])
    aug_y = np.array([m[2] for m in meta], dtype=int)

    X_m = np.vstack([r[0] for r in clean_res] + [r[0] for r in aug_res] + [r[0] for r in b7_res]).astype(np.float32)
    y_m = np.concatenate([y, aug_y, b7_y])

    X_01 = np.vstack(
        [r[1] for r in clean_res if r[1] is not None]
        + [r[1] for r in aug_res if r[1] is not None]
        + [r[1] for r in b7_res if r[1] is not None]
    ).astype(np.float32)
    c01_mask = (y == 0) | (y == 1)
    a01_mask = (aug_y == 0) | (aug_y == 1)
    b01_mask = (b7_y == 0) | (b7_y == 1)
    y_01 = np.concatenate([y[c01_mask], aug_y[a01_mask], b7_y[b01_mask]])
    k_01 = np.concatenate([np.full(int(np.sum(c01_mask)), "clean"), aug_kind[a01_mask], b7_kind[b01_mask]])

    X_36 = np.vstack(
        [r[2] for r in clean_res if r[2] is not None]
        + [r[2] for r in aug_res if r[2] is not None]
        + [r[2] for r in b7_res if r[2] is not None]
    ).astype(np.float32)
    c36_mask = (y == 3) | (y == 6)
    a36_mask = (aug_y == 3) | (aug_y == 6)
    b36_mask = (b7_y == 3) | (b7_y == 6)
    y_36 = np.concatenate([y[c36_mask], aug_y[a36_mask], b7_y[b36_mask]])
    k_36 = np.concatenate([np.full(int(np.sum(c36_mask)), "clean"), aug_kind[a36_mask], b7_kind[b36_mask]])

    del clean_res, aug_res, b7_res
    gc.collect()

    t1 = time.time()
    bundle = fit_models(X_m, y_m, w_main, X_01, y_01, k_01, w_spec, X_36, y_36, k_36, w_spec36, cfg)
    del X_m, X_01, X_36
    gc.collect()
    bundle["spread_thresh"] = float(spread)

    for key in ("main", "specialist", "specialist_36"):
        quantize_svc_float32(bundle[key]["models"]["svc"])

    joblib.dump(bundle, out_path, compress=3)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Train] Fitted & saved {out_path} ({sz_mb:.2f} MB) in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    ap.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    ap.add_argument("--basic7-dir", type=Path, default=None)
    ap.add_argument("--eval-cv", action="store_true")
    ap.add_argument("--train-final", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--output-model", type=Path, default=PKG_DIR / "model.joblib")
    ap.add_argument("--spec36-weight", type=float, default=None)
    args = ap.parse_args()

    cfg = PipelineConfig()
    if args.spec36_weight is not None:
        from dataclasses import replace
        cfg = replace(cfg, spec36_main_weight=args.spec36_weight)

    paths, y, groups = discover_images([args.train_dir, args.phase2_dir])
    images = Parallel(n_jobs=args.n_jobs, batch_size=64)(delayed(load_and_sanitize_image)(p) for p in paths)
    raw_q = np.array(Parallel(n_jobs=args.n_jobs, batch_size=64)(delayed(compute_raw_quality)(im) for im in images), dtype=np.float32)
    spread = float(calibrate_quality_thresholds(raw_q)["spread_40th"])

    sample = extract_used_features(images[0], spread, cfg)
    sample["N3"] = n3_feats(images[0])
    dims = {k: len(v) for k, v in sample.items()}
    w_main = build_group_weights(TRAIN_MAIN_GROUPS, dims, BOOST_MAIN)
    w_spec = build_group_weights(TRAIN_SPEC_GROUPS, dims, {})
    w_spec36 = build_group_weights(SPEC36_GROUPS, dims, BOOST_SPEC36)
    print(f"Feature dims: main={len(w_main)} spec01={len(w_spec)} spec36={len(w_spec36)}", flush=True)

    u, cnts = np.unique(y, return_counts=True)
    print(f"Discovered {len(images)} images across classes {dict(zip(u.tolist(), cnts.tolist()))} | spread_40th={spread:.4f}", flush=True)

    if args.eval_cv:
        run_cv(images, y, groups, spread, dims, w_main, w_spec, w_spec36, cfg, args.n_jobs)
    if args.train_final:
        train_final(images, y, spread, w_main, w_spec, w_spec36, cfg, args.n_jobs, args.output_model, args.basic7_dir)


if __name__ == "__main__":
    main()

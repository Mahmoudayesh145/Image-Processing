"""
Athena Lite — Simple, Fast, 100% Classical ML Inference Ensemble
================================================================
Uses only the fast, highest-accuracy classical branches (zero Stage-1 RBF-SVMs,
zero neural networks, zero TTA overhead):
  - Pillar 3 (View C):   hm_extra_trees, hm_hgb
  - Pillar 4 (View P4):  pg_comb_hl_lr, pg_comb_cal_lsvc, pg_rcr_hl_lr, pg_super_et, pg_super_hgb
  - Stage-2 Specialists: Spec42 (4 vs 2), Spec12 (1 vs 2), Spec01 (0 vs 1 w/ sp01_hard_hgb)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from src.config import PipelineConfig
from src.features import (
    extract_all_features,
    hellinger_power_map,
    l2_normalize_rows,
    transform_group_scaled,
    transform_hema_subspaces,
)


LITE_EXPERT_NAMES: Tuple[str, ...] = (
    "hm_extra_trees",
    "hm_hgb",
    "pg_comb_hl_lr",
    "pg_comb_cal_lsvc",
    "pg_rcr_hl_lr",
    "pg_super_et",
    "pg_super_hgb",
)

# Exact normalized Stage-1 weights from Athena for the 7 fast non-SVM experts
LITE_EXPERT_WEIGHTS = np.array(
    [0.10106, 0.06737, 0.05808, 0.06776, 0.07744, 0.05808, 0.03872],
    dtype=np.float64,
)
LITE_EXPERT_WEIGHTS /= LITE_EXPERT_WEIGHTS.sum()


def hstack_branches(br: Dict[str, np.ndarray], keys) -> np.ndarray:
    """Horizontally concatenate selected feature groups into float32 matrix."""
    return np.hstack([br[k].reshape(1, -1) if br[k].ndim == 1 else br[k] for k in keys]).astype(np.float32)


def dequantize_svm_float64(est) -> None:
    """Restore contiguous float64 SVM arrays after LZMA deserialization."""
    if est is None:
        return
    if hasattr(est, "support_vectors_"):
        if est.support_vectors_.dtype != np.float64:
            est.support_vectors_ = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
        if est._dual_coef_.dtype != np.float64:
            est._dual_coef_ = np.ascontiguousarray(est._dual_coef_, dtype=np.float64)
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            dequantize_svm_float64(cc.estimator)
    if hasattr(est, "estimators_"):
        for sub in est.estimators_:
            dequantize_svm_float64(sub)


def load_models(models_dir: Path) -> Dict:
    """Load Athena Lite LZMA artifacts and dequantize Stage-2 SVMs to float64."""
    base = joblib.load(models_dir / "athena_lite_base.joblib")
    spec = joblib.load(models_dir / "athena_lite_spec.joblib")
    for grp in ("spec01", "spec12", "spec42"):
        for mdl in (spec.get(grp) or {}).values():
            dequantize_svm_float64(mdl)
    return {
        "meta": base["meta"],
        "pillar_vc": base["pillar_vc"],
        "pillar_pg": base["pillar_pg"],
        "spec01": spec.get("spec01") or {},
        "spec12": spec.get("spec12") or {},
        "spec42": spec.get("spec42") or {},
    }


def _transform_p4_subspaces(br: Dict[str, np.ndarray], meta: Dict, cfg: PipelineConfig):
    """Project View-P4 features onto Hellinger-L2, RCR, and compact tree subspaces."""
    extra_keys = tuple(getattr(cfg, "custom_feature_keys", ()))
    comb_keys = cfg.ay_prim_keys + cfg.p4_new_keys + extra_keys
    comb_boosts = [1.0] * len(cfg.ay_prim_keys) + [cfg.p4_comb_new_boost] * (len(cfg.p4_new_keys) + len(extra_keys))
    x_comb_gs = transform_group_scaled(br, meta["pg_sc_comb"], comb_keys, boosts=comb_boosts, soft_clip=cfg.ay_soft_clip)
    x_comb_hl = l2_normalize_rows(hellinger_power_map(x_comb_gs)).astype(np.float32)

    x_rcr_gs = transform_group_scaled(br, meta["pg_sc_rcr"], cfg.p4_rcr_keys, soft_clip=cfg.ay_soft_clip)
    x_rcr_hl = l2_normalize_rows(hellinger_power_map(x_rcr_gs)).astype(np.float32)

    sem_keys = cfg.p4_sem_keys + extra_keys
    s_hl = l2_normalize_rows(hellinger_power_map(meta["pg_sc_sem"].transform(hstack_branches(br, sem_keys))))
    hog_pca = meta["pg_pca_hog"].transform(meta["pg_sc_hog"].transform(hstack_branches(br, cfg.p4_hog_keys)))
    x_lda_sem_in = np.hstack([s_hl, l2_normalize_rows(hog_pca)]).astype(np.float32)
    x_rcr_lda_in = l2_normalize_rows(hellinger_power_map(meta["pg_sc_rcr_lda"].transform(hstack_branches(br, ("F2_chroma", "F7_ring"))))).astype(np.float32)
    x_compact = np.hstack([
        hstack_branches(br, sem_keys),
        hog_pca,
        meta["pg_lda_sem"].predict_proba(x_lda_sem_in),
        meta["pg_lda_rcr"].predict_proba(x_rcr_lda_in),
        s_hl @ meta["pg_cents_sem"].T,
        x_rcr_lda_in @ meta["pg_cents_rcr"].T,
    ]).astype(np.float32)
    return x_comb_hl, x_rcr_hl, x_compact


def _apply_pairwise(
    probs: np.ndarray,
    preds: np.ndarray,
    cls_to_idx: Dict[int, int],
    neg_cls: int,
    pos_cls: int,
    ps_pos: np.ndarray,
    gate_margin: float,
    beta: float,
) -> None:
    """Refine top-2 decision between neg_cls and pos_cls using specialist P(pos_cls)."""
    if beta <= 0.0 or neg_cls not in cls_to_idx or pos_cls not in cls_to_idx:
        return
    i_neg, i_pos = cls_to_idx[neg_cls], cls_to_idx[pos_cls]
    for i in range(len(preds)):
        p_neg, p_pos = float(probs[i, i_neg]), float(probs[i, i_pos])
        if preds[i] in (neg_cls, pos_cls) and abs(p_neg - p_pos) < gate_margin:
            s = max(p_neg + p_pos, 1e-6)
            pb_pos = beta * float(ps_pos[i]) + (1.0 - beta) * (p_pos / s)
            probs[i, i_pos], probs[i, i_neg] = s * pb_pos, s * (1.0 - pb_pos)
            preds[i] = pos_cls if pb_pos >= 0.50 else neg_cls


def predict_proba_batch(imgs_bgr: List[np.ndarray], bundle: Dict, batch_size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic single-pass batch inference using Athena Lite fast classical pipeline."""
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    classes: np.ndarray = meta["classes"]
    spread: float = float(meta["quality_thresholds"]["spread_40th"])
    n_imgs, n_cls = len(imgs_bgr), len(classes)
    if n_imgs == 0:
        return np.empty(0, dtype=int), np.empty((0, n_cls), dtype=np.float64)

    preds_out = np.full(n_imgs, int(cfg.fallback_class), dtype=int)
    probs_out = np.zeros((n_imgs, n_cls), dtype=np.float64)
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}

    p3, p4 = bundle["pillar_vc"], bundle["pillar_pg"]
    s01, s12, s42 = bundle["spec01"], bundle["spec12"], bundle["spec42"]

    for start in range(0, n_imgs, batch_size):
        chunk = imgs_bgr[start:start + batch_size]
        br_items = [extract_all_features(im, spread, cfg) for im in chunk]
        br = {k: np.array([it[k] for it in br_items], dtype=np.float32) for k in br_items[0]}

        # Stage 1: Pillar 3 (VC ET+HGB) + Pillar 4 (PG LR+LSVC+ET+HGB)
        x_vc_full, x_vc_in = transform_hema_subspaces(
            br, cfg, meta["vc_scaler"], meta["vc_pca_full"], meta["vc_pca_inner"],
            meta["vc_lda"], meta["vc_centroids"], meta["vc_inner_tail_dim"],
        )
        x_comb_hl, x_rcr_hl, x_comp = _transform_p4_subspaces(br, meta, cfg)

        expert_probs = [
            p3["hm_extra_trees"].predict_proba(x_vc_full),
            p3["hm_hgb"].predict_proba(x_vc_full),
            p4["pg_comb_hl_lr"].predict_proba(x_comb_hl),
            p4["pg_comb_cal_lsvc"].predict_proba(x_comb_hl),
            p4["pg_rcr_hl_lr"].predict_proba(x_rcr_hl),
            p4["pg_super_et"].predict_proba(x_comp),
            p4["pg_super_hgb"].predict_proba(x_comp),
        ]
        probs = np.zeros((len(chunk), n_cls), dtype=np.float64)
        for w, ep in zip(LITE_EXPERT_WEIGHTS, expert_probs):
            probs += float(w) * ep
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)

        priors = tuple(getattr(cfg, "class_prior_multipliers", ()))
        if len(priors) == n_cls:
            probs = probs * np.asarray(priors, dtype=np.float64)[None, :]
            probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)

        preds = classes[np.argmax(probs, axis=1)].copy()

        # Stage 2: Spec42 (4 vs 2)
        if s42:
            x42_gs = transform_group_scaled(br, meta["sc_42_gs"], meta["sp42_keys"], boosts=meta["sp42_boosts"], soft_clip=cfg.ay_soft_clip)
            x42_hl = l2_normalize_rows(hellinger_power_map(x42_gs)).astype(np.float32)
            x42_hgb = hstack_branches(br, meta["t42_keys"])
            ps4 = (
                0.35 * s42["sp42_svm"].predict_proba(x42_gs)[:, 1]
                + 0.35 * s42["sp42_lr"].predict_proba(x42_hl)[:, 1]
                + 0.30 * s42["sp42_hgb"].predict_proba(x42_hgb)[:, 1]
            )
            _apply_pairwise(probs, preds, cls_to_idx, 2, 4, ps4, cfg.sp42_gate_margin, cfg.sp42_beta)

        # Stage 2: Spec12 (1 vs 2)
        if s12:
            x12_vb = l2_normalize_rows(meta["sc_12_vb"].transform(hellinger_power_map(np.hstack([br["B_F12"], br["B_Mce"]])))).astype(np.float32)
            sp12_tree_keys = ("B_in12_prof", "B_Mce", "B_Mdt", "B_G39", "B_rad60", "B_D", "C_col", "C_sem")
            x12_tree = np.hstack([hstack_branches(br, sp12_tree_keys), meta["pca_12_hog"].transform(meta["sc_12_hog"].transform(br["B_in12_hog"]))]).astype(np.float32)
            sp12_lin_keys = ("B_in12_hog", "B_in12_prof", "B_G39", "B_Mce", "B_Mdt")
            x12_lin_hl = l2_normalize_rows(hellinger_power_map(meta["sc_12_lin"].transform(hstack_branches(br, sp12_lin_keys)))).astype(np.float32)
            ps1 = (
                0.30 * s12["sp12_vb_rbf"].predict_proba(x12_vb)[:, 0]
                + 0.30 * s12["sp12_vc_rbf"].predict_proba(x_vc_full)[:, 0]
                + 0.40 * (
                    0.55 * s12["sp12_hgb"].predict_proba(x12_tree)[:, 0]
                    + 0.25 * s12["sp12_et"].predict_proba(x12_tree)[:, 0]
                    + 0.20 * s12["sp12_lr"].predict_proba(x12_lin_hl)[:, 0]
                )
            )
            _apply_pairwise(probs, preds, cls_to_idx, 2, 1, ps1, cfg.sp12_gate_margin, cfg.sp12_beta)

        # Stage 2: Spec01 (0 vs 1)
        if s01 and 0 in cls_to_idx and 1 in cls_to_idx:
            x01_ay = transform_group_scaled(br, meta["sc_01_ay"], cfg.ay01_keys, boosts=cfg.ay01_boosts, soft_clip=0.0)
            sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16", "B_adap_hog")
            sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_adap_geom", "B_Mdt", "B_G39", "C_digit")
            x01_tree = np.hstack([
                hstack_branches(br, sp01_geom_keys),
                x_vc_in[:, -16:],
                meta["pca_01_thog"].transform(meta["sc_01_thog"].transform(hstack_branches(br, sp01_hog_keys))),
            ]).astype(np.float32)
            p01_ay = 0.75 * s01["sp01_ay_rbf"].predict_proba(x01_ay)[:, 0] + 0.25 * s01["sp01_ay_lr"].predict_proba(x01_ay)[:, 0]
            p01_vc = s01["sp01_vc_rbf"].predict_proba(x_vc_in)[:, 0]
            p01_tr = s01["sp01_tree"].predict_proba(x01_tree)[:, 0]
            p01_hd = s01["sp01_hard_hgb"].predict_proba(hstack_branches(br, s01["sp01_hard_keys"]))[:, 1]
            ps0 = 0.31 * p01_ay + 0.18 * p01_vc + 0.16 * p01_tr + 0.35 * p01_hd

            i0, i1 = cls_to_idx[0], cls_to_idx[1]
            thr = float(cfg.sp01_thresh)
            for i in range(len(preds)):
                p0, p1 = float(probs[i, i0]), float(probs[i, i1])
                if preds[i] in (0, 1) or (p0 >= cfg.sp01_trig_p0 and preds[i] == 1):
                    s_01 = max(p0 + p1, 1e-6)
                    p_mix0 = cfg.sp01_alpha * float(ps0[i]) + (1.0 - cfg.sp01_alpha) * (p0 / s_01)
                    if p_mix0 >= thr:
                        p_cal0 = 0.50 + 0.50 * (p_mix0 - thr) / max(1.0 - thr, 1e-6)
                    else:
                        p_cal0 = 0.50 * p_mix0 / max(thr, 1e-6)
                    probs[i, i0], probs[i, i1] = s_01 * p_cal0, s_01 * (1.0 - p_cal0)
                    preds[i] = 0 if p_cal0 >= 0.50 else 1

        preds_out[start:start + len(chunk)] = preds
        probs_out[start:start + len(chunk)] = probs

    return preds_out, probs_out


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Predict single BGR image identically to predict_proba_batch."""
    preds, _ = predict_proba_batch([img_bgr], bundle, batch_size=1)
    return int(preds[0])

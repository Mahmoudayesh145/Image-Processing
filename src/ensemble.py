"""
SuperFusion v2 Ensemble, Pairwise Multi-View Specialists & LZMA Packaging
=========================================================================
12 Primary 5-Class Experts across 3 Complementary Classical Views:
  Pillar 1 (View B - Surgical 64x64 + Radial Cues):
    - vb_svm_raw_nat  : Calibrated RBF-SVM raw prior
    - vb_svm_hl_bal   : Calibrated RBF-SVM Hellinger balanced
    - vb_hgb_rich     : HistGB on semantic/radial cues + LDA + prototype cosines
  Pillar 2 (Upgraded Ayesh 3,998-D Dark-Lifted + High-Pass + Soft-Clip=6.0):
    - ay_clean_rbf    : Orig + Mild equalized RBF-SVM balanced
    - ay_clean_lr     : Orig + Mild equalized LogisticRegression balanced
    - ay_stress_rbf   : Orig + 16-Mode Stress equalized RBF-SVM balanced
    - ay_stress_lr    : Orig + 16-Mode Stress equalized LogisticRegression balanced
    - ay_tree         : 0.70 HistGB + 0.30 ExtraTrees on semantic + PCA(96) HOG
  Pillar 3 (Hema View C - Inner 24x24 NORM_MINMAX + Hellinger/PCA/LDA/Proto):
    - hm_svm_rbf_bal  : RBF-SVM balanced
    - hm_svm_poly2    : Poly-2 SVM balanced
    - hm_extra_trees  : ExtraTreesClassifier(balanced_subsample)
    - hm_hgb          : HistGradientBoostingClassifier

Stage-1 Meta-Stacker:
  - Uses ONLY the 12 genuine 5-class experts + raw quality cues (NO binary specialist
    leakage or oversampled C0 distortion).

Stage-2 Pairwise Specialists:
  - Spec01 ('20 vs 30'): View-B (F2+M_dt), Ayesh High-Pass (G14..G16, G19..G21),
    View-C (PCA_inner+LDA+Proto), SpeedTree (HistGB + PCA(80)), calibrated around thresh.
  - Spec12 ('30 vs Truck'): View-B (F12+M_ce), View-C (PCA_full), Tree (HistGB+ET on
    concentric ring/radial/edge/gradient contours), conservatively gated on {1,2} ties.
"""

from typing import Dict, List, Optional, Tuple
import gc

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import PipelineConfig
from src.features import (
    compute_prototype_cosine,
    extract_all_branches,
    hellinger_power_map,
    l2_normalize_rows,
    transform_group_scaled,
    transform_hema_subspaces,
    transform_weighted_branches,
)
from src.preprocess import generate_tta_views


BASE_EXPERT_NAMES: Tuple[str, ...] = (
    "vb_svm_raw_nat",
    "vb_svm_hl_bal",
    "vb_hgb_rich",
    "ay_clean_rbf",
    "ay_clean_lr",
    "ay_stress_rbf",
    "ay_stress_lr",
    "ay_tree",
    "hm_svm_rbf_bal",
    "hm_svm_poly2",
    "hm_extra_trees",
    "hm_hgb",
)

# Balanced equal-pillar weights giving real vote share to strong tree experts
DEFAULT_EXPERT_WEIGHTS = np.array([
    0.10, 0.10, 0.08,              # Pillar 1 (View B): 0.28
    0.07, 0.04, 0.10, 0.05, 0.10,  # Pillar 2 (Upgraded Ayesh): 0.36
    0.10, 0.06, 0.12, 0.08,        # Pillar 3 (View C Hema): 0.36
], dtype=np.float64)


def quantize_svm_float16(est) -> None:
    """Downcast SVM support vectors & dual coefs to float16 for compact LZMA storage."""
    if est is None:
        return
    if hasattr(est, "support_vectors_"):
        est.support_vectors_ = est.support_vectors_.astype(np.float16)
        est._dual_coef_ = est._dual_coef_.astype(np.float16)
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            quantize_svm_float16(cc.estimator)
    if hasattr(est, "estimators_"):
        for sub in est.estimators_:
            quantize_svm_float16(sub)


def dequantize_svm_float64(est) -> None:
    """Restore contiguous float64 SVM arrays after LZMA load."""
    if est is None:
        return
    if hasattr(est, "support_vectors_"):
        est.support_vectors_ = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
        est._dual_coef_ = np.ascontiguousarray(est._dual_coef_, dtype=np.float64)
        est.dual_coef_ = est._dual_coef_
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            dequantize_svm_float64(cc.estimator)
    if hasattr(est, "estimators_"):
        for sub in est.estimators_:
            dequantize_svm_float64(sub)


def _cal_svc(cfg: PipelineConfig, **svc_kwargs) -> CalibratedClassifierCV:
    """Single-process 3-fold Platt-calibrated SVC with 450MB cache (fast & compact)."""
    svc_kwargs.pop("probability", None)
    svc_kwargs.setdefault("cache_size", 450)
    return CalibratedClassifierCV(SVC(**svc_kwargs), cv=3, ensemble=False, n_jobs=1)


def _slice_dict(br: Dict[str, np.ndarray], idx_or_mask) -> Dict[str, np.ndarray]:
    return {k: v[idx_or_mask] for k, v in br.items()}


def _hstack_br(br: Dict[str, np.ndarray], keys) -> np.ndarray:
    return np.hstack([
        br[k].reshape(1, -1) if br[k].ndim == 1 else br[k]
        for k in keys
    ])


def _merge_pools(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    br_extra1: Optional[Dict[str, np.ndarray]] = None,
    y_extra1: Optional[np.ndarray] = None,
    br_extra2: Optional[Dict[str, np.ndarray]] = None,
    y_extra2: Optional[np.ndarray] = None,
) -> tuple:
    keys = list(br_clean.keys())
    mats = {k: [br_clean[k]] for k in keys}
    ys = [y_clean]
    if br_extra1 is not None and y_extra1 is not None and len(y_extra1) > 0:
        for k in keys:
            mats[k].append(br_extra1[k])
        ys.append(y_extra1)
    if br_extra2 is not None and y_extra2 is not None and len(y_extra2) > 0:
        for k in keys:
            mats[k].append(br_extra2[k])
        ys.append(y_extra2)
    return {k: np.vstack(mats[k]) for k in keys}, np.concatenate(ys)


def fit_super_base_bundle(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    br_mild: Optional[Dict[str, np.ndarray]],
    y_mild: Optional[np.ndarray],
    br_stress: Optional[Dict[str, np.ndarray]],
    y_stress: Optional[np.ndarray],
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
    stacker=None,
) -> Dict:
    """Fit all 12 base experts, dual multi-view specialists, and feature transformers."""
    classes = np.array(sorted(np.unique(y_clean)), dtype=int)

    br_cs, y_cs = _merge_pools(br_clean, y_clean, br_stress, y_stress)
    br_cm, y_cm = _merge_pools(br_clean, y_clean, br_mild, y_mild)

    # ---- PILLAR 1: View B (Surgical 64x64 + Radial Occlusion Cues) ----
    vb_sc_raw = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_weights}
    x_vb_raw = transform_weighted_branches(br_cs, vb_sc_raw, cfg.vb_weights)
    vb_svm_raw_nat = _cal_svc(
        cfg, kernel="rbf", C=cfg.vb_svm_c, gamma="scale", random_state=cfg.seed
    ).fit(x_vb_raw, y_cs)
    del x_vb_raw
    gc.collect()

    h_set = set(cfg.vb_hellinger_keys)
    vb_sc_hl = {
        k: StandardScaler().fit(hellinger_power_map(br_cs[k]) if k in h_set else br_cs[k])
        for k in cfg.vb_weights
    }
    x_vb_hl = transform_weighted_branches(br_cs, vb_sc_hl, cfg.vb_weights, cfg.vb_hellinger_keys)
    vb_svm_hl_bal = _cal_svc(
        cfg, kernel="rbf", C=cfg.vb_svm_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 1,
    ).fit(x_vb_hl, y_cs)

    vb_sem_sc = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_semantic_keys}
    vb_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_vb_hl, y_cs)
    vb_cents = np.vstack([x_vb_hl[y_cs == c].mean(axis=0) for c in classes]).astype(np.float64)
    x_vb_rich = np.hstack(
        [vb_sem_sc[k].transform(br_cs[k]) for k in cfg.vb_semantic_keys]
        + [vb_lda.predict_proba(x_vb_hl), compute_prototype_cosine(x_vb_hl, vb_cents)]
    ).astype(np.float32)
    if hasattr(vb_lda, "covariance_"):
        delattr(vb_lda, "covariance_")
    del x_vb_hl
    gc.collect()

    vb_hgb_rich = HistGradientBoostingClassifier(
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31,
        l2_regularization=1.0, class_weight="balanced", random_state=cfg.seed,
    ).fit(x_vb_rich, y_cs)
    del x_vb_rich
    gc.collect()

    # ---- PILLAR 2: Upgraded Ayesh 3,998-D + Soft-Clip(6.0) + TreeSemanticBranch ----
    ay_sc_clean = StandardScaler().fit(_hstack_br(br_cm, cfg.ay_prim_keys))
    x_ay_cm = transform_group_scaled(br_cm, ay_sc_clean, cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    ay_clean_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.ay_svm_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 3,
    ).fit(x_ay_cm, y_cm)
    ay_clean_lr = LogisticRegression(
        C=cfg.ay_lr_c, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 3
    ).fit(x_ay_cm, y_cm)
    del x_ay_cm, br_cm, y_cm
    gc.collect()

    ay_sc_stress = StandardScaler().fit(_hstack_br(br_cs, cfg.ay_prim_keys))
    x_ay_cs = transform_group_scaled(br_cs, ay_sc_stress, cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    ay_stress_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.ay_svm_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 4,
    ).fit(x_ay_cs, y_cs)
    ay_stress_lr = LogisticRegression(
        C=cfg.ay_lr_c, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 4
    ).fit(x_ay_cs, y_cs)
    del x_ay_cs

    # Ayesh TreeSemanticBranch: Semantic (362) + PCA(96) of View A/B HOGs
    ay_hog_sc = StandardScaler().fit(_hstack_br(br_cs, cfg.ay_hog_keys))
    ay_hog_pca = PCA(n_components=min(96, len(y_cs) - 1), random_state=cfg.seed).fit(
        ay_hog_sc.transform(_hstack_br(br_cs, cfg.ay_hog_keys))
    )
    x_ay_tree = np.hstack([
        _hstack_br(br_cs, cfg.ay_sem_keys),
        ay_hog_pca.transform(ay_hog_sc.transform(_hstack_br(br_cs, cfg.ay_hog_keys))),
    ]).astype(np.float32)
    ay_tree_hgb = HistGradientBoostingClassifier(
        max_iter=240, learning_rate=0.08, max_depth=6, l2_regularization=1.0,
        class_weight="balanced", random_state=cfg.seed,
    ).fit(x_ay_tree, y_cs)
    ay_tree_et = ExtraTreesClassifier(
        n_estimators=150, max_depth=16, min_samples_leaf=4,
        class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed,
    ).fit(x_ay_tree, y_cs)
    del x_ay_tree
    gc.collect()

    # ---- PILLAR 3: Hema View C Inner-Norm Hellinger + PCA + LDA + Prototypes ----
    vc_raw_mat = _hstack_br(br_cs, cfg.vc_keys)
    vc_inner_tail_dim = int(sum(br_cs[k].shape[1] for k in cfg.vc_inner_tail_keys))
    vc_hell = hellinger_power_map(vc_raw_mat.astype(np.float64))
    del vc_raw_mat
    vc_scaler = StandardScaler(with_std=True).fit(vc_hell)
    vc_sc = vc_scaler.transform(vc_hell)
    del vc_hell

    vc_centroids = np.vstack([vc_sc[y_cs == c].mean(axis=0) for c in classes]).astype(np.float64)
    n_pca_full = min(cfg.vc_pca_full_dim, vc_sc.shape[0] - 1, vc_sc.shape[1])
    vc_pca_full = PCA(n_components=n_pca_full, random_state=cfg.seed).fit(vc_sc)
    n_pca_in = min(cfg.vc_pca_inner_dim, vc_sc.shape[0] - 1, vc_inner_tail_dim)
    vc_pca_inner = PCA(n_components=n_pca_in, random_state=cfg.seed).fit(vc_sc[:, -vc_inner_tail_dim:])
    vc_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(vc_sc, y_cs)
    if hasattr(vc_lda, "covariance_"):
        delattr(vc_lda, "covariance_")
    del vc_sc
    gc.collect()

    x_vc_full, _ = transform_hema_subspaces(
        br_cs, cfg, vc_scaler, vc_pca_full, vc_pca_inner, vc_lda, vc_centroids, vc_inner_tail_dim
    )

    hm_svm_rbf_bal = _cal_svc(
        cfg, kernel="rbf", C=cfg.vc_svm_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 5,
    ).fit(x_vc_full, y_cs)
    hm_svm_poly2 = _cal_svc(
        cfg, kernel="poly", degree=2, C=cfg.vc_poly_c, coef0=1.0, gamma="scale",
        class_weight="balanced", random_state=cfg.seed + 6,
    ).fit(x_vc_full, y_cs)
    hm_extra_trees = ExtraTreesClassifier(
        n_estimators=cfg.et_estimators, max_depth=cfg.et_max_depth, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", random_state=cfg.seed, n_jobs=6,
    ).fit(x_vc_full, y_cs)
    hm_hgb = HistGradientBoostingClassifier(
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31,
        min_samples_leaf=15, l2_regularization=1.5, class_weight="balanced", random_state=cfg.seed + 7,
    ).fit(x_vc_full, y_cs)

    # ---- PAIRWISE SPECIALIST 1-vs-2 ("30 vs Truck", Occlusion-Safe Multi-View) ----
    m12_cs = (y_cs == 1) | (y_cs == 2)
    y12 = y_cs[m12_cs]
    f12_in = hellinger_power_map(np.hstack([br_cs["B_F12"][m12_cs], br_cs["B_Mce"][m12_cs]]))
    sc_12_vb = StandardScaler().fit(f12_in)
    x12_vb = l2_normalize_rows(sc_12_vb.transform(f12_in))
    sp12_vb_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.sp12_vb_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 15,
    ).fit(x12_vb, y12)
    sp12_vc_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.sp12_vc_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 16,
    ).fit(x_vc_full[m12_cs], y12)

    sp12_tree_keys = ("B_Mce", "B_G", "B_rad60", "B_D", "C_col", "C_sem")
    x12_tree = _hstack_br(_slice_dict(br_cs, m12_cs), sp12_tree_keys)
    sp12_hgb = HistGradientBoostingClassifier(
        max_iter=220, learning_rate=0.06, max_depth=6, l2_regularization=1.0,
        class_weight="balanced", random_state=cfg.seed + 17,
    ).fit(x12_tree, y12)
    sp12_et = ExtraTreesClassifier(
        n_estimators=180, max_depth=18, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed + 17,
    ).fit(x12_tree, y12)
    del x_vc_full, f12_in, x12_vb, x12_tree, br_cs, y_cs
    gc.collect()

    # ---- PAIRWISE SPECIALIST 0-vs-1 ("20 vs 30" across Clean + Mild + 16-Stress) ----
    br_01_all, y01 = _merge_pools(
        _slice_dict(br_clean, (y_clean == 0) | (y_clean == 1)), y_clean[(y_clean == 0) | (y_clean == 1)],
        _slice_dict(br_mild, (y_mild == 0) | (y_mild == 1)) if br_mild is not None else None,
        y_mild[(y_mild == 0) | (y_mild == 1)] if y_mild is not None else None,
        _slice_dict(br_stress, (y_stress == 0) | (y_stress == 1)) if br_stress is not None else None,
        y_stress[(y_stress == 0) | (y_stress == 1)] if y_stress is not None else None,
    )

    f2b_in = hellinger_power_map(np.hstack([br_01_all["B_F2"], br_01_all["B_Mdt"]]))
    sc_01_vb = StandardScaler().fit(f2b_in)
    x01_vb = l2_normalize_rows(sc_01_vb.transform(f2b_in))
    sp01_vb_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.sp01_vb_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 10,
    ).fit(x01_vb, y01)
    del f2b_in, x01_vb

    # Ayesh Upgraded High-Pass Binary Specialist (3,878 dims, boosts [0.8, 0.9, 1.0, 1.0, 1.3, 1.3])
    ay01_keys = ("A_dig32", "A_digL16", "A_dig_geom", "B_hp32", "B_hpL16", "B_hp_geom")
    ay01_boosts = (0.8, 0.9, 1.0, 1.0, 1.3, 1.3)
    sc_01_ay = StandardScaler().fit(_hstack_br(br_01_all, ay01_keys))
    x01_ay = transform_group_scaled(br_01_all, sc_01_ay, ay01_keys, boosts=ay01_boosts, soft_clip=0.0)
    sp01_ay_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.sp01_ay_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 11,
    ).fit(x01_ay, y01)
    sp01_ay_lr = LogisticRegression(
        C=5.0, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 11
    ).fit(x01_ay, y01)
    del x01_ay

    _, x01_vc = transform_hema_subspaces(
        br_01_all, cfg, vc_scaler, vc_pca_full, vc_pca_inner, vc_lda, vc_centroids, vc_inner_tail_dim
    )
    sp01_vc_rbf = _cal_svc(
        cfg, kernel="rbf", C=cfg.sp01_vc_c, gamma="scale", class_weight="balanced",
        random_state=cfg.seed + 12,
    ).fit(x01_vc, y01)

    sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16")
    sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_Mdt", "C_digit")
    sc_01_thog = StandardScaler().fit(_hstack_br(br_01_all, sp01_hog_keys))
    pca_01_thog = PCA(n_components=min(80, len(y01) - 1), random_state=cfg.seed).fit(
        sc_01_thog.transform(_hstack_br(br_01_all, sp01_hog_keys))
    )
    x01_tree = np.hstack([
        _hstack_br(br_01_all, sp01_geom_keys),
        x01_vc[:, -16:],
        pca_01_thog.transform(sc_01_thog.transform(_hstack_br(br_01_all, sp01_hog_keys))),
    ]).astype(np.float32)
    sp01_tree = HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.07, max_depth=6, l2_regularization=1.0,
        class_weight="balanced", random_state=cfg.seed + 13,
    ).fit(x01_tree, y01)
    del br_01_all, x01_vc, x01_tree
    gc.collect()

    q_meta_sc = StandardScaler().fit(br_clean["B_E"])

    return {
        "meta": {
            "cfg": cfg,
            "quality_thresholds": q_thresh,
            "classes": classes,
            "vb_sc_raw": vb_sc_raw,
            "vb_sc_hl": vb_sc_hl,
            "vb_sem_sc": vb_sem_sc,
            "vb_lda": vb_lda,
            "vb_cents": vb_cents,
            "ay_sc_clean": ay_sc_clean,
            "ay_sc_stress": ay_sc_stress,
            "ay_hog_sc": ay_hog_sc,
            "ay_hog_pca": ay_hog_pca,
            "vc_scaler": vc_scaler,
            "vc_pca_full": vc_pca_full,
            "vc_pca_inner": vc_pca_inner,
            "vc_lda": vc_lda,
            "vc_centroids": vc_centroids,
            "vc_inner_tail_dim": vc_inner_tail_dim,
            "sc_01_vb": sc_01_vb,
            "sc_01_ay": sc_01_ay,
            "sc_01_thog": sc_01_thog,
            "pca_01_thog": pca_01_thog,
            "sc_12_vb": sc_12_vb,
            "q_meta_sc": q_meta_sc,
            "stacker": stacker,
        },
        "pillar_vb": {
            "vb_svm_raw_nat": vb_svm_raw_nat,
            "vb_svm_hl_bal": vb_svm_hl_bal,
            "vb_hgb_rich": vb_hgb_rich,
        },
        "pillar_ay": {
            "ay_clean_rbf": ay_clean_rbf,
            "ay_clean_lr": ay_clean_lr,
            "ay_stress_rbf": ay_stress_rbf,
            "ay_stress_lr": ay_stress_lr,
            "ay_tree_hgb": ay_tree_hgb,
            "ay_tree_et": ay_tree_et,
        },
        "pillar_vc": {
            "hm_svm_rbf_bal": hm_svm_rbf_bal,
            "hm_svm_poly2": hm_svm_poly2,
            "hm_extra_trees": hm_extra_trees,
            "hm_hgb": hm_hgb,
        },
        "spec01": {
            "sp01_vb_rbf": sp01_vb_rbf,
            "sp01_ay_rbf": sp01_ay_rbf,
            "sp01_ay_lr": sp01_ay_lr,
            "sp01_vc_rbf": sp01_vc_rbf,
            "sp01_tree": sp01_tree,
        },
        "spec12": {
            "sp12_vb_rbf": sp12_vb_rbf,
            "sp12_vc_rbf": sp12_vc_rbf,
            "sp12_hgb": sp12_hgb,
            "sp12_et": sp12_et,
        },
        "stacker": stacker,
    }


def predict_components(branches: Dict[str, np.ndarray], bundle: Dict) -> Dict[str, np.ndarray]:
    """Compute base probabilities for all 12 primary learners, Sp01, Sp12, and scaled quality."""
    br = {k: (v.reshape(1, -1) if v.ndim == 1 else v) for k, v in branches.items()}
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]

    x_vb_raw = transform_weighted_branches(br, meta["vb_sc_raw"], cfg.vb_weights)
    x_vb_hl = transform_weighted_branches(br, meta["vb_sc_hl"], cfg.vb_weights, cfg.vb_hellinger_keys)
    x_vb_rich = np.hstack(
        [meta["vb_sem_sc"][k].transform(br[k]) for k in cfg.vb_semantic_keys]
        + [meta["vb_lda"].predict_proba(x_vb_hl), compute_prototype_cosine(x_vb_hl, meta["vb_cents"])]
    ).astype(np.float32)

    p1 = bundle["pillar_vb"]
    out: Dict[str, np.ndarray] = {
        "vb_svm_raw_nat": p1["vb_svm_raw_nat"].predict_proba(x_vb_raw),
        "vb_svm_hl_bal": p1["vb_svm_hl_bal"].predict_proba(x_vb_hl),
        "vb_hgb_rich": p1["vb_hgb_rich"].predict_proba(x_vb_rich),
    }

    p2 = bundle["pillar_ay"]
    x_ay_cm = transform_group_scaled(br, meta["ay_sc_clean"], cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    x_ay_cs = transform_group_scaled(br, meta["ay_sc_stress"], cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    x_ay_tree = np.hstack([
        _hstack_br(br, cfg.ay_sem_keys),
        meta["ay_hog_pca"].transform(meta["ay_hog_sc"].transform(_hstack_br(br, cfg.ay_hog_keys))),
    ]).astype(np.float32)
    out["ay_clean_rbf"] = p2["ay_clean_rbf"].predict_proba(x_ay_cm)
    out["ay_clean_lr"] = p2["ay_clean_lr"].predict_proba(x_ay_cm)
    out["ay_stress_rbf"] = p2["ay_stress_rbf"].predict_proba(x_ay_cs)
    out["ay_stress_lr"] = p2["ay_stress_lr"].predict_proba(x_ay_cs)
    out["ay_tree"] = 0.70 * p2["ay_tree_hgb"].predict_proba(x_ay_tree) + 0.30 * p2["ay_tree_et"].predict_proba(x_ay_tree)

    x_vc_full, x_vc_in = transform_hema_subspaces(
        br, cfg, meta["vc_scaler"], meta["vc_pca_full"], meta["vc_pca_inner"],
        meta["vc_lda"], meta["vc_centroids"], meta["vc_inner_tail_dim"],
    )
    p3 = bundle["pillar_vc"]
    out["hm_svm_rbf_bal"] = p3["hm_svm_rbf_bal"].predict_proba(x_vc_full)
    out["hm_svm_poly2"] = p3["hm_svm_poly2"].predict_proba(x_vc_full)
    out["hm_extra_trees"] = p3["hm_extra_trees"].predict_proba(x_vc_full)
    out["hm_hgb"] = p3["hm_hgb"].predict_proba(x_vc_full)

    # Multi-view 0-vs-1 specialist probabilities (prob of Class 0 given {0, 1})
    s01 = bundle["spec01"]
    f2b_in = hellinger_power_map(np.hstack([br["B_F2"], br["B_Mdt"]]))
    x01_vb = l2_normalize_rows(meta["sc_01_vb"].transform(f2b_in))

    ay01_keys = ("A_dig32", "A_digL16", "A_dig_geom", "B_hp32", "B_hpL16", "B_hp_geom")
    x01_ay = transform_group_scaled(br, meta["sc_01_ay"], ay01_keys, boosts=(0.8, 0.9, 1.0, 1.0, 1.3, 1.3), soft_clip=0.0)

    sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16")
    sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_Mdt", "C_digit")
    x01_tree = np.hstack([
        _hstack_br(br, sp01_geom_keys),
        x_vc_in[:, -16:],
        meta["pca_01_thog"].transform(meta["sc_01_thog"].transform(_hstack_br(br, sp01_hog_keys))),
    ]).astype(np.float32)

    out["sp01_vb"] = s01["sp01_vb_rbf"].predict_proba(x01_vb)[:, 0]
    out["sp01_ay"] = 0.75 * s01["sp01_ay_rbf"].predict_proba(x01_ay)[:, 0] + 0.25 * s01["sp01_ay_lr"].predict_proba(x01_ay)[:, 0]
    out["sp01_vc"] = s01["sp01_vc_rbf"].predict_proba(x_vc_in)[:, 0]
    out["sp01_tree"] = s01["sp01_tree"].predict_proba(x01_tree)[:, 0]
    out["ps0"] = 0.20 * out["sp01_vb"] + 0.38 * out["sp01_ay"] + 0.24 * out["sp01_vc"] + 0.18 * out["sp01_tree"]

    # Multi-view occlusion-safe 1-vs-2 specialist probabilities (prob of Class 1 given {1, 2})
    s12 = bundle["spec12"]
    f12_in = hellinger_power_map(np.hstack([br["B_F12"], br["B_Mce"]]))
    x12_vb = l2_normalize_rows(meta["sc_12_vb"].transform(f12_in))
    x12_tree = _hstack_br(br, ("B_Mce", "B_G", "B_rad60", "B_D", "C_col", "C_sem"))
    out["sp12_vb"] = s12["sp12_vb_rbf"].predict_proba(x12_vb)[:, 0]
    out["sp12_vc"] = s12["sp12_vc_rbf"].predict_proba(x_vc_full)[:, 0]
    out["sp12_tree"] = 0.60 * s12["sp12_hgb"].predict_proba(x12_tree)[:, 0] + 0.40 * s12["sp12_et"].predict_proba(x12_tree)[:, 0]
    out["ps1"] = 0.35 * out["sp12_vb"] + 0.35 * out["sp12_vc"] + 0.30 * out["sp12_tree"]

    out["q_meta"] = np.clip(meta["q_meta_sc"].transform(br["B_E"]), -4.0, 4.0)
    return out


def compute_weighted_primary_probs(comp: Dict[str, np.ndarray], expert_weights: Optional[np.ndarray] = None) -> np.ndarray:
    w_arr = DEFAULT_EXPERT_WEIGHTS if expert_weights is None else expert_weights
    probs = np.zeros_like(comp[BASE_EXPERT_NAMES[0]], dtype=np.float64)
    for w, name in zip(w_arr, BASE_EXPERT_NAMES):
        probs += float(w) * comp[name]
    probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)
    return probs


def build_meta_feature_matrix(comp: Dict[str, np.ndarray], include_quality: bool = True) -> np.ndarray:
    """Pure 5-class Stage-1 meta features (excludes binary sp01/sp12 to prevent double-counting)."""
    parts = [comp[name] for name in BASE_EXPERT_NAMES]
    if include_quality and "q_meta" in comp:
        parts.append(comp["q_meta"])
    return np.hstack(parts).astype(np.float32)


def route_super_cascade(
    comp: Dict[str, np.ndarray],
    classes: np.ndarray,
    cfg: PipelineConfig,
    stacker=None,
    include_quality_in_stacker: bool = True,
    expert_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean Stage-1 Fusion + Stage-2 Calibrated Pairwise Specialists."""
    p_weighted = compute_weighted_primary_probs(comp, expert_weights=expert_weights)
    if stacker is not None and cfg.hybrid_stack_weight > 0.0:
        x_meta = build_meta_feature_matrix(comp, include_quality=include_quality_in_stacker)
        p_stk = stacker.predict_proba(x_meta)
        probs = (cfg.hybrid_stack_weight * p_stk + (1.0 - cfg.hybrid_stack_weight) * p_weighted).copy()
    else:
        probs = p_weighted.copy()

    preds = classes[np.argmax(probs, axis=1)].copy()
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}

    # Conservative 1-vs-2 refinement ONLY on genuine Stage-1 {1, 2} close ties
    if 1 in cls_to_idx and 2 in cls_to_idx and cfg.sp12_beta > 0.0:
        i1, i2 = cls_to_idx[1], cls_to_idx[2]
        ps1 = comp["ps1"]
        for i in range(len(preds)):
            p1, p2 = float(probs[i, i1]), float(probs[i, i2])
            if preds[i] in (1, 2) and abs(p1 - p2) < cfg.sp12_gate_margin:
                s12 = max(p1 + p2, 1e-6)
                pb1 = cfg.sp12_beta * float(ps1[i]) + (1.0 - cfg.sp12_beta) * (p1 / s12)
                probs[i, i1] = s12 * pb1
                probs[i, i2] = s12 * (1.0 - pb1)
                preds[i] = 1 if pb1 >= 0.50 else 2

    # Calibrated 0-vs-1 Stage-2 refinement (Ayesh thresh piece-wise calibration)
    if 0 in cls_to_idx and 1 in cls_to_idx:
        i0, i1 = cls_to_idx[0], cls_to_idx[1]
        ps0 = comp["ps0"]
        thr = float(cfg.sp01_thresh)
        for i in range(len(preds)):
            p0, p1 = float(probs[i, i0]), float(probs[i, i1])
            if preds[i] in (0, 1) or (p0 >= cfg.sp01_trig_p0 and preds[i] == 1):
                s01 = max(p0 + p1, 1e-6)
                p_mix0 = cfg.sp01_alpha * float(ps0[i]) + (1.0 - cfg.sp01_alpha) * (p0 / s01)
                if p_mix0 >= thr:
                    p_cal0 = 0.50 + 0.50 * (p_mix0 - thr) / max(1.0 - thr, 1e-6)
                else:
                    p_cal0 = 0.50 * p_mix0 / max(thr, 1e-6)
                probs[i, i0] = s01 * p_cal0
                probs[i, i1] = s01 * (1.0 - p_cal0)
                preds[i] = 0 if p_cal0 >= 0.50 else 1

    return preds, probs


def predict_batch(imgs_bgr: List[np.ndarray], bundle: Dict, batch_size: int = 256) -> List[int]:
    """Deterministic vectorized batch prediction with confidence-gated Border-Replicate TTA."""
    if not imgs_bgr:
        return []
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    spread_thresh: float = meta["quality_thresholds"]["spread_40th"]
    classes: np.ndarray = meta["classes"]
    stacker = bundle.get("stacker")
    ew = meta.get("expert_weights")
    c_map = {int(c): i for i, c in enumerate(classes)}

    results: List[int] = [int(cfg.fallback_class)] * len(imgs_bgr)
    w0 = cfg.tta_weights[0]
    wv = cfg.tta_weights[1:]

    for start in range(0, len(imgs_bgr), batch_size):
        chunk = imgs_bgr[start:start + batch_size]
        br_items = [extract_all_branches(im, spread_thresh, cfg) for im in chunk]
        keys = list(br_items[0].keys())
        br_chunk = {k: np.array([it[k] for it in br_items], dtype=np.float32) for k in keys}
        c0 = predict_components(br_chunk, bundle)
        pr0, p0_arr = route_super_cascade(c0, classes, cfg, stacker=stacker, expert_weights=ew)

        uncertain_idx: List[int] = []
        for idx_loc in range(len(chunk)):
            p0 = p0_arr[idx_loc]
            max_p = float(np.max(p0))
            m01 = abs(float(p0[c_map[0]]) - float(p0[c_map[1]])) if (0 in c_map and 1 in c_map) else 1.0
            m12 = abs(float(p0[c_map[1]]) - float(p0[c_map[2]])) if (1 in c_map and 2 in c_map) else 1.0
            top_c = int(pr0[idx_loc])
            need_tta = (
                max_p < cfg.tta_conf_thresh
                or (top_c in (0, 1) and m01 < cfg.tta_margin_01)
                or (top_c in (1, 2) and m12 < cfg.tta_margin_12)
            )
            if need_tta:
                uncertain_idx.append(idx_loc)
            else:
                results[start + idx_loc] = top_c

        if uncertain_idx:
            tta_imgs: List[np.ndarray] = []
            for idx_loc in uncertain_idx:
                tta_imgs.extend(generate_tta_views(chunk[idx_loc]))
            tta_items = [extract_all_branches(v, spread_thresh, cfg) for v in tta_imgs]
            br_tta = {k: np.array([it[k] for it in tta_items], dtype=np.float32) for k in keys}
            cv_comp = predict_components(br_tta, bundle)

            blended_unc: Dict[str, np.ndarray] = {}
            for k, arr0 in c0.items():
                base_sel = arr0[uncertain_idx]
                acc = w0 * base_sel
                for j, w in enumerate(wv):
                    acc = acc + w * cv_comp[k][j::4]
                blended_unc[k] = acc
            pr_tta, _ = route_super_cascade(blended_unc, classes, cfg, stacker=stacker, expert_weights=ew)
            for out_pos, idx_loc in enumerate(uncertain_idx):
                results[start + idx_loc] = int(pr_tta[out_pos])

    return results


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Single-image prediction identical to predict_batch([img_bgr])."""
    return predict_batch([img_bgr], bundle, batch_size=1)[0]


def save_lzma_bundle(bundle: Dict, models_dir) -> Dict[str, float]:
    """Pack SVM support vectors to float16 and persist LZMA-compressed modular artifacts."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for grp in ("pillar_vb", "pillar_ay", "pillar_vc", "spec01", "spec12"):
        for mdl in bundle[grp].values():
            quantize_svm_float16(mdl)

    artifacts = {
        "meta_config.joblib": bundle["meta"],
        "pillar_vb.joblib": bundle["pillar_vb"],
        "pillar_ay.joblib": bundle["pillar_ay"],
        "pillar_vc.joblib": bundle["pillar_vc"],
        "specialists.joblib": {"spec01": bundle["spec01"], "spec12": bundle["spec12"]},
    }
    sizes_mb: Dict[str, float] = {}
    for fname, obj in artifacts.items():
        fp = models_dir / fname
        joblib.dump(obj, fp, compress=("lzma", 6))
        sizes_mb[fname] = fp.stat().st_size / (1024 * 1024)
    return sizes_mb


def dequantize_bundle(bundle: Dict) -> Dict:
    for grp in ("pillar_vb", "pillar_ay", "pillar_vc", "spec01", "spec12"):
        for mdl in bundle[grp].values():
            dequantize_svm_float64(mdl)
    return bundle


def load_models(models_dir) -> Dict:
    """Load modular LZMA-compressed artifacts and restore float64 SVM support vectors."""
    meta = joblib.load(models_dir / "meta_config.joblib")
    p1 = joblib.load(models_dir / "pillar_vb.joblib")
    p2 = joblib.load(models_dir / "pillar_ay.joblib")
    p3 = joblib.load(models_dir / "pillar_vc.joblib")
    sp = joblib.load(models_dir / "specialists.joblib")

    bundle = {
        "meta": meta,
        "pillar_vb": p1,
        "pillar_ay": p2,
        "pillar_vc": p3,
        "spec01": sp["spec01"],
        "spec12": sp["spec12"],
        "stacker": meta.get("stacker"),
    }
    return dequantize_bundle(bundle)

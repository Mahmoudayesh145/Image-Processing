"""
Mockingbird Classical Multi-Pillar Ensemble & Specialist Cascade
===============================================================
100% Classical ML (zero neural networks). Modular, single-job functions:
  - Pillar 1 (View B Surgical): vb_svm_raw_nat, vb_svm_hl_bal, vb_hgb_rich
  - Pillar 2 (Upgraded 17-group 4,982-D Classical): ay_stress_rbf, ay_hl_lr, ay_tree
  - Pillar 3 (View C Inner-Norm Hellinger): hm_svm_rbf_bal, hm_extra_trees, hm_hgb
  - Stage-1 Meta-Stacker (optional low-weight blend)
  - Stage-2 Specialists: Spec01 (20 vs 30 w/ adaptive tight digits) & Spec12 (30 vs Truck w/ inner12 Lab a*)
"""

import gc
from typing import Dict, List, Optional, Tuple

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
    extract_all_features,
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
    "ay_stress_rbf",
    "ay_hl_lr",
    "ay_tree",
    "hm_svm_rbf_bal",
    "hm_extra_trees",
    "hm_hgb",
)

# Balanced across Pillar 1 (0.23), Pillar 2 (0.37), and Pillar 3 (0.40)
DEFAULT_EXPERT_WEIGHTS = np.array([
    0.08, 0.06, 0.09,
    0.12, 0.14, 0.11,
    0.15, 0.15, 0.10,
], dtype=np.float64)


def quantize_svm_float16(est) -> None:
    """Downcast SVM support vectors and dual coefficients to float16 for LZMA storage."""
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


def make_calibrated_svc(cfg: PipelineConfig, **svc_kwargs) -> CalibratedClassifierCV:
    """Create deterministic sigmoid-calibrated SVC wrapper."""
    svc = SVC(cache_size=450, **svc_kwargs)
    return CalibratedClassifierCV(svc, cv=3, method="sigmoid", ensemble=False, n_jobs=1)


def slice_branches(br: Dict[str, np.ndarray], idx_or_mask) -> Dict[str, np.ndarray]:
    """Slice all feature matrices by a boolean mask or index array."""
    return {k: v[idx_or_mask] for k, v in br.items()}


def hstack_branches(br: Dict[str, np.ndarray], keys) -> np.ndarray:
    """Horizontally concatenate selected feature groups into float32 matrix."""
    return np.hstack([br[k].reshape(1, -1) if br[k].ndim == 1 else br[k] for k in keys]).astype(np.float32)


def merge_pools(
    br_a: Dict[str, np.ndarray],
    y_a: np.ndarray,
    br_b: Optional[Dict[str, np.ndarray]] = None,
    y_b: Optional[np.ndarray] = None,
    br_c: Optional[Dict[str, np.ndarray]] = None,
    y_c: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Concatenate clean, mild, and stress feature pools preserving key alignment."""
    keys = list(br_a.keys())
    pools_br = [br_a]
    pools_y = [y_a]
    if br_b is not None and y_b is not None:
        pools_br.append(br_b)
        pools_y.append(y_b)
    if br_c is not None and y_c is not None:
        pools_br.append(br_c)
        pools_y.append(y_c)
    return {k: np.concatenate([p[k] for p in pools_br], axis=0) for k in keys}, np.concatenate(pools_y, axis=0)


def fit_pillar_vb(
    br_cs: Dict[str, np.ndarray],
    y_cs: np.ndarray,
    classes: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Pillar 1 (View B Surgical SVMs + Semantic/LDA/Prototype HistGB)."""
    vb_sc_raw = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_weights}
    x_raw = transform_weighted_branches(br_cs, vb_sc_raw, cfg.vb_weights)
    svm_raw = make_calibrated_svc(cfg, kernel="rbf", C=cfg.vb_svm_c, gamma="scale", random_state=cfg.seed).fit(x_raw, y_cs)
    del x_raw

    h_set = set(cfg.vb_hellinger_keys)
    vb_sc_hl = {k: StandardScaler().fit(hellinger_power_map(br_cs[k]) if k in h_set else br_cs[k]) for k in cfg.vb_weights}
    x_hl = transform_weighted_branches(br_cs, vb_sc_hl, cfg.vb_weights, cfg.vb_hellinger_keys)
    svm_hl = make_calibrated_svc(cfg, kernel="rbf", C=cfg.vb_svm_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 1).fit(x_hl, y_cs)

    vb_sem_sc = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_semantic_keys}
    vb_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x_hl, y_cs)
    vb_cents = np.vstack([x_hl[y_cs == c].mean(axis=0) for c in classes]).astype(np.float64)
    x_rich = np.hstack(
        [vb_sem_sc[k].transform(br_cs[k]) for k in cfg.vb_semantic_keys]
        + [vb_lda.predict_proba(x_hl), compute_prototype_cosine(x_hl, vb_cents)]
    ).astype(np.float32)
    if hasattr(vb_lda, "covariance_"):
        delattr(vb_lda, "covariance_")
    del x_hl
    hgb_rich = HistGradientBoostingClassifier(
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31,
        l2_regularization=1.0, class_weight="balanced", random_state=cfg.seed,
    ).fit(x_rich, y_cs)
    del x_rich
    gc.collect()

    meta_vb = {"vb_sc_raw": vb_sc_raw, "vb_sc_hl": vb_sc_hl, "vb_sem_sc": vb_sem_sc, "vb_lda": vb_lda, "vb_cents": vb_cents}
    mdls_vb = {"vb_svm_raw_nat": svm_raw, "vb_svm_hl_bal": svm_hl, "vb_hgb_rich": hgb_rich}
    return meta_vb, mdls_vb


def fit_pillar_ay(
    br_cs: Dict[str, np.ndarray],
    y_cs: np.ndarray,
    classes: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Pillar 2 (Upgraded 17-group 4,982-D RBF-SVM + Hellinger-L2 LR + Semantic/PCA Tree)."""
    ay_sc = StandardScaler().fit(hstack_branches(br_cs, cfg.ay_prim_keys))
    x_ay = transform_group_scaled(br_cs, ay_sc, cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    ay_stress_rbf = make_calibrated_svc(
        cfg, kernel="rbf", C=cfg.ay_svm_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 4
    ).fit(x_ay, y_cs)
    del x_ay

    # Fast Hellinger-L2 Linear Regularized Logistic Classifier
    ay_hl_sc = StandardScaler().fit(hstack_branches(br_cs, cfg.ay_prim_keys))
    h_mat = l2_normalize_rows(hellinger_power_map(ay_hl_sc.transform(hstack_branches(br_cs, cfg.ay_prim_keys))))
    ay_hl_lr = LogisticRegression(C=cfg.ay_lr_c, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 4).fit(h_mat, y_cs)
    del h_mat

    # Semantic + Hellinger Prototypes + PCA(96) HOG Tree Ensemble
    ay_hog_sc = StandardScaler().fit(hstack_branches(br_cs, cfg.ay_hog_keys))
    ay_hog_pca = PCA(n_components=min(96, len(y_cs) - 1), random_state=cfg.seed).fit(ay_hog_sc.transform(hstack_branches(br_cs, cfg.ay_hog_keys)))
    ay_sem_sc = StandardScaler().fit(hstack_branches(br_cs, cfg.ay_sem_keys))
    s_hl = l2_normalize_rows(hellinger_power_map(ay_sem_sc.transform(hstack_branches(br_cs, cfg.ay_sem_keys))))
    cents = np.vstack([s_hl[y_cs == c].mean(axis=0) for c in classes]).astype(np.float32)
    ay_sem_cents = l2_normalize_rows(cents).astype(np.float32)

    x_tree = np.hstack([
        hstack_branches(br_cs, cfg.ay_sem_keys),
        ay_hog_pca.transform(ay_hog_sc.transform(hstack_branches(br_cs, cfg.ay_hog_keys))),
        s_hl @ ay_sem_cents.T,
    ]).astype(np.float32)
    ay_tree_hgb = HistGradientBoostingClassifier(
        max_iter=280, learning_rate=0.06, max_depth=6, l2_regularization=1.0,
        class_weight="balanced", random_state=cfg.seed,
    ).fit(x_tree, y_cs)
    ay_tree_et = ExtraTreesClassifier(
        n_estimators=120, max_depth=16, min_samples_leaf=4,
        class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed,
    ).fit(x_tree, y_cs)
    del x_tree, s_hl
    gc.collect()

    meta_ay = {
        "ay_sc_stress": ay_sc, "ay_hl_sc": ay_hl_sc,
        "ay_hog_sc": ay_hog_sc, "ay_hog_pca": ay_hog_pca,
        "ay_sem_sc": ay_sem_sc, "ay_sem_cents": ay_sem_cents,
    }
    mdls_ay = {"ay_stress_rbf": ay_stress_rbf, "ay_hl_lr": ay_hl_lr, "ay_tree_hgb": ay_tree_hgb, "ay_tree_et": ay_tree_et}
    return meta_ay, mdls_ay


def fit_pillar_vc(
    br_cs: Dict[str, np.ndarray],
    y_cs: np.ndarray,
    classes: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict, np.ndarray]:
    """Fit Pillar 3 (View C Inner-Norm Hellinger -> PCA + LDA + Prototypes -> SVM/ET/HGB)."""
    vc_raw = hstack_branches(br_cs, cfg.vc_keys)
    inner_tail_dim = int(sum(br_cs[k].shape[1] for k in cfg.vc_inner_tail_keys))
    vc_hell = hellinger_power_map(vc_raw.astype(np.float64))
    del vc_raw
    vc_scaler = StandardScaler(with_std=True).fit(vc_hell)
    vc_sc = vc_scaler.transform(vc_hell)
    del vc_hell

    vc_centroids = np.vstack([vc_sc[y_cs == c].mean(axis=0) for c in classes]).astype(np.float64)
    vc_pca_full = PCA(n_components=min(cfg.vc_pca_full_dim, vc_sc.shape[0] - 1, vc_sc.shape[1]), random_state=cfg.seed).fit(vc_sc)
    vc_pca_inner = PCA(n_components=min(cfg.vc_pca_inner_dim, vc_sc.shape[0] - 1, inner_tail_dim), random_state=cfg.seed).fit(vc_sc[:, -inner_tail_dim:])
    vc_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(vc_sc, y_cs)
    if hasattr(vc_lda, "covariance_"):
        delattr(vc_lda, "covariance_")
    del vc_sc

    x_vc_full, _ = transform_hema_subspaces(br_cs, cfg, vc_scaler, vc_pca_full, vc_pca_inner, vc_lda, vc_centroids, inner_tail_dim)
    hm_svm = make_calibrated_svc(cfg, kernel="rbf", C=cfg.vc_svm_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 5).fit(x_vc_full, y_cs)
    hm_et = ExtraTreesClassifier(
        n_estimators=cfg.et_estimators, max_depth=cfg.et_max_depth, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed,
    ).fit(x_vc_full, y_cs)
    hm_hgb = HistGradientBoostingClassifier(
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31,
        min_samples_leaf=15, l2_regularization=1.5, class_weight="balanced", random_state=cfg.seed + 7,
    ).fit(x_vc_full, y_cs)
    gc.collect()

    meta_vc = {
        "vc_scaler": vc_scaler, "vc_pca_full": vc_pca_full, "vc_pca_inner": vc_pca_inner,
        "vc_lda": vc_lda, "vc_centroids": vc_centroids, "vc_inner_tail_dim": inner_tail_dim,
    }
    mdls_vc = {"hm_svm_rbf_bal": hm_svm, "hm_extra_trees": hm_et, "hm_hgb": hm_hgb}
    return meta_vc, mdls_vc, x_vc_full


def fit_spec12(
    br_cs: Dict[str, np.ndarray],
    y_cs: np.ndarray,
    x_vc_full: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Stage-2 Binary '30 vs No Trucks' Multi-View & Inner-Chromaticity Specialist."""
    m12 = (y_cs == 1) | (y_cs == 2)
    br12, y12 = slice_branches(br_cs, m12), y_cs[m12]

    f12_in = hellinger_power_map(np.hstack([br12["B_F12"], br12["B_Mce"]]))
    sc_12_vb = StandardScaler().fit(f12_in)
    x12_vb = l2_normalize_rows(sc_12_vb.transform(f12_in))
    sp12_vb_rbf = make_calibrated_svc(cfg, kernel="rbf", C=cfg.sp12_vb_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 15).fit(x12_vb, y12)
    sp12_vc_rbf = make_calibrated_svc(cfg, kernel="rbf", C=cfg.sp12_vc_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 16).fit(x_vc_full[m12], y12)

    # Inner12 Lab a* PCA(48) + semantic chromaticity (HistGB + ExtraTrees + Hellinger-LR)
    sc_12_hog = StandardScaler().fit(br12["B_in12_hog"])
    pca_12_hog = PCA(n_components=min(48, len(y12) - 1), random_state=cfg.seed).fit(sc_12_hog.transform(br12["B_in12_hog"]))
    sp12_tree_keys = ("B_in12_prof", "B_Mce", "B_Mdt", "B_G39", "B_rad60", "B_D", "C_col", "C_sem")
    x12_tree = np.hstack([hstack_branches(br12, sp12_tree_keys), pca_12_hog.transform(sc_12_hog.transform(br12["B_in12_hog"]))]).astype(np.float32)

    sp12_hgb = HistGradientBoostingClassifier(
        max_iter=260, learning_rate=0.06, max_depth=5, l2_regularization=1.2,
        class_weight="balanced", random_state=cfg.seed + 17,
    ).fit(x12_tree, y12)
    sp12_et = ExtraTreesClassifier(
        n_estimators=150, max_depth=16, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed + 17,
    ).fit(x12_tree, y12)

    sp12_lin_keys = ("B_in12_hog", "B_in12_prof", "B_G39", "B_Mce", "B_Mdt")
    sc_12_lin = StandardScaler().fit(hstack_branches(br12, sp12_lin_keys))
    x12_lin_hl = l2_normalize_rows(hellinger_power_map(sc_12_lin.transform(hstack_branches(br12, sp12_lin_keys))))
    sp12_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 17).fit(x12_lin_hl, y12)
    del f12_in, x12_vb, x12_tree, x12_lin_hl
    gc.collect()

    meta_12 = {"sc_12_vb": sc_12_vb, "sc_12_hog": sc_12_hog, "pca_12_hog": pca_12_hog, "sc_12_lin": sc_12_lin}
    mdls_12 = {"sp12_vb_rbf": sp12_vb_rbf, "sp12_vc_rbf": sp12_vc_rbf, "sp12_hgb": sp12_hgb, "sp12_et": sp12_et, "sp12_lr": sp12_lr}
    return meta_12, mdls_12


def fit_spec01(
    br_01: Dict[str, np.ndarray],
    y_01: np.ndarray,
    meta_vc: Dict,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Stage-2 Binary '20 vs 30' Multi-View Equalized Specialist."""
    f2b_in = hellinger_power_map(np.hstack([br_01["B_F2"], br_01["B_Mdt"]]))
    sc_01_vb = StandardScaler().fit(f2b_in)
    x01_vb = l2_normalize_rows(sc_01_vb.transform(f2b_in))
    sp01_vb_rbf = make_calibrated_svc(cfg, kernel="rbf", C=cfg.sp01_vb_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 10).fit(x01_vb, y_01)
    del f2b_in, x01_vb

    sc_01_ay = StandardScaler().fit(hstack_branches(br_01, cfg.ay01_keys))
    x01_ay = transform_group_scaled(br_01, sc_01_ay, cfg.ay01_keys, boosts=cfg.ay01_boosts, soft_clip=0.0)
    sp01_ay_rbf = make_calibrated_svc(cfg, kernel="rbf", C=cfg.sp01_ay_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 11).fit(x01_ay, y_01)
    sp01_ay_lr = LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 11).fit(x01_ay, y_01)
    del x01_ay

    _, x01_vc = transform_hema_subspaces(
        br_01, cfg, meta_vc["vc_scaler"], meta_vc["vc_pca_full"], meta_vc["vc_pca_inner"],
        meta_vc["vc_lda"], meta_vc["vc_centroids"], meta_vc["vc_inner_tail_dim"],
    )
    sp01_vc_rbf = make_calibrated_svc(cfg, kernel="rbf", C=cfg.sp01_vc_c, gamma="scale", class_weight="balanced", random_state=cfg.seed + 12).fit(x01_vc, y_01)

    sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16", "B_adap_hog")
    sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_adap_geom", "B_Mdt", "B_G39", "C_digit")
    sc_01_thog = StandardScaler().fit(hstack_branches(br_01, sp01_hog_keys))
    pca_01_thog = PCA(n_components=min(80, len(y_01) - 1), random_state=cfg.seed).fit(sc_01_thog.transform(hstack_branches(br_01, sp01_hog_keys)))
    x01_tree = np.hstack([
        hstack_branches(br_01, sp01_geom_keys),
        x01_vc[:, -16:],
        pca_01_thog.transform(sc_01_thog.transform(hstack_branches(br_01, sp01_hog_keys))),
    ]).astype(np.float32)
    sp01_tree = HistGradientBoostingClassifier(
        max_iter=280, learning_rate=0.06, max_depth=6, l2_regularization=1.2,
        class_weight="balanced", random_state=cfg.seed + 13,
    ).fit(x01_tree, y_01)
    del x01_vc, x01_tree
    gc.collect()

    meta_01 = {"sc_01_vb": sc_01_vb, "sc_01_ay": sc_01_ay, "sc_01_thog": sc_01_thog, "pca_01_thog": pca_01_thog}
    mdls_01 = {"sp01_vb_rbf": sp01_vb_rbf, "sp01_ay_rbf": sp01_ay_rbf, "sp01_ay_lr": sp01_ay_lr, "sp01_vc_rbf": sp01_vc_rbf, "sp01_tree": sp01_tree}
    return meta_01, mdls_01


def fit_mockingbird_bundle(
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
    """Train all 9 classical primary experts and dual Stage-2 specialists."""
    classes = np.array(sorted(np.unique(y_clean)), dtype=int)
    br_cs, y_cs = merge_pools(br_clean, y_clean, br_stress, y_stress)

    meta_vb, mdls_vb = fit_pillar_vb(br_cs, y_cs, classes, cfg)
    meta_ay, mdls_ay = fit_pillar_ay(br_cs, y_cs, classes, cfg)
    meta_vc, mdls_vc, x_vc_full = fit_pillar_vc(br_cs, y_cs, classes, cfg)
    meta_12, mdls_12 = fit_spec12(br_cs, y_cs, x_vc_full, cfg)
    del x_vc_full, br_cs, y_cs
    gc.collect()

    br_01, y_01 = merge_pools(
        slice_branches(br_clean, (y_clean == 0) | (y_clean == 1)), y_clean[(y_clean == 0) | (y_clean == 1)],
        slice_branches(br_mild, (y_mild == 0) | (y_mild == 1)) if br_mild is not None else None,
        y_mild[(y_mild == 0) | (y_mild == 1)] if y_mild is not None else None,
        slice_branches(br_stress, (y_stress == 0) | (y_stress == 1)) if br_stress is not None else None,
        y_stress[(y_stress == 0) | (y_stress == 1)] if y_stress is not None else None,
    )
    meta_01, mdls_01 = fit_spec01(br_01, y_01, meta_vc, cfg)
    del br_01, y_01
    gc.collect()

    meta: Dict = {
        "cfg": cfg,
        "quality_thresholds": q_thresh,
        "classes": classes,
        "q_meta_sc": StandardScaler().fit(br_clean["B_E"]),
        "stacker": stacker,
    }
    for m_sub in (meta_vb, meta_ay, meta_vc, meta_01, meta_12):
        meta.update(m_sub)

    return {
        "meta": meta,
        "pillar_vb": mdls_vb,
        "pillar_ay": mdls_ay,
        "pillar_vc": mdls_vc,
        "spec01": mdls_01,
        "spec12": mdls_12,
        "stacker": stacker,
    }


def predict_components(branches: Dict[str, np.ndarray], bundle: Dict) -> Dict[str, np.ndarray]:
    """Compute calibrated probabilities for all 9 experts, Spec01, Spec12, and quality cues."""
    br = {k: (v.reshape(1, -1) if v.ndim == 1 else v) for k, v in branches.items()}
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]

    # Pillar 1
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

    # Pillar 2
    p2 = bundle["pillar_ay"]
    x_ay = transform_group_scaled(br, meta["ay_sc_stress"], cfg.ay_prim_keys, soft_clip=cfg.ay_soft_clip)
    h_ay = l2_normalize_rows(hellinger_power_map(meta["ay_hl_sc"].transform(hstack_branches(br, cfg.ay_prim_keys))))
    s_hl = l2_normalize_rows(hellinger_power_map(meta["ay_sem_sc"].transform(hstack_branches(br, cfg.ay_sem_keys))))
    x_ay_tree = np.hstack([
        hstack_branches(br, cfg.ay_sem_keys),
        meta["ay_hog_pca"].transform(meta["ay_hog_sc"].transform(hstack_branches(br, cfg.ay_hog_keys))),
        s_hl @ meta["ay_sem_cents"].T,
    ]).astype(np.float32)
    out["ay_stress_rbf"] = p2["ay_stress_rbf"].predict_proba(x_ay)
    out["ay_hl_lr"] = p2["ay_hl_lr"].predict_proba(h_ay)
    out["ay_tree"] = 0.72 * p2["ay_tree_hgb"].predict_proba(x_ay_tree) + 0.28 * p2["ay_tree_et"].predict_proba(x_ay_tree)

    # Pillar 3
    x_vc_full, x_vc_in = transform_hema_subspaces(
        br, cfg, meta["vc_scaler"], meta["vc_pca_full"], meta["vc_pca_inner"],
        meta["vc_lda"], meta["vc_centroids"], meta["vc_inner_tail_dim"],
    )
    p3 = bundle["pillar_vc"]
    out["hm_svm_rbf_bal"] = p3["hm_svm_rbf_bal"].predict_proba(x_vc_full)
    out["hm_extra_trees"] = p3["hm_extra_trees"].predict_proba(x_vc_full)
    out["hm_hgb"] = p3["hm_hgb"].predict_proba(x_vc_full)

    # Stage-2 Spec01 (20 vs 30)
    s01 = bundle["spec01"]
    x01_vb = l2_normalize_rows(meta["sc_01_vb"].transform(hellinger_power_map(np.hstack([br["B_F2"], br["B_Mdt"]]))))
    x01_ay = transform_group_scaled(br, meta["sc_01_ay"], cfg.ay01_keys, boosts=cfg.ay01_boosts, soft_clip=0.0)
    sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16", "B_adap_hog")
    sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_adap_geom", "B_Mdt", "B_G39", "C_digit")
    x01_tree = np.hstack([
        hstack_branches(br, sp01_geom_keys),
        x_vc_in[:, -16:],
        meta["pca_01_thog"].transform(meta["sc_01_thog"].transform(hstack_branches(br, sp01_hog_keys))),
    ]).astype(np.float32)
    out["sp01_vb"] = s01["sp01_vb_rbf"].predict_proba(x01_vb)[:, 0]
    out["sp01_ay"] = 0.75 * s01["sp01_ay_rbf"].predict_proba(x01_ay)[:, 0] + 0.25 * s01["sp01_ay_lr"].predict_proba(x01_ay)[:, 0]
    out["sp01_vc"] = s01["sp01_vc_rbf"].predict_proba(x_vc_in)[:, 0]
    out["sp01_tree"] = s01["sp01_tree"].predict_proba(x01_tree)[:, 0]
    out["ps0"] = 0.18 * out["sp01_vb"] + 0.42 * out["sp01_ay"] + 0.20 * out["sp01_vc"] + 0.20 * out["sp01_tree"]

    # Stage-2 Spec12 (30 vs Truck)
    s12 = bundle["spec12"]
    x12_vb = l2_normalize_rows(meta["sc_12_vb"].transform(hellinger_power_map(np.hstack([br["B_F12"], br["B_Mce"]]))))
    sp12_tree_keys = ("B_in12_prof", "B_Mce", "B_Mdt", "B_G39", "B_rad60", "B_D", "C_col", "C_sem")
    x12_tree = np.hstack([
        hstack_branches(br, sp12_tree_keys),
        meta["pca_12_hog"].transform(meta["sc_12_hog"].transform(br["B_in12_hog"])),
    ]).astype(np.float32)
    sp12_lin_keys = ("B_in12_hog", "B_in12_prof", "B_G39", "B_Mce", "B_Mdt")
    x12_lin_hl = l2_normalize_rows(hellinger_power_map(meta["sc_12_lin"].transform(hstack_branches(br, sp12_lin_keys))))

    out["sp12_vb"] = s12["sp12_vb_rbf"].predict_proba(x12_vb)[:, 0]
    out["sp12_vc"] = s12["sp12_vc_rbf"].predict_proba(x_vc_full)[:, 0]
    out["sp12_tree"] = 0.55 * s12["sp12_hgb"].predict_proba(x12_tree)[:, 0] + 0.25 * s12["sp12_et"].predict_proba(x12_tree)[:, 0] + 0.20 * s12["sp12_lr"].predict_proba(x12_lin_hl)[:, 0]
    out["ps1"] = 0.30 * out["sp12_vb"] + 0.30 * out["sp12_vc"] + 0.40 * out["sp12_tree"]

    out["q_meta"] = np.clip(meta["q_meta_sc"].transform(br["B_E"]), -4.0, 4.0)
    return out


def compute_weighted_primary_probs(comp: Dict[str, np.ndarray], expert_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Combine all 9 primary experts via normalized convex weights."""
    w_arr = DEFAULT_EXPERT_WEIGHTS if expert_weights is None else expert_weights
    probs = np.zeros_like(comp[BASE_EXPERT_NAMES[0]], dtype=np.float64)
    for w, name in zip(w_arr, BASE_EXPERT_NAMES):
        probs += float(w) * comp[name]
    probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)
    return probs


def build_meta_feature_matrix(comp: Dict[str, np.ndarray], include_quality: bool = True) -> np.ndarray:
    """Build Stage-1 meta-stacker feature matrix (excludes binary specialists to avoid leakage)."""
    parts = [comp[name] for name in BASE_EXPERT_NAMES]
    if include_quality and "q_meta" in comp:
        parts.append(comp["q_meta"])
    return np.hstack(parts).astype(np.float32)


def route_mockingbird_cascade(
    comp: Dict[str, np.ndarray],
    classes: np.ndarray,
    cfg: PipelineConfig,
    stacker=None,
    include_quality_in_stacker: bool = True,
    expert_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Execute Stage-1 convex fusion + Stage-2 pairwise {1,2} and {0,1} calibration."""
    p_weighted = compute_weighted_primary_probs(comp, expert_weights=expert_weights)
    if stacker is not None and cfg.hybrid_stack_weight > 0.0:
        x_meta = build_meta_feature_matrix(comp, include_quality=include_quality_in_stacker)
        probs = (cfg.hybrid_stack_weight * stacker.predict_proba(x_meta) + (1.0 - cfg.hybrid_stack_weight) * p_weighted).copy()
    else:
        probs = p_weighted.copy()

    preds = classes[np.argmax(probs, axis=1)].copy()
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}

    if 1 in cls_to_idx and 2 in cls_to_idx and cfg.sp12_beta > 0.0:
        i1, i2 = cls_to_idx[1], cls_to_idx[2]
        ps1 = comp["ps1"]
        for i in range(len(preds)):
            p1, p2 = float(probs[i, i1]), float(probs[i, i2])
            if preds[i] in (1, 2) and abs(p1 - p2) < cfg.sp12_gate_margin:
                s12 = max(p1 + p2, 1e-6)
                pb1 = cfg.sp12_beta * float(ps1[i]) + (1.0 - cfg.sp12_beta) * (p1 / s12)
                probs[i, i1], probs[i, i2] = s12 * pb1, s12 * (1.0 - pb1)
                preds[i] = 1 if pb1 >= 0.50 else 2

    if 0 in cls_to_idx and 1 in cls_to_idx:
        i0, i1 = cls_to_idx[0], cls_to_idx[1]
        ps0, thr = comp["ps0"], float(cfg.sp01_thresh)
        for i in range(len(preds)):
            p0, p1 = float(probs[i, i0]), float(probs[i, i1])
            if preds[i] in (0, 1) or (p0 >= cfg.sp01_trig_p0 and preds[i] == 1):
                s01 = max(p0 + p1, 1e-6)
                p_mix0 = cfg.sp01_alpha * float(ps0[i]) + (1.0 - cfg.sp01_alpha) * (p0 / s01)
                if p_mix0 >= thr:
                    p_cal0 = 0.50 + 0.50 * (p_mix0 - thr) / max(1.0 - thr, 1e-6)
                else:
                    p_cal0 = 0.50 * p_mix0 / max(thr, 1e-6)
                probs[i, i0], probs[i, i1] = s01 * p_cal0, s01 * (1.0 - p_cal0)
                preds[i] = 0 if p_cal0 >= 0.50 else 1

    return preds, probs


def predict_batch(imgs_bgr: List[np.ndarray], bundle: Dict, batch_size: int = 256) -> List[int]:
    """Deterministic batch prediction with confidence-gated Border-Replicate TTA."""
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
    w0, wv = cfg.tta_weights[0], cfg.tta_weights[1:]

    for start in range(0, len(imgs_bgr), batch_size):
        chunk = imgs_bgr[start:start + batch_size]
        br_items = [extract_all_features(im, spread_thresh, cfg) for im in chunk]
        keys = list(br_items[0].keys())
        br_chunk = {k: np.array([it[k] for it in br_items], dtype=np.float32) for k in keys}
        c0 = predict_components(br_chunk, bundle)
        pr0, p0_arr = route_mockingbird_cascade(c0, classes, cfg, stacker=stacker, expert_weights=ew)

        uncertain_idx: List[int] = []
        for idx_loc in range(len(chunk)):
            p0 = p0_arr[idx_loc]
            max_p = float(np.max(p0))
            m01 = abs(float(p0[c_map[0]]) - float(p0[c_map[1]])) if (0 in c_map and 1 in c_map) else 1.0
            m12 = abs(float(p0[c_map[1]]) - float(p0[c_map[2]])) if (1 in c_map and 2 in c_map) else 1.0
            top_c = int(pr0[idx_loc])
            if max_p < cfg.tta_conf_thresh or (top_c in (0, 1) and m01 < cfg.tta_margin_01) or (top_c in (1, 2) and m12 < cfg.tta_margin_12):
                uncertain_idx.append(idx_loc)
            else:
                results[start + idx_loc] = top_c

        if uncertain_idx:
            tta_imgs: List[np.ndarray] = []
            for idx_loc in uncertain_idx:
                tta_imgs.extend(generate_tta_views(chunk[idx_loc]))
            tta_items = [extract_all_features(v, spread_thresh, cfg) for v in tta_imgs]
            br_tta = {k: np.array([it[k] for it in tta_items], dtype=np.float32) for k in keys}
            cv_comp = predict_components(br_tta, bundle)

            blended_unc: Dict[str, np.ndarray] = {}
            for k, arr0 in c0.items():
                acc = w0 * arr0[uncertain_idx]
                for j, w in enumerate(wv):
                    acc = acc + w * cv_comp[k][j::4]
                blended_unc[k] = acc
            pr_tta, _ = route_mockingbird_cascade(blended_unc, classes, cfg, stacker=stacker, expert_weights=ew)
            for out_pos, idx_loc in enumerate(uncertain_idx):
                results[start + idx_loc] = int(pr_tta[out_pos])

    return results


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Predict a single BGR image identically to predict_batch([img_bgr])."""
    return predict_batch([img_bgr], bundle, batch_size=1)[0]


def save_lzma_bundle(bundle: Dict, models_dir) -> Dict[str, float]:
    """Pack SVM support vectors to float16 and save modular LZMA-compressed files (<100MB/file)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for grp in ("pillar_vb", "pillar_ay", "pillar_vc", "spec01", "spec12"):
        for mdl in bundle[grp].values():
            quantize_svm_float16(mdl)

    artifacts = {
        "mockingbird_meta.joblib": bundle["meta"],
        "mockingbird_vb.joblib": bundle["pillar_vb"],
        "mockingbird_ay.joblib": bundle["pillar_ay"],
        "mockingbird_vc.joblib": bundle["pillar_vc"],
        "mockingbird_spec.joblib": {"spec01": bundle["spec01"], "spec12": bundle["spec12"]},
    }
    sizes_mb: Dict[str, float] = {}
    for fname, obj in artifacts.items():
        fp = models_dir / fname
        joblib.dump(obj, fp, compress=("lzma", 6))
        sizes_mb[fname] = fp.stat().st_size / (1024 * 1024)
    return sizes_mb


def dequantize_bundle(bundle: Dict) -> Dict:
    """Restore all packed float16 SVM support vectors to float64."""
    for grp in ("pillar_vb", "pillar_ay", "pillar_vc", "spec01", "spec12"):
        for mdl in bundle[grp].values():
            dequantize_svm_float64(mdl)
    return bundle


def load_models(models_dir) -> Dict:
    """Load modular Mockingbird LZMA artifacts and dequantize SVMs to float64."""
    meta = joblib.load(models_dir / "mockingbird_meta.joblib")
    p1 = joblib.load(models_dir / "mockingbird_vb.joblib")
    p2 = joblib.load(models_dir / "mockingbird_ay.joblib")
    p3 = joblib.load(models_dir / "mockingbird_vc.joblib")
    sp = joblib.load(models_dir / "mockingbird_spec.joblib")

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

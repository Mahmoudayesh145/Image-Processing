"""
Athena Classical Multi-Pillar Ensemble & Specialist Cascade
==========================================================
100% Classical ML (zero neural networks). Modular, N-class extensible functions:
  - Pillar 1 (View B Surgical): vb_svm_raw_nat, vb_svm_hl_bal, vb_hgb_rich
  - Pillar 2 (Upgraded 17-group Classical): ay_stress_rbf, ay_hl_lr, ay_tree
  - Pillar 3 (View C Inner-Norm Hellinger): hm_svm_rbf_bal, hm_extra_trees, hm_hgb
  - Pillar 4 (Athena/Peregrine Retinex/Chroma/Gabor/Polar-DT/ULBP/Ring-Aligned):
      pg_comb_hl_lr, pg_comb_cal_lsvc, pg_rcr_hl_lr, pg_super_rbf, pg_super_et, pg_super_hgb
  - Stage-2 Specialists: Spec42 (4 vs 2), Spec12 (1 vs 2), Spec01 (0 vs 1), + SpecExtra
"""

import gc
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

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
    "pg_comb_hl_lr",
    "pg_comb_cal_lsvc",
    "pg_rcr_hl_lr",
    "pg_super_rbf",
    "pg_super_et",
    "pg_super_hgb",
)

# Tuned flat-plateau balance: Pillar-1 (0.116), Pillar-2 (0.208), Pillar-3 (0.269), Pillar-4 (0.407)
DEFAULT_EXPERT_WEIGHTS = np.array([
    0.04042, 0.03032, 0.04548,
    0.06737, 0.07860, 0.06176,
    0.10106, 0.10106, 0.06737,
    0.05808, 0.06776, 0.07744, 0.10648, 0.05808, 0.03872,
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


def safe_cv_folds(y: np.ndarray, desired: int = 3) -> int:
    """Clamp calibration CV fold count so sparse extension classes never fail."""
    _, cnts = np.unique(y, return_counts=True)
    return max(2, min(int(desired), int(cnts.min()))) if len(cnts) > 0 else 2


def make_calibrated_svc(cfg: PipelineConfig, **svc_kwargs) -> CalibratedClassifierCV:
    """Create deterministic sigmoid-calibrated SVC wrapper."""
    cv = svc_kwargs.pop("cv", 3)
    svc = SVC(cache_size=450, **svc_kwargs)
    return CalibratedClassifierCV(svc, cv=cv, method="sigmoid", ensemble=False, n_jobs=1)


def fit_kernel_classifier(
    cfg: PipelineConfig,
    x: np.ndarray,
    y: np.ndarray,
    c_val: float,
    random_state: int,
    class_weight=None,
):
    """Fit RBF-SVC ('full') or fast Nystroem+LR matching gamma='scale' ('fast')."""
    cv_folds = safe_cv_folds(y)
    if getattr(cfg, "train_profile", "full") == "fast":
        n_comp = min(int(getattr(cfg, "nystroem_components", 650)), max(16, x.shape[0] - 1))
        var_x = float(np.var(x))
        gamma_val = float(1.0 / max(1e-8, x.shape[1] * var_x)) if var_x > 0.0 else None
        return Pipeline([
            ("nys", Nystroem(kernel="rbf", gamma=gamma_val, n_components=n_comp, random_state=random_state)),
            ("lr", LogisticRegression(C=max(1.0, float(c_val) * 0.5), class_weight=class_weight, max_iter=1000, random_state=random_state)),
        ]).fit(x, y)
    return make_calibrated_svc(
        cfg, kernel="rbf", C=c_val, gamma="scale", class_weight=class_weight, random_state=random_state, cv=cv_folds,
    ).fit(x, y)


def fit_lda_classifier(cfg: PipelineConfig, x: np.ndarray, y: np.ndarray, max_pca_dim: int = 220):
    """Fit exact shrinkage LDA ('full') or PCA-projected LDA ('fast') without covariance bloat."""
    if getattr(cfg, "train_profile", "full") == "fast" and x.shape[1] > max_pca_dim:
        n_comp = min(max_pca_dim, max(2, x.shape[0] - 1), x.shape[1])
        pipe = Pipeline([
            ("pca", PCA(n_components=n_comp, random_state=cfg.seed)),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]).fit(x, y)
        lda_step = pipe.named_steps["lda"]
        if hasattr(lda_step, "covariance_"):
            delattr(lda_step, "covariance_")
        return pipe
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y)
    if hasattr(lda, "covariance_"):
        delattr(lda, "covariance_")
    return lda


def fit_tree_classifier(
    cfg: PipelineConfig,
    x: np.ndarray,
    y: np.ndarray,
    random_state: int,
    max_iter: int = 260,
    learning_rate: float = 0.05,
    max_leaf_nodes: int = 31,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
):
    """Fit HGB ('full') or multi-core RandomForest ('fast' for <3m 2-hour extension runs)."""
    if getattr(cfg, "train_profile", "full") == "fast":
        return RandomForestClassifier(
            n_estimators=180,
            max_depth=max_depth if max_depth is not None else 18,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=6,
            random_state=random_state,
        ).fit(x, y)
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        class_weight="balanced",
        random_state=random_state,
    ).fit(x, y)


def slice_binary_pair(
    br: Dict[str, np.ndarray],
    y: np.ndarray,
    cls_a: int,
    cls_b: int,
    min_per_class: int = 2,
) -> Optional[Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    """Extract subset containing only cls_a and cls_b, returning None if either class is absent."""
    mask = (y == cls_a) | (y == cls_b)
    if int((y == cls_a).sum()) < min_per_class or int((y == cls_b).sum()) < min_per_class:
        return None
    return slice_branches(br, mask), y[mask], mask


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
    """Fit Pillar 1 (View B Surgical SVMs/Nystroem + Semantic/LDA/Prototype HistGB)."""
    vb_sc_raw = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_weights}
    x_raw = transform_weighted_branches(br_cs, vb_sc_raw, cfg.vb_weights)
    svm_raw = fit_kernel_classifier(cfg, x_raw, y_cs, cfg.vb_svm_c, cfg.seed, class_weight=None)
    del x_raw

    h_set = set(cfg.vb_hellinger_keys)
    vb_sc_hl = {k: StandardScaler().fit(hellinger_power_map(br_cs[k]) if k in h_set else br_cs[k]) for k in cfg.vb_weights}
    x_hl = transform_weighted_branches(br_cs, vb_sc_hl, cfg.vb_weights, cfg.vb_hellinger_keys)
    svm_hl = fit_kernel_classifier(cfg, x_hl, y_cs, cfg.vb_svm_c, cfg.seed + 1, class_weight="balanced")

    vb_sem_sc = {k: StandardScaler().fit(br_cs[k]) for k in cfg.vb_semantic_keys}
    vb_lda = fit_lda_classifier(cfg, x_hl, y_cs)
    vb_cents = np.vstack([x_hl[y_cs == c].mean(axis=0) for c in classes]).astype(np.float64)
    x_rich = np.hstack(
        [vb_sem_sc[k].transform(br_cs[k]) for k in cfg.vb_semantic_keys]
        + [vb_lda.predict_proba(x_hl), compute_prototype_cosine(x_hl, vb_cents)]
    ).astype(np.float32)
    del x_hl
    hgb_rich = fit_tree_classifier(
        cfg, x_rich, y_cs, random_state=cfg.seed,
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31, l2_regularization=1.0,
    )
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
    ay_stress_rbf = fit_kernel_classifier(cfg, x_ay, y_cs, cfg.ay_svm_c, cfg.seed + 4, class_weight="balanced")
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
    ay_tree_hgb = fit_tree_classifier(
        cfg, x_tree, y_cs, random_state=cfg.seed,
        max_iter=280, learning_rate=0.06, max_depth=6, l2_regularization=1.0,
    )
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
    vc_lda = fit_lda_classifier(cfg, vc_sc, y_cs)
    del vc_sc

    x_vc_full, _ = transform_hema_subspaces(br_cs, cfg, vc_scaler, vc_pca_full, vc_pca_inner, vc_lda, vc_centroids, inner_tail_dim)
    hm_svm = fit_kernel_classifier(cfg, x_vc_full, y_cs, cfg.vc_svm_c, cfg.seed + 5, class_weight="balanced")
    hm_et = ExtraTreesClassifier(
        n_estimators=cfg.et_estimators, max_depth=cfg.et_max_depth, min_samples_leaf=2,
        max_features="sqrt", class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed,
    ).fit(x_vc_full, y_cs)
    hm_hgb = fit_tree_classifier(
        cfg, x_vc_full, y_cs, random_state=cfg.seed + 7,
        max_iter=cfg.hgb_max_iter, learning_rate=cfg.hgb_lr, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.5,
    )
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
    """Fit Stage-2 Binary 'Class 1 vs Class 2' Multi-View & Inner-Chromaticity Specialist."""
    sliced = slice_binary_pair(br_cs, y_cs, 1, 2)
    if sliced is None:
        return {}, {}
    br12, y12, m12 = sliced

    f12_in = hellinger_power_map(np.hstack([br12["B_F12"], br12["B_Mce"]]))
    sc_12_vb = StandardScaler().fit(f12_in)
    x12_vb = l2_normalize_rows(sc_12_vb.transform(f12_in))
    sp12_vb_rbf = fit_kernel_classifier(cfg, x12_vb, y12, cfg.sp12_vb_c, cfg.seed + 15, class_weight="balanced")
    sp12_vc_rbf = fit_kernel_classifier(cfg, x_vc_full[m12], y12, cfg.sp12_vc_c, cfg.seed + 16, class_weight="balanced")

    # Inner12 Lab a* PCA(48) + semantic chromaticity (HistGB + ExtraTrees + Hellinger-LR)
    sc_12_hog = StandardScaler().fit(br12["B_in12_hog"])
    pca_12_hog = PCA(n_components=min(48, len(y12) - 1), random_state=cfg.seed).fit(sc_12_hog.transform(br12["B_in12_hog"]))
    sp12_tree_keys = ("B_in12_prof", "B_Mce", "B_Mdt", "B_G39", "B_rad60", "B_D", "C_col", "C_sem")
    x12_tree = np.hstack([hstack_branches(br12, sp12_tree_keys), pca_12_hog.transform(sc_12_hog.transform(br12["B_in12_hog"]))]).astype(np.float32)

    sp12_hgb = fit_tree_classifier(
        cfg, x12_tree, y12, random_state=cfg.seed + 17,
        max_iter=260, learning_rate=0.06, max_depth=5, l2_regularization=1.2,
    )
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
    """Fit Stage-2 Binary 'Class 0 vs Class 1' Multi-View Equalized Specialist."""
    if br_01 is None or y_01 is None or int((y_01 == 0).sum()) < 2 or int((y_01 == 1).sum()) < 2:
        return {}, {}
    f2b_in = hellinger_power_map(np.hstack([br_01["B_F2"], br_01["B_Mdt"]]))
    sc_01_vb = StandardScaler().fit(f2b_in)
    x01_vb = l2_normalize_rows(sc_01_vb.transform(f2b_in))
    sp01_vb_rbf = fit_kernel_classifier(cfg, x01_vb, y_01, cfg.sp01_vb_c, cfg.seed + 10, class_weight="balanced")
    del f2b_in, x01_vb

    sc_01_ay = StandardScaler().fit(hstack_branches(br_01, cfg.ay01_keys))
    x01_ay = transform_group_scaled(br_01, sc_01_ay, cfg.ay01_keys, boosts=cfg.ay01_boosts, soft_clip=0.0)
    sp01_ay_rbf = fit_kernel_classifier(cfg, x01_ay, y_01, cfg.sp01_ay_c, cfg.seed + 11, class_weight="balanced")
    sp01_ay_lr = LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=cfg.seed + 11).fit(x01_ay, y_01)
    del x01_ay

    _, x01_vc = transform_hema_subspaces(
        br_01, cfg, meta_vc["vc_scaler"], meta_vc["vc_pca_full"], meta_vc["vc_pca_inner"],
        meta_vc["vc_lda"], meta_vc["vc_centroids"], meta_vc["vc_inner_tail_dim"],
    )
    sp01_vc_rbf = fit_kernel_classifier(cfg, x01_vc, y_01, cfg.sp01_vc_c, cfg.seed + 12, class_weight="balanced")

    sp01_hog_keys = ("A_dig32", "A_digL16", "B_hp32", "B_hpL16", "B_adap_hog")
    sp01_geom_keys = ("A_dig_geom", "B_hp_geom", "B_adap_geom", "B_Mdt", "B_G39", "C_digit")
    sc_01_thog = StandardScaler().fit(hstack_branches(br_01, sp01_hog_keys))
    pca_01_thog = PCA(n_components=min(80, len(y_01) - 1), random_state=cfg.seed).fit(sc_01_thog.transform(hstack_branches(br_01, sp01_hog_keys)))
    x01_tree = np.hstack([
        hstack_branches(br_01, sp01_geom_keys),
        x01_vc[:, -16:],
        pca_01_thog.transform(sc_01_thog.transform(hstack_branches(br_01, sp01_hog_keys))),
    ]).astype(np.float32)
    sp01_tree = fit_tree_classifier(
        cfg, x01_tree, y_01, random_state=cfg.seed + 13,
        max_iter=280, learning_rate=0.06, max_depth=6, l2_regularization=1.2,
    )
    del x01_vc, x01_tree
    gc.collect()

    meta_01 = {"sc_01_vb": sc_01_vb, "sc_01_ay": sc_01_ay, "sc_01_thog": sc_01_thog, "pca_01_thog": pca_01_thog}
    mdls_01 = {"sp01_vb_rbf": sp01_vb_rbf, "sp01_ay_rbf": sp01_ay_rbf, "sp01_ay_lr": sp01_ay_lr, "sp01_vc_rbf": sp01_vc_rbf, "sp01_tree": sp01_tree}
    return meta_01, mdls_01


def transform_p4_subspaces(
    br: Dict[str, np.ndarray],
    cfg: PipelineConfig,
    pg_sc_comb,
    pg_sc_rcr,
    pg_sc_rcr_lda,
    pg_sc_hog,
    pg_pca_hog,
    pg_sc_sem,
    pg_lda_sem,
    pg_lda_rcr,
    pg_cents_sem: np.ndarray,
    pg_cents_rcr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform batches into Athena P4 Combined-HL, Anti-Glare-RCR-HL, and SuperCompact matrices."""
    extra_keys = tuple(getattr(cfg, "custom_feature_keys", ()))
    comb_keys = cfg.ay_prim_keys + cfg.p4_new_keys + extra_keys
    comb_boosts = [1.0] * len(cfg.ay_prim_keys) + [cfg.p4_comb_new_boost] * (len(cfg.p4_new_keys) + len(extra_keys))
    x_comb_gs = transform_group_scaled(br, pg_sc_comb, comb_keys, boosts=comb_boosts, soft_clip=cfg.ay_soft_clip)
    x_comb_hl = l2_normalize_rows(hellinger_power_map(x_comb_gs)).astype(np.float32)

    x_rcr_gs = transform_group_scaled(br, pg_sc_rcr, cfg.p4_rcr_keys, soft_clip=cfg.ay_soft_clip)
    x_rcr_hl = l2_normalize_rows(hellinger_power_map(x_rcr_gs)).astype(np.float32)

    sem_keys = cfg.p4_sem_keys + extra_keys
    s_hl = l2_normalize_rows(hellinger_power_map(pg_sc_sem.transform(hstack_branches(br, sem_keys))))
    hog_pca = pg_pca_hog.transform(pg_sc_hog.transform(hstack_branches(br, cfg.p4_hog_keys)))
    x_lda_sem_in = np.hstack([s_hl, l2_normalize_rows(hog_pca)]).astype(np.float32)
    x_rcr_lda_in = l2_normalize_rows(hellinger_power_map(pg_sc_rcr_lda.transform(hstack_branches(br, ("F2_chroma", "F7_ring"))))).astype(np.float32)
    x_compact = np.hstack([
        hstack_branches(br, sem_keys),
        hog_pca,
        pg_lda_sem.predict_proba(x_lda_sem_in),
        pg_lda_rcr.predict_proba(x_rcr_lda_in),
        s_hl @ pg_cents_sem.T,
        x_rcr_lda_in @ pg_cents_rcr.T,
    ]).astype(np.float32)
    return x_comb_hl, x_rcr_hl, x_compact


def fit_pillar_pg(
    br_all: Dict[str, np.ndarray],
    y_all: np.ndarray,
    br_tgt: Optional[Dict[str, np.ndarray]],
    y_tgt: Optional[np.ndarray],
    classes: np.ndarray,
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Pillar 4 (Retinex/Anti-Glare Chroma/Gabor/Polar-DT/ULBP/Ring-Aligned + custom hooks)."""
    extra_keys = tuple(getattr(cfg, "custom_feature_keys", ()))
    comb_keys = cfg.ay_prim_keys + cfg.p4_new_keys + extra_keys
    comb_boosts = [1.0] * len(cfg.ay_prim_keys) + [cfg.p4_comb_new_boost] * (len(cfg.p4_new_keys) + len(extra_keys))
    sem_keys = cfg.p4_sem_keys + extra_keys
    cv_all = safe_cv_folds(y_all)

    pg_sc_comb = StandardScaler().fit(hstack_branches(br_all, comb_keys))
    x_comb_gs = transform_group_scaled(br_all, pg_sc_comb, comb_keys, boosts=comb_boosts, soft_clip=cfg.ay_soft_clip)
    x_comb_hl = l2_normalize_rows(hellinger_power_map(x_comb_gs)).astype(np.float32)
    del x_comb_gs

    pg_comb_hl_lr = LogisticRegression(C=cfg.p4_lr_c, class_weight="balanced", max_iter=1200, random_state=cfg.seed + 21).fit(x_comb_hl, y_all)
    pg_comb_cal_lsvc = CalibratedClassifierCV(
        LinearSVC(C=cfg.p4_lsvc_c, class_weight="balanced", max_iter=4000, random_state=cfg.seed + 22), cv=cv_all, n_jobs=1,
    ).fit(x_comb_hl, y_all)
    del x_comb_hl

    # Anti-Glare Retinex + Chroma + Ring-Aligned trained on Clean+Mild+Stress + Targeted Bokeh/Dark/Haze
    br_rcr_fit, y_rcr_fit = merge_pools(br_all, y_all, br_tgt, y_tgt)
    pg_sc_rcr = StandardScaler().fit(hstack_branches(br_rcr_fit, cfg.p4_rcr_keys))
    x_rcr_fit = l2_normalize_rows(hellinger_power_map(
        transform_group_scaled(br_rcr_fit, pg_sc_rcr, cfg.p4_rcr_keys, soft_clip=cfg.ay_soft_clip)
    )).astype(np.float32)
    pg_rcr_hl_lr = LogisticRegression(C=cfg.p4_lr_c, class_weight="balanced", max_iter=1200, random_state=cfg.seed + 23).fit(x_rcr_fit, y_rcr_fit)
    del br_rcr_fit, y_rcr_fit, x_rcr_fit

    pg_sc_hog = StandardScaler().fit(hstack_branches(br_all, cfg.p4_hog_keys))
    pg_pca_hog = PCA(n_components=min(cfg.p4_pca_dim, len(y_all) - 1), random_state=cfg.seed).fit(
        pg_sc_hog.transform(hstack_branches(br_all, cfg.p4_hog_keys))
    )
    pg_pca_hog.components_ = pg_pca_hog.components_.astype(np.float32)
    pg_pca_hog.mean_ = pg_pca_hog.mean_.astype(np.float32)

    pg_sc_sem = StandardScaler().fit(hstack_branches(br_all, sem_keys))
    s_hl = l2_normalize_rows(hellinger_power_map(pg_sc_sem.transform(hstack_branches(br_all, sem_keys))))
    hog_pca_l2 = l2_normalize_rows(pg_pca_hog.transform(pg_sc_hog.transform(hstack_branches(br_all, cfg.p4_hog_keys))))

    pg_sc_rcr_lda = StandardScaler().fit(hstack_branches(br_all, ("F2_chroma", "F7_ring")))
    x_rcr_lda = l2_normalize_rows(hellinger_power_map(pg_sc_rcr_lda.transform(hstack_branches(br_all, ("F2_chroma", "F7_ring"))))).astype(np.float32)

    pg_lda_sem = fit_lda_classifier(cfg, np.hstack([s_hl, hog_pca_l2]).astype(np.float32), y_all)
    pg_lda_rcr = fit_lda_classifier(cfg, x_rcr_lda, y_all)

    pg_cents_sem = l2_normalize_rows(np.vstack([s_hl[y_all == c].mean(axis=0) for c in classes])).astype(np.float32)
    pg_cents_rcr = l2_normalize_rows(np.vstack([x_rcr_lda[y_all == c].mean(axis=0) for c in classes])).astype(np.float32)
    del s_hl, hog_pca_l2, x_rcr_lda

    _, _, x_compact = transform_p4_subspaces(
        br_all, cfg, pg_sc_comb, pg_sc_rcr, pg_sc_rcr_lda, pg_sc_hog, pg_pca_hog, pg_sc_sem,
        pg_lda_sem, pg_lda_rcr, pg_cents_sem, pg_cents_rcr,
    )
    pg_super_et = ExtraTreesClassifier(
        n_estimators=260, max_depth=18, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced_subsample", n_jobs=6, random_state=cfg.seed + 24,
    ).fit(x_compact, y_all)
    pg_super_hgb = fit_tree_classifier(
        cfg, x_compact, y_all, random_state=cfg.seed + 25,
        max_iter=360, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=15, l2_regularization=1.2,
    )

    pg_sc_comp = StandardScaler().fit(x_compact)
    x_comp_hl = l2_normalize_rows(hellinger_power_map(pg_sc_comp.transform(x_compact))).astype(np.float32)
    del x_compact
    pg_super_rbf = fit_kernel_classifier(cfg, x_comp_hl, y_all, cfg.p4_svm_c, cfg.seed + 26, class_weight="balanced")
    del x_comp_hl
    gc.collect()

    meta_pg = {
        "pg_sc_comb": pg_sc_comb, "pg_sc_rcr": pg_sc_rcr, "pg_sc_rcr_lda": pg_sc_rcr_lda,
        "pg_sc_hog": pg_sc_hog, "pg_pca_hog": pg_pca_hog, "pg_sc_sem": pg_sc_sem,
        "pg_lda_sem": pg_lda_sem, "pg_lda_rcr": pg_lda_rcr,
        "pg_cents_sem": pg_cents_sem, "pg_cents_rcr": pg_cents_rcr, "pg_sc_comp": pg_sc_comp,
    }
    mdls_pg = {
        "pg_comb_hl_lr": pg_comb_hl_lr,
        "pg_comb_cal_lsvc": pg_comb_cal_lsvc,
        "pg_rcr_hl_lr": pg_rcr_hl_lr,
        "pg_super_rbf": pg_super_rbf,
        "pg_super_et": pg_super_et,
        "pg_super_hgb": pg_super_hgb,
    }
    return meta_pg, mdls_pg


def fit_spec42(
    br_all: Dict[str, np.ndarray],
    y_all: np.ndarray,
    br_tgt: Optional[Dict[str, np.ndarray]],
    y_tgt: Optional[np.ndarray],
    cfg: PipelineConfig,
) -> Tuple[Dict, Dict]:
    """Fit Stage-2 Binary 'Class 4 vs Class 2' Bokeh/Anti-Glare Specialist."""
    br_fit, y_fit = merge_pools(br_all, y_all, br_tgt, y_tgt)
    sliced = slice_binary_pair(br_fit, y_fit, 2, 4)
    del br_fit, y_fit
    if sliced is None:
        return {}, {}
    br42, y_sub, _ = sliced
    y42 = (y_sub == 4).astype(int)

    sp42_keys = (
        "B_C", "B_D", "B_E", "B_G39", "B_Mce", "B_Mdt", "B_rad60",
        "B_in12_prof", "C_col", "C_sem", "F1_ret_z", "F2_chroma", "F3_gabor", "F7_ring",
    )
    sp42_boosts = (1.1, 1.1, 1.0, 1.5, 1.2, 1.1, 1.2, 1.2, 1.3, 1.2, 1.1, 1.7, 1.0, 1.2)
    sc_42_gs = StandardScaler().fit(hstack_branches(br42, sp42_keys))
    x42_gs = transform_group_scaled(br42, sc_42_gs, sp42_keys, boosts=sp42_boosts, soft_clip=cfg.ay_soft_clip)
    x42_hl = l2_normalize_rows(hellinger_power_map(x42_gs)).astype(np.float32)

    sp42_svm = fit_kernel_classifier(cfg, x42_gs, y42, cfg.sp42_svm_c, cfg.seed + 30, class_weight="balanced")
    sp42_lr = LogisticRegression(C=cfg.sp42_lr_c, class_weight="balanced", max_iter=1200, random_state=cfg.seed + 31).fit(x42_hl, y42)

    t42_keys = ("B_C", "B_D", "B_E", "B_G39", "B_Mce", "B_Mdt", "B_rad60", "B_in12_prof", "C_col", "C_sem", "F2_chroma", "F3_gabor")
    sp42_hgb = fit_tree_classifier(
        cfg, hstack_branches(br42, t42_keys), y42, random_state=cfg.seed + 32,
        max_iter=260, learning_rate=0.05, max_depth=5, l2_regularization=1.2,
    )
    del x42_gs, x42_hl
    gc.collect()
    return {"sc_42_gs": sc_42_gs, "sp42_keys": sp42_keys, "sp42_boosts": sp42_boosts, "t42_keys": t42_keys}, {
        "sp42_svm": sp42_svm, "sp42_lr": sp42_lr, "sp42_hgb": sp42_hgb,
    }


def fit_extra_pair_specialists(
    br_all: Dict[str, np.ndarray],
    y_all: np.ndarray,
    br_tgt: Optional[Dict[str, np.ndarray]],
    y_tgt: Optional[np.ndarray],
    cfg: PipelineConfig,
) -> Dict[str, Dict]:
    """Fit configurable pairwise specialists registered in cfg.extra_pair_specialists."""
    pairs = tuple(getattr(cfg, "extra_pair_specialists", ()))
    if not pairs:
        return {}
    br_fit, y_fit = merge_pools(br_all, y_all, br_tgt, y_tgt)
    extra_keys = tuple(getattr(cfg, "custom_feature_keys", ()))
    sp_keys = (
        "B_C", "B_D", "B_E", "B_F", "B_G39", "B_rad60", "B_Mce", "B_Mdt",
        "C_col", "C_sem", "F1_ret_z", "F2_chroma", "F7_ring",
    ) + extra_keys
    specs: Dict[str, Dict] = {}
    for p_idx, (neg_cls, pos_cls, _, _) in enumerate(pairs):
        sliced = slice_binary_pair(br_fit, y_fit, int(neg_cls), int(pos_cls))
        if sliced is None:
            continue
        br_p, y_sub, _ = sliced
        y_bin = (y_sub == int(pos_cls)).astype(int)
        x_raw = hstack_branches(br_p, sp_keys)
        sc = StandardScaler().fit(x_raw)
        x_sc = sc.transform(x_raw).astype(np.float32)
        x_hl = l2_normalize_rows(hellinger_power_map(x_sc)).astype(np.float32)
        seed_p = cfg.seed + 50 + p_idx * 4
        lr = LogisticRegression(C=2.0, class_weight="balanced", max_iter=1200, random_state=seed_p).fit(x_hl, y_bin)
        kern = fit_kernel_classifier(cfg, x_hl, y_bin, 4.0, seed_p + 1, class_weight="balanced")
        hgb = fit_tree_classifier(
            cfg, x_raw, y_bin, random_state=seed_p + 2,
            max_iter=200, learning_rate=0.06, max_depth=5, l2_regularization=1.0,
        )
        specs[f"sp_{int(neg_cls)}_{int(pos_cls)}"] = {
            "neg_cls": int(neg_cls),
            "pos_cls": int(pos_cls),
            "scaler": sc,
            "sp_keys": sp_keys,
            "models": {"lr": lr, "kern": kern, "hgb": hgb},
        }
    del br_fit, y_fit
    gc.collect()
    return specs


def fit_athena_bundle(
    br_clean: Dict[str, np.ndarray],
    y_clean: np.ndarray,
    br_mild: Optional[Dict[str, np.ndarray]],
    y_mild: Optional[np.ndarray],
    br_stress: Optional[Dict[str, np.ndarray]],
    y_stress: Optional[np.ndarray],
    cfg: PipelineConfig,
    q_thresh: Dict[str, float],
    br_tgt: Optional[Dict[str, np.ndarray]] = None,
    y_tgt: Optional[np.ndarray] = None,
    stacker=None,
) -> Dict:
    """Train all 15 classical primary experts across 4 pillars and Stage-2 specialists."""
    classes = np.array(sorted(np.unique(y_clean)), dtype=int)
    br_cs, y_cs = merge_pools(br_clean, y_clean, br_stress, y_stress)

    meta_vb, mdls_vb = fit_pillar_vb(br_cs, y_cs, classes, cfg)
    meta_ay, mdls_ay = fit_pillar_ay(br_cs, y_cs, classes, cfg)
    meta_vc, mdls_vc, x_vc_full = fit_pillar_vc(br_cs, y_cs, classes, cfg)
    meta_12, mdls_12 = fit_spec12(br_cs, y_cs, x_vc_full, cfg)
    del x_vc_full, br_cs, y_cs
    gc.collect()

    br_all, y_all = merge_pools(br_clean, y_clean, br_mild, y_mild, br_stress, y_stress)
    meta_pg, mdls_pg = fit_pillar_pg(br_all, y_all, br_tgt, y_tgt, classes, cfg)
    meta_42, mdls_42 = fit_spec42(br_all, y_all, br_tgt, y_tgt, cfg)
    spec_extra = fit_extra_pair_specialists(br_all, y_all, br_tgt, y_tgt, cfg)
    del br_all, y_all
    gc.collect()

    meta_01: Dict = {}
    mdls_01: Dict = {}
    if 0 in classes and 1 in classes:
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
        "expert_weights": DEFAULT_EXPERT_WEIGHTS.copy(),
    }
    for m_sub in (meta_vb, meta_ay, meta_vc, meta_pg, meta_01, meta_12, meta_42):
        meta.update(m_sub)

    return {
        "meta": meta,
        "pillar_vb": mdls_vb,
        "pillar_ay": mdls_ay,
        "pillar_vc": mdls_vc,
        "pillar_pg": mdls_pg,
        "spec01": mdls_01,
        "spec12": mdls_12,
        "spec42": mdls_42,
        "spec_extra": spec_extra,
        "stacker": stacker,
    }


fit_peregrine_bundle = fit_athena_bundle


def predict_components(branches: Dict[str, np.ndarray], bundle: Dict) -> Dict[str, np.ndarray]:
    """Compute calibrated probabilities for all 9 experts, Spec01, Spec12, and quality cues."""
    br = {k: (v.reshape(1, -1) if v.ndim == 1 else v) for k, v in branches.items()}
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    active = set(getattr(cfg, "active_pillars", ("vb", "ay", "vc", "pg")))
    out: Dict[str, np.ndarray] = {}

    # Pillar 1
    if "vb" in active:
        x_vb_raw = transform_weighted_branches(br, meta["vb_sc_raw"], cfg.vb_weights)
        x_vb_hl = transform_weighted_branches(br, meta["vb_sc_hl"], cfg.vb_weights, cfg.vb_hellinger_keys)
        x_vb_rich = np.hstack(
            [meta["vb_sem_sc"][k].transform(br[k]) for k in cfg.vb_semantic_keys]
            + [meta["vb_lda"].predict_proba(x_vb_hl), compute_prototype_cosine(x_vb_hl, meta["vb_cents"])]
        ).astype(np.float32)
        p1 = bundle["pillar_vb"]
        out["vb_svm_raw_nat"] = p1["vb_svm_raw_nat"].predict_proba(x_vb_raw)
        out["vb_svm_hl_bal"] = p1["vb_svm_hl_bal"].predict_proba(x_vb_hl)
        out["vb_hgb_rich"] = p1["vb_hgb_rich"].predict_proba(x_vb_rich)

    # Pillar 2
    if "ay" in active:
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

    # Pillar 3 (+ Stage-2 Spec01 & Spec12 which depend on View-C subspaces)
    if "vc" in active:
        x_vc_full, x_vc_in = transform_hema_subspaces(
            br, cfg, meta["vc_scaler"], meta["vc_pca_full"], meta["vc_pca_inner"],
            meta["vc_lda"], meta["vc_centroids"], meta["vc_inner_tail_dim"],
        )
        p3 = bundle["pillar_vc"]
        out["hm_svm_rbf_bal"] = p3["hm_svm_rbf_bal"].predict_proba(x_vc_full)
        out["hm_extra_trees"] = p3["hm_extra_trees"].predict_proba(x_vc_full)
        out["hm_hgb"] = p3["hm_hgb"].predict_proba(x_vc_full)

        s01 = bundle.get("spec01") or {}
        if s01 and "sp01_vb_rbf" in s01:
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

        s12 = bundle.get("spec12") or {}
        if s12 and "sp12_vb_rbf" in s12:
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

    # Pillar 4 (Athena Retinex/Chroma/Gabor/Polar-DT/ULBP/Ring-Aligned)
    if "pg" in active:
        x_comb_hl, x_rcr_hl, x_comp = transform_p4_subspaces(
            br, cfg, meta["pg_sc_comb"], meta["pg_sc_rcr"], meta["pg_sc_rcr_lda"],
            meta["pg_sc_hog"], meta["pg_pca_hog"], meta["pg_sc_sem"], meta["pg_lda_sem"],
            meta["pg_lda_rcr"], meta["pg_cents_sem"], meta["pg_cents_rcr"],
        )
        p4 = bundle["pillar_pg"]
        x_comp_hl = l2_normalize_rows(hellinger_power_map(meta["pg_sc_comp"].transform(x_comp))).astype(np.float32)
        out["pg_comb_hl_lr"] = p4["pg_comb_hl_lr"].predict_proba(x_comb_hl)
        out["pg_comb_cal_lsvc"] = p4["pg_comb_cal_lsvc"].predict_proba(x_comb_hl)
        out["pg_rcr_hl_lr"] = p4["pg_rcr_hl_lr"].predict_proba(x_rcr_hl)
        out["pg_super_rbf"] = p4["pg_super_rbf"].predict_proba(x_comp_hl)
        out["pg_super_et"] = p4["pg_super_et"].predict_proba(x_comp)
        out["pg_super_hgb"] = p4["pg_super_hgb"].predict_proba(x_comp)

    # Stage-2 Spec42 (4 vs 2)
    s42 = bundle.get("spec42") or {}
    if s42 and "sp42_svm" in s42:
        x42_gs = transform_group_scaled(
            br, meta["sc_42_gs"], meta["sp42_keys"], boosts=meta["sp42_boosts"], soft_clip=cfg.ay_soft_clip,
        )
        x42_hl = l2_normalize_rows(hellinger_power_map(x42_gs)).astype(np.float32)
        x42_hgb = hstack_branches(br, meta["t42_keys"])
        out["ps4"] = (
            0.35 * s42["sp42_svm"].predict_proba(x42_gs)[:, 1]
            + 0.35 * s42["sp42_lr"].predict_proba(x42_hl)[:, 1]
            + 0.30 * s42["sp42_hgb"].predict_proba(x42_hgb)[:, 1]
        )

    # Configurable Stage-2 extension pair specialists
    for sp in (bundle.get("spec_extra") or {}).values():
        x_raw = hstack_branches(br, sp["sp_keys"])
        x_hl = l2_normalize_rows(hellinger_power_map(sp["scaler"].transform(x_raw))).astype(np.float32)
        mdls = sp["models"]
        out[f"ps_{sp['neg_cls']}_{sp['pos_cls']}"] = (
            0.35 * mdls["lr"].predict_proba(x_hl)[:, 1]
            + 0.35 * mdls["kern"].predict_proba(x_hl)[:, 1]
            + 0.30 * mdls["hgb"].predict_proba(x_raw)[:, 1]
        )

    out["q_meta"] = np.clip(meta["q_meta_sc"].transform(br["B_E"]), -4.0, 4.0)
    return out


def compute_weighted_primary_probs(comp: Dict[str, np.ndarray], expert_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Combine all active primary experts via normalized convex weights."""
    w_arr = DEFAULT_EXPERT_WEIGHTS if expert_weights is None else expert_weights
    first_key = next(n for n in BASE_EXPERT_NAMES if n in comp)
    probs = np.zeros_like(comp[first_key], dtype=np.float64)
    for w, name in zip(w_arr, BASE_EXPERT_NAMES):
        if name in comp:
            probs += float(w) * comp[name]
    probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)
    return probs


def build_meta_feature_matrix(comp: Dict[str, np.ndarray], include_quality: bool = True) -> np.ndarray:
    """Build Stage-1 meta-stacker feature matrix (excludes binary specialists to avoid leakage)."""
    parts = [comp[name] for name in BASE_EXPERT_NAMES]
    if include_quality and "q_meta" in comp:
        parts.append(comp["q_meta"])
    return np.hstack(parts).astype(np.float32)


def _apply_pairwise_specialist(
    probs: np.ndarray,
    preds: np.ndarray,
    cls_to_idx: Dict[int, int],
    neg_cls: int,
    pos_cls: int,
    ps_pos: np.ndarray,
    gate_margin: float,
    beta: float,
) -> None:
    """Refine top-2 decision between neg_cls and pos_cls using specialist probability P(pos_cls)."""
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


def _resolve_tta_triggers(cfg: PipelineConfig) -> Tuple[Tuple[int, int, float], ...]:
    """Resolve pairwise TTA margin triggers while respecting scalar threshold overrides."""
    default_pairs = ((0, 1, 0.40), (1, 2, 0.28), (2, 4, 0.40))
    pairs = tuple(getattr(cfg, "tta_trigger_pairs", default_pairs))
    if pairs == default_pairs:
        return ((0, 1, cfg.tta_margin_01), (1, 2, cfg.tta_margin_12), (2, 4, cfg.sp42_gate_margin))
    return pairs


def route_athena_cascade(
    comp: Dict[str, np.ndarray],
    classes: np.ndarray,
    cfg: PipelineConfig,
    stacker=None,
    include_quality_in_stacker: bool = True,
    expert_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Execute Stage-1 convex fusion, optional prior scaling, and Stage-2 pairwise calibration."""
    p_weighted = compute_weighted_primary_probs(comp, expert_weights=expert_weights)
    if stacker is not None and cfg.hybrid_stack_weight > 0.0:
        x_meta = build_meta_feature_matrix(comp, include_quality=include_quality_in_stacker)
        probs = (cfg.hybrid_stack_weight * stacker.predict_proba(x_meta) + (1.0 - cfg.hybrid_stack_weight) * p_weighted).copy()
    else:
        probs = p_weighted.copy()

    priors = tuple(getattr(cfg, "class_prior_multipliers", ()))
    if len(priors) == len(classes):
        probs = probs * np.asarray(priors, dtype=np.float64)[None, :]
        probs /= np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-8)

    preds = classes[np.argmax(probs, axis=1)].copy()
    cls_to_idx = {int(c): i for i, c in enumerate(classes)}

    if "ps4" in comp:
        _apply_pairwise_specialist(probs, preds, cls_to_idx, 2, 4, comp["ps4"], cfg.sp42_gate_margin, cfg.sp42_beta)
    if "ps1" in comp:
        _apply_pairwise_specialist(probs, preds, cls_to_idx, 2, 1, comp["ps1"], cfg.sp12_gate_margin, cfg.sp12_beta)

    if 0 in cls_to_idx and 1 in cls_to_idx and "ps0" in comp:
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

    for neg_cls, pos_cls, gate_margin, beta in tuple(getattr(cfg, "extra_pair_specialists", ())):
        ps_key = f"ps_{int(neg_cls)}_{int(pos_cls)}"
        if ps_key in comp:
            _apply_pairwise_specialist(probs, preds, cls_to_idx, int(neg_cls), int(pos_cls), comp[ps_key], gate_margin, beta)

    return preds, probs


route_peregrine_cascade = route_athena_cascade


def predict_proba_batch(
    imgs_bgr: List[np.ndarray],
    bundle: Dict,
    batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic batch prediction returning (labels, calibrated probabilities)."""
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    classes: np.ndarray = meta["classes"]
    n_imgs, n_cls = len(imgs_bgr), len(classes)
    if n_imgs == 0:
        return np.empty(0, dtype=int), np.empty((0, n_cls), dtype=np.float64)

    spread_thresh: float = meta["quality_thresholds"]["spread_40th"]
    stacker = bundle.get("stacker")
    ew = meta.get("expert_weights")
    c_map = {int(c): i for i, c in enumerate(classes)}
    trig_pairs = _resolve_tta_triggers(cfg)

    preds_out = np.full(n_imgs, int(cfg.fallback_class), dtype=int)
    probs_out = np.zeros((n_imgs, n_cls), dtype=np.float64)
    w0, wv = cfg.tta_weights[0], cfg.tta_weights[1:]

    for start in range(0, n_imgs, batch_size):
        chunk = imgs_bgr[start:start + batch_size]
        br_items = [extract_all_features(im, spread_thresh, cfg) for im in chunk]
        keys = list(br_items[0].keys())
        br_chunk = {k: np.array([it[k] for it in br_items], dtype=np.float32) for k in keys}
        c0 = predict_components(br_chunk, bundle)
        pr0, p0_arr = route_athena_cascade(c0, classes, cfg, stacker=stacker, expert_weights=ew)

        tta_on = bool(getattr(cfg, "tta_enabled", True))
        uncertain_idx: List[int] = []
        for idx_loc in range(len(chunk)):
            p0 = p0_arr[idx_loc]
            max_p = float(np.max(p0))
            top_c = int(pr0[idx_loc])
            need_tta = False
            if tta_on:
                need_tta = max_p < cfg.tta_conf_thresh
                if not need_tta:
                    for cls_a, cls_b, margin_thr in trig_pairs:
                        if cls_a in c_map and cls_b in c_map and top_c in (cls_a, cls_b):
                            if abs(float(p0[c_map[cls_a]]) - float(p0[c_map[cls_b]])) < margin_thr:
                                need_tta = True
                                break
            if need_tta:
                uncertain_idx.append(idx_loc)
            else:
                preds_out[start + idx_loc] = top_c
                probs_out[start + idx_loc] = p0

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
            pr_tta, p_tta = route_athena_cascade(blended_unc, classes, cfg, stacker=stacker, expert_weights=ew)
            for out_pos, idx_loc in enumerate(uncertain_idx):
                preds_out[start + idx_loc] = int(pr_tta[out_pos])
                probs_out[start + idx_loc] = p_tta[out_pos]

    unk_thr = float(getattr(cfg, "unknown_conf_thresh", 0.0))
    if unk_thr > 0.0:
        unk_lbl = int(getattr(cfg, "unknown_label", -1))
        preds_out[np.max(probs_out, axis=1) < unk_thr] = unk_lbl

    return preds_out, probs_out


def predict_batch(imgs_bgr: List[np.ndarray], bundle: Dict, batch_size: int = 256) -> List[int]:
    """Deterministic batch prediction returning integer labels."""
    preds, _ = predict_proba_batch(imgs_bgr, bundle, batch_size=batch_size)
    return preds.tolist()


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Predict a single BGR image identically to predict_batch([img_bgr])."""
    return predict_batch([img_bgr], bundle, batch_size=1)[0]


def _walk_bundle_models(bundle: Dict):
    """Yield every estimator stored across pillars and binary specialists."""
    for grp in ("pillar_vb", "pillar_ay", "pillar_vc", "pillar_pg", "spec01", "spec12", "spec42"):
        for mdl in (bundle.get(grp) or {}).values():
            yield mdl
    for sp in (bundle.get("spec_extra") or {}).values():
        for mdl in (sp.get("models") or {}).values():
            yield mdl


def save_lzma_bundle(bundle: Dict, models_dir: Path) -> Dict[str, float]:
    """Pack SVM support vectors to float16 and save modular LZMA-compressed files (<99MB/file)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    for mdl in _walk_bundle_models(bundle):
        quantize_svm_float16(mdl)

    prefix = str(getattr(bundle["meta"]["cfg"], "model_prefix", "athena"))
    artifacts = {
        f"{prefix}_meta.joblib": bundle["meta"],
        f"{prefix}_vb.joblib": bundle["pillar_vb"],
        f"{prefix}_ay.joblib": bundle["pillar_ay"],
        f"{prefix}_vc.joblib": bundle["pillar_vc"],
        f"{prefix}_pg.joblib": bundle["pillar_pg"],
        f"{prefix}_spec.joblib": {
            "spec01": bundle.get("spec01") or {},
            "spec12": bundle.get("spec12") or {},
            "spec42": bundle.get("spec42") or {},
            "spec_extra": bundle.get("spec_extra") or {},
        },
    }
    lzma_level = 2 if getattr(bundle["meta"]["cfg"], "train_profile", "full") == "fast" else 6
    sizes_mb: Dict[str, float] = {}
    for fname, obj in artifacts.items():
        fp = models_dir / fname
        joblib.dump(obj, fp, compress=("lzma", lzma_level))
        sizes_mb[fname] = fp.stat().st_size / (1024 * 1024)
    return sizes_mb


def dequantize_bundle(bundle: Dict) -> Dict:
    """Restore all packed float16 SVM support vectors to float64."""
    for mdl in _walk_bundle_models(bundle):
        dequantize_svm_float64(mdl)
    return bundle


def load_models(models_dir: Path, prefix: Optional[str] = None) -> Dict:
    """Load modular Athena/Peregrine LZMA artifacts and dequantize SVMs to float64."""
    if prefix is None:
        prefix = "athena" if (models_dir / "athena_meta.joblib").is_file() else "peregrine"
    meta = joblib.load(models_dir / f"{prefix}_meta.joblib")
    p1 = joblib.load(models_dir / f"{prefix}_vb.joblib")
    p2 = joblib.load(models_dir / f"{prefix}_ay.joblib")
    p3 = joblib.load(models_dir / f"{prefix}_vc.joblib")
    p4 = joblib.load(models_dir / f"{prefix}_pg.joblib")
    sp = joblib.load(models_dir / f"{prefix}_spec.joblib")

    bundle = {
        "meta": meta,
        "pillar_vb": p1,
        "pillar_ay": p2,
        "pillar_vc": p3,
        "pillar_pg": p4,
        "spec01": sp.get("spec01") or {},
        "spec12": sp.get("spec12") or {},
        "spec42": sp.get("spec42") or {},
        "spec_extra": sp.get("spec_extra") or {},
        "stacker": meta.get("stacker"),
    }
    return dequantize_bundle(bundle)

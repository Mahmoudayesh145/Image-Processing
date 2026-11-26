"""
Inference, Float16 Compression & Hybrid Stack-Cascade Routing Logic
====================================================================
Loads xz-compressed modular artifacts from `models/`, restores float64 SVM
arrays at startup, executes single-pass extraction + confidence-gated TTA-B
on uncertain inputs, and combines the 3-fold OOF LogisticRegression stacker
with soft specialist probability refinement (0-vs-1 and 1-vs-2).
"""

from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np

from src.config import PipelineConfig
from src.features import (
    extract_all_branches,
    hellinger_power_map,
    l2_normalize_rows,
    transform_primary_branches,
    transform_semantic_matrix,
)
from src.preprocess import generate_tta_views


def quantize_svm_float16(est) -> None:
    """Downcast SVM support vectors & dual coefficients to float16 prior to saving."""
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            quantize_svm_float16(cc.estimator)
    elif hasattr(est, "support_vectors_"):
        est.support_vectors_ = est.support_vectors_.astype(np.float16)
        est._dual_coef_ = est._dual_coef_.astype(np.float16)


def dequantize_svm_float64(est) -> None:
    """Restore contiguous float64 SVM arrays after loading from disk."""
    if hasattr(est, "calibrated_classifiers_"):
        for cc in est.calibrated_classifiers_:
            dequantize_svm_float64(cc.estimator)
    elif hasattr(est, "support_vectors_"):
        est.support_vectors_ = np.ascontiguousarray(est.support_vectors_, dtype=np.float64)
        est._dual_coef_ = np.ascontiguousarray(est._dual_coef_, dtype=np.float64)
        est.dual_coef_ = est._dual_coef_


def load_models(models_dir: Path) -> Dict:
    """Load pipeline config, scalers, diverse primary models, stacker, and specialists."""
    assert models_dir.is_dir(), f"Models directory not found: {models_dir}"
    meta = joblib.load(models_dir / "pipeline_config.joblib")
    p_raw = joblib.load(models_dir / "primary_svm_raw.joblib")
    p_hl = joblib.load(models_dir / "primary_svm_hl.joblib")
    p_poly = joblib.load(models_dir / "primary_poly_hl.joblib")
    spec01 = joblib.load(models_dir / "specialist_01.joblib")
    spec12 = joblib.load(models_dir / "specialist_12.joblib")

    bundle = {
        "meta": meta,
        "primary": {
            "svm_raw": p_raw["svm_raw"],
            "lr_raw": p_raw["lr_raw"],
            "svm_hl": p_hl["svm_hl"],
            "hgb_rich": p_hl["hgb_rich"],
            "poly_hl": p_poly["poly_hl"],
            "classes": meta["classes"],
        },
        "stacker": meta.get("stacker"),
        "spec01": spec01,
        "spec12": spec12,
    }
    for mdl in (p_raw["svm_raw"], p_hl["svm_hl"], p_poly["poly_hl"]):
        dequantize_svm_float64(mdl)
    if spec01 is not None:
        for k in ("sp01_raw", "sp01_hl", "sp01_poly"):
            if spec01.get(k) is not None:
                dequantize_svm_float64(spec01[k])
    if spec12 is not None:
        for k in ("sp12_hl", "sp12_poly"):
            if spec12.get(k) is not None:
                dequantize_svm_float64(spec12[k])
    return bundle


def _ensure_2d(branches: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: (v.reshape(1, -1) if v.ndim == 1 else v) for k, v in branches.items()}


def predict_components(branches: Dict[str, np.ndarray], bundle: Dict) -> Dict[str, Optional[np.ndarray]]:
    """Compute probability predictions from all base models and cascade specialists."""
    br = _ensure_2d(branches)
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    primary = bundle["primary"]

    X_raw = transform_primary_branches(br, meta["prim_sc_raw"], cfg.primary_weights)
    X_hl = transform_primary_branches(
        br, meta["prim_sc_hl"], cfg.primary_weights, hellinger_keys=cfg.hellinger_primary_keys
    )
    X_rich = transform_semantic_matrix(
        br, meta["sem_sc"], cfg.semantic_keys, X_hl, meta["lda"], meta["cents"]
    )

    out: Dict[str, Optional[np.ndarray]] = {
        "svm_raw": primary["svm_raw"].predict_proba(X_raw),
        "svm_hl": primary["svm_hl"].predict_proba(X_hl),
        "poly_hl": primary["poly_hl"].predict_proba(X_hl),
        "lr_raw": primary["lr_raw"].predict_proba(X_raw),
        "hgb_rich": primary["hgb_rich"].predict_proba(X_rich),
        "ps0": None,
        "ps1": None,
    }

    spec01 = bundle.get("spec01")
    if spec01 is not None and spec01.get("sp01_raw") is not None:
        xf2_raw = l2_normalize_rows(meta["sc_f2_raw"].transform(br["F2"]))
        f2_hl_in = hellinger_power_map(np.hstack([br["F2"], br["M_dt"]]))
        xf2_hl = l2_normalize_rows(meta["sc_f2_hl"].transform(f2_hl_in))
        w0, w1, w2 = cfg.spec01_weights
        out["ps0"] = (
            w0 * spec01["sp01_raw"].predict_proba(xf2_raw)[:, 0]
            + w1 * spec01["sp01_hl"].predict_proba(xf2_hl)[:, 0]
            + w2 * spec01["sp01_poly"].predict_proba(xf2_hl)[:, 0]
        )

    spec12 = bundle.get("spec12")
    if spec12 is not None and spec12.get("sp12_hl") is not None:
        f12_hl_in = hellinger_power_map(np.hstack([br["F12"], br["M_ce"]]))
        xf12_hl = l2_normalize_rows(meta["sc_f12_hl"].transform(f12_hl_in))
        xs12_hgb = np.hstack([meta["sc_s12_hgb"][k].transform(br[k]) for k in cfg.s12_hgb_keys])
        w0, w1, w2 = cfg.spec12_weights
        out["ps1"] = (
            w0 * spec12["sp12_hl"].predict_proba(xf12_hl)[:, 0]
            + w1 * spec12["sp12_poly"].predict_proba(xf12_hl)[:, 0]
            + w2 * spec12["sp12_hgb"].predict_proba(xs12_hgb)[:, 0]
        )

    return out


def compute_weighted_primary_probs(comp: Dict[str, Optional[np.ndarray]], cfg: PipelineConfig) -> np.ndarray:
    """Blend base classifier probabilities using configured primary component weights."""
    w0, w1, w2, w3, w4 = cfg.primary_component_weights
    return (
        w0 * comp["svm_raw"]
        + w1 * comp["svm_hl"]
        + w2 * comp["poly_hl"]
        + w3 * comp["lr_raw"]
        + w4 * comp["hgb_rich"]
    )


def build_meta_feature_matrix(comp: Dict[str, Optional[np.ndarray]]) -> np.ndarray:
    """Assemble meta-stacker feature matrix from base probabilities and specialist marginals."""
    parts = [
        comp["svm_raw"],
        comp["svm_hl"],
        comp["poly_hl"],
        comp["lr_raw"],
        comp["hgb_rich"],
    ]
    if comp["ps0"] is not None:
        ps0 = comp["ps0"].reshape(-1, 1)
        parts.extend([ps0, 1.0 - ps0])
    if comp["ps1"] is not None:
        ps1 = comp["ps1"].reshape(-1, 1)
        parts.extend([ps1, 1.0 - ps1])
    return np.hstack(parts)


def route_hybrid_cascade(
    comp: Dict[str, Optional[np.ndarray]],
    classes: np.ndarray,
    cfg: PipelineConfig,
    stacker=None,
) -> np.ndarray:
    """Apply Hybrid(Stacker + Weighted Primary) probability estimation and specialist routing."""
    p_weighted = compute_weighted_primary_probs(comp, cfg)
    if stacker is not None:
        p_stk = stacker.predict_proba(build_meta_feature_matrix(comp))
        probs = cfg.hybrid_stack_weight * p_stk + (1.0 - cfg.hybrid_stack_weight) * p_weighted
    else:
        probs = p_weighted

    preds = classes[np.argmax(probs, axis=1)].copy()
    cls_to_idx = {int(c): idx for idx, c in enumerate(classes)}

    ps0 = comp["ps0"]
    if ps0 is not None and 0 in cls_to_idx and 1 in cls_to_idx:
        idx0, idx1 = cls_to_idx[0], cls_to_idx[1]
        for i in range(len(preds)):
            if preds[i] in (0, 1):
                p0, p1 = float(probs[i, idx0]), float(probs[i, idx1])
                pb0 = cfg.spec01_alpha * float(ps0[i]) + (1.0 - cfg.spec01_alpha) * (p0 / max(p0 + p1, 1e-6))
                preds[i] = 0 if pb0 >= 0.50 else 1

    ps1 = comp["ps1"]
    if ps1 is not None and 1 in cls_to_idx and 2 in cls_to_idx:
        idx1, idx2 = cls_to_idx[1], cls_to_idx[2]
        for i in range(len(preds)):
            if preds[i] in (1, 2):
                p1, p2 = float(probs[i, idx1]), float(probs[i, idx2])
                pb1 = cfg.spec12_beta * float(ps1[i]) + (1.0 - cfg.spec12_beta) * (p1 / max(p1 + p2, 1e-6))
                preds[i] = 1 if pb1 >= 0.50 else 2

    return preds


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Run feature extraction, confidence-gated TTA-B, and hybrid cascade inference for one image."""
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    spread_thresh: float = meta["quality_thresholds"]["spread_40th"]
    classes: np.ndarray = bundle["primary"]["classes"]

    br0 = extract_all_branches(img_bgr, spread_thresh, cfg)
    c0 = predict_components(br0, bundle)
    p0 = compute_weighted_primary_probs(c0, cfg)[0]

    max_p = float(np.max(p0))
    top_cls = int(classes[int(np.argmax(p0))])
    cls_to_idx = {int(c): idx for idx, c in enumerate(classes)}
    borderline_01 = (
        top_cls in (0, 1)
        and 0 in cls_to_idx
        and 1 in cls_to_idx
        and abs(float(p0[cls_to_idx[0]]) - float(p0[cls_to_idx[1]])) < cfg.tta_margin_01
    )

    if max_p < cfg.tta_conf_thresh or borderline_01:
        tta_imgs = generate_tta_views(img_bgr)
        v_branches = [extract_all_branches(v, spread_thresh, cfg) for v in tta_imgs]
        br_v = {k: np.array([it[k] for it in v_branches], dtype=np.float32) for k in br0}
        cv_comp = predict_components(br_v, bundle)
        w0 = cfg.tta_weights[0]
        wv = cfg.tta_weights[1:]
        comp_final: Dict[str, Optional[np.ndarray]] = {}
        for k, val0 in c0.items():
            if val0 is None:
                comp_final[k] = None
            else:
                acc = w0 * val0
                for j, w in enumerate(wv):
                    acc = acc + w * cv_comp[k][j:j + 1]
                comp_final[k] = acc
    else:
        comp_final = c0

    pred = route_hybrid_cascade(comp_final, classes, cfg, stacker=bundle.get("stacker"))
    return int(pred[0])

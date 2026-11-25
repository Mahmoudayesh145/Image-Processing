"""
Inference & Cascade Routing Logic
=================================
Loads compressed model artifacts from models/ and executes the 3-stage
Placebo cascade (Primary Ensemble -> 0-vs-1 Specialist -> 1-vs-2 Specialist).
"""

from pathlib import Path
from typing import Dict

import joblib
import numpy as np

from src.config import PipelineConfig
from src.features import extract_all_branches, l2_normalize_rows, transform_weighted_branches


def load_models(models_dir: Path) -> Dict:
    """Load pipeline config, scalers, primary ensemble, and specialist models from models/."""
    assert models_dir.is_dir(), f"Models directory not found: {models_dir}"
    meta = joblib.load(models_dir / "pipeline_config.joblib")
    primary = joblib.load(models_dir / "primary_model.joblib")
    spec01 = joblib.load(models_dir / "specialist_01.joblib")
    spec12 = joblib.load(models_dir / "specialist_12.joblib")
    return {
        "meta": meta,
        "primary": primary,
        "spec01": spec01,
        "spec12": spec12,
    }


def predict_image(img_bgr: np.ndarray, bundle: Dict) -> int:
    """Run feature extraction and two-stage cascade inference for a single sanitized BGR image."""
    meta = bundle["meta"]
    cfg: PipelineConfig = meta["cfg"]
    spread_thresh: float = meta["quality_thresholds"]["spread_40th"]

    branches = extract_all_branches(img_bgr, spread_thresh, cfg)

    # Primary 5-class ensemble: 0.70 * RBF-SVM + 0.15 * LogReg + 0.15 * Semantic HistGBM
    X_prim = transform_weighted_branches(branches, meta["primary_scalers"], cfg.primary_weights)
    X_sem = transform_weighted_branches(branches, meta["semantic_scalers"], cfg.semantic_weights)

    primary = bundle["primary"]
    w_svm, w_lr, w_hgb = cfg.ensemble_weights
    probs = (
        w_svm * primary["svm"].predict_proba(X_prim)[0]
        + w_lr * primary["logreg"].predict_proba(X_prim)[0]
        + w_hgb * primary["hgb"].predict_proba(X_sem)[0]
    )

    classes = primary["classes"]
    top_idx = int(np.argmax(probs))
    pred = int(classes[top_idx])

    # Route 0 vs 1 through 0-vs-1 Specialist when top prediction is 0 or 1
    if pred in (0, 1) and bundle["spec01"] is not None:
        xf2 = l2_normalize_rows(meta["scaler_f2"].transform(branches["F2"].reshape(1, -1)))
        p_spec0 = float(bundle["spec01"].predict_proba(xf2)[0, 0])
        idx0 = int(np.where(classes == 0)[0][0])
        idx1 = int(np.where(classes == 1)[0][0])
        p0, p1 = float(probs[idx0]), float(probs[idx1])
        p_prim_0 = p0 / max(p0 + p1, 1e-6)
        blended_0 = cfg.spec01_alpha * p_spec0 + (1.0 - cfg.spec01_alpha) * p_prim_0
        pred = 0 if blended_0 >= 0.50 else 1

    # Route 1 vs 2 through 1-vs-2 Specialist when prediction is 1 or 2 (never overrides 0)
    if pred in (1, 2) and bundle["spec12"] is not None:
        xf12 = l2_normalize_rows(meta["scaler_f12"].transform(branches["F12"].reshape(1, -1)))
        p_spec1 = float(bundle["spec12"].predict_proba(xf12)[0, 0])
        idx1 = int(np.where(classes == 1)[0][0])
        idx2 = int(np.where(classes == 2)[0][0])
        p1, p2 = float(probs[idx1]), float(probs[idx2])
        p_prim_1 = p1 / max(p1 + p2, 1e-6)
        blended_1 = cfg.spec12_beta * p_spec1 + (1.0 - cfg.spec12_beta) * p_prim_1
        pred = 1 if blended_1 >= 0.50 else 2

    return pred

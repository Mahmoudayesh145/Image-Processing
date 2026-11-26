"""
Central configuration for the Placebo v2 Traffic Sign Recognition pipeline.
All hyperparameters, weights, and thresholds live here so stages remain modular
and easy to extend under time pressure.
"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


SEED: int = 42
FALLBACK_CLASS: int = 1
TARGET_SIZE: int = 64

CLASS_NAMES: Dict[int, str] = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Heavy Trucks",
    3: "Priority at Intersection",
    4: "Go Straight",
}


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = SEED
    target_size: int = TARGET_SIZE
    fallback_class: int = FALLBACK_CLASS

    # Stage 1B: Surgical Telea occlusion inpainting thresholds (0% clean false trigger)
    telea_s_green: int = 110
    telea_s_magenta: int = 110
    telea_min_ratio: float = 0.02
    telea_max_ratio: float = 0.45

    # Stage 6: Selective neutral-pixel white balance
    wb_s_max: int = 89
    wb_v_min: int = 128
    wb_alpha: float = 0.50
    wb_min_neutral_pixels: int = 20
    wb_cast_dev_thresh: float = 0.10

    # Stage 5: Luminance normalization (Lab L)
    stretch_percentiles: Tuple[float, float] = (2.0, 98.0)
    gamma_target: float = 0.45
    gamma_gate_delta: float = 40.0
    clahe_clip_limit: float = 3.0
    clahe_grid_size: int = 4

    # Stage 9: Primary branch weights & Hellinger transform targets
    primary_weights: Dict[str, float] = field(default_factory=lambda: {
        "A": 1.0,
        "A2": 1.5,
        "C": 1.5,
        "D": 1.2,
        "E": 1.0,
        "G": 1.8,
        "H": 1.0,
    })
    hellinger_primary_keys: Tuple[str, ...] = ("A", "A2", "C", "H")
    semantic_keys: Tuple[str, ...] = ("C", "D", "E", "G", "M_ce", "M_dt")
    s12_hgb_keys: Tuple[str, ...] = ("G", "C", "E", "M_ce")

    # Stage 10: Diverse base classifiers & Hybrid Stack/Cascade weights
    primary_svm_c: float = 10.0
    primary_poly_c: float = 5.0
    primary_poly_degree: int = 2
    primary_logreg_c: float = 0.2
    primary_hgb_max_iter: int = 260
    primary_hgb_lr: float = 0.05
    primary_hgb_max_leaf_nodes: int = 31
    primary_hgb_l2: float = 1.0
    svm_cal_cv: int = 3
    primary_component_weights: Tuple[float, float, float, float, float] = (
        0.42,  # svm_raw
        0.20,  # svm_hl
        0.14,  # poly_hl
        0.10,  # lr_raw
        0.14,  # hgb_rich (semantic + M_ce + M_dt + LDA + Proto)
    )
    meta_stacker_c: float = 0.5
    hybrid_stack_weight: float = 0.55

    # Stage 11A: 0-vs-1 Specialist ("20 vs 30")
    spec01_c: float = 0.5
    spec01_poly_c: float = 1.0
    spec01_weights: Tuple[float, float, float] = (0.35, 0.45, 0.20)  # (F2_raw, F2+M_dt Hell RBF, F2+M_dt Hell Poly2)
    spec01_alpha: float = 0.85

    # Stage 11B: 1-vs-2 Specialist ("30 vs No Heavy Trucks")
    spec12_c: float = 3.0
    spec12_poly_c: float = 2.0
    spec12_hgb_iter: int = 200
    spec12_hgb_lr: float = 0.06
    spec12_weights: Tuple[float, float, float] = (0.55, 0.25, 0.20)  # (F12+M_ce Hell RBF, Poly2, HGB)
    spec12_beta: float = 0.65

    # Stage 12: Proportional physical augmentation & Confidence-gated TTA-B
    aug_stride: int = 3
    tta_conf_thresh: float = 0.82
    tta_margin_01: float = 0.40
    tta_weights: Tuple[float, float, float, float, float] = (0.50, 0.17, 0.15, 0.09, 0.09)

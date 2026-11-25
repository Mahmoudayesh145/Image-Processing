"""
Central configuration for the Placebo Traffic Sign Recognition pipeline.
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

    # Stage 9: Primary branch weights (A, A2, C, D, E, G, H)
    primary_weights: Dict[str, float] = field(default_factory=lambda: {
        "A": 1.0,
        "A2": 1.5,
        "C": 1.5,
        "D": 1.2,
        "E": 1.0,
        "G": 1.8,
        "H": 1.0,
    })

    # Semantic tree subset weights (C, D, E, G)
    semantic_weights: Dict[str, float] = field(default_factory=lambda: {
        "C": 1.0,
        "D": 1.0,
        "E": 1.0,
        "G": 1.0,
    })

    # Stage 10: Primary ensemble weights & classifier hyperparameters
    primary_svm_c: float = 10.0
    primary_logreg_c: float = 0.2
    primary_hgb_max_iter: int = 250
    primary_hgb_lr: float = 0.06
    primary_hgb_max_leaf_nodes: int = 31
    ensemble_weights: Tuple[float, float, float] = (0.70, 0.15, 0.15)  # (SVM, LogReg, HGB)

    # Stage 11A: 0-vs-1 Specialist ("20 vs 30")
    spec01_c: float = 0.5
    spec01_alpha: float = 0.85

    # Stage 11B: 1-vs-2 Specialist ("30 vs No Heavy Trucks")
    spec12_c: float = 3.0
    spec12_beta: float = 0.65

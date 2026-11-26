"""Central Configuration for SuperFusion v2 Traffic Sign Recognition."""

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

    # Sensor scanline & impulse sanitization
    scanline_dark_ratio: float = 0.68
    impulse_min_frac: float = 0.025

    # View-B surgical Telea thresholds (preserves clean/red signs)
    vb_telea_s_green: int = 110
    vb_telea_s_magenta: int = 110
    vb_telea_min_ratio: float = 0.02
    vb_telea_max_ratio: float = 0.45

    # View-A upgraded sensitive Telea (catches blurred green foliage S>=42)
    va_telea_s_green: int = 42
    va_telea_s_magenta: int = 52
    va_telea_v_min: int = 24
    va_telea_h_min: int = 36
    va_telea_h_max: int = 88
    va_telea_min_ratio: float = 0.025
    va_telea_max_ratio: float = 0.55

    # View-A noise & dark-lift gating
    va_dark_lift_v: float = 58.0
    noise_sigma_thresh: float = 14.0

    # View-B white balance & luminance normalization
    wb_s_max: int = 89
    wb_v_min: int = 128
    wb_alpha: float = 0.50
    wb_min_neutral_pixels: int = 20
    wb_cast_dev_thresh: float = 0.10

    stretch_percentiles: Tuple[float, float] = (2.0, 98.0)
    gamma_target: float = 0.47
    gamma_gate_delta: float = 35.0
    clahe_clip_limit: float = 3.0
    clahe_grid_size: int = 4

    # View-C (Hema) 48x48 + inner 24x24 NORM_MINMAX parameters
    vc_size: int = 48
    vc_clahe_clip: float = 2.5
    vc_clahe_grid: int = 4
    vc_unsharp_amount: float = 0.60
    vc_blur_lap_thresh: float = 80.0

    # Pillar 1: View-B Weighted Branch Keys & Weights
    vb_weights: Dict[str, float] = field(default_factory=lambda: {
        "B_A": 1.0,
        "B_A2": 1.5,
        "B_C": 1.5,
        "B_D": 1.2,
        "B_E": 1.0,
        "B_G": 1.8,
        "B_H": 1.0,
        "B_hp32": 1.2,
    })
    vb_hellinger_keys: Tuple[str, ...] = ("B_A", "B_A2", "B_C", "B_H", "B_hp32")
    vb_semantic_keys: Tuple[str, ...] = ("B_C", "B_D", "B_E", "B_G", "B_Mce", "B_Mdt", "B_rad60")

    # Pillar 2: Ayesh Upgraded 13-Group Primary Keys (3,998 dims)
    ay_prim_keys: Tuple[str, ...] = (
        "A_hog48", "A_hog32", "A_colhist", "A_colratio", "A_shape", "A_edge",
        "B_A", "B_A2", "B_C", "B_D", "B_E", "B_hp32", "B_rad60",
    )
    ay_sem_keys: Tuple[str, ...] = ("A_colhist", "A_colratio", "A_shape", "A_edge", "B_C", "B_D", "B_E", "B_rad60")
    ay_hog_keys: Tuple[str, ...] = ("A_hog48", "A_hog32", "B_A", "B_A2", "B_hp32")
    ay_soft_clip: float = 6.0

    # Pillar 3: Hema View C Hellinger + PCA + LDA + Prototype Keys
    vc_keys: Tuple[str, ...] = ("C_hog48", "C_hog24", "C_col", "C_sem", "C_hogL", "C_digit")
    vc_inner_tail_keys: Tuple[str, ...] = ("C_hog24", "C_sem", "C_hogL", "C_digit")
    vc_pca_full_dim: int = 560
    vc_pca_inner_dim: int = 340

    # Dual-Regime Augmentation settings (strictly Training-Set fold isolated)
    c0_mild_per_img: int = 5
    other_mild_stride: int = 4
    c0_stress_per_img: int = 8
    other_stress_stride: int = 2

    # Classifier hyperparameters
    vb_svm_c: float = 10.0
    ay_svm_c: float = 10.0
    ay_lr_c: float = 5.0
    vc_svm_c: float = 14.0
    vc_poly_c: float = 5.0
    et_estimators: int = 320
    et_max_depth: int = 20
    hgb_max_iter: int = 260
    hgb_lr: float = 0.05

    # Stage-2 Specialists & Routing
    sp01_vb_c: float = 2.0
    sp01_ay_c: float = 8.0
    sp01_vc_c: float = 7.0
    sp01_alpha: float = 0.70
    sp01_thresh: float = 0.425
    sp01_trig_p0: float = 0.28

    sp12_vb_c: float = 5.0
    sp12_vc_c: float = 9.0
    sp12_beta: float = 0.30
    sp12_gate_margin: float = 0.25

    # Stacker & Stage-1 Fusion
    meta_stacker_c: float = 0.5
    hybrid_stack_weight: float = 0.10

    # Confidence-Gated Border-Replicate TTA
    tta_conf_thresh: float = 0.85
    tta_margin_01: float = 0.40
    tta_margin_12: float = 0.28
    tta_weights: Tuple[float, float, float, float, float] = (0.48, 0.15, 0.13, 0.12, 0.12)

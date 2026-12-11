"""Central Configuration for Athena Extensible Classical Traffic Sign Classifier."""

from dataclasses import dataclass, field
from typing import Dict, Tuple


SEED: int = 42
FALLBACK_CLASS: int = 1
TARGET_SIZE: int = 64

CLASS_NAMES: Dict[int, str] = {
    0: "Speed Limit 20",
    1: "Speed Limit 30",
    2: "No Passing",
    3: "Priority at Intersection",
    4: "Go Straight",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Single source of truth for preprocessing, features, training, and routing."""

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

    # View-C (48x48 + inner 24x24 NORM_MINMAX) parameters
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
        "B_G39": 1.8,
        "B_H": 1.0,
        "B_hp32": 1.2,
    })
    vb_hellinger_keys: Tuple[str, ...] = ("B_A", "B_A2", "B_C", "B_H", "B_hp32")
    vb_semantic_keys: Tuple[str, ...] = ("B_C", "B_D", "B_E", "B_G39", "B_Mce", "B_Mdt", "B_rad60")

    # Pillar 2: Unified 17-Group Classical Feature Space (4,982 dims)
    ay_prim_keys: Tuple[str, ...] = (
        "A_hog48", "A_hog32", "A_colhist", "A_colratio", "A_shape", "A_edge",
        "B_A", "B_A2", "B_C", "B_D", "B_E", "B_hp32", "B_rad60",
        "B_G39", "B_H", "B_Mce", "B_Mdt",
    )
    ay_sem_keys: Tuple[str, ...] = (
        "A_colhist", "A_colratio", "A_shape", "A_edge",
        "B_C", "B_D", "B_E", "B_rad60", "B_G39", "B_Mce", "B_Mdt",
    )
    ay_hog_keys: Tuple[str, ...] = ("A_hog48", "A_hog32", "B_A", "B_A2", "B_hp32", "B_H")
    ay_soft_clip: float = 6.0

    # Pillar 3: View-C Hellinger + PCA + LDA + Prototype Keys
    vc_keys: Tuple[str, ...] = ("C_hog48", "C_hog24", "C_col", "C_sem", "C_hogL", "C_digit")
    vc_inner_tail_keys: Tuple[str, ...] = ("C_hog24", "C_sem", "C_hogL", "C_digit")
    vc_pca_full_dim: int = 560
    vc_pca_inner_dim: int = 340

    # Stage-2 Binary '20 vs 30' Equalized Feature Space (5,071 dims)
    ay01_keys: Tuple[str, ...] = (
        "A_dig32", "A_digL16", "A_dig_geom", "B_hp32", "B_hpL16", "B_hp_geom",
        "B_adap_hog", "B_adap_geom", "B_Mdt", "B_G39",
    )
    ay01_boosts: Tuple[float, ...] = (0.8, 0.9, 1.0, 1.0, 1.3, 1.3, 1.3, 1.2, 1.2, 0.9)

    # Pillar 4: Athena Retinex + Local-Z + Anti-Glare Chroma + Gabor + Polar-DT + ULBP + Ring-Aligned
    p4_new_keys: Tuple[str, ...] = (
        "F1_ret_z", "F2_chroma", "F3_gabor", "F4_pol_dt", "F5_ulbp", "F7_ring",
    )
    p4_rcr_keys: Tuple[str, ...] = ("F1_ret_z", "F2_chroma", "F7_ring")
    p4_sem_keys: Tuple[str, ...] = (
        "A_colhist", "A_colratio", "A_shape", "A_edge",
        "B_C", "B_D", "B_E", "B_rad60", "B_G39", "B_Mce", "B_Mdt",
        "C_sem", "C_col", "B_in12_prof", "F2_chroma", "F3_gabor", "F4_pol_dt",
    )
    p4_hog_keys: Tuple[str, ...] = (
        "A_hog48", "A_hog32", "B_A", "B_A2", "B_hp32", "B_H",
        "C_hog48", "C_hog24", "B_in12_hog", "F1_ret_z", "F5_ulbp", "F7_ring",
    )
    p4_pca_dim: int = 256
    p4_comb_new_boost: float = 1.25
    p4_svm_c: float = 8.0
    p4_lr_c: float = 3.0
    p4_lsvc_c: float = 1.5

    # Dual-Regime Augmentation counts (strictly Training-Set fold isolated)
    c0_mild_per_img: int = 6
    other_mild_stride: int = 3
    c0_stress_per_img: int = 10
    other_stress_mod: int = 3  # keep idx % 3 != 2 (67% of non-C0 images)
    p4_target_c0_rep: int = 2

    # Classifier hyperparameters
    vb_svm_c: float = 10.0
    ay_svm_c: float = 10.0
    ay_lr_c: float = 3.0
    vc_svm_c: float = 14.0
    et_estimators: int = 240
    et_max_depth: int = 18
    hgb_max_iter: int = 260
    hgb_lr: float = 0.05

    # Stage-2 Specialists & Routing
    sp01_vb_c: float = 2.0
    sp01_ay_c: float = 8.0
    sp01_vc_c: float = 7.0
    sp01_alpha: float = 0.75
    sp01_thresh: float = 0.50
    sp01_trig_p0: float = 0.28

    sp12_vb_c: float = 5.0
    sp12_vc_c: float = 9.0
    sp12_beta: float = 0.07
    sp12_gate_margin: float = 0.25

    sp42_svm_c: float = 6.0
    sp42_lr_c: float = 3.0
    sp42_beta: float = 0.35
    sp42_gate_margin: float = 0.40

    # Stage-1 Meta-Stacker Fusion (low weight preserves out-of-domain robustness)
    meta_stacker_c: float = 0.5
    hybrid_stack_weight: float = 0.00

    # Confidence-Gated Border-Replicate TTA & N-Class Extensibility Hooks
    tta_conf_thresh: float = 0.85
    tta_margin_01: float = 0.40
    tta_margin_12: float = 0.28
    tta_weights: Tuple[float, float, float, float, float] = (0.44, 0.16, 0.14, 0.13, 0.13)
    tta_trigger_pairs: Tuple[Tuple[int, int, float], ...] = ((0, 1, 0.40), (1, 2, 0.28), (2, 4, 0.40))

    # 2-Hour Extension & Multi-Class Plug-in Controls (all defaults preserve Phase-1 weights)
    model_prefix: str = "athena"
    allowed_extensions: Tuple[str, ...] = (".png",)
    symmetric_classes: Tuple[int, ...] = (3, 4)
    rare_class_ratio: float = 0.35
    extra_rare_classes: Tuple[int, ...] = ()
    train_profile: str = "full"  # "full" (RBF-SVM flagship) | "fast" (<4 min 2-hour extension)
    nystroem_components: int = 650
    custom_feature_keys: Tuple[str, ...] = ()
    extra_pair_specialists: Tuple[Tuple[int, int, float, float], ...] = ()  # (neg_cls, pos_cls, gate_margin, beta)
    class_prior_multipliers: Tuple[float, ...] = (1.15, 1.0, 1.0, 1.0, 1.0)
    unknown_conf_thresh: float = 0.0
    unknown_label: int = -1
    tta_enabled: bool = False
    recursive_input_scan: bool = False
    enable_roi_crop: bool = False
    roi_min_side: int = 88
    roi_pad_ratio: float = 0.14
    custom_prefilter: str = ""
    active_pillars: Tuple[str, ...] = ("vc", "pg")

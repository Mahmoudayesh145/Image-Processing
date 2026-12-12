"""Central configuration for the Pluto Phase 2 (7-class) traffic sign classifier."""

from dataclasses import dataclass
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
    5: "Stop",
    6: "Uneven Road",
}

@dataclass(frozen=True)
class PipelineConfig:
    """Single source of truth for preprocessing, features, training, and routing."""

    target_size: int = TARGET_SIZE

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

    # Dual-Regime Augmentation counts (strictly Training-Set fold isolated)
    c0_mild_per_img: int = 6
    other_mild_stride: int = 3
    c0_stress_per_img: int = 10
    other_stress_mod: int = 3  # keep idx % 3 != 2 (67% of non-C0 images)
    p4_target_c0_rep: int = 2
    c5_mild_per_img: int = 1
    c5_stress_per_img: int = 2
    c5_target_rep: int = 1
    c6_mild_per_img: int = 3
    c6_stress_per_img: int = 5
    c6_target_rep: int = 1

    # Specialist blending weights (0 = pure specialist, 1 = pure main OVO)
    spec01_main_weight: float = 0.5
    spec36_main_weight: float = 0.5

    allowed_extensions: Tuple[str, ...] = (".png",)
    symmetric_classes: Tuple[int, ...] = (3, 4, 6)
    rare_class_ratio: float = 0.35
    extra_rare_classes: Tuple[int, ...] = ()

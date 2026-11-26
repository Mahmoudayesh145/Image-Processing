"""
Physical Defect Simulation & Proportional Multi-Defect Training Augmentation
============================================================================
Shared by both training-time proportional augmentation (across ALL classes equally
to avoid class-prior distortion) and evaluation stress suites.
"""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from joblib import Parallel, delayed

from src.config import PipelineConfig
from src.features import extract_all_branches


STRESS_REGIMES: Tuple[str, ...] = (
    "clean",
    "glare",
    "blur",
    "dark",
    "color_cast",
    "occlusion",
    "foliage",
    "graffiti",
    "perspective",
)

TRAIN_AUG_MIX: Tuple[str, ...] = (
    "occlusion",
    "foliage",
    "graffiti",
    "perspective",
    "blur",
    "dark",
    "dark",
    "blur",
    "glare",
    "color_cast",
)


def apply_physical_defect(
    img_bgr: np.ndarray,
    defect: str,
    rng: np.random.Generator,
    idx: int = 0,
) -> np.ndarray:
    """Apply deterministic physical camera/weather/occlusion defects to a BGR image."""
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    if defect == "clean":
        return out
    if defect == "glare":
        cx, cy = int(w * rng.uniform(0.35, 0.65)), int(h * rng.uniform(0.35, 0.65))
        rad = int(min(h, w) * rng.uniform(0.28, 0.42))
        ov = out.copy()
        cv2.circle(ov, (cx, cy), rad, (235, 235, 235), -1)
        return cv2.addWeighted(ov, 0.55, out, 0.45, 0)
    if defect == "blur":
        return cv2.GaussianBlur(out, (5, 5), 1.2)
    if defect == "dark":
        return np.clip(np.power(out.astype(np.float32) / 255.0, 2.2) * 0.65 * 255.0, 0, 255).astype(np.uint8)
    if defect == "color_cast":
        gains = np.array([0.65, 1.15, 1.25], dtype=np.float32).reshape(1, 1, 3)
        return np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if defect == "occlusion":
        pts = np.array([
            [int(w * 0.15), int(h * 0.20)],
            [int(w * 0.55), int(h * 0.35)],
            [int(w * 0.25), int(h * 0.75)],
        ], dtype=np.int32)
        cv2.fillPoly(out, [pts], (25, 25, 25))
        return out
    if defect == "foliage":
        r_f = np.random.default_rng(10000 + idx)
        buf = out.astype(np.float32)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(5):
            cx = int(w * r_f.uniform(0.05, 0.95))
            cy = int(h * r_f.uniform(0.02, 0.42))
            axes = (max(2, int(w * r_f.uniform(0.09, 0.17))), max(2, int(h * r_f.uniform(0.06, 0.12))))
            cv2.ellipse(mask, (cx, cy), axes, float(r_f.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, np.newaxis]
        leaf = np.array([28.0, 110.0, 36.0], dtype=np.float32)
        res = np.clip(buf * (1.0 - mask) + leaf * mask, 0, 255).astype(np.uint8)
        cv2.line(res, (0, int(h * 0.25)), (int(w * 0.55), 0), (25, 48, 68), max(1, min(w, h) // 20))
        return res
    if defect == "graffiti":
        r_g = np.random.default_rng(20000 + idx)
        pw, ph = max(2, int(w * 0.18)), max(2, int(h * 0.18))
        px = int(r_g.integers(0, max(1, w - pw)))
        py = int(r_g.integers(0, max(1, h - ph)))
        col = [(40, 175, 45), (175, 45, 165), (210, 185, 35), (30, 30, 32)][(20000 + idx) % 4]
        out[py:py + ph, px:px + pw] = col
        return out
    if defect == "perspective":
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        if (30000 + idx) % 2 == 0:
            dst = np.float32([[int(w * 0.18), int(h * 0.07)], [w, 0], [int(w * 0.18), int(h * 0.93)], [w, h]])
        else:
            dst = np.float32([[0, 0], [int(w * 0.82), int(h * 0.07)], [0, h], [int(w * 0.82), int(h * 0.93)]])
        return cv2.warpPerspective(out, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    raise ValueError(f"Unknown physical defect type: {defect}")


def generate_proportional_aug_branches(
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Generate 1 physical augmentation per `cfg.aug_stride` training images uniformly across all classes."""
    indices = list(range(0, len(images), cfg.aug_stride))

    def _one(pos: int, orig_i: int) -> Dict[str, np.ndarray]:
        defect = TRAIN_AUG_MIX[pos % len(TRAIN_AUG_MIX)]
        rng = np.random.default_rng(70000 + orig_i)
        aug_im = apply_physical_defect(images[orig_i], defect, rng, idx=orig_i)
        return extract_all_branches(aug_im, spread_thresh, cfg)

    res = Parallel(n_jobs=-1, batch_size=32)(delayed(_one)(pos, oi) for pos, oi in enumerate(indices))
    br_aug = {k: np.array([it[k] for it in res], dtype=np.float32) for k in res[0]}
    y_aug = labels[indices].copy()
    return br_aug, y_aug

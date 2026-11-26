"""
Dual-Regime 16-Mode Physical Stress Augmentation Generator (SuperFusion v2)
===========================================================================
Operates strictly within active Training-Set folds (never touching validation
folds or external test datasets):
  - Pool M (5 mild modes): affine/scale/crop/padding/dusk-warm lighting/mild blur
    + safe horizontal flip for symmetric classes (3, 4).
  - Pool S (16 physical stress modes from upgraded Ayesh + street defects):
    perspective(18-30 deg), foliage+twigs, compound foliage+motion blur,
    urban walls/poles, half-barriers (top/bottom/left/right 32-44%),
    box cutouts (gray/white/black/RED) + polygon shards, dual quadrants/slashes,
    spray graffiti+stickers, dark dusk gradient, extreme backlight+flare,
    headlight bloom+bokeh circles, dark/light rain streaks, fog+snow slush,
    bottom-heavy mud grime spray, motion blur+ISO noise, S&P+scanlines/16px pixelation.
"""

from typing import Dict, List, Tuple

import cv2
import numpy as np
from joblib import Parallel, delayed

from src.config import PipelineConfig
from src.features import extract_all_branches


STRESS_NAMES: Tuple[str, ...] = (
    "perspective",
    "foliage_twigs",
    "foliage_blur",
    "wall_or_pole",
    "half_barrier",
    "box_or_poly",
    "quad_or_slash",
    "graffiti_spray",
    "dark_dusk",
    "backlight_flare",
    "bloom_bokeh",
    "storm_rain",
    "fog_or_snow",
    "mud_grime",
    "blur_noise",
    "scanline_pixel",
)


def apply_mild_variation(img_bgr: np.ndarray, mode: int, seed: int, label: int = -1) -> np.ndarray:
    """Apply label-preserving geometric/scale/lighting jitter without heavy occlusion."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    m = mode % 5

    if m == 0:
        ang = 4.5 if (seed % 2 == 0) else -4.5
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ang, float(rng.uniform(0.95, 1.05)))
        mat[0, 2] += 1.5 if (seed % 2 == 0) else -1.5
        out = cv2.warpAffine(img_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif m == 1:
        dx, dy = max(1, int(w * 0.08)), max(1, int(h * 0.08))
        crop = img_bgr[dy:h - dy, dx:w - dx]
        out = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) if crop.size > 0 else img_bgr.copy()
    elif m == 2:
        pad = max(2, int(max(w, h) * 0.14))
        padded = cv2.copyMakeBorder(img_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        out = cv2.resize(padded, (w, h), interpolation=cv2.INTER_AREA)
    elif m == 3:
        buf = img_bgr.astype(np.float32)
        if seed % 2 == 0:
            buf[:, :, 0] *= 1.18
            buf[:, :, 2] *= 0.85
        else:
            buf[:, :, 2] *= 1.15
            buf[:, :, 0] *= 0.88
        out = np.clip(buf, 0, 255).astype(np.uint8)
    else:
        k = np.eye(3, dtype=np.float32) / 3.0
        out = cv2.filter2D(img_bgr, -1, k)

    if label in (3, 4) and (seed % 5 == 0):
        out = cv2.flip(out, 1)
    return out


def apply_stress_variation(img_bgr: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Apply 16 realistic street, occlusion, weather, flare, mud, and sensor corruptions."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    m = mode % 16

    if m == 0:  # Perspective tilt (18-30 deg)
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        sw = int(w * rng.uniform(0.18, 0.30))
        sh = int(h * rng.uniform(0.07, 0.14))
        if seed % 2 == 0:
            dst = np.float32([[sw, sh], [w, 0], [sw, h - sh], [w, h]])
        else:
            dst = np.float32([[0, 0], [w - sw, sh], [0, h], [w - sw, h - sh]])
        return cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)

    if m == 1:  # Roadside foliage + dark branches
        buf = img_bgr.astype(np.float32)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(int(rng.integers(4, 8))):
            cx = int(w * rng.uniform(0.08, 0.92))
            cy = int(h * rng.uniform(0.05, 0.85))
            axes = (max(2, int(w * rng.uniform(0.08, 0.20))), max(2, int(h * rng.uniform(0.07, 0.18))))
            cv2.ellipse(mask, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, np.newaxis]
        leaf = np.array([float(rng.integers(15, 45)), float(rng.integers(85, 155)), float(rng.integers(20, 60))], dtype=np.float32)
        res = np.clip(buf * (1.0 - mask) + leaf * mask, 0, 255).astype(np.uint8)
        cv2.line(res, (0, int(h * rng.uniform(0.1, 0.4))), (int(w * rng.uniform(0.5, 0.9)), int(h * rng.uniform(0.0, 0.3))), (25, 48, 68), max(1, min(w, h) // 20))
        return res

    if m == 2:  # Compound foliage + directional motion blur
        res = apply_stress_variation(img_bgr, 1, seed + 7)
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        return cv2.filter2D(res, -1, k)

    if m == 3:  # Urban concrete edge / mounting pole
        out = img_bgr.copy()
        col = [(115, 118, 122), (80, 84, 90), (138, 134, 128)][seed % 3]
        side = seed % 4
        if side == 0:
            out[:, :max(2, int(w * 0.24))] = col
        elif side == 1:
            out[:, max(0, w - max(2, int(w * 0.24))):] = col
        elif side == 2:
            out[max(0, h - max(2, int(h * 0.22))):, :] = col
        else:
            pw = max(2, int(w * 0.13))
            px = int(w * 0.12) if (seed % 2 == 0) else int(w * 0.75)
            out[:, px:px + pw] = (75, 80, 85)
        return out

    if m == 4:  # Half-sign barrier occlusion
        out = img_bgr.copy()
        side = seed % 4
        col = tuple(int(c) for c in rng.integers(32, 85, size=3))
        if side == 0:
            out[:max(3, int(h * rng.uniform(0.32, 0.42))), :] = col
        elif side == 1:
            out[int(h * rng.uniform(0.56, 0.66)):, :] = col
        elif side == 2:
            out[:, :max(3, int(w * rng.uniform(0.34, 0.44)))] = col
        else:
            out[:, int(w * rng.uniform(0.54, 0.64)):] = col
        return out

    if m == 5:  # Center/off-center boxes (gray/white/black/RED) & jagged polygon shards
        out = img_bgr.copy()
        if seed % 4 != 3:
            f0, f1 = rng.uniform(0.27, 0.34), rng.uniform(0.66, 0.73)
            bx0, bx1, by0, by1 = int(w * f0), int(w * f1), int(h * f0), int(h * f1)
            cols = [(45, 45, 45), (205, 205, 205), (30, 30, 32), (20, 20, 180)]
            out[by0:by1, bx0:bx1] = cols[seed % len(cols)]
        else:
            pts = np.array([
                [int(w * rng.uniform(0.2, 0.5)), int(h * rng.uniform(0.15, 0.4))],
                [int(w * rng.uniform(0.5, 0.8)), int(h * rng.uniform(0.2, 0.5))],
                [int(w * rng.uniform(0.5, 0.85)), int(h * rng.uniform(0.5, 0.85))],
                [int(w * rng.uniform(0.15, 0.5)), int(h * rng.uniform(0.5, 0.8))],
            ], np.int32)
            cv2.fillPoly(out, [pts], (30, 30, 32))
        return out

    if m == 6:  # Dual opposing quadrant cutouts OR diagonal barrier slash
        out = img_bgr.copy()
        if seed % 2 == 0:
            col1 = tuple(int(c) for c in rng.integers(35, 75, size=3))
            col2 = tuple(int(c) for c in rng.integers(35, 75, size=3))
            out[:int(h * 0.42), :int(w * 0.42)] = col1
            out[int(h * 0.58):, int(w * 0.58):] = col2
        else:
            pt1 = (0, int(h * rng.uniform(0.12, 0.35)))
            pt2 = (w, int(h * rng.uniform(0.65, 0.88)))
            col = tuple(int(c) for c in rng.integers(45, 85, size=3))
            cv2.line(out, pt1, pt2, col, max(3, int(min(w, h) * rng.uniform(0.18, 0.26))))
        return out

    if m == 7:  # Multi-hue spray graffiti & colored stickers
        out = img_bgr.copy()
        for _ in range(int(rng.integers(2, 4))):
            pts = np.array([
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
            ], np.int32).reshape((-1, 1, 2))
            c = tuple(int(v) for v in rng.integers(20, 235, size=3))
            cv2.polylines(out, [pts], False, c, thickness=max(2, int(w * 0.06)))
        pw, ph = max(2, int(w * 0.16)), max(2, int(h * 0.16))
        px, py = int(rng.integers(0, max(1, w - pw))), int(rng.integers(0, max(1, h - ph)))
        scol = [(40, 175, 45), (180, 30, 185), (210, 185, 35), (30, 30, 32)][seed % 4]
        out[py:py + ph, px:px + pw] = scol
        return out

    if m == 8:  # Severe underexposure & vertical dusk gradient
        factor = float(rng.uniform(0.20, 0.38))
        out = img_bgr.astype(np.float32) * factor
        out = out * np.linspace(0.45, 1.0, h).reshape(h, 1, 1)
        out[:, :, 0] *= 1.12
        return np.clip(out, 0, 255).astype(np.uint8)

    if m == 9:  # Extreme backlight silhouette & corner solar flare
        out = img_bgr.astype(np.float32) * rng.uniform(0.25, 0.45)
        gx, gy = int(w * rng.uniform(0.15, 0.85)), int(h * rng.uniform(0.05, 0.40))
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
        flare = np.clip(1.0 - dist / (max(w, h) * 0.75), 0.0, 1.0) ** 1.6
        return np.clip(out + flare[:, :, np.newaxis] * 210.0, 0, 255).astype(np.uint8)

    if m == 10:  # Central headlight bloom & radial lens bokeh circles
        out = img_bgr.astype(np.float32)
        if seed % 2 == 0:
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2)
            r = max(4.0, min(w, h) * rng.uniform(0.24, 0.35))
            spot = np.clip(1.0 - dist / r, 0.0, 1.0) ** 1.3
            out += spot[:, :, np.newaxis] * 220.0
        else:
            for _ in range(3):
                cx, cy = int(w * rng.uniform(0.2, 0.8)), int(h * rng.uniform(0.2, 0.8))
                r = max(3, int(min(w, h) * rng.uniform(0.14, 0.26)))
                ov = out.copy()
                cv2.circle(ov, (cx, cy), r, (235, 235, 235), -1)
                out = 0.65 * out + 0.35 * ov
        return np.clip(out, 0, 255).astype(np.uint8)

    if m == 11:  # Dark storm rain & rain streaks
        scale = 0.45 if (seed % 2 == 0) else 0.85
        out = img_bgr.astype(np.float32) * scale
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(14):
            x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, max(1, int(h * 0.65))))
            cv2.line(mask, (x1, y1), (min(w - 1, x1 + max(2, w // 10)), min(h - 1, y1 + max(3, h // 4))), 1.0, 1)
        out += cv2.GaussianBlur(mask, (3, 3), 0.5)[:, :, np.newaxis] * 65.0
        return np.clip(out, 0, 255).astype(np.uint8)

    if m == 12:  # Fog OR heavy snow slush splatters
        if seed % 2 == 0:
            fog_lvl = float(rng.uniform(0.35, 0.48))
            fog = np.full((h, w, 3), 192.0, dtype=np.float32)
            return np.clip(img_bgr.astype(np.float32) * (1.0 - fog_lvl) + fog * fog_lvl, 0, 255).astype(np.uint8)
        out = img_bgr.copy()
        for _ in range(int(rng.integers(6, 11))):
            cx, cy = int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)
            r = max(2, int(rng.uniform(0.06, 0.14) * min(w, h)))
            ov = out.copy()
            cv2.circle(ov, (cx, cy), r, (230, 230, 230), -1)
            cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
        return out

    if m == 13:  # Mud grime spray
        mud_mask = (np.linspace(0.0, 1.0, h) ** 1.8)[:, np.newaxis]
        mud_mask = np.repeat(mud_mask, w, axis=1)
        mud_mask = np.clip(mud_mask * rng.uniform(0.65, 1.35, (h, w)), 0.0, 1.0)[:, :, np.newaxis]
        mud_color = np.array([32.0, 68.0, 96.0], dtype=np.float32)
        return np.clip(img_bgr.astype(np.float32) * (1.0 - mud_mask * 0.72) + mud_color * (mud_mask * 0.72), 0, 255).astype(np.uint8)

    if m == 14:  # Directional motion blur + chromatic ISO noise
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        out = cv2.filter2D(img_bgr, -1, k).astype(np.float32)
        noise = rng.normal(0, float(rng.uniform(16.0, 26.0)), (h, w, 3)).astype(np.float32)
        return np.clip(out + noise, 0, 255).astype(np.uint8)

    # m == 15: Salt-and-pepper + horizontal scanlines OR 16x16/20x20 pixelation
    if seed % 2 == 0:
        out = img_bgr.copy()
        out[rng.random((h, w)) < 0.07] = 255
        out[rng.random((h, w)) < 0.07] = 0
        out[::4, :] = (out[::4, :].astype(np.float32) * 0.35).astype(np.uint8)
        return out
    sz = 16 if (seed % 4 == 1) else 20
    tiny = cv2.resize(img_bgr, (sz, sz), interpolation=cv2.INTER_AREA)
    return cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)


def generate_dual_regime_aug_branches(
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate balanced Pool M (mild) and Pool S (16-stress) branches preserving track parent indices."""
    mild_tasks: List[Tuple[int, int, int]] = []
    stress_tasks: List[Tuple[int, int, int]] = []

    for idx, lbl in enumerate(labels):
        c = int(lbl)
        if c == 0:
            for k in range(cfg.c0_mild_per_img):
                mild_tasks.append((idx, k, 50000 + idx * 10 + k))
            for k in range(cfg.c0_stress_per_img):
                stress_tasks.append((idx, (idx * 3 + k) % 16, 90000 + idx * 20 + k))
        else:
            if idx % cfg.other_mild_stride == 0:
                mild_tasks.append((idx, (idx // cfg.other_mild_stride) % 5, 50000 + idx * 10))
            if idx % cfg.other_stress_stride == 0:
                stress_tasks.append((idx, (idx // cfg.other_stress_stride) % 16, 90000 + idx * 20))

    def _run_mild(task: Tuple[int, int, int]):
        oi, md, sd = task
        return extract_all_branches(apply_mild_variation(images[oi], md, sd, label=int(labels[oi])), spread_thresh, cfg)

    def _run_stress(task: Tuple[int, int, int]):
        oi, md, sd = task
        return extract_all_branches(apply_stress_variation(images[oi], md, sd), spread_thresh, cfg)

    res_m = Parallel(n_jobs=6, batch_size=32)(delayed(_run_mild)(t) for t in mild_tasks)
    res_s = Parallel(n_jobs=6, batch_size=32)(delayed(_run_stress)(t) for t in stress_tasks)

    keys = list(res_m[0].keys())
    br_mild = {k: np.array([it[k] for it in res_m], dtype=np.float32) for k in keys}
    y_mild = np.array([int(labels[t[0]]) for t in mild_tasks], dtype=np.int64)
    pidx_mild = np.array([t[0] for t in mild_tasks], dtype=np.int64)

    br_stress = {k: np.array([it[k] for it in res_s], dtype=np.float32) for k in keys}
    y_stress = np.array([int(labels[t[0]]) for t in stress_tasks], dtype=np.int64)
    pidx_stress = np.array([t[0] for t in stress_tasks], dtype=np.int64)

    return br_mild, y_mild, pidx_mild, br_stress, y_stress, pidx_stress

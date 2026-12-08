"""
Dual-Regime Physical Augmentation Generator (Athena)
====================================================
Strictly isolated to active Training-Set folds, with N-class dynamic balancing:
  - Pool M (7 mild modes): affine/scale/crop/padding, color cast, motion blur,
    mild Gaussian blur + contrast compression (m=5), and tight-crop cool dusk (m=6),
    plus config-driven horizontal flip on symmetric classes.
  - Pool S (16 physical street/sensor stress modes + optional plug-in hooks).
  - Pool T (5 targeted Bokeh/UltraDark/Haze stress modes).
"""

from typing import Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from joblib import Parallel, delayed

from src.config import PipelineConfig
from src.features import extract_all_features

# Plug-in registry for adding extra domain corruptions without touching core loops
EXTRA_STRESS_FNS: Dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {}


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


def apply_mild_variation(
    img_bgr: np.ndarray,
    mode: int,
    seed: int,
    label: int = -1,
    symmetric_classes: Iterable[int] = (3, 4),
) -> np.ndarray:
    """Apply label-preserving geometric, blur/haze compression, or cool/warm tint jitter."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    m = mode % 7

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
    elif m == 4:
        k = np.eye(3, dtype=np.float32) / 3.0
        out = cv2.filter2D(img_bgr, -1, k)
    elif m == 5:
        blurred = cv2.GaussianBlur(img_bgr, (3, 3), 0.9).astype(np.float32)
        mean_val = float(np.mean(blurred))
        out = np.clip(0.78 * blurred + 0.22 * mean_val, 0, 255).astype(np.uint8)
    else:
        dx, dy = max(1, int(w * 0.10)), max(1, int(h * 0.10))
        crop = img_bgr[dy:h - dy, dx:w - dx]
        base = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) if crop.size > 0 else img_bgr.copy()
        buf = base.astype(np.float32)
        buf[:, :, 0] *= 1.12
        buf[:, :, 2] *= 0.90
        out = np.clip(buf * 0.88, 0, 255).astype(np.uint8)

    if label in set(symmetric_classes) and (seed % 5 == 0):
        out = cv2.flip(out, 1)
    return out


def _stress_foliage(img_bgr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(4, 8))):
        cx, cy = int(w * rng.uniform(0.08, 0.92)), int(h * rng.uniform(0.05, 0.85))
        axes = (max(2, int(w * rng.uniform(0.08, 0.20))), max(2, int(h * rng.uniform(0.07, 0.18))))
        cv2.ellipse(mask, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, np.newaxis]
    leaf = np.array([float(rng.integers(15, 45)), float(rng.integers(85, 155)), float(rng.integers(20, 60))], dtype=np.float32)
    res = np.clip(img_bgr.astype(np.float32) * (1.0 - mask) + leaf * mask, 0, 255).astype(np.uint8)
    cv2.line(
        res,
        (0, int(h * rng.uniform(0.1, 0.4))),
        (int(w * rng.uniform(0.5, 0.9)), int(h * rng.uniform(0.0, 0.3))),
        (25, 48, 68),
        max(1, min(w, h) // 20),
    )
    return res


def _stress_occlusions(img_bgr: np.ndarray, mode: int, seed: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()

    if mode == 3:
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

    if mode == 4:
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

    if mode == 5:
        if seed % 4 != 3:
            f0, f1 = rng.uniform(0.27, 0.34), rng.uniform(0.66, 0.73)
            cols = [(45, 45, 45), (205, 205, 205), (30, 30, 32), (20, 20, 180)]
            out[int(h * f0):int(h * f1), int(w * f0):int(w * f1)] = cols[seed % 4]
        else:
            pts = np.array([
                [int(w * rng.uniform(0.2, 0.5)), int(h * rng.uniform(0.15, 0.4))],
                [int(w * rng.uniform(0.5, 0.8)), int(h * rng.uniform(0.2, 0.5))],
                [int(w * rng.uniform(0.5, 0.85)), int(h * rng.uniform(0.5, 0.85))],
                [int(w * rng.uniform(0.15, 0.5)), int(h * rng.uniform(0.5, 0.8))],
            ], np.int32)
            cv2.fillPoly(out, [pts], (30, 30, 32))
        return out

    if mode == 6:
        if seed % 2 == 0:
            c1 = tuple(int(c) for c in rng.integers(35, 75, size=3))
            c2 = tuple(int(c) for c in rng.integers(35, 75, size=3))
            out[:int(h * 0.42), :int(w * 0.42)] = c1
            out[int(h * 0.58):, int(w * 0.58):] = c2
        else:
            pt1, pt2 = (0, int(h * rng.uniform(0.12, 0.35))), (w, int(h * rng.uniform(0.65, 0.88)))
            col = tuple(int(c) for c in rng.integers(45, 85, size=3))
            cv2.line(out, pt1, pt2, col, max(3, int(min(w, h) * rng.uniform(0.18, 0.26))))
        return out

    # mode == 7: graffiti & stickers
    for _ in range(int(rng.integers(2, 4))):
        pts = np.array([[int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)] for _ in range(3)], np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], False, tuple(int(v) for v in rng.integers(20, 235, size=3)), thickness=max(2, int(w * 0.06)))
    pw, ph = max(2, int(w * 0.16)), max(2, int(h * 0.16))
    px, py = int(rng.integers(0, max(1, w - pw))), int(rng.integers(0, max(1, h - ph)))
    out[py:py + ph, px:px + pw] = [(40, 175, 45), (180, 30, 185), (210, 185, 35), (30, 30, 32)][seed % 4]
    return out


def _stress_lighting_and_weather(img_bgr: np.ndarray, mode: int, seed: int, rng: np.random.Generator) -> np.ndarray:
    h, w = img_bgr.shape[:2]

    if mode == 8:
        out = img_bgr.astype(np.float32) * float(rng.uniform(0.20, 0.38)) * np.linspace(0.45, 1.0, h).reshape(h, 1, 1)
        out[:, :, 0] *= 1.12
        return np.clip(out, 0, 255).astype(np.uint8)

    if mode == 9:
        out = img_bgr.astype(np.float32) * float(rng.uniform(0.25, 0.45))
        gx, gy = int(w * rng.uniform(0.15, 0.85)), int(h * rng.uniform(0.05, 0.40))
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)
        flare = np.clip(1.0 - dist / (max(w, h) * 0.75), 0.0, 1.0) ** 1.6
        return np.clip(out + flare[:, :, np.newaxis] * 210.0, 0, 255).astype(np.uint8)

    if mode == 10:
        out = img_bgr.astype(np.float32)
        if seed % 2 == 0:
            yy, xx = np.ogrid[:h, :w]
            dist = np.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2)
            r = max(4.0, min(w, h) * float(rng.uniform(0.24, 0.35)))
            out += (np.clip(1.0 - dist / r, 0.0, 1.0) ** 1.3)[:, :, np.newaxis] * 220.0
        else:
            for _ in range(3):
                ov = out.copy()
                cv2.circle(ov, (int(w * rng.uniform(0.2, 0.8)), int(h * rng.uniform(0.2, 0.8))), max(3, int(min(w, h) * rng.uniform(0.14, 0.26))), (235, 235, 235), -1)
                out = 0.65 * out + 0.35 * ov
        return np.clip(out, 0, 255).astype(np.uint8)

    if mode == 11:
        out = img_bgr.astype(np.float32) * (0.45 if (seed % 2 == 0) else 0.85)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(14):
            x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, max(1, int(h * 0.65))))
            cv2.line(mask, (x1, y1), (min(w - 1, x1 + max(2, w // 10)), min(h - 1, y1 + max(3, h // 4))), 1.0, 1)
        return np.clip(out + cv2.GaussianBlur(mask, (3, 3), 0.5)[:, :, np.newaxis] * 65.0, 0, 255).astype(np.uint8)

    if mode == 12:
        if seed % 2 == 0:
            fog_lvl = float(rng.uniform(0.35, 0.48))
            return np.clip(img_bgr.astype(np.float32) * (1.0 - fog_lvl) + 192.0 * fog_lvl, 0, 255).astype(np.uint8)
        out = img_bgr.copy()
        for _ in range(int(rng.integers(6, 11))):
            ov = out.copy()
            cv2.circle(ov, (int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)), max(2, int(rng.uniform(0.06, 0.14) * min(w, h))), (230, 230, 230), -1)
            cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
        return out

    # mode == 13: mud grime
    mud_m = np.clip(np.repeat((np.linspace(0.0, 1.0, h) ** 1.8)[:, np.newaxis], w, axis=1) * rng.uniform(0.65, 1.35, (h, w)), 0.0, 1.0)[:, :, np.newaxis]
    mud_col = np.array([32.0, 68.0, 96.0], dtype=np.float32)
    return np.clip(img_bgr.astype(np.float32) * (1.0 - mud_m * 0.72) + mud_col * (mud_m * 0.72), 0, 255).astype(np.uint8)


def apply_stress_variation(img_bgr: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Apply 1 of 16 realistic street, occlusion, lighting, weather, and sensor corruptions."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    m = mode % 16

    if m == 0:
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        sw, sh = int(w * rng.uniform(0.18, 0.30)), int(h * rng.uniform(0.07, 0.14))
        dst = np.float32([[sw, sh], [w, 0], [sw, h - sh], [w, h]]) if (seed % 2 == 0) else np.float32([[0, 0], [w - sw, sh], [0, h], [w - sw, h - sh]])
        return cv2.warpPerspective(img_bgr, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)
    if m == 1:
        return _stress_foliage(img_bgr, rng)
    if m == 2:
        res = _stress_foliage(img_bgr, np.random.default_rng(seed + 7))
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        return cv2.filter2D(res, -1, k)
    if 3 <= m <= 7:
        return _stress_occlusions(img_bgr, m, seed, rng)
    if 8 <= m <= 13:
        return _stress_lighting_and_weather(img_bgr, m, seed, rng)
    if m == 14:
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        noise = rng.normal(0, float(rng.uniform(16.0, 26.0)), (h, w, 3)).astype(np.float32)
        return np.clip(cv2.filter2D(img_bgr, -1, k).astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if seed % 2 == 0:
        out = img_bgr.copy()
        out[rng.random((h, w)) < 0.07] = 255
        out[rng.random((h, w)) < 0.07] = 0
        out[::4, :] = (out[::4, :].astype(np.float32) * 0.35).astype(np.uint8)
        return out
    sz = 16 if (seed % 4 == 1) else 20
    return cv2.resize(cv2.resize(img_bgr, (sz, sz), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_NEAREST)


def identify_rare_classes(labels: np.ndarray, rare_ratio: float = 0.35, extra_rare: Iterable[int] = ()) -> set:
    """Detect minority classes dynamically for balanced mild/stress oversampling."""
    vals, cnts = np.unique(labels, return_counts=True)
    rare = set(int(c) for c in extra_rare)
    if len(cnts) > 0:
        max_cnt = int(np.max(cnts))
        rare.update(int(c) for c, n in zip(vals, cnts) if int(n) < rare_ratio * max_cnt)
    return rare


def _majority_class(labels: np.ndarray) -> int:
    vals, cnts = np.unique(labels, return_counts=True)
    return int(vals[int(np.argmax(cnts))]) if len(vals) > 0 else 1


def generate_dual_regime_aug_branches(
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
    indices: Optional[Iterable[int]] = None,
    rare_classes: Optional[set] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate Pool M (mild) and Pool S (16-stress) features dynamically across any N classes."""
    sym_classes = tuple(getattr(cfg, "symmetric_classes", (3, 4)))
    if rare_classes is None:
        rare_classes = identify_rare_classes(
            labels,
            getattr(cfg, "rare_class_ratio", 0.35),
            getattr(cfg, "extra_rare_classes", ()),
        )
    idx_list = list(range(len(images))) if indices is None else [int(i) for i in indices]

    mild_tasks: List[Tuple[int, int, int]] = []
    stress_tasks: List[Tuple[int, int, int]] = []

    n_stress_modes = 16 + len(EXTRA_STRESS_FNS)
    extra_fns = list(EXTRA_STRESS_FNS.values())

    for idx in idx_list:
        c = int(labels[idx])
        if c in rare_classes:
            for k in range(cfg.c0_mild_per_img):
                mild_tasks.append((idx, k, 50000 + idx * 10 + k))
            for k in range(cfg.c0_stress_per_img):
                stress_tasks.append((idx, (idx * 3 + k) % n_stress_modes, 90000 + idx * 20 + k))
        else:
            if idx % cfg.other_mild_stride == 0:
                mild_tasks.append((idx, (idx // cfg.other_mild_stride) % 7, 50000 + idx * 10))
            if idx % cfg.other_stress_mod != 2:
                stress_tasks.append((idx, idx % n_stress_modes, 90000 + idx * 20))

    def _run_mild(task: Tuple[int, int, int]):
        cv2.setNumThreads(1)
        oi, md, sd = task
        aug = apply_mild_variation(images[oi], md, sd, label=int(labels[oi]), symmetric_classes=sym_classes)
        return extract_all_features(aug, spread_thresh, cfg)

    def _run_stress(task: Tuple[int, int, int]):
        cv2.setNumThreads(1)
        oi, md, sd = task
        if md < 16:
            aug = apply_stress_variation(images[oi], md, sd)
        else:
            aug = extra_fns[md - 16](images[oi], np.random.default_rng(sd))
        return extract_all_features(aug, spread_thresh, cfg)

    res_m = Parallel(n_jobs=6, batch_size=32)(delayed(_run_mild)(t) for t in mild_tasks)
    res_s = Parallel(n_jobs=6, batch_size=32)(delayed(_run_stress)(t) for t in stress_tasks)

    keys = list(res_m[0].keys()) if res_m else (list(res_s[0].keys()) if res_s else [])
    br_mild = {k: np.array([it[k] for it in res_m], dtype=np.float32) for k in keys} if res_m else {}
    y_mild = np.array([int(labels[t[0]]) for t in mild_tasks], dtype=np.int64)
    pidx_mild = np.array([t[0] for t in mild_tasks], dtype=np.int64)

    br_stress = {k: np.array([it[k] for it in res_s], dtype=np.float32) for k in keys} if res_s else {}
    y_stress = np.array([int(labels[t[0]]) for t in stress_tasks], dtype=np.int64)
    pidx_stress = np.array([t[0] for t in stress_tasks], dtype=np.int64)
    return br_mild, y_mild, pidx_mild, br_stress, y_stress, pidx_stress


def apply_bokeh_dark_haze_variation(img_bgr: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Realistic Bokeh-glare, starburst veil, ultra-dark dynamic range collapse, haze, shards, and rain."""
    rng = np.random.default_rng(seed)
    h, w = img_bgr.shape[:2]
    m = mode % 5
    f = img_bgr.astype(np.float32)

    if m == 0:
        out = f * float(rng.uniform(0.55, 0.90))
        for _ in range(int(rng.integers(3, 8))):
            cx, cy = int(w * rng.uniform(0.08, 0.92)), int(h * rng.uniform(0.08, 0.92))
            rad = max(4, int(min(w, h) * rng.uniform(0.16, 0.34)))
            ov = np.zeros_like(out)
            val = float(rng.uniform(210.0, 255.0))
            cv2.circle(ov, (cx, cy), rad, (val, val, val), -1)
            out = np.clip(out + ov * float(rng.uniform(0.16, 0.36)), 0, 255)
            if rng.random() < 0.45:
                arm = max(2, rad // 3)
                cv2.line(out, (cx - arm, cy), (cx + arm, cy), (255, 255, 255), 1)
                cv2.line(out, (cx, cy - arm), (cx, cy + arm), (255, 255, 255), 1)
        return np.clip(out, 0, 255).astype(np.uint8)

    if m == 1:
        out = f * float(rng.uniform(0.06, 0.18))
        out[:, :, 0] *= float(rng.uniform(0.95, 1.15))
        return np.clip(out + rng.normal(0, 1.8, (h, w, 3)), 0, 255).astype(np.uint8)

    if m == 2:
        veil = float(rng.uniform(140.0, 225.0))
        keep = float(rng.uniform(0.18, 0.38))
        return np.clip(f * keep + veil * (1.0 - keep), 0, 255).astype(np.uint8)

    if m == 3:
        out = img_bgr.copy()
        n_pts = int(rng.integers(3, 6))
        pts = np.array([[int(w * rng.uniform(0.05, 0.95)), int(h * rng.uniform(0.05, 0.95))] for _ in range(n_pts)], np.int32)
        shade = int(rng.integers(15, 70))
        cv2.fillPoly(out, [pts], (shade, shade, shade))
        if rng.random() < 0.5:
            x1, y1 = int(w * rng.uniform(0.0, 0.5)), int(h * rng.uniform(0.0, 0.5))
            cv2.line(out, (x1, y1), (min(w - 1, x1 + w // 2), min(h - 1, y1 + h // 2)), (18, 18, 18), max(1, min(w, h) // 18))
        return out

    out = f * float(rng.uniform(0.35, 0.85))
    mask = np.zeros((h, w), dtype=np.float32)
    for _ in range(int(rng.integers(8, 16))):
        x1, y1 = int(rng.integers(0, w)), int(rng.integers(0, h))
        dx, dy = int(rng.integers(max(2, w // 10), max(3, w // 4))), int(rng.integers(max(3, h // 6), max(4, h // 3)))
        cv2.line(mask, (x1, y1), (min(w - 1, x1 + dx), min(h - 1, y1 + dy)), 1.0, max(1, min(w, h) // 24))
    return np.clip(out + cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, None] * 175.0, 0, 255).astype(np.uint8)


def generate_targeted_stress_pool(
    images: List[np.ndarray],
    labels: np.ndarray,
    spread_thresh: float,
    cfg: PipelineConfig,
    indices: Optional[Iterable[int]] = None,
    rare_classes: Optional[set] = None,
    majority_cls: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Generate targeted Bokeh-glare / ultra-dark / haze stress features dynamically for N classes."""
    if rare_classes is None:
        rare_classes = identify_rare_classes(
            labels,
            getattr(cfg, "rare_class_ratio", 0.35),
            getattr(cfg, "extra_rare_classes", ()),
        )
    if majority_cls is None:
        majority_cls = _majority_class(labels)
    idx_list = list(range(len(images))) if indices is None else [int(i) for i in indices]

    tasks: List[Tuple[int, int, int]] = []
    for idx in idx_list:
        c = int(labels[idx])
        if c in rare_classes:
            n_rep = cfg.p4_target_c0_rep
        elif c == majority_cls:
            n_rep = 1 if (idx % 2 == 0) else 0
        else:
            n_rep = 1
        for k in range(n_rep):
            tasks.append((idx, (idx + k * 2) % 5, 190000 + idx * 10 + k))

    def _run_tgt(t: Tuple[int, int, int]):
        cv2.setNumThreads(1)
        oi, md, sd = t
        return extract_all_features(apply_bokeh_dark_haze_variation(images[oi], md, sd), spread_thresh, cfg)

    res_t = Parallel(n_jobs=6, batch_size=32)(delayed(_run_tgt)(t) for t in tasks)
    keys = list(res_t[0].keys()) if res_t else []
    br_t = {k: np.array([it[k] for it in res_t], dtype=np.float32) for k in keys} if res_t else {}
    y_t = np.array([int(labels[t[0]]) for t in tasks], dtype=np.int64)
    pidx_t = np.array([t[0] for t in tasks], dtype=np.int64)
    return br_t, y_t, pidx_t

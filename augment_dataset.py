"""
model3/augment_dataset.py
================================================================================
Comprehensive 16-Mode Dual-Regime Augmentation Generator for Upgraded Model 3 (11,922 Dims):
  1. Mild / Scale / White-Balance / Moderate-Blur Pool (7 modes; 7x Class 0 + 33% C1-4):
     - Subtle +/- 4.5 deg affine rotations & translations
     - Scale / Margin Jitter (zoom-in 8%, tight 11% crop + cast, zoom-out 14%)
     - Cool shadow / Warm sunlight color-cast jitter
     - Mild camera blur & mild blur+contrast drop (boosts real-world & hard Class 0!)
  2. Stress / Occlusion / Severe Sensor Pool (16 modes; 12x Class 0 + 67% C1-4):
     - Perspective tilt, foliage, compound foliage+motion blur, urban poles/walls,
       half-sign barriers, cutouts, quadrant/diagonal slashes, graffiti/stickers,
       darkness/dusk, backlight flare, headlight bloom, rain, fog/snow, mud,
       motion+ISO noise, salt-pepper/scanline/low-res pixelation.

Outputs: data_cache/augmented_features_model3_v4.joblib
"""

import os
import pathlib
import sys
import tempfile
import time
import types
from typing import List, Tuple

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_TMP_DIR = PROJECT_ROOT / "data_cache" / "_train_tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(_TMP_DIR))
tempfile.tempdir = str(_TMP_DIR)

import cv2
import joblib
import numpy as np

import features
import preprocessing
import model3
model3.features = features
model3.preprocessing = preprocessing
sys.modules["model3.features"] = features
sys.modules["model3.preprocessing"] = preprocessing

from model3.cache_dataset import load_cached_dataset
from features import TOTAL_DIM, extract_features_model3
from preprocessing import load_image, preprocess_image

AUG_CACHE_FILE = PROJECT_ROOT / "data_cache" / "augmented_features_model3_v4.joblib"
AUG_VERSION = f"model3_v4_16modes_{TOTAL_DIM}dims"


def apply_mild_variation(img: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Scale, affine, mild blur/contrast, and white-balance lighting jitter without heavy occlusion."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    m = mode % 7
    if m == 0:
        ang = 4.5 if (seed % 2 == 0) else -4.5
        M = cv2.getRotationMatrix2D(center, ang, 1.0)
        M[0, 2] += 1.5 if (seed % 2 == 0) else -1.5
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif m == 1:
        dx, dy = max(1, int(w * 0.08)), max(1, int(h * 0.08))
        crop = img[dy:h - dy, dx:w - dx]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) if crop.size > 0 else img
    elif m == 2:
        pad = max(2, int(max(w, h) * 0.14))
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return cv2.resize(padded, (w, h), interpolation=cv2.INTER_AREA)
    elif m == 3:
        out = img.astype(np.float32)
        if seed % 2 == 0:
            out[:, :, 0] *= 1.18
            out[:, :, 2] *= 0.85
        else:
            out[:, :, 2] *= 1.15
            out[:, :, 0] *= 0.88
        return np.clip(out, 0, 255).astype(np.uint8)
    elif m == 4:
        k = np.eye(3, dtype=np.float32) / 3.0
        return cv2.filter2D(img, -1, k)
    elif m == 5:
        # Mild blur + slight contrast compression (mimics soft telephoto/hazy GTSRB hard frames)
        blurred = cv2.GaussianBlur(img, (3, 3), 0.9).astype(np.float32)
        mean_val = float(np.mean(blurred))
        out = 0.78 * blurred + 0.22 * mean_val
        return np.clip(out, 0, 255).astype(np.uint8)
    else:
        # Slight perspective/tight crop + cool dusk tint (rescues real-world Class 0 & low-res)
        dx, dy = max(1, int(w * 0.10)), max(1, int(h * 0.10))
        crop = img[dy:h - dy, dx:w - dx]
        base = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) if crop.size > 0 else img.copy()
        out = base.astype(np.float32)
        out[:, :, 0] *= 1.12
        out[:, :, 2] *= 0.90
        return np.clip(out * 0.88, 0, 255).astype(np.uint8)


def apply_stress_variation(img: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """16-mode physical occlusion, urban barrier, severe lighting, weather & sensor corruption."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    m = mode % 16

    if m == 0:  # Perspective tilt (18-30 deg)
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        sw = int(w * rng.uniform(0.18, 0.30))
        sh = int(h * rng.uniform(0.07, 0.14))
        if seed % 2 == 0:
            dst = np.float32([[sw, sh], [w, 0], [sw, h - sh], [w, h]])
        else:
            dst = np.float32([[0, 0], [w - sw, sh], [0, h], [w - sw, h - sh]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)

    elif m == 1:  # Roadside foliage + dark branches
        out = img.copy().astype(np.float32)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(int(rng.integers(4, 8))):
            cx = int(w * rng.uniform(0.08, 0.92))
            cy = int(h * rng.uniform(0.05, 0.85))
            axes = (max(2, int(w * rng.uniform(0.08, 0.20))), max(2, int(h * rng.uniform(0.07, 0.18))))
            cv2.ellipse(mask, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, np.newaxis]
        leaf = np.array([float(rng.integers(15, 45)), float(rng.integers(85, 155)), float(rng.integers(20, 60))], dtype=np.float32)
        res = np.clip(out * (1.0 - mask) + leaf * mask, 0, 255).astype(np.uint8)
        cv2.line(res, (0, int(h * rng.uniform(0.1, 0.4))), (int(w * rng.uniform(0.5, 0.9)), int(h * rng.uniform(0.0, 0.3))), (25, 48, 68), max(1, min(w, h) // 20))
        return res

    elif m == 2:  # Compound foliage + directional motion blur
        res = apply_stress_variation(img, 1, seed + 7)
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        return cv2.filter2D(res, -1, k)

    elif m == 3:  # Urban concrete edge / metal pole
        out = img.copy()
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

    elif m == 4:  # Half-sign barrier occlusion
        out = img.copy()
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

    elif m == 5:  # Center/off-center box cutouts & polygon shards
        out = img.copy()
        if seed % 4 != 3:
            f0 = rng.uniform(0.27, 0.34)
            f1 = rng.uniform(0.66, 0.73)
            bx0, bx1 = int(w * f0), int(w * f1)
            by0, by1 = int(h * f0), int(h * f1)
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

    elif m == 6:  # Dual opposing quadrant cutouts OR diagonal barrier slash
        out = img.copy()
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

    elif m == 7:  # Multi-hue spray graffiti & stickers
        out = img.copy()
        for _ in range(int(rng.integers(2, 4))):
            pts = np.array([
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
                [int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)],
            ], np.int32).reshape((-1, 1, 2))
            c = tuple(int(v) for v in rng.integers(20, 235, size=3))
            cv2.polylines(out, [pts], False, c, thickness=max(2, int(w * 0.06)))
        pw, ph = max(2, int(w * 0.16)), max(2, int(h * 0.16))
        px = int(rng.integers(0, max(1, w - pw)))
        py = int(rng.integers(0, max(1, h - ph)))
        scol = [(40, 175, 45), (180, 30, 185), (210, 185, 35), (30, 30, 32)][seed % 4]
        out[py:py + ph, px:px + pw] = scol
        return out

    elif m == 8:  # Severe underexposure & vertical dusk shadow gradient
        factor = float(rng.uniform(0.20, 0.38))
        out = img.astype(np.float32) * factor
        grad = np.linspace(0.45, 1.0, h).reshape(h, 1, 1)
        out = out * grad
        out[:, :, 0] *= 1.12
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 9:  # Extreme backlight silhouette & corner solar flare
        out = img.astype(np.float32) * rng.uniform(0.25, 0.45)
        gx = int(w * rng.uniform(0.15, 0.85))
        gy = int(h * rng.uniform(0.05, 0.40))
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - gx) ** 2 + (Y - gy) ** 2)
        flare = np.clip(1.0 - dist / (max(w, h) * 0.75), 0.0, 1.0) ** 1.6
        out = out + flare[:, :, np.newaxis] * 210.0
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 10:  # Central headlight bloom & radial lens bokeh circles
        out = img.astype(np.float32)
        if seed % 2 == 0:
            Y, X = np.ogrid[:h, :w]
            dist = np.sqrt((X - w * 0.5) ** 2 + (Y - h * 0.5) ** 2)
            r = max(4.0, min(w, h) * rng.uniform(0.24, 0.35))
            spot = np.clip(1.0 - dist / r, 0.0, 1.0) ** 1.3
            out += spot[:, :, np.newaxis] * 220.0
        else:
            for _ in range(3):
                cx = int(w * rng.uniform(0.2, 0.8))
                cy = int(h * rng.uniform(0.2, 0.8))
                r = max(3, int(min(w, h) * rng.uniform(0.14, 0.26)))
                ov = out.copy()
                cv2.circle(ov, (cx, cy), r, (235, 235, 235), -1)
                out = 0.65 * out + 0.35 * ov
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 11:  # Rain streaks & dark storm rain
        scale = 0.45 if (seed % 2 == 0) else 0.85
        out = img.astype(np.float32) * scale
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(14):
            x1 = int(rng.integers(0, w))
            y1 = int(rng.integers(0, max(1, int(h * 0.65))))
            cv2.line(mask, (x1, y1), (min(w - 1, x1 + max(2, w // 10)), min(h - 1, y1 + max(3, h // 4))), 1.0, 1)
        out += cv2.GaussianBlur(mask, (3, 3), 0.5)[:, :, np.newaxis] * 65.0
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 12:  # Fog OR heavy snow slush splatters
        if seed % 2 == 0:
            fog_lvl = float(rng.uniform(0.35, 0.48))
            fog = np.full((h, w, 3), 192.0, dtype=np.float32)
            return np.clip(img.astype(np.float32) * (1.0 - fog_lvl) + fog * fog_lvl, 0, 255).astype(np.uint8)
        else:
            out = img.copy()
            for _ in range(int(rng.integers(6, 11))):
                cx = int(rng.uniform(0.1, 0.9) * w)
                cy = int(rng.uniform(0.1, 0.9) * h)
                r = max(2, int(rng.uniform(0.06, 0.14) * min(w, h)))
                ov = out.copy()
                cv2.circle(ov, (cx, cy), r, (230, 230, 230), -1)
                cv2.addWeighted(ov, 0.78, out, 0.22, 0, out)
            return out

    elif m == 13:  # Mud grime spray
        mud_mask = np.linspace(0.0, 1.0, h) ** 1.8
        mud_mask = np.repeat(mud_mask[:, np.newaxis], w, axis=1)
        noise = rng.uniform(0.65, 1.35, (h, w))
        mud_mask = np.clip(mud_mask * noise, 0.0, 1.0)[:, :, np.newaxis]
        mud_color = np.array([32.0, 68.0, 96.0], dtype=np.float32)
        return np.clip(img.astype(np.float32) * (1.0 - mud_mask * 0.72) + mud_color * (mud_mask * 0.72), 0, 255).astype(np.uint8)

    elif m == 14:  # Directional motion blur + chromatic ISO noise
        ks = 7 if min(w, h) < 40 else 9
        k = np.zeros((ks, ks), dtype=np.float32)
        k[ks // 2, :] = 1.0 / ks
        out = cv2.filter2D(img, -1, k).astype(np.float32)
        noise = rng.normal(0, float(rng.uniform(16.0, 26.0)), (h, w, 3)).astype(np.float32)
        return np.clip(out + noise, 0, 255).astype(np.uint8)

    else:  # Salt-and-pepper + horizontal scanline dropout OR 16x16/20x20 low-res pixelation
        if seed % 2 == 0:
            out = img.copy()
            ms = rng.random((h, w)) < 0.07
            mp = rng.random((h, w)) < 0.07
            out[ms] = 255
            out[mp] = 0
            out[::4, :] = (out[::4, :].astype(np.float32) * 0.35).astype(np.uint8)
            return out
        else:
            sz = 16 if (seed % 4 == 1) else 20
            tiny = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)
            return cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)


def _process_one_sample(item: Tuple[int, str, int]) -> Tuple[List, List]:
    cv2.setNumThreads(1)
    idx, rel_path, label = item
    img = load_image(str(PROJECT_ROOT / rel_path))
    if img is None:
        return [], []

    mild_res, stress_res = [], []
    if label == 0:
        for k in range(7):
            aug_m = apply_mild_variation(img, k, idx * 10 + k)
            mild_res.append((idx, extract_features_model3(preprocess_image(aug_m)), 0))
        for k in range(12):
            aug_s = apply_stress_variation(img, (idx * 3 + k) % 16, idx * 100 + k)
            stress_res.append((idx, extract_features_model3(preprocess_image(aug_s)), 0))
    else:
        if idx % 3 == 0:
            aug_m = apply_mild_variation(img, (idx // 3) % 7, idx * 10)
            mild_res.append((idx, extract_features_model3(preprocess_image(aug_m)), label))
        if idx % 3 != 2:
            aug_s = apply_stress_variation(img, idx % 16, idx * 100)
            stress_res.append((idx, extract_features_model3(preprocess_image(aug_s)), label))

    return mild_res, stress_res


def build_and_cache_augmented_dataset(force: bool = False):
    if AUG_CACHE_FILE.is_file() and not force:
        payload = joblib.load(AUG_CACHE_FILE)
        if (
            payload.get("n_features") == TOTAL_DIM
            and payload.get("version") == AUG_VERSION
            and "X_mild" in payload
        ):
            print(f"[AUG-CACHE] Found up-to-date Model 3 v4 aug cache at: {AUG_CACHE_FILE}")
            return payload
        print("[AUG-CACHE] Rebuilding Model 3 v4 16-mode dual-regime augmentation cache...")

    AUG_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    total = len(filenames)

    print("=" * 80)
    print(f"MODEL 3 v4: GENERATING DUAL-REGIME AUGMENTATIONS ({TOTAL_DIM} DIMS)")
    print("=" * 80)

    items = [(i, filenames[i], int(y[i])) for i in range(total)]
    t0 = time.time()
    batch_results = joblib.Parallel(n_jobs=-1, batch_size=32)(
        joblib.delayed(_process_one_sample)(item) for item in items
    )

    mild_flat = [r for pair in batch_results for r in pair[0]]
    stress_flat = [r for pair in batch_results for r in pair[1]]

    payload = {
        "X_mild": np.vstack([r[1] for r in mild_flat]).astype(np.float32),
        "y_mild": np.array([r[2] for r in mild_flat], dtype=np.int64),
        "pidx_mild": np.array([r[0] for r in mild_flat], dtype=np.int64),
        "X_aug": np.vstack([r[1] for r in stress_flat]).astype(np.float32),
        "y_aug": np.array([r[2] for r in stress_flat], dtype=np.int64),
        "parent_indices": np.array([r[0] for r in stress_flat], dtype=np.int64),
        "n_samples": len(mild_flat) + len(stress_flat),
        "n_features": TOTAL_DIM,
        "version": AUG_VERSION,
        "time_seconds": time.time() - t0,
    }

    joblib.dump(payload, AUG_CACHE_FILE, compress=3)
    print(f"[AUG-CACHE] Done in {payload['time_seconds']:.1f}s! Mild={len(mild_flat)}, Stress={len(stress_flat)}")
    return payload


if __name__ == "__main__":
    build_and_cache_augmented_dataset(force=True)

"""
model3/augment_dataset.py
================================================================================
Dual-Regime Balanced Augmentation Generator for Model 3 (6,267 Dimensions):
Generates TWO complementary, strictly Training-Set-isolated augmentation pools:
  1. Mild / Scale / White-Balance Pool (for Branch A & Stage-2 Binary Specialist):
     - Subtle +/- 4 deg affine rotations & translations
     - Scale / Margin Jitter (zoom-in 0.88x and zoom-out 1.14x to bridge GTSRB vs street margins)
     - Cool shadow / Warm sunlight color-cast jitter
     - Mild camera blur
  2. Stress / Occlusion / Urban Pool (ALL 5 classes INCLUDING Class 0 balanced!):
     - Tree foliage + brown branches
     - Concrete building walls, overhangs & mounting poles
     - Colored stickers & spray graffiti overlays
     - Windshield rain streaks, dense fog/mist, night/tunnel shadow, sun glare, ISO noise
     - 18-deg oblique perspective tilts & low-res distance scaling

Outputs: data_cache/augmented_features_model3.joblib
"""

import pathlib
import sys
import time
from typing import List, Tuple
import cv2
import joblib
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.cache_dataset import load_cached_dataset
from model3.features import TOTAL_DIM, extract_features_model3
from model3.preprocessing import load_image, preprocess_image

AUG_CACHE_FILE = PROJECT_ROOT / "data_cache" / "augmented_features_model3.joblib"


def apply_mild_variation(img: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Scale, affine, and white-balance lighting jitter without heavy occlusion."""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    m = mode % 5
    if m == 0:  # Subtle rotation + translation
        ang = 4.5 if (seed % 2 == 0) else -4.5
        M = cv2.getRotationMatrix2D(center, ang, 1.0)
        M[0, 2] += 1.5 if (seed % 2 == 0) else -1.5
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif m == 1:  # Tighter crop zoom-in (removes extra border padding)
        dx, dy = max(1, int(w * 0.08)), max(1, int(h * 0.08))
        crop = img[dy:h - dy, dx:w - dx]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR) if crop.size > 0 else img
    elif m == 2:  # Looser padding zoom-out (matches wider street crops)
        pad = max(2, int(max(w, h) * 0.14))
        padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        return cv2.resize(padded, (w, h), interpolation=cv2.INTER_AREA)
    elif m == 3:  # Cool/teal dusk tint or warm sunlight cast
        out = img.astype(np.float32)
        if seed % 2 == 0:
            out[:, :, 0] *= 1.18
            out[:, :, 2] *= 0.85
        else:
            out[:, :, 2] *= 1.15
            out[:, :, 0] *= 0.88
        return np.clip(out, 0, 255).astype(np.uint8)
    else:  # Mild motion blur
        k = np.eye(3, dtype=np.float32) / 3.0
        return cv2.filter2D(img, -1, k)


def apply_stress_variation(img: np.ndarray, mode: int, seed: int) -> np.ndarray:
    """Physical street occlusions, buildings, tree foliage, graffiti, weather & tilt."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    m = mode % 12

    if m == 0:  # Perspective tilt (18 deg)
        src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
        if seed % 2 == 0:
            dst = np.float32([[int(w * 0.18), int(h * 0.07)], [w, 0], [int(w * 0.18), int(h * 0.93)], [w, h]])
        else:
            dst = np.float32([[0, 0], [int(w * 0.82), int(h * 0.07)], [0, h], [int(w * 0.82), int(h * 0.93)]])
        return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)

    elif m in (1, 2):  # Roadside tree foliage + dark branch
        out = img.copy().astype(np.float32)
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(5):
            cx = int(w * rng.uniform(0.05, 0.95))
            cy = int(h * rng.uniform(0.02, 0.42))
            axes = (max(2, int(w * rng.uniform(0.09, 0.17))), max(2, int(h * rng.uniform(0.06, 0.12))))
            cv2.ellipse(mask, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.6)[:, :, np.newaxis]
        leaf = np.array([28.0, 110.0, 36.0], dtype=np.float32)
        res = np.clip(out * (1.0 - mask) + leaf * mask, 0, 255).astype(np.uint8)
        cv2.line(res, (0, int(h * 0.25)), (int(w * 0.55), 0), (25, 48, 68), max(1, min(w, h) // 20))
        return res

    elif m in (3, 4):  # Building wall, roof overhang, or metal pole occlusion
        out = img.copy()
        col = [(115, 118, 122), (80, 84, 90), (138, 134, 128)][seed % 3]
        side = seed % 4
        if side == 0:
            out[:, :max(2, int(w * 0.22))] = col
        elif side == 1:
            out[:, max(0, w - max(2, int(w * 0.22))):] = col
        elif side == 2:
            out[max(0, h - max(2, int(h * 0.18))):, :] = col
        else:
            pw = max(2, int(w * 0.12))
            px = int(w * 0.12) if (seed % 2 == 0) else int(w * 0.76)
            out[:, px:px + pw] = (75, 80, 85)
        return out

    elif m == 5:  # Colored sticker / graffiti cutout patch
        out = img.copy()
        pw, ph = max(2, int(w * 0.18)), max(2, int(h * 0.18))
        px = int(rng.integers(0, max(1, w - pw)))
        py = int(rng.integers(0, max(1, h - ph)))
        col = [(40, 175, 45), (175, 45, 165), (210, 185, 35), (30, 30, 32)][seed % 4]
        out[py:py + ph, px:px + pw] = col
        return out

    elif m == 6:  # Heavy rain streaks
        out = img.astype(np.float32) * 0.85
        mask = np.zeros((h, w), dtype=np.float32)
        for _ in range(14):
            x1 = int(rng.integers(0, w))
            y1 = int(rng.integers(0, max(1, int(h * 0.65))))
            cv2.line(mask, (x1, y1), (min(w - 1, x1 + max(2, w // 10)), min(h - 1, y1 + max(3, h // 4))), 1.0, 1)
        out += cv2.GaussianBlur(mask, (3, 3), 0.5)[:, :, np.newaxis] * 60.0
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 7:  # Dense fog / mist haze
        fog_lvl = 0.38
        fog = np.full((h, w, 3), 192.0, dtype=np.float32)
        return np.clip(img.astype(np.float32) * (1.0 - fog_lvl) + fog * fog_lvl, 0, 255).astype(np.uint8)

    elif m == 8:  # Dark dusk / tunnel underexposure
        out = img.astype(np.float32) * 0.42
        out[:, :, 0] *= 1.15
        return np.clip(out, 0, 255).astype(np.uint8)

    elif m == 9:  # Harsh specular sun glare
        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (w // 2, h // 3), (max(2, w // 3), max(2, h // 5)), 20, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (11, 11), 0)[:, :, np.newaxis]
        return np.clip(img.astype(np.float32) + mask * 85.0, 0, 255).astype(np.uint8)

    elif m == 10:  # Gaussian sensor noise
        noise = rng.normal(0, 20.0, (h, w, 3)).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    else:  # Scale zoom + distant low-res
        return apply_mild_variation(img, 1 if seed % 2 == 0 else 2, seed)


def _process_one_sample(item: Tuple[int, str, int]) -> Tuple[List, List]:
    idx, rel_path, label = item
    img = load_image(str(PROJECT_ROOT / rel_path))
    if img is None:
        return [], []

    mild_res, stress_res = [], []
    if label == 0:
        # Class 0 (Speed 20): 5 mild variations covering affine, zoom-in, zoom-out, tint, blur
        for k in range(5):
            aug_m = apply_mild_variation(img, k, idx * 10 + k)
            mild_res.append((idx, extract_features_model3(preprocess_image(aug_m)), 0))
        # Class 0: 6 physical stress variations covering foliage, walls, stickers, weather, tilt, scale
        for k in range(6):
            aug_s = apply_stress_variation(img, (idx + k) % 12, idx * 100 + k)
            stress_res.append((idx, extract_features_model3(preprocess_image(aug_s)), 0))
    else:
        if idx % 4 == 0:
            aug_m = apply_mild_variation(img, (idx // 4) % 5, idx * 10)
            mild_res.append((idx, extract_features_model3(preprocess_image(aug_m)), label))
        if idx % 2 == 0:
            aug_s = apply_stress_variation(img, (idx // 2) % 12, idx * 100)
            stress_res.append((idx, extract_features_model3(preprocess_image(aug_s)), label))

    return mild_res, stress_res


def build_and_cache_augmented_dataset(force: bool = False):
    if AUG_CACHE_FILE.is_file() and not force:
        payload = joblib.load(AUG_CACHE_FILE)
        if payload.get("n_features") == TOTAL_DIM and "X_mild" in payload:
            print(f"[AUG-CACHE] Found up-to-date Model 3 aug cache at: {AUG_CACHE_FILE}")
            return payload
        print("[AUG-CACHE] Rebuilding Model 3 dual-regime augmentation cache...")

    AUG_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    total = len(filenames)

    print("=" * 80)
    print(f"MODEL 3: GENERATING DUAL-REGIME AUGMENTATIONS ({TOTAL_DIM} DIMS)")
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
        "time_seconds": time.time() - t0,
    }

    joblib.dump(payload, AUG_CACHE_FILE, compress=3)
    print(f"[AUG-CACHE] Done in {payload['time_seconds']:.1f}s! Mild={len(mild_flat)}, Stress={len(stress_flat)}")
    return payload


if __name__ == "__main__":
    build_and_cache_augmented_dataset(force=True)

"""
Realistic Data Augmentation Generator (Task 3).
=================================================
Generates realistic image perturbations for training-fold augmentation:
  - Brightness / Gamma shifts
  - Gaussian & Motion blur
  - Small specular glare blobs
  - Partial edge occlusion
  - Small affine transforms (scale / rotation / translation)

Fixed random seed ensures 100% reproducible, deterministic results.
Class 0 (Speed 20, 210 samples) is augmented 4x to balance minority representation.
Classes 1-4 are augmented at a 20% rate (1 realistic variant per 5 images).

Outputs:
  data_cache/augmented_features_task3.joblib
  Contains:
    - X_aug: (N_aug, 2262) float32 feature vectors
    - y_aug: (N_aug,) int64 labels
    - parent_indices: (N_aug,) int64 parent sample indices (for leak-free fold filtering)
"""

import pathlib
import sys
import time
from typing import List, Tuple

import cv2
import joblib
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.features import extract_features_10groups
from model2.preprocessing import load_image, preprocess_image

AUG_CACHE_FILE = PROJECT_ROOT / "data_cache" / "augmented_features_task3.joblib"


def _process_one_sample(item: Tuple[int, str, int]) -> List[Tuple[int, np.ndarray, int]]:
    """
    Applies realistic perturbations to a single image and extracts 2,262-dim features.
    Returns list of tuples: (parent_index, feature_vector, label).
    """
    idx, rel_path, label = item
    full_path = PROJECT_ROOT / rel_path
    img = load_image(str(full_path))
    if img is None:
        return []

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    results = []

    if label == 0:
        # Class 0: Speed 20 is a heavy minority (only 7 tracks / 210 images).
        # We apply 4 distinct perturbations to reinforce digit stroke structure.

        # 1. Affine positive tilt (+4 deg, +2px shift)
        M1 = cv2.getRotationMatrix2D(center, 4.0, 1.0)
        M1[0, 2] += 2
        img1 = cv2.warpAffine(img, M1, (w, h), borderMode=cv2.BORDER_REPLICATE)
        f1 = extract_features_10groups(preprocess_image(img1))
        results.append((idx, f1, 0))

        # 2. Affine negative tilt (-4 deg, -2px shift)
        M2 = cv2.getRotationMatrix2D(center, -4.0, 1.0)
        M2[0, 2] -= 2
        img2 = cv2.warpAffine(img, M2, (w, h), borderMode=cv2.BORDER_REPLICATE)
        f2 = extract_features_10groups(preprocess_image(img2))
        results.append((idx, f2, 0))

        # 3. Brightness/Gamma shift (gamma=0.80 simulates low morning sun)
        table = np.array([((v / 255.0) ** (1.0 / 0.80)) * 255 for v in range(256)]).astype("uint8")
        img3 = cv2.LUT(img, table)
        f3 = extract_features_10groups(preprocess_image(img3))
        results.append((idx, f3, 0))

        # 4. Motion blur (simulates vehicle movement vibration)
        k_motion = np.eye(3, dtype=np.float32) / 3.0
        img4 = cv2.filter2D(img, -1, k_motion)
        f4 = extract_features_10groups(preprocess_image(img4))
        results.append((idx, f4, 0))

    elif idx % 5 == 0:
        # Classes 1-4: 20% augmentation rate using deterministic modulo selection.
        aug_type = (idx // 5) % 5

        if aug_type == 0:
            # (a) Gamma shift: simulates overcast / bright afternoon lighting
            gamma_val = 1.25
            table = np.array([((v / 255.0) ** (1.0 / gamma_val)) * 255 for v in range(256)]).astype("uint8")
            aug_img = cv2.LUT(img, table)
        elif aug_type == 1:
            # (b) Gaussian blur: simulates slight camera defocus
            aug_img = cv2.GaussianBlur(img, (3, 3), 0.8)
        elif aug_type == 2:
            # (c) Glare spot: simulates specular sun reflection on sign face
            overlay = img.copy()
            cv2.circle(overlay, (w // 2, h // 2), max(2, w // 8), (245, 245, 245), -1)
            overlay = cv2.GaussianBlur(overlay, (5, 5), 1.5)
            aug_img = cv2.addWeighted(img, 0.70, overlay, 0.30, 0)
        elif aug_type == 3:
            # (d) Partial occlusion: small corner patch simulating a sticker or pole edge
            aug_img = img.copy()
            aug_img[:max(2, h // 6), :max(2, w // 6)] = 120
        else:
            # (e) Small affine shift: viewing perspective tilt (+3 deg)
            M = cv2.getRotationMatrix2D(center, 3.0, 1.0)
            aug_img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        f = extract_features_10groups(preprocess_image(aug_img))
        results.append((idx, f, label))

    return results


def build_and_cache_augmented_dataset(force: bool = False):
    """Generates and caches all realistic augmentations using joblib Parallel."""
    if AUG_CACHE_FILE.is_file() and not force:
        print(f"[AUG-CACHE] Found existing augmented cache at: {AUG_CACHE_FILE}")
        return joblib.load(AUG_CACHE_FILE)

    AUG_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    X, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    total = len(filenames)

    print("=" * 80)
    print("TASK 3: GENERATING REALISTIC DATA AUGMENTATIONS (PARALLEL)")
    print(f"Total Source Images: {total}")
    print(f"Target Cache File:   {AUG_CACHE_FILE}")
    print("=" * 80)

    items = [(i, filenames[i], int(y[i])) for i in range(total)]
    t0 = time.time()
    batch_results = joblib.Parallel(n_jobs=-1, batch_size=32)(
        joblib.delayed(_process_one_sample)(item) for item in items
    )

    flat_results = [r for sublist in batch_results for r in sublist]
    elapsed = time.time() - t0

    parent_indices = np.array([r[0] for r in flat_results], dtype=np.int64)
    X_aug = np.vstack([r[1] for r in flat_results]).astype(np.float32)
    y_aug = np.array([r[2] for r in flat_results], dtype=np.int64)

    payload = {
        "X_aug": X_aug,
        "y_aug": y_aug,
        "parent_indices": parent_indices,
        "elapsed_sec": elapsed,
        "num_augmented": len(y_aug),
    }

    print(f"\n[AUG-CACHE] Generated {len(y_aug)} augmented samples in {elapsed:.1f}s!")
    print(f"[AUG-CACHE] Saving to {AUG_CACHE_FILE}...")
    joblib.dump(payload, AUG_CACHE_FILE, compress=3)
    size_mb = AUG_CACHE_FILE.stat().st_size / (1024 * 1024)
    print(f"[AUG-CACHE] Saved successfully ({size_mb:.2f} MB)!")
    return payload


if __name__ == "__main__":
    force_run = "--force" in sys.argv
    build_and_cache_augmented_dataset(force=force_run)

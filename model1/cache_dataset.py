"""
Dataset Feature Extraction & Caching Script.
Extracts 2,262-dimensional feature vectors across all images in the Training Set
using the student_10groups pipeline and caches them to disk with joblib.

Location: student_10groups/cache_dataset.py
Output: data_cache/train_features_student10.joblib
"""

import os
import pathlib
import sys
import time
from typing import Dict, Tuple

import joblib
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model1.features import extract_features_10groups
from model1.preprocessing import load_image, preprocess_image

DEFAULT_DATA_DIR = PROJECT_ROOT / "Training Set"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"
DEFAULT_CACHE_FILE = DEFAULT_CACHE_DIR / "train_features_student10.joblib"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


def extract_and_cache_dataset(
    data_dir: pathlib.Path = DEFAULT_DATA_DIR,
    cache_path: pathlib.Path = DEFAULT_CACHE_FILE,
    force_recompute: bool = False
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Extracts features for all images in data_dir and saves to cache_path.
    If the cache already exists and force_recompute is False, loads it directly.

    Returns:
        X: Feature matrix of shape (N, 2262), dtype float32
        y: Integer labels array of shape (N,)
        metadata: Dictionary containing filenames, class counts, timing, and feature dimension
    """
    if cache_path.is_file() and not force_recompute:
        print(f"[CACHE] Found existing cache at: {cache_path}")
        print("[CACHE] Loading cached dataset...")
        t0 = time.time()
        payload = joblib.load(cache_path)
        print(f"[CACHE] Loaded {len(payload['y'])} samples in {time.time() - t0:.2f}s!")
        return payload["X"], payload["y"], payload["metadata"]

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("DATASET FEATURE EXTRACTION & CACHING (student_10groups)")
    print(f"Dataset path: {data_dir}")
    print(f"Target cache: {cache_path}")
    print("=" * 80)

    # 1. Discover all image files
    all_files = []
    for cls in range(5):
        cls_folder = data_dir / str(cls)
        if not cls_folder.is_dir():
            print(f"[WARN] Class folder {cls_folder} not found, skipping...")
            continue
        pngs = sorted(list(cls_folder.glob("*.png")))
        print(f"  - Class {cls} ({CLASS_NAMES.get(cls, 'Unknown')}): {len(pngs)} images")
        for p in pngs:
            all_files.append((p, cls))

    total_images = len(all_files)
    if total_images == 0:
        raise RuntimeError(f"No PNG images found in {data_dir}!")

    print(f"\nTotal images to process: {total_images}")
    print("Starting feature extraction...\n")

    X_list = []
    y_list = []
    valid_paths = []

    t_start = time.time()
    for idx, (img_path, label) in enumerate(all_files, start=1):
        # Load image safely
        img = load_image(str(img_path))
        if img is None:
            print(f"[WARN] Failed to load {img_path}, skipping.")
            continue

        # Preprocess
        pre = preprocess_image(img)

        # Extract 2,262-dim features
        feat = extract_features_10groups(pre)

        X_list.append(feat)
        y_list.append(label)
        valid_paths.append(str(img_path.relative_to(PROJECT_ROOT)))

        # Progress update every 500 images or at completion
        if idx % 500 == 0 or idx == total_images:
            elapsed = time.time() - t_start
            ms_per_img = (elapsed / idx) * 1000.0
            percent = (idx / total_images) * 100.0
            print(f"  [{idx:4d}/{total_images}] ({percent:5.1f}%) | {elapsed:5.1f}s elapsed | {ms_per_img:.2f} ms/img")

    total_elapsed = time.time() - t_start
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)

    metadata = {
        "num_samples": len(y),
        "feature_dim": X.shape[1],
        "class_counts": {cls: int(np.sum(y == cls)) for cls in range(5)},
        "class_names": CLASS_NAMES,
        "filenames": valid_paths,
        "extraction_time_sec": total_elapsed,
        "ms_per_image": (total_elapsed / len(y)) * 1000.0,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Save to disk using joblib with compression
    payload = {
        "X": X,
        "y": y,
        "metadata": metadata
    }
    print(f"\n[CACHE] Saving {X.shape[0]} feature vectors to {cache_path}...")
    joblib.dump(payload, cache_path, compress=3)

    size_mb = cache_path.stat().st_size / (1024 * 1024)
    print(f"[CACHE] Successfully saved! File size: {size_mb:.2f} MB")
    print(f"[CACHE] Total time: {total_elapsed:.2f}s ({metadata['ms_per_image']:.2f} ms/img)")
    print("=" * 80)

    return X, y, metadata


def load_cached_dataset(cache_path: pathlib.Path = DEFAULT_CACHE_FILE) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Convenience helper to load the cached dataset."""
    return extract_and_cache_dataset(cache_path=cache_path, force_recompute=False)


if __name__ == "__main__":
    force = "--force" in sys.argv
    X, y, meta = extract_and_cache_dataset(force_recompute=force)
    print(f"\nVerification:")
    print(f"  X shape: {X.shape}, dtype: {X.dtype}")
    print(f"  y shape: {y.shape}, classes: {np.unique(y)}")
    print(f"  Finite check (NaN count): {np.isnan(X).sum()}")
    print(f"  Class distribution: {meta['class_counts']}")

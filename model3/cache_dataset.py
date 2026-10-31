"""
model3/cache_dataset.py
================================================================================
Feature Extraction & Caching for Model 3 (2,292 Dimensions).
Extracts all 11 feature groups and caches to data_cache/train_features_model3.joblib.
"""

import pathlib
import sys
import time
from typing import Dict, Tuple
import joblib
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.features import extract_features_model3
from model3.preprocessing import load_image, preprocess_image

DEFAULT_DATA_DIR = PROJECT_ROOT / "Training Set"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"
DEFAULT_CACHE_FILE = DEFAULT_CACHE_DIR / "train_features_model3.joblib"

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
    if cache_path.is_file() and not force_recompute:
        print(f"[CACHE] Found existing cache at: {cache_path}")
        t0 = time.time()
        payload = joblib.load(cache_path)
        print(f"[CACHE] Loaded {len(payload['y'])} samples in {time.time() - t0:.2f}s!")
        return payload["X"], payload["y"], payload["metadata"]

    cache_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("MODEL 3: DATASET FEATURE EXTRACTION & CACHING (2,292 DIMS)")
    print(f"Dataset path: {data_dir}")
    print(f"Target cache: {cache_path}")
    print("=" * 80)

    all_files = []
    for cls in range(5):
        cls_folder = data_dir / str(cls)
        if not cls_folder.is_dir():
            continue
        pngs = sorted(list(cls_folder.glob("*.png")))
        print(f"  - Class {cls} ({CLASS_NAMES.get(cls, 'Unknown')}): {len(pngs)} images")
        for p in pngs:
            all_files.append((p, cls))

    total_images = len(all_files)
    print(f"\nTotal images to process: {total_images}")

    def _process_one(item):
        img_path, label = item
        img = load_image(str(img_path))
        if img is None:
            return None
        pre = preprocess_image(img)
        feat = extract_features_model3(pre)
        return feat, label, str(img_path.relative_to(PROJECT_ROOT))

    t_start = time.time()
    results = joblib.Parallel(n_jobs=-1, batch_size=64)(
        joblib.delayed(_process_one)(item) for item in all_files
    )

    valid_results = [r for r in results if r is not None]
    X = np.vstack([r[0] for r in valid_results]).astype(np.float32)
    y = np.array([r[1] for r in valid_results], dtype=np.int64)
    filenames = [r[2] for r in valid_results]

    metadata = {
        "filenames": filenames,
        "n_samples": len(y),
        "n_features": X.shape[1],
        "class_counts": {int(c): int(np.sum(y == c)) for c in range(5)},
        "time_seconds": time.time() - t_start,
        "feature_version": "model3_11groups_2292dims"
    }

    joblib.dump({"X": X, "y": y, "metadata": metadata}, cache_path, compress=3)
    print(f"\n[CACHE] Done in {metadata['time_seconds']:.2f}s! Cached shape: {X.shape} -> {cache_path}")
    return X, y, metadata


def load_cached_dataset(cache_path: pathlib.Path = DEFAULT_CACHE_FILE):
    return extract_and_cache_dataset(cache_path=cache_path, force_recompute=False)


if __name__ == "__main__":
    extract_and_cache_dataset(force_recompute=True)


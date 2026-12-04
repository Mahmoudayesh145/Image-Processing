"""
model3/cache_dataset.py
================================================================================
Feature Extraction & Caching for Upgraded Model 3 (11,922 Dimensions).
Extracts all multi-view, color-cast/shape, concentric/loop, and fine-digit features
and caches to data_cache/train_features_model3_v4.joblib.
"""

import os
import pathlib
import sys
import tempfile
import time
import types
from typing import Dict, Tuple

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

from features import TOTAL_DIM, extract_features_model3
from preprocessing import load_image, preprocess_image

DEFAULT_DATA_DIR = PROJECT_ROOT / "Training Set"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data_cache"
DEFAULT_CACHE_FILE = DEFAULT_CACHE_DIR / "train_features_model3_v4.joblib"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight",
}


def _process_one(item):
    cv2.setNumThreads(1)
    img_path, label = item
    img = load_image(str(img_path))
    if img is None:
        return None
    pre = preprocess_image(img)
    feat = extract_features_model3(pre)
    return feat, label, str(img_path.relative_to(PROJECT_ROOT))


def extract_and_cache_dataset(
    data_dir: pathlib.Path = DEFAULT_DATA_DIR,
    cache_path: pathlib.Path = DEFAULT_CACHE_FILE,
    force_recompute: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    if cache_path.is_file() and not force_recompute:
        payload = joblib.load(cache_path)
        meta = payload.get("metadata", {})
        if payload["X"].shape[1] == TOTAL_DIM and meta.get("feature_version") == f"model3_v4_{TOTAL_DIM}dims":
            print(f"[CACHE] Found up-to-date Model 3 v4 cache ({payload['X'].shape}) at: {cache_path}")
            return payload["X"], payload["y"], meta
        print(f"[CACHE] Upgrade detected ({payload['X'].shape[1]} -> {TOTAL_DIM}, version={meta.get('feature_version')}). Recomputing...")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print(f"MODEL 3 v4: DATASET FEATURE EXTRACTION & CACHING ({TOTAL_DIM} DIMS)")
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

    t_start = time.time()
    results = joblib.Parallel(n_jobs=-1, batch_size=64)(
        joblib.delayed(_process_one)(item) for item in all_files
    )

    valid = [r for r in results if r is not None]
    X = np.vstack([r[0] for r in valid]).astype(np.float32)
    y = np.array([r[1] for r in valid], dtype=np.int64)
    filenames = [r[2] for r in valid]

    metadata = {
        "filenames": filenames,
        "n_samples": len(y),
        "n_features": int(X.shape[1]),
        "class_counts": {int(c): int(np.sum(y == c)) for c in range(5)},
        "time_seconds": time.time() - t_start,
        "feature_version": f"model3_v4_{TOTAL_DIM}dims",
    }

    joblib.dump({"X": X, "y": y, "metadata": metadata}, cache_path, compress=3)
    print(f"\n[CACHE] Done in {metadata['time_seconds']:.2f}s! Cached shape: {X.shape} -> {cache_path}")
    return X, y, metadata


def load_cached_dataset(cache_path: pathlib.Path = DEFAULT_CACHE_FILE):
    return extract_and_cache_dataset(cache_path=cache_path, force_recompute=False)


if __name__ == "__main__":
    extract_and_cache_dataset(force_recompute=True)

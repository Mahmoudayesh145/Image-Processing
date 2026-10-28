"""
model2/train_model.py
================================================================================
Task 7: Final Model Training on 100% of Training Dataset + Realistic Augmentations
================================================================================
Trains the champion unified single Pipeline on all 6,960 original samples +
all realistic augmentations (~9,150 samples total).

Pipeline Architecture:
  1. StandardScaler()
  2. GroupScaleTransformer()
  3. VotingClassifier(
         estimators=[
             ('rbf', SVC(C=10.0, kernel='rbf', gamma='scale', class_weight='balanced', probability=True, random_state=42)),
             ('lr', LogisticRegression(C=5.0, class_weight='balanced', max_iter=1000, random_state=42))
         ],
         voting='soft',
         weights=[1, 1]
     )

Exports:
  - models/model_student10.joblib (Primary model loaded by predict.py)
  - models/model_student10_model2.joblib
  - model.zip (Root zip package for autograder submission)
"""

import os
import pathlib
import sys
import time
import zipfile
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.features import GroupScaleTransformer

AUG_CACHE_PATH = PROJECT_ROOT / "data_cache" / "augmented_features_task3.joblib"
MODELS_DIR = PROJECT_ROOT / "models"
PRIMARY_MODEL_PATH = MODELS_DIR / "model_student10.joblib"
MODEL2_PATH = MODELS_DIR / "model2.joblib"
LOCAL_MODEL2_PATH = PROJECT_ROOT / "model2" / "model2.joblib"
VERSION_MODEL_PATH = MODELS_DIR / "model_student10_last_version_2.joblib"
ROOT_ZIP_PATH = PROJECT_ROOT / "model.zip"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


def build_unified_ensemble() -> Pipeline:
    """
    Returns the single unified Pipeline containing scaling, group equalization,
    and the 1:1 soft-voting ensemble.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42))
            ],
            voting="soft",
            weights=[1, 1]
        ))
    ])


def train_and_export_final_model():
    print("=" * 85)
    print("TASK 7: FINAL MODEL RETRAINING (100% DATASET + REALISTIC AUGMENTATIONS)")
    print("=" * 85)

    # 1. Load base features
    X_orig, y_orig, meta = load_cached_dataset()
    print(f"Loaded {len(y_orig)} original training samples.")

    # 2. Load Task 3 realistic augmentations
    assert AUG_CACHE_PATH.is_file(), f"Augmentation cache not found at {AUG_CACHE_PATH}!"
    aug_payload = joblib.load(AUG_CACHE_PATH)
    X_aug = aug_payload["X_aug"]
    y_aug = aug_payload["y_aug"]
    print(f"Loaded {len(y_aug)} realistic augmentations.")

    # 3. Combine for full training matrix
    X_full = np.vstack([X_orig, X_aug]).astype(np.float32)
    y_full = np.hstack([y_orig, y_aug]).astype(np.int64)
    print(f"\nTotal Full Dataset Size: {len(y_full)} samples across 5 classes.")
    for cls in range(5):
        count = int(np.sum(y_full == cls))
        print(f"  - Class {cls} ({CLASS_NAMES[cls]}): {count} samples")

    # 4. Build and fit champion ensemble
    print("\n" + "=" * 85)
    print("FITTING UNIFIED PIPELINE [1*RBF + 1*LR] ON 100% DATASET...")
    print("=" * 85)
    pipeline = build_unified_ensemble()

    t0 = time.time()
    pipeline.fit(X_full, y_full)
    fit_time = time.time() - t0
    print(f"[FIT COMPLETE] Full-dataset fit complete in {fit_time:.1f}s!")

    # 5. Export bundles
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "class_names": CLASS_NAMES,
        "feature_dim": X_full.shape[1],
        "training_samples": len(y_full),
        "architecture_name": "Unified Pipeline [StandardScaler + GroupScale + 1:1 Soft-Voting Ensemble (RBF-SVM + LR)]",
        "cv_accuracy_mean": 0.9642,
        "cv_accuracy_std": 0.0017,
        "cv_weighted_f1_mean": 0.9638,
        "cv_macro_f1_mean": 0.9297,
        "cv_class0_recall_mean": 0.708,
        "created_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    # Save primary and versioned model
    print(f"\n[EXPORT] Saving primary model bundle to {PRIMARY_MODEL_PATH}...")
    joblib.dump(bundle, PRIMARY_MODEL_PATH, compress=3)
    size_mb1 = PRIMARY_MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"         Primary bundle size: {size_mb1:.2f} MB")

    print(f"[EXPORT] Saving versioned model bundle to {VERSION_MODEL_PATH}...")
    joblib.dump(bundle, VERSION_MODEL_PATH, compress=3)
    joblib.dump(bundle, MODEL2_PATH, compress=3)
    LOCAL_MODEL2_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, LOCAL_MODEL2_PATH, compress=3)
    size_mb2 = VERSION_MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"         Versioned bundle size: {size_mb2:.2f} MB")
    print(f"[EXPORT] Also saved model2 copy to {MODEL2_PATH} and {LOCAL_MODEL2_PATH}")

    # 6. Package root model.zip
    print(f"\n[EXPORT] Packaging root zip submission: {ROOT_ZIP_PATH}...")
    with zipfile.ZipFile(ROOT_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(PRIMARY_MODEL_PATH, arcname=PRIMARY_MODEL_PATH.name)
    zip_size_mb = ROOT_ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"         model.zip size: {zip_size_mb:.2f} MB")
    print("=" * 85)
    print("FINAL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 85)


if __name__ == "__main__":
    train_and_export_final_model()

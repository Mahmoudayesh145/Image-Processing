"""
model3/train_model.py
================================================================================
Trains and Exports Model 3: Pure-OpenCV 3-Branch Specialist Ensemble (6,267 Dimensions).
Completely self-contained: Zero imports from model1 or model2, zero skimage.

Architecture:
  - Branch A (Digit/Scale/ColorCast Specialist):
      Trained on Orig + mild scale/affine/white-balance variations across all 5 classes.
  - Branch B (Heavy Weather/Foliage/Building/Occlusion Specialist):
      Trained on Orig + balanced physical stress variations across all 5 classes (inc. Class 0!).
  - Branch C (Stage-2 Binary '20 vs 30' Fine-Scale Digit Specialist):
      Trained exclusively on Speed 20 vs Speed 30 using fine 4x4-cell OpenCV HOG + Otsu
      projections & stroke gap geometry.
================================================================================
"""

import pathlib
import sys
import time
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model3
import model3.features
sys.modules["model3"] = model3
sys.modules["model3.features"] = model3.features

from model3.augment_dataset import build_and_cache_augmented_dataset
from model3.cache_dataset import load_cached_dataset
from model3.features import (
    DIGIT_DIM,
    PRIMARY_DIM,
    GroupScaleTransformer,
    Model3DualSpecialistPipeline,
)

MODEL3_PATH = PROJECT_ROOT / "model3" / "model3.joblib"


def _make_calibrated_rbf(c_val: float = 10.0) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42),
        cv=3,
        ensemble=False,
        n_jobs=-1,
    )


def make_primary_specialist(svm_weight: int = 1, lr_weight: int = 1) -> Pipeline:
    """5-class calibrated soft-voting ensemble over 11 equalized feature groups."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", _make_calibrated_rbf(c_val=10.0)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)),
            ],
            voting="soft",
            weights=[svm_weight, lr_weight],
        )),
    ])


def make_speed_specialist() -> Pipeline:
    """Stage-2 Binary '20 vs 30' specialist on fine 4x4-cell HOG + Otsu projections."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", _make_calibrated_rbf(c_val=10.0)),
                ("lr", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)),
            ],
            voting="soft",
            weights=[3, 1],
        )),
    ])


def train_model3():
    print("=" * 85)
    print("TRAINING MODEL 3: PURE-OPENCV 3-BRANCH SPECIALIST ENSEMBLE (6,267 DIMS)")
    print("=" * 85)

    print("\n[1/4] Loading/caching Model 3 training & dual-regime augmentation matrices...")
    X_orig, y_orig, _ = load_cached_dataset()
    aug = build_and_cache_augmented_dataset(force=False)
    X_mild, y_mild = aug["X_mild"], aug["y_mild"]
    X_stress, y_stress = aug["X_aug"], aug["y_aug"]

    # Partition branch datasets strictly from Training Set
    print("\n[2/4] Constructing specialist training partitions...")
    X_A = np.vstack([X_orig[:, :PRIMARY_DIM], X_mild[:, :PRIMARY_DIM]])
    y_A = np.hstack([y_orig, y_mild])
    print(f"      Branch A (Scale/Digit/Tint 5-Class): {len(y_A)} samples")

    X_B = np.vstack([X_orig[:, :PRIMARY_DIM], X_stress[:, :PRIMARY_DIM]])
    y_B = np.hstack([y_orig, y_stress])
    print(f"      Branch B (Weather/Occlusion 5-Class): {len(y_B)} samples")

    m_o = (y_orig == 0) | (y_orig == 1)
    m_m = (y_mild == 0) | (y_mild == 1)
    m_s = (y_stress == 0) | (y_stress == 1)
    X_C = np.vstack([
        X_orig[m_o, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
        X_mild[m_m, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
        X_stress[m_s, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
    ])
    y_C = np.hstack([y_orig[m_o], y_mild[m_m], y_stress[m_s]])
    print(f"      Branch C (Binary 20-vs-30 Specialist): {len(y_C)} samples (C0={np.sum(y_C == 0)}, C1={np.sum(y_C == 1)})")

    # Fit all 3 branches
    print("\n[3/4] Fitting 3 specialist branches on CPU (parallelized CV calibration)...")
    t0 = time.time()
    branch_digit = make_primary_specialist(svm_weight=2, lr_weight=1)
    branch_digit.fit(X_A, y_A)
    print(f"      Branch A fitted in {time.time() - t0:.1f}s.")

    t0 = time.time()
    branch_weather = make_primary_specialist(svm_weight=1, lr_weight=1)
    branch_weather.fit(X_B, y_B)
    print(f"      Branch B fitted in {time.time() - t0:.1f}s.")

    t0 = time.time()
    branch_speed01 = make_speed_specialist()
    branch_speed01.fit(X_C, y_C)
    print(f"      Branch C fitted in {time.time() - t0:.1f}s.")

    # Unified Pipeline Export
    print("\n[4/4] Packaging unified Model3DualSpecialistPipeline & exporting...")
    weights_digit = np.array([0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)
    ensemble = Model3DualSpecialistPipeline(
        branch_digit=branch_digit,
        branch_weather=branch_weather,
        branch_speed01=branch_speed01,
        weights_digit=weights_digit,
        speed_alpha=0.60,
        speed_thresh=0.38,
        primary_dim=PRIMARY_DIM,
    )

    MODEL3_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, MODEL3_PATH, compress=3)
    size_mb = MODEL3_PATH.stat().st_size / (1024 * 1024)
    print(f"      Saved upgraded Model 3 to: {MODEL3_PATH} ({size_mb:.2f} MB)")
    print("=" * 85)
    return ensemble


if __name__ == "__main__":
    train_model3()

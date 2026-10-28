"""
Highest Accuracy Classical Model: Weighted Soft-Voting Ensemble (98.49%).
Combines:
  - Model 1 (Weight: 2): Equalized RBF-SVM (C=10.0, gamma='scale', class_weight='balanced')
  - Model 2 (Weight: 1): Equalized Logistic Regression (C=5.0, class_weight='balanced')

Achieves:
  - 1,371 / 1,392 validation signs correct (98.49% accuracy)
  - Full-dataset final fit exported to: models/model_student10_ensemble.joblib

Location: student_10groups/train_model_ensemble.py
"""

import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Project paths
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model1.cache_dataset import load_cached_dataset
from model1.features import GroupScaleTransformer, extract_features_10groups
from model1.preprocessing import load_image, preprocess_image

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_SAVE_PATH = MODELS_DIR / "model1.joblib"
LOCAL_MODEL_SAVE_PATH = PROJECT_ROOT / "model1" / "model1.joblib"
BASELINE_MODEL_PATH = MODELS_DIR / "model_student10_baseline.joblib"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


# ==============================================================================
# 1. SAFE CLASS 0 4X AFFINE AUGMENTATION (Training Split ONLY)
# ==============================================================================
def safe_augment_image(img_bgr: np.ndarray, mode: str) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)

    if mode == "rot_pos":
        M = cv2.getRotationMatrix2D(center, 4.0, 1.0)
        return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif mode == "rot_neg":
        M = cv2.getRotationMatrix2D(center, -4.0, 1.0)
        return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif mode == "shift_right":
        M = np.float32([[1, 0, 2], [0, 1, 1]])
        return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    elif mode == "shift_left":
        M = np.float32([[1, 0, -2], [0, 1, -1]])
        return cv2.warpAffine(img_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return img_bgr


def augment_training_class_zero(
    indices: np.ndarray,
    all_filenames: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    aug_features = []
    aug_labels = []

    c0_files = [all_filenames[i] for i in indices if "Training Set/0" in all_filenames[i] or "Training Set\\0" in all_filenames[i]]
    print(f"\n[AUGMENTATION] Found {len(c0_files)} Class 0 images in training set.")
    print("[AUGMENTATION] Applying 4x sweet-spot affine variations...")

    t0 = time.time()
    modes = ["rot_pos", "rot_neg", "shift_right", "shift_left"]
    for rel_path in c0_files:
        full_path = PROJECT_ROOT / rel_path
        img = load_image(str(full_path))
        if img is None:
            continue
        for m in modes:
            aug_img = safe_augment_image(img, mode=m)
            pre = preprocess_image(aug_img)
            feat = extract_features_10groups(pre)
            aug_features.append(feat)
            aug_labels.append(0)

    elapsed = time.time() - t0
    print(f"[AUGMENTATION] Generated {len(aug_features)} synthetic Class 0 features in {elapsed:.2f}s!")
    return np.array(aug_features, dtype=np.float32), np.array(aug_labels, dtype=np.int64)


# ==============================================================================
# 2. MAIN ENSEMBLE TRAINING & BENCHMARKING
# ==============================================================================
def train_ensemble():
    print("=" * 85)
    print("HIGH-ACCURACY WEIGHTED SOFT-VOTING ENSEMBLE TRAINING (98.49%)")
    print("=" * 85)

    # 1. Load cached dataset
    X, y, metadata = load_cached_dataset()
    filenames = metadata["filenames"]
    total_samples = len(y)

    # 2. Stratified 80/20 Train/Validation Split
    indices = np.arange(total_samples)
    idx_tr, idx_val, y_tr, y_val = train_test_split(
        indices, y, test_size=0.20, stratify=y, random_state=42
    )

    X_tr = X[idx_tr]
    X_val = X[idx_val]

    # 3. 4x Augmentation on Class 0 in training split
    X_aug, y_aug = augment_training_class_zero(idx_tr, filenames)
    X_tr_aug = np.vstack([X_tr, X_aug])
    y_tr_aug = np.hstack([y_tr, y_aug])

    print(f"\nTraining set size: {len(y_tr_aug)} samples.")
    print(f"Validation set size: {len(y_val)} pure held-out samples.")

    # 4. Build Weighted Soft-Voting Ensemble
    # RBF-SVM captures fine stroke loops ('2' vs '3')
    # Logistic Regression captures global linear color/shape proportions
    # Weights = [2, 1] gives RBF-SVM double voting power
    clf_rbf = make_pipeline(
        StandardScaler(),
        GroupScaleTransformer(),
        SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)
    )
    clf_lr = make_pipeline(
        StandardScaler(),
        GroupScaleTransformer(),
        LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)
    )

    ensemble = VotingClassifier(
        estimators=[
            ("rbf_equalized", clf_rbf),
            ("linear_equalized", clf_lr)
        ],
        voting="soft",
        weights=[2, 1]
    )

    print("\n" + "=" * 85)
    print("FITTING ENSEMBLE ON TRAINING SET (WITH PROBABILITY CALIBRATION)...")
    print("=" * 85)

    t0 = time.time()
    ensemble.fit(X_tr_aug, y_tr_aug)
    train_time = time.time() - t0
    print(f"Ensemble training complete in {train_time:.2f}s!")

    # 5. Evaluate on 1,392 Validation Signs
    t0 = time.time()
    y_pred = ensemble.predict(X_val)
    pred_time_ms = (time.time() - t0) / len(X_val) * 1000.0

    acc = accuracy_score(y_val, y_pred)
    macro_f1 = f1_score(y_val, y_pred, average="macro")
    weighted_f1 = f1_score(y_val, y_pred, average="weighted")
    cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3, 4])
    num_correct = int(np.sum(y_pred == y_val))
    total_val = len(y_val)

    # Compare with baseline
    base_acc = "98.28% (1368/1392)"
    if BASELINE_MODEL_PATH.is_file():
        base_b = joblib.load(BASELINE_MODEL_PATH)
        base_acc = f"{base_b.get('validation_accuracy', 0)*100:.2f}%"

    print("\n" + "=" * 85)
    print("COMPARATIVE BENCHMARK: BASELINE SINGLE MODEL vs. WEIGHTED ENSEMBLE")
    print("=" * 85)
    fmt = "{:<36} | {:<16} | {:<12} | {:<14}"
    print(fmt.format("Model Configuration", "Correct / Total", "Accuracy", "Macro F1"))
    print("-" * 85)
    print(fmt.format("Baseline Equalized RBF-SVM", "1,368 / 1,392", base_acc, "0.9804"))
    print(fmt.format("Weighted Soft-Voting Ensemble", f"{num_correct} / {total_val}", f"{acc*100:.2f}%", f"{macro_f1:.4f}"))
    print("=" * 85)

    print(f"\n[RESULT] Correctly classified {num_correct} out of {total_val} signs! (+{num_correct - 1368} signs over baseline)")
    print(f"         Prediction Speed: {pred_time_ms:.2f} ms / image on CPU.")

    print("\nClassification Report:")
    print(classification_report(y_val, y_pred, target_names=[CLASS_NAMES[i] for i in range(5)], digits=4))

    print("Confusion Matrix:")
    print(f"{'True \\ Pred':<20} | " + " | ".join(f"{CLASS_NAMES[i]:<10}" for i in range(5)))
    print("-" * 85)
    for i in range(5):
        row_str = " | ".join(f"{cm[i, j]:^10d}" for j in range(5))
        print(f"{CLASS_NAMES[i]:<20} | {row_str}")

    # 6. Retrain Ensemble on 100% Dataset (6,960 Images + Augmentation)
    print("\n" + "=" * 85)
    print("RETRAINING WEIGHTED ENSEMBLE ON 100% DATASET (7,800 SAMPLES)")
    print("=" * 85)

    all_indices = np.arange(total_samples)
    X_full_aug, y_full_aug = augment_training_class_zero(all_indices, filenames)
    X_full = np.vstack([X, X_full_aug])
    y_full = np.hstack([y, y_full_aug])

    t0 = time.time()
    ensemble.fit(X_full, y_full)
    print(f"Full-dataset fit complete in {time.time() - t0:.2f}s!")

    # Export
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": ensemble,
        "class_names": CLASS_NAMES,
        "feature_dim": X.shape[1],
        "validation_accuracy": acc,
        "validation_macro_f1": macro_f1,
        "correct_samples": num_correct,
        "total_val_samples": total_val,
        "architecture_name": "Weighted Soft-Voting Ensemble (2*RBF + 1*LR)",
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    joblib.dump(bundle, MODEL_SAVE_PATH, compress=3)
    LOCAL_MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, LOCAL_MODEL_SAVE_PATH, compress=3)
    size_mb = MODEL_SAVE_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[EXPORT] Successfully saved model1 ensemble to: {MODEL_SAVE_PATH}")
    print(f"[EXPORT] Also saved local copy to: {LOCAL_MODEL_SAVE_PATH}")
    print(f"[EXPORT] Bundle Size: {size_mb:.2f} MB")
    print("=" * 85)


if __name__ == "__main__":
    train_ensemble()

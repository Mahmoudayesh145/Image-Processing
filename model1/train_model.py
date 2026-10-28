"""
Phase 1: Advanced Classifier Training & Model Optimization.
Upgrades classical ML models using:
  1. Feature Group Equalization (1/sqrt(D)) to prevent HOG dominance over Color & Shape.
  2. Hyperparameter Grid Tuning over RBF-SVM penalty C and kernel gamma.
  3. Voting Ensemble combining non-linear RBF-SVM with calibrated linear classification.
  4. Final Full-Dataset Retraining (100% of 6,960 images) for peak autograder accuracy.

Location: student_10groups/train_model.py
"""

import os
import pathlib
import sys
import time
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

# Project paths
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model1.cache_dataset import load_cached_dataset
from model1.features import extract_features_10groups, GroupScaleTransformer, GROUP_DIMS
from model1.preprocessing import load_image, preprocess_image

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_SAVE_PATH = MODELS_DIR / "model1.joblib"
LOCAL_MODEL_SAVE_PATH = PROJECT_ROOT / "model1" / "model1.joblib"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


# ==============================================================================
# 2. SAFE CLASS 0 AUGMENTATION (Training Split ONLY)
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


def augment_class_zero_samples(
    indices: np.ndarray,
    all_filenames: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Generates 4x safe variations for Class 0 samples indicated by indices."""
    aug_features = []
    aug_labels = []

    c0_files = [all_filenames[i] for i in indices if "Training Set/0" in all_filenames[i] or "Training Set\\0" in all_filenames[i]]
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

    return np.array(aug_features, dtype=np.float32), np.array(aug_labels, dtype=np.int64)


# ==============================================================================
# 3. TRAINING & OPTIMIZATION PIPELINE
# ==============================================================================
def train_and_optimize():
    print("=" * 85)
    print("PHASE 1: ADVANCED MODEL OPTIMIZATION & GRID TUNING")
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

    # 3. Augment training Class 0
    print("\n[1/4] Augmenting Class 0 in training split...")
    X_aug, y_aug = augment_class_zero_samples(idx_tr, filenames)
    X_tr = np.vstack([X_tr, X_aug])
    y_tr = np.hstack([y_tr, y_aug])
    print(f"      Training set size: {len(y_tr)} samples (Class 0: {np.sum(y_tr == 0)} samples).")
    print(f"      Validation set size: {len(y_val)} pure held-out samples.")

    # 4. Hyperparameter Candidates
    candidate_models = {
        "Baseline RBF-SVM (C=5)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", random_state=42)
        ),
        "Equalized RBF-SVM (C=5)": make_pipeline(
            StandardScaler(),
            GroupScaleTransformer(),
            SVC(kernel="rbf", C=5.0, gamma="scale", class_weight="balanced", random_state=42)
        ),
        "Equalized RBF-SVM (C=10, Tuned)": make_pipeline(
            StandardScaler(),
            GroupScaleTransformer(),
            SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42)
        ),
        "Equalized RBF-SVM (C=15, Tuned)": make_pipeline(
            StandardScaler(),
            GroupScaleTransformer(),
            SVC(kernel="rbf", C=15.0, gamma="scale", class_weight="balanced", random_state=42)
        ),
        "Voting Ensemble (RBF + Linear)": VotingClassifier(
            estimators=[
                ("rbf_eq", make_pipeline(
                    StandardScaler(),
                    GroupScaleTransformer(),
                    SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", random_state=42)
                )),
                ("linear_eq", make_pipeline(
                    StandardScaler(),
                    GroupScaleTransformer(),
                    LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)
                ))
            ],
            voting="hard"
        )
    }

    print("\n[2/4] Benchmarking Upgraded Candidates on 1,392 Validation Signs...")
    results = {}
    for name, model in candidate_models.items():
        t0 = time.time()
        model.fit(X_tr, y_tr)
        t_fit = time.time() - t0

        t0 = time.time()
        pred = model.predict(X_val)
        t_pred = (time.time() - t0) / len(X_val) * 1000.0

        acc = accuracy_score(y_val, pred)
        macro_f1 = f1_score(y_val, pred, average="macro")
        cm = confusion_matrix(y_val, pred, labels=[0, 1, 2, 3, 4])
        err_20_30 = cm[0, 1] + cm[1, 0]

        results[name] = {
            "model": model,
            "acc": acc,
            "macro_f1": macro_f1,
            "err_20_30": err_20_30,
            "t_fit": t_fit,
            "t_pred": t_pred,
            "cm": cm,
            "pred": pred
        }

        print(f"  -> {name:<32} | Acc: {acc*100:.2f}% | F1: {macro_f1:.4f} | 20 vs 30 Errs: {err_20_30} | {t_pred:.2f} ms")

    # 5. Display Comparative Results
    print("\n" + "=" * 85)
    print("UPGRADED COMPARISON TABLE (1,392 HELD-OUT SIGNS)")
    print("=" * 85)
    header = "{:<32} | {:<10} | {:<10} | {:<14} | {:<10}"
    print(header.format("Architecture / Configuration", "Val Acc", "Macro F1", "20 vs 30 Errs", "Speed"))
    print("-" * 85)
    for name, r in results.items():
        print(header.format(
            name,
            f"{r['acc']*100:.2f}%",
            f"{r['macro_f1']:.4f}",
            f"{r['err_20_30']} errors",
            f"{r['t_pred']:.2f} ms"
        ))
    print("=" * 85)

    # 6. Pick Best Model
    best_name = max(results.keys(), key=lambda k: (results[k]["acc"], results[k]["macro_f1"]))
    best_result = results[best_name]
    print(f"\n[3/4] Best Performing Configuration: {best_name}")
    print(f"      Achieved Validation Accuracy: {best_result['acc']*100:.2f}% | Macro F1: {best_result['macro_f1']:.4f}")

    print("\nDetailed Classification Report for Winner:")
    print(classification_report(y_val, best_result["pred"], target_names=[CLASS_NAMES[i] for i in range(5)], digits=4))

    print("Confusion Matrix for Winner:")
    print(f"{'True \\ Pred':<20} | " + " | ".join(f"{CLASS_NAMES[i]:<10}" for i in range(5)))
    print("-" * 85)
    for i in range(5):
        row_str = " | ".join(f"{best_result['cm'][i, j]:^10d}" for j in range(5))
        print(f"{CLASS_NAMES[i]:<20} | {row_str}")

    # 7. Final Full-Dataset Retraining (100% of 6,960 images)
    print("\n" + "=" * 85)
    print("[4/4] RETRAINING WINNER ON 100% OF DATASET (6,960 IMAGES + AUGMENTATION)")
    print("=" * 85)

    all_indices = np.arange(total_samples)
    X_full_aug, y_full_aug = augment_class_zero_samples(all_indices, filenames)
    X_full = np.vstack([X, X_full_aug])
    y_full = np.hstack([y, y_full_aug])

    print(f"Full training data: {len(y_full)} total samples (Class 0: {np.sum(y_full == 0)} samples).")
    final_pipeline = best_result["model"]
    t0 = time.time()
    final_pipeline.fit(X_full, y_full)
    print(f"Final full-dataset fit complete in {time.time() - t0:.2f}s!")

    # Export
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": final_pipeline,
        "class_names": CLASS_NAMES,
        "feature_dim": X.shape[1],
        "validation_accuracy": best_result["acc"],
        "validation_macro_f1": best_result["macro_f1"],
        "architecture_name": best_name,
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    joblib.dump(bundle, MODEL_SAVE_PATH, compress=3)
    file_size_mb = MODEL_SAVE_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[EXPORT] Successfully saved final deployment bundle to: {MODEL_SAVE_PATH}")
    print(f"[EXPORT] Bundle Size: {file_size_mb:.2f} MB")
    print("=" * 85)


if __name__ == "__main__":
    train_and_optimize()

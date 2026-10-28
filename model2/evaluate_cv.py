"""
Leak-Free 5-Fold Stratified Group Cross-Validation Scoreboard.
==============================================================
Evaluates models using StratifiedGroupKFold on the 232 physical sign tracks.
Guarantees 100% leak-free evaluation on unseen physical signs.

Rules Enforced:
  1. Group key: {class_id}_{track_id} (each physical sign sequence has 30 frames).
  2. Exactly 5 folds, fixed seed 42.
  3. Augmentation applied ONLY to training folds AFTER splitting.
  4. Outputs per-fold scores, mean +/- std, per-class breakdown, and confusion matrix.
  5. This script is our official benchmark scoreboard.

Usage:
    python last_version/evaluate_cv.py
"""

import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Project paths
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.features import GroupScaleTransformer, extract_features_10groups
from model2.preprocessing import load_image, preprocess_image

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


# ==============================================================================
# 1. GROUP KEY EXTRACTION (232 Physical Sign Tracks)
# ==============================================================================
def get_track_group_ids(filenames: List[str]) -> np.ndarray:
    """
    Extracts {class_id}_{track_id} from filename.
    Format in GTSRB: 'Training Set/0/00000_00001_00015.png' -> Group: '0_00001'
    Ensures all 30 consecutive video frames of a sign stay together.
    """
    groups = []
    for fn in filenames:
        p = pathlib.Path(fn)
        parts = p.stem.split("_")
        # parts[0] is class folder prefix, parts[1] is 5-digit track id
        if len(parts) >= 2:
            cls_part = p.parent.name if p.parent.name.isdigit() else parts[0]
            track_id = f"{cls_part}_{parts[1]}"
        else:
            track_id = f"{p.parent.name}_{p.stem}"
        groups.append(track_id)
    return np.array(groups)


# Path to Task 3 realistic augmentation cache
AUG_CACHE_PATH = PROJECT_ROOT / "data_cache" / "augmented_features_task3.joblib"


# ==============================================================================
# 2. TRAINING-FOLD-ONLY AUGMENTATION (Task 3 Realistic & Class 0)
# ==============================================================================
def augment_train_fold_c0_only(
    train_indices: np.ndarray,
    all_filenames: List[str]
) -> Tuple[np.ndarray, np.ndarray]:
    """Fallback: on-the-fly 4x affine augmentation for Class 0."""
    aug_feats = []
    aug_labels = []

    c0_files = [all_filenames[i] for i in train_indices if "Training Set/0" in all_filenames[i] or "Training Set\\0" in all_filenames[i]]
    modes = ["rot_pos", "rot_neg", "shift_r", "shift_l"]

    for rel_path in c0_files:
        full_p = PROJECT_ROOT / rel_path
        img = load_image(str(full_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        center = (w // 2, h // 2)

        for m in modes:
            if m == "rot_pos":
                M = cv2.getRotationMatrix2D(center, 4.0, 1.0)
                aug_img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            elif m == "rot_neg":
                M = cv2.getRotationMatrix2D(center, -4.0, 1.0)
                aug_img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            elif m == "shift_r":
                M = np.float32([[1, 0, 2], [0, 1, 1]])
                aug_img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            else:
                M = np.float32([[1, 0, -2], [0, 1, -1]])
                aug_img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

            pre = preprocess_image(aug_img)
            feat = extract_features_10groups(pre)
            aug_feats.append(feat)
            aug_labels.append(0)

    return np.array(aug_feats, dtype=np.float32), np.array(aug_labels, dtype=np.int64)


def _evaluate_single_fold(
    fold: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    X_aug_all: Optional[np.ndarray],
    y_aug_all: Optional[np.ndarray],
    aug_parent_indices: Optional[np.ndarray],
    filenames: List[str],
    pipe_builder
) -> Tuple[int, float, float, float, float, np.ndarray, np.ndarray, float]:
    """
    Evaluates one single fold independently.
    Applies training fold augmentations strictly on training samples.
    """
    t_fold = time.time()
    X_tr = X[tr_idx]
    y_tr = y[tr_idx]

    if X_aug_all is not None and aug_parent_indices is not None:
        # Task 3: Realistic augmentations strictly filtered to training fold parent samples
        aug_mask = np.isin(aug_parent_indices, tr_idx)
        X_tr_fold = np.vstack([X_tr, X_aug_all[aug_mask]])
        y_tr_fold = np.hstack([y_tr, y_aug_all[aug_mask]])
    else:
        # Fallback to Class 0 only
        X_aug, y_aug = augment_train_fold_c0_only(tr_idx, filenames)
        if len(X_aug) > 0:
            X_tr_fold = np.vstack([X_tr, X_aug])
            y_tr_fold = np.hstack([y_tr, y_aug])
        else:
            X_tr_fold, y_tr_fold = X_tr, y_tr

    X_val_fold = X[val_idx]
    y_val_fold = y[val_idx]

    model = pipe_builder()
    model.fit(X_tr_fold, y_tr_fold)
    preds = model.predict(X_val_fold)

    acc = accuracy_score(y_val_fold, preds)
    w_f1 = f1_score(y_val_fold, preds, average="weighted")
    m_f1 = f1_score(y_val_fold, preds, average="macro")
    c0_mask = (y_val_fold == 0)
    c0_rec = float(np.sum(preds[c0_mask] == 0)) / max(float(np.sum(c0_mask)), 1.0)
    elapsed = time.time() - t_fold

    return fold, acc, w_f1, m_f1, c0_rec, val_idx, preds, elapsed


# ==============================================================================
# 3. BUILD MODEL PIPELINE
# ==============================================================================
def build_default_pipeline():
    """
    Returns the standard Weighted Soft-Voting Ensemble:
      - 2x Equalized RBF-SVM (C=10.0)
      - 1x Equalized Logistic Regression (C=5.0)
    """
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
        estimators=[("rbf", clf_rbf), ("lr", clf_lr)],
        voting="soft",
        weights=[2, 1]
    )
    return ensemble


# ==============================================================================
# 4. 5-FOLD STRATIFIED GROUP CV SCOREBOARD
# ==============================================================================
def run_scoreboard(custom_pipeline_fn=None, seed: int = 42, use_realistic_aug: bool = True) -> Dict:
    """
    Executes 5-fold StratifiedGroupKFold cross-validation.
    Returns dictionary with fold metrics, mean, std, and OOF predictions.
    """
    print("=" * 85)
    print("HONEST 5-FOLD STRATIFIED GROUP CROSS-VALIDATION (OFFICIAL SCOREBOARD)")
    print(f"Grouping: 232 Physical Sign Video Tracks | Seed: {seed} | Folds: 5")
    print(f"Realistic Augmentation (Task 3): {'ENABLED' if use_realistic_aug else 'DISABLED (Class 0 only)'}")
    print("=" * 85)

    # 1. Load cached features
    X, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    total_samples = len(y)

    # 2. Load Task 3 augmented features if requested
    X_aug_all, y_aug_all, parent_indices = None, None, None
    if use_realistic_aug and AUG_CACHE_PATH.is_file():
        aug_payload = joblib.load(AUG_CACHE_PATH)
        X_aug_all = aug_payload["X_aug"]
        y_aug_all = aug_payload["y_aug"]
        parent_indices = aug_payload["parent_indices"]
        print(f"[SCOREBOARD] Loaded {len(y_aug_all)} Task 3 realistic augmentations.")

    # 3. Extract track groups
    groups = get_track_group_ids(filenames)
    unique_tracks = len(np.unique(groups))
    print(f"Total Images: {total_samples} | Unique Physical Sign Tracks: {unique_tracks}")

    # 4. Stratified Group K-Fold
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)

    oof_preds = np.zeros(total_samples, dtype=np.int64)
    fold_accuracies = []
    fold_weighted_f1s = []
    fold_macro_f1s = []
    fold_c0_recalls = []

    pipe_builder = custom_pipeline_fn if custom_pipeline_fn is not None else build_default_pipeline

    t_start = time.time()
    # Execute all 5 folds in parallel across all available CPU cores
    results = joblib.Parallel(n_jobs=5)(
        joblib.delayed(_evaluate_single_fold)(
            fold, tr_idx, val_idx, X, y,
            X_aug_all, y_aug_all, parent_indices,
            filenames, pipe_builder
        )
        for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1)
    )

    results.sort(key=lambda r: r[0])
    for (fold, acc, w_f1, m_f1, c0_rec, val_idx, preds, elapsed) in results:
        oof_preds[val_idx] = preds
        fold_accuracies.append(acc)
        fold_weighted_f1s.append(w_f1)
        fold_macro_f1s.append(m_f1)
        fold_c0_recalls.append(c0_rec)
        c0_count = int(np.sum(y[val_idx] == 0))
        print(f"Fold {fold}/5: Acc={acc*100:6.2f}% | W-F1={w_f1:6.4f} | M-F1={m_f1:6.4f} | C0-Recall={c0_rec*100:5.1f}% ({c0_count:2d} signs) | Time: {elapsed:4.1f}s")

    total_time = time.time() - t_start

    # Summary Statistics
    mean_acc = float(np.mean(fold_accuracies))
    std_acc = float(np.std(fold_accuracies))
    mean_wf1 = float(np.mean(fold_weighted_f1s))
    std_wf1 = float(np.std(fold_weighted_f1s))
    mean_mf1 = float(np.mean(fold_macro_f1s))
    std_mf1 = float(np.std(fold_macro_f1s))

    oof_acc = accuracy_score(y, oof_preds)
    oof_wf1 = f1_score(y, oof_preds, average="weighted")
    oof_mf1 = f1_score(y, oof_preds, average="macro")
    oof_cm = confusion_matrix(y, oof_preds, labels=[0, 1, 2, 3, 4])

    print("\n" + "=" * 85)
    print("5-FOLD GROUP-CV SUMMARY (LEAK-FREE SCOREBOARD)")
    print("=" * 85)
    print(f"Mean Accuracy:     {mean_acc*100:.2f}% +/- {std_acc*100:.2f}%")
    print(f"Mean Weighted F1:  {mean_wf1:.4f} +/- {std_wf1:.4f}")
    print(f"Mean Macro F1:     {mean_mf1:.4f} +/- {std_mf1:.4f}")
    print(f"Overall OOF Acc:   {oof_acc*100:.2f}% ({int(np.sum(oof_preds == y))}/{total_samples})")
    print(f"Total CV Runtime:  {total_time:.1f}s")
    print("=" * 85)

    print("\nPer-Class Classification Report (Out-Of-Fold All 6,960 Signs):")
    print(classification_report(y, oof_preds, target_names=[CLASS_NAMES[i] for i in range(5)], digits=4))

    print("Full Out-Of-Fold Confusion Matrix:")
    print(f"{'True \\ Pred':<20} | " + " | ".join(f"{CLASS_NAMES[i]:<10}" for i in range(5)))
    print("-" * 85)
    for i in range(5):
        row_str = " | ".join(f"{oof_cm[i, j]:^10d}" for j in range(5))
        print(f"{CLASS_NAMES[i]:<20} | {row_str}")

    return {
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "mean_wf1": mean_wf1,
        "std_wf1": std_wf1,
        "mean_mf1": mean_mf1,
        "std_mf1": std_mf1,
        "fold_accuracies": fold_accuracies,
        "fold_weighted_f1s": fold_weighted_f1s,
        "fold_macro_f1s": fold_macro_f1s,
        "oof_accuracy": oof_acc,
        "oof_weighted_f1": oof_wf1,
        "confusion_matrix": oof_cm
    }


if __name__ == "__main__":
    run_scoreboard()

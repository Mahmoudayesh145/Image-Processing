"""
model3/evaluate_cv.py
================================================================================
Leak-Free 5-Fold Stratified Group Cross-Validation Scoreboard for Model 3.
Evaluates Model 3 on the 232 physical sign tracks.
Guarantees 100% leak-free evaluation on unseen physical signs.
"""

import pathlib
import sys
import time
from typing import Dict, List, Tuple
import joblib
import numpy as np
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.augment_dataset import AUG_CACHE_FILE, build_and_cache_augmented_dataset
from model3.cache_dataset import extract_and_cache_dataset, load_cached_dataset
from model3.features import GroupScaleTransformerM3

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}


def get_track_group_ids(filenames: List[str]) -> np.ndarray:
    groups = []
    for fn in filenames:
        p = pathlib.Path(fn)
        stem = p.stem
        parts = stem.split("_")
        if len(parts) >= 2:
            track = parts[1]
            parent_dir = p.parent.name
            groups.append(f"{parent_dir}_{track}")
        else:
            groups.append(stem)
    return np.array(groups)


def build_model3_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformerM3()),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", SVC(C=10.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42))
            ],
            voting="soft",
            weights=[2, 1]
        ))
    ])


def run_cv_evaluation():
    print("=" * 85)
    print("MODEL 3: LEAK-FREE 5-FOLD STRATIFIED GROUP CROSS-VALIDATION")
    print("=" * 85)

    X, y, meta = load_cached_dataset()
    groups = get_track_group_ids(meta["filenames"])
    n_tracks = len(np.unique(groups))
    print(f"Loaded {len(y)} samples across {n_tracks} disjoint physical sign tracks.")

    # Load augmentations
    aug_payload = joblib.load(AUG_CACHE_FILE)
    X_aug_all = aug_payload["X_aug"]
    y_aug_all = aug_payload["y_aug"]
    parent_indices = aug_payload["parent_indices"]
    print(f"Loaded {len(y_aug_all)} realistic augmentations.")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    fold_accs = []
    fold_wf1s = []
    fold_mf1s = []
    y_true_all = []
    y_pred_all = []

    t0 = time.time()
    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        # Augment ONLY training fold
        aug_mask = np.isin(parent_indices, tr_idx)
        X_tr = np.vstack([X[tr_idx], X_aug_all[aug_mask]])
        y_tr = np.hstack([y[tr_idx], y_aug_all[aug_mask]])

        X_val = X[val_idx]
        y_val = y[val_idx]

        pipe = build_model3_pipeline()
        pipe.fit(X_tr, y_tr)

        y_pred = pipe.predict(X_val)

        acc = accuracy_score(y_val, y_pred)
        wf1 = f1_score(y_val, y_pred, average="weighted")
        mf1 = f1_score(y_val, y_pred, average="macro")

        fold_accs.append(acc)
        fold_wf1s.append(wf1)
        fold_mf1s.append(mf1)
        y_true_all.extend(y_val)
        y_pred_all.extend(y_pred)

        print(f"  Fold {fold}/5: Acc = {acc*100:5.2f}% | Weighted F1 = {wf1:.4f} | Macro F1 = {mf1:.4f}")

    mean_acc = np.mean(fold_accs)
    std_acc = np.std(fold_accs)
    mean_wf1 = np.mean(fold_wf1s)
    std_wf1 = np.std(fold_wf1s)
    mean_mf1 = np.mean(fold_mf1s)
    std_mf1 = np.std(fold_mf1s)

    print("\n" + "=" * 85)
    print("MODEL 3 CROSS-VALIDATION SUMMARY (OUT-OF-FOLD)")
    print("=" * 85)
    print(f"Mean Accuracy:    {mean_acc*100:5.2f}% +/- {std_acc*100:4.2f}%")
    print(f"Mean Weighted F1: {mean_wf1:.4f} +/- {std_wf1:.4f}")
    print(f"Mean Macro F1:    {mean_mf1:.4f} +/- {std_mf1:.4f}")
    print(f"Total CV Runtime: {time.time() - t0:.1f}s")
    print("=" * 85)

    print("\nCLASSIFICATION REPORT (ALL 6,960 OUT-OF-FOLD SAMPLES):")
    print(classification_report(y_true_all, y_pred_all, target_names=[CLASS_NAMES[i] for i in range(5)], digits=4))

    print("CONFUSION MATRIX:")
    print(confusion_matrix(y_true_all, y_pred_all))

    return mean_acc, mean_wf1, mean_mf1


if __name__ == "__main__":
    run_cv_evaluation()


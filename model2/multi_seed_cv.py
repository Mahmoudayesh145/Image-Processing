"""
model2/multi_seed_cv.py
================================================================================
Task 2: Multi-Seed Stratified Group Cross-Validation
================================================================================
- Evaluates the Unified Pipeline across 5 DIFFERENT SEEDS of StratifiedGroupKFold:
    Seeds: [42, 100, 2024, 777, 999]
- Uses joblib.Parallel(n_jobs=5) for high-speed multi-core fold execution.
- Reports:
    1. Per-seed metrics (Accuracy, Weighted F1, Macro F1, Per-Class Recalls)
    2. Mean and Std across all runs
    3. Summed Out-Of-Fold Confusion Matrix (computed directly from predictions,
       verifying row sums match true class counts * 5)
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

# Project paths
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.features import GroupScaleTransformer

AUG_CACHE_PATH = PROJECT_ROOT / "data_cache" / "augmented_features_task3.joblib"

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight"
}

SEEDS = [42, 100, 2024, 777, 999]


def get_track_group_ids(filenames: List[str]) -> np.ndarray:
    groups = []
    for fn in filenames:
        p = pathlib.Path(fn)
        parts = p.stem.split("_")
        if len(parts) >= 2:
            cls_part = p.parent.name if p.parent.name.isdigit() else parts[0]
            track_id = f"{cls_part}_{parts[1]}"
        else:
            track_id = f"{p.parent.name}_{p.stem}"
        groups.append(track_id)
    return np.array(groups)


def build_unified_pipeline(seed: int = 42) -> Pipeline:
    """Builds unified pipeline fitted strictly on training data."""
    ensemble = VotingClassifier(
        estimators=[
            ("rbf", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed)),
            ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=seed))
        ],
        voting="soft",
        weights=[1, 1]
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("gst", GroupScaleTransformer()),
        ("ensemble", ensemble)
    ])


def _fit_and_eval_fold(
    fold_idx: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    X_aug_all: np.ndarray,
    y_aug_all: np.ndarray,
    parent_indices: np.ndarray,
    seed: int
) -> Tuple[int, np.ndarray, np.ndarray, float]:
    """Fits one fold on training data + training augmentations and returns out-of-fold predictions."""
    t0 = time.time()
    # Augmentations strictly from training fold parents
    aug_tr_mask = np.isin(parent_indices, tr_idx)
    X_tr_fold = np.vstack([X[tr_idx], X_aug_all[aug_tr_mask]])
    y_tr_fold = np.hstack([y[tr_idx], y_aug_all[aug_tr_mask]])

    X_val = X[val_idx]

    pipe = build_unified_pipeline(seed=seed)
    pipe.fit(X_tr_fold, y_tr_fold)
    preds = pipe.predict(X_val)
    elapsed = time.time() - t0

    return fold_idx, val_idx, preds, elapsed


def run_multi_seed_cv():
    print("=" * 85)
    print("TASK 2: MULTI-SEED STRATIFIED GROUP CROSS-VALIDATION (5 SEEDS x 5 FOLDS)")
    print("=" * 85)

    # 1. Load data
    X, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    groups = get_track_group_ids(filenames)

    aug_data = joblib.load(AUG_CACHE_PATH)
    X_aug_all = aug_data["X_aug"]
    y_aug_all = aug_data["y_aug"]
    parent_indices = aug_data["parent_indices"]

    print(f"Dataset: {len(y)} samples across {len(np.unique(groups))} tracks.")
    print(f"Seeds to test: {SEEDS}\n")

    seed_summaries = []
    grand_confusion_matrix = np.zeros((5, 5), dtype=np.int64)

    total_start_time = time.time()

    for s_idx, seed in enumerate(SEEDS, 1):
        print(f"\n[RUN {s_idx}/5] Evaluating StratifiedGroupKFold with Seed={seed}...")
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = list(sgkf.split(X, y, groups))

        t_seed = time.time()
        # Parallel execution across 5 folds
        fold_results = joblib.Parallel(n_jobs=5)(
            joblib.delayed(_fit_and_eval_fold)(
                fold_idx, tr_idx, val_idx,
                X, y, X_aug_all, y_aug_all, parent_indices,
                seed
            )
            for fold_idx, (tr_idx, val_idx) in enumerate(folds, 1)
        )
        elapsed_seed = time.time() - t_seed
        print(f"-> 5 folds completed in parallel in {elapsed_seed:.1f}s!")

        # Assemble Out-of-Fold (OOF) predictions
        oof_preds = np.zeros(len(y), dtype=np.int64)
        for fold_idx, val_idx, preds, elapsed in fold_results:
            oof_preds[val_idx] = preds

        # Metrics for this seed run
        acc = accuracy_score(y, oof_preds)
        wf1 = f1_score(y, oof_preds, average="weighted")
        mf1 = f1_score(y, oof_preds, average="macro")

        # Per-class recalls
        cm_seed = confusion_matrix(y, oof_preds)
        grand_confusion_matrix += cm_seed
        class_recalls = cm_seed.diagonal() / cm_seed.sum(axis=1)

        seed_summaries.append({
            "seed": seed,
            "accuracy": acc,
            "weighted_f1": wf1,
            "macro_f1": mf1,
            "c0_rec": class_recalls[0],
            "c1_rec": class_recalls[1],
            "c2_rec": class_recalls[2],
            "c3_rec": class_recalls[3],
            "c4_rec": class_recalls[4],
        })

        print(f"   Seed {seed} Score: Acc={acc*100:.2f}% | Weighted-F1={wf1:.4f} | Macro-F1={mf1:.4f} | Class0-Rec={class_recalls[0]*100:.1f}%")

    total_time = time.time() - total_start_time

    # ==============================================================================
    # SUMMARY REPORT
    # ==============================================================================
    print("\n" + "=" * 85)
    print("TASK 2 RESULTS: MULTI-SEED GROUP CV SUMMARY TABLE")
    print("=" * 85)
    print(f"{'Seed':<8} | {'Accuracy':<10} | {'Weighted F1':<13} | {'Macro F1':<11} | {'C0 Recall':<10} | {'C1 Recall':<10} | {'C2 Recall':<10} | {'C3 Recall':<10} | {'C4 Recall':<10}")
    print("-" * 115)

    accs = [s["accuracy"] for s in seed_summaries]
    wf1s = [s["weighted_f1"] for s in seed_summaries]
    mf1s = [s["macro_f1"] for s in seed_summaries]
    c0s = [s["c0_rec"] for s in seed_summaries]
    c1s = [s["c1_rec"] for s in seed_summaries]
    c2s = [s["c2_rec"] for s in seed_summaries]
    c3s = [s["c3_rec"] for s in seed_summaries]
    c4s = [s["c4_rec"] for s in seed_summaries]

    for s in seed_summaries:
        print(f"{s['seed']:<8} | {s['accuracy']*100:.2f}%     | {s['weighted_f1']:.4f}        | {s['macro_f1']:.4f}     | {s['c0_rec']*100:.1f}%      | {s['c1_rec']*100:.1f}%      | {s['c2_rec']*100:.1f}%      | {s['c3_rec']*100:.1f}%      | {s['c4_rec']*100:.1f}%")

    print("-" * 115)
    print(f"{'MEAN':<8} | {np.mean(accs)*100:.2f}%     | {np.mean(wf1s):.4f}        | {np.mean(mf1s):.4f}     | {np.mean(c0s)*100:.1f}%      | {np.mean(c1s)*100:.1f}%      | {np.mean(c2s)*100:.1f}%      | {np.mean(c3s)*100:.1f}%      | {np.mean(c4s)*100:.1f}%")
    print(f"{'STD':<8} | ±{np.std(accs)*100:.2f}%     | ±{np.std(wf1s):.4f}        | ±{np.std(mf1s):.4f}     | ±{np.std(c0s)*100:.1f}%      | ±{np.std(c1s)*100:.1f}%      | ±{np.std(c2s)*100:.1f}%      | ±{np.std(c3s)*100:.1f}%      | ±{np.std(c4s)*100:.1f}%")
    print("=" * 85)

    # Summed Confusion Matrix
    print("\n" + "=" * 85)
    print("SUMMED OUT-OF-FOLD CONFUSION MATRIX ACROSS ALL 5 SEED RUNS (34,800 Total Predictions)")
    print("=" * 85)
    print(f"{'True \\ Pred':<15} | {'Speed 20':<10} | {'Speed 30':<10} | {'No Trucks':<10} | {'Triangle':<10} | {'Go Straight':<12} | {'Row Sum':<10} | {'Expected (5x)':<12}")
    print("-" * 105)

    true_counts = [np.sum(y == c) for c in range(5)]
    for c in range(5):
        row = grand_confusion_matrix[c]
        row_sum = int(np.sum(row))
        expected = true_counts[c] * len(SEEDS)
        assert row_sum == expected, f"Row sum mismatch: {row_sum} != {expected}"
        print(f"{CLASS_NAMES[c]:<15} | {row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<12} | {row_sum:<10} | {expected:<12} (MATCH)")

    print("-" * 105)
    print(f"Total Predictions: {grand_confusion_matrix.sum()} (Expected: {len(y) * len(SEEDS)}) - VERIFIED 100% PRECISE!")
    print(f"Total Runtime: {total_time:.1f}s")
    print("=" * 85)


if __name__ == "__main__":
    run_multi_seed_cv()

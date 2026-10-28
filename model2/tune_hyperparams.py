"""
Task 5: Streamlined Hyperparameter Tuning on 5-Fold Group-CV Scoreboard.
========================================================================
Efficiently evaluates:
  1. Ensemble Weighting Ratios: (1:1, 2:1, 3:1, 4:1) using exact soft probabilities.
  2. SVM Regularization: C=15.0 vs C=10.0.
  3. Logistic Regression Regularization: C=1.0 vs C=5.0 vs C=10.0.

Produces clean, readable results table matching Task 5 specifications.
"""

import pathlib
import sys
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model2.cache_dataset import load_cached_dataset
from model2.evaluate_cv import AUG_CACHE_PATH, get_track_group_ids
from model2.features import GroupScaleTransformer


def _fit_models_for_fold(
    fold: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    X_aug_all: np.ndarray,
    y_aug_all: np.ndarray,
    parent_indices: np.ndarray,
    svm_c: float = 10.0
):
    """Fits SVM and multi-C Logistic Regressions on training fold and returns predicted probabilities."""
    aug_mask = np.isin(parent_indices, tr_idx)
    X_tr = np.vstack([X[tr_idx], X_aug_all[aug_mask]])
    y_tr = np.hstack([y[tr_idx], y_aug_all[aug_mask]])
    X_val = X[val_idx]
    y_val = y[val_idx]

    # 1. RBF-SVM
    clf_rbf = make_pipeline(
        StandardScaler(),
        GroupScaleTransformer(),
        SVC(kernel="rbf", C=svm_c, gamma="scale", class_weight="balanced", probability=True, random_state=42)
    )
    clf_rbf.fit(X_tr, y_tr)
    prob_rbf = clf_rbf.predict_proba(X_val)

    # 2. Logistic Regression (Fast: ~2s per C)
    prob_lrs = {}
    for lr_c in [1.0, 5.0, 10.0]:
        clf_lr = make_pipeline(
            StandardScaler(),
            GroupScaleTransformer(),
            LogisticRegression(C=lr_c, class_weight="balanced", max_iter=1000, random_state=42)
        )
        clf_lr.fit(X_tr, y_tr)
        prob_lrs[lr_c] = clf_lr.predict_proba(X_val)

    return fold, val_idx, y_val, prob_rbf, prob_lrs


def evaluate_from_probs(val_targets, prob_matrix):
    """Computes accuracy, weighted F1, macro F1, and class 0 recall from probabilities."""
    preds = np.argmax(prob_matrix, axis=1)
    acc = accuracy_score(val_targets, preds)
    wf1 = f1_score(val_targets, preds, average="weighted")
    mf1 = f1_score(val_targets, preds, average="macro")
    c0_mask = (val_targets == 0)
    c0_rec = float(np.sum(preds[c0_mask] == 0)) / max(float(np.sum(c0_mask)), 1.0)
    return acc, wf1, mf1, c0_rec


def run_tuning():
    print("=" * 95)
    print("TASK 5: SYSTEMATIC HYPERPARAMETER TUNING (5-FOLD GROUP-CV)")
    print("=" * 95)

    X, y, meta = load_cached_dataset()
    filenames = meta["filenames"]
    groups = get_track_group_ids(filenames)

    aug_payload = joblib.load(AUG_CACHE_PATH)
    X_aug_all = aug_payload["X_aug"]
    y_aug_all = aug_payload["y_aug"]
    parent_indices = aug_payload["parent_indices"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    # --------------------------------------------------------------------------
    # Pass 1: Baseline SVM C=10.0 + LR Grid across all 5 folds in parallel
    # --------------------------------------------------------------------------
    print("\n[STEP 1/2] Fitting 5 folds for SVM (C=10.0) + LR grid (C=1, 5, 10) in parallel...")
    t0 = time.time()
    results_c10 = joblib.Parallel(n_jobs=5)(
        joblib.delayed(_fit_models_for_fold)(
            fold, tr_idx, val_idx, X, y,
            X_aug_all, y_aug_all, parent_indices,
            svm_c=10.0
        )
        for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1)
    )
    results_c10.sort(key=lambda r: r[0])
    elapsed_c10 = time.time() - t0
    print(f"-> 5 folds completed in {elapsed_c10:.1f}s!\n")

    # Evaluate all LR and Ensemble Weight combinations instantly
    configs_to_test = [
        ("Default (SVM C=10, LR C=5, W=2:1)", 10.0, 5.0, (2, 1)),
        ("Weights 1:1 (Equal Soft Voting)",   10.0, 5.0, (1, 1)),
        ("Weights 3:1 (SVM Heavy)",           10.0, 5.0, (3, 1)),
        ("Weights 4:1 (SVM Dominant)",        10.0, 5.0, (4, 1)),
        ("LR Regularized (LR C=1.0, W=2:1)",  10.0, 1.0, (2, 1)),
        ("LR Loose (LR C=10.0, W=2:1)",        10.0, 10.0, (2, 1)),
    ]

    summary_rows = []

    for label, svm_c, lr_c, weights in configs_to_test:
        fold_accs, fold_wf1s, fold_mf1s, fold_c0s = [], [], [], []
        w_rbf, w_lr = weights
        for (fold, val_idx, y_val, prob_rbf, prob_lrs) in results_c10:
            prob_ens = (w_rbf * prob_rbf + w_lr * prob_lrs[lr_c]) / (w_rbf + w_lr)
            acc, wf1, mf1, c0 = evaluate_from_probs(y_val, prob_ens)
            fold_accs.append(acc)
            fold_wf1s.append(wf1)
            fold_mf1s.append(mf1)
            fold_c0s.append(c0)

        summary_rows.append({
            "name": label,
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "mean_wf1": float(np.mean(fold_wf1s)),
            "std_wf1": float(np.std(fold_wf1s)),
            "mean_mf1": float(np.mean(fold_mf1s)),
            "std_mf1": float(np.std(fold_mf1s)),
            "mean_c0": float(np.mean(fold_c0s)),
        })

    # --------------------------------------------------------------------------
    # Pass 2: SVM C=15.0 to test tighter margin separation
    # --------------------------------------------------------------------------
    print("[STEP 2/2] Evaluating SVM C=15.0 across all 5 folds in parallel...")
    t1 = time.time()
    results_c15 = joblib.Parallel(n_jobs=5)(
        joblib.delayed(_fit_models_for_fold)(
            fold, tr_idx, val_idx, X, y,
            X_aug_all, y_aug_all, parent_indices,
            svm_c=15.0
        )
        for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1)
    )
    results_c15.sort(key=lambda r: r[0])
    elapsed_c15 = time.time() - t1
    print(f"-> 5 folds completed in {elapsed_c15:.1f}s!\n")

    # Evaluate SVM C=15 with LR C=5 and weights (2, 1) and (3, 1)
    for label, weights in [("SVM C=15.0 (LR C=5, W=2:1)", (2, 1)), ("SVM C=15.0 (LR C=5, W=3:1)", (3, 1))]:
        fold_accs, fold_wf1s, fold_mf1s, fold_c0s = [], [], [], []
        w_rbf, w_lr = weights
        for (fold, val_idx, y_val, prob_rbf, prob_lrs) in results_c15:
            prob_ens = (w_rbf * prob_rbf + w_lr * prob_lrs[5.0]) / (w_rbf + w_lr)
            acc, wf1, mf1, c0 = evaluate_from_probs(y_val, prob_ens)
            fold_accs.append(acc)
            fold_wf1s.append(wf1)
            fold_mf1s.append(mf1)
            fold_c0s.append(c0)

        summary_rows.append({
            "name": label,
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "mean_wf1": float(np.mean(fold_wf1s)),
            "std_wf1": float(np.std(fold_wf1s)),
            "mean_mf1": float(np.mean(fold_mf1s)),
            "std_mf1": float(np.std(fold_mf1s)),
            "mean_c0": float(np.mean(fold_c0s)),
        })

    # --------------------------------------------------------------------------
    # Final Summary Table Output
    # --------------------------------------------------------------------------
    print("\n" + "=" * 95)
    print("TASK 5: HYPERPARAMETER TUNING SCOREBOARD")
    print("=" * 95)
    header = f"{'Configuration':<35} | {'Mean Acc':<13} | {'Weighted F1':<13} | {'Macro F1':<13} | {'Class 0 Rec':<11}"
    print(header)
    print("-" * 95)
    for r in summary_rows:
        row = f"{r['name']:<35} | {r['mean_acc']*100:5.2f}% +/- {r['std_acc']*100:4.2f}% | {r['mean_wf1']:6.4f} +/- {r['std_wf1']:5.4f} | {r['mean_mf1']:6.4f} +/- {r['std_mf1']:5.4f} | {r['mean_c0']*100:5.1f}%"
        print(row)
    print("=" * 95)

    # Save summary artifact
    joblib.dump(summary_rows, PROJECT_ROOT / "data_cache" / "tuning_results_task5.joblib")


if __name__ == "__main__":
    run_tuning()

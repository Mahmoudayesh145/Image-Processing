"""
Task 6: Test Extra Classical Model (HistGradientBoosting / ExtraTrees) on 5-Fold Group CV.
Compares:
  - Base Winner: Equal Soft Voting [1*RBF + 1*LR] (Mean W-F1: 0.9636, Acc: 96.50%)
  - Trio Ensemble: [1*RBF + 1*LR + 1*HGB]
  - Trio Ensemble: [2*RBF + 1*LR + 1*HGB]
"""

import sys
import pathlib
import time
import joblib
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score

from model2.cache_dataset import load_cached_dataset
from model2.evaluate_cv import AUG_CACHE_PATH, get_track_group_ids
from model2.features import GroupScaleTransformer


def test_extra_model():
    print("=" * 85)
    print("TASK 6: EVALUATING EXTRA MODEL (HistGradientBoosting) ON GROUP-CV")
    print("=" * 85)

    X, y, meta = load_cached_dataset()
    groups = get_track_group_ids(meta["filenames"])

    aug_payload = joblib.load(AUG_CACHE_PATH)
    X_aug_all = aug_payload["X_aug"]
    y_aug_all = aug_payload["y_aug"]
    parent_indices = aug_payload["parent_indices"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    def _eval_fold(fold, tr_idx, val_idx):
        aug_mask = np.isin(parent_indices, tr_idx)
        X_tr = np.vstack([X[tr_idx], X_aug_all[aug_mask]])
        y_tr = np.hstack([y[tr_idx], y_aug_all[aug_mask]])
        X_val = X[val_idx]
        y_val = y[val_idx]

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
        clf_hgb = HistGradientBoostingClassifier(
            max_iter=100, class_weight="balanced", random_state=42
        )

        clf_rbf.fit(X_tr, y_tr)
        clf_lr.fit(X_tr, y_tr)
        clf_hgb.fit(X_tr, y_tr)

        p_rbf = clf_rbf.predict_proba(X_val)
        p_lr = clf_lr.predict_proba(X_val)
        p_hgb = clf_hgb.predict_proba(X_val)

        return y_val, p_rbf, p_lr, p_hgb

    t0 = time.time()
    results = joblib.Parallel(n_jobs=5)(
        joblib.delayed(_eval_fold)(fold, tr_idx, val_idx)
        for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1)
    )
    print(f"-> 5 folds completed in {time.time() - t0:.1f}s!\n")

    combos = [
        ("Base Winner: [1*RBF + 1*LR]",          lambda r, l, h: 0.5 * r + 0.5 * l),
        ("Trio Equal: [1*RBF + 1*LR + 1*HGB]",   lambda r, l, h: (r + l + h) / 3.0),
        ("Trio Balanced: [2*RBF + 2*LR + 1*HGB]",lambda r, l, h: (2*r + 2*l + h) / 5.0),
        ("Trio SVM-Heavy: [3*RBF + 1*LR + 1*HGB]", lambda r, l, h: (3*r + l + h) / 5.0),
    ]

    print("=" * 85)
    print("TASK 6 MODEL SELECTION SCOREBOARD")
    print("=" * 85)
    header = f"{'Ensemble Configuration':<38} | {'Mean Acc':<13} | {'Weighted F1':<13} | {'Macro F1':<13}"
    print(header)
    print("-" * 85)

    for name, combiner in combos:
        fold_accs, fold_wf1s, fold_mf1s = [], [], []
        for (y_val, p_rbf, p_lr, p_hgb) in results:
            p_ens = combiner(p_rbf, p_lr, p_hgb)
            preds = np.argmax(p_ens, axis=1)
            fold_accs.append(accuracy_score(y_val, preds))
            fold_wf1s.append(f1_score(y_val, preds, average="weighted"))
            fold_mf1s.append(f1_score(y_val, preds, average="macro"))

        acc_mean, acc_std = np.mean(fold_accs), np.std(fold_accs)
        wf1_mean, wf1_std = np.mean(fold_wf1s), np.std(fold_wf1s)
        mf1_mean, mf1_std = np.mean(fold_mf1s), np.std(fold_mf1s)
        print(f"{name:<38} | {acc_mean*100:5.2f}% +/- {acc_std*100:4.2f}% | {wf1_mean:6.4f} +/- {wf1_std:5.4f} | {mf1_mean:6.4f} +/- {mf1_std:5.4f}")
    print("=" * 85)


if __name__ == "__main__":
    test_extra_model()

"""
model3/evaluate_cv.py
================================================================================
Leak-Free 5-Fold Stratified Group Cross-Validation Scoreboard for Model 3.
Evaluates the complete 3-Branch Model 3 pipeline across 232 physical sign tracks.
"""

import pathlib
import sys
import time
from typing import List
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model3.augment_dataset import build_and_cache_augmented_dataset
from model3.cache_dataset import load_cached_dataset
from model3.features import DIGIT_DIM, PRIMARY_DIM, Model3DualSpecialistPipeline
from model3.train_model import make_primary_specialist, make_speed_specialist

CLASS_NAMES = {
    0: "Speed 20",
    1: "Speed 30",
    2: "No Trucks",
    3: "Priority Triangle",
    4: "Go Straight",
}


def get_track_group_ids(filenames: List[str]) -> np.ndarray:
    groups = []
    for fn in filenames:
        p = pathlib.Path(fn)
        parts = p.stem.split("_")
        if len(parts) >= 2:
            groups.append(f"{p.parent.name}_{parts[1]}")
        else:
            groups.append(p.stem)
    return np.array(groups)


def run_cv_evaluation():
    print("=" * 85)
    print("MODEL 3: LEAK-FREE 5-FOLD STRATIFIED GROUP CROSS-VALIDATION (3-BRANCH)")
    print("=" * 85)

    X, y, meta = load_cached_dataset()
    groups = get_track_group_ids(meta["filenames"])
    aug = build_and_cache_augmented_dataset(force=False)
    X_mild, y_mild, pidx_mild = aug["X_mild"], aug["y_mild"], aug["pidx_mild"]
    X_stress, y_stress, pidx_stress = aug["X_aug"], aug["y_aug"], aug["parent_indices"]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accs, fold_wf1s, fold_mf1s, fold_c0s = [], [], [], []
    y_true_all, y_pred_all = [], []

    t0 = time.time()
    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        m_mask = np.isin(pidx_mild, tr_idx)
        s_mask = np.isin(pidx_stress, tr_idx)

        X_tr_A = np.vstack([X[tr_idx, :PRIMARY_DIM], X_mild[m_mask, :PRIMARY_DIM]])
        y_tr_A = np.hstack([y[tr_idx], y_mild[m_mask]])

        X_tr_B = np.vstack([X[tr_idx, :PRIMARY_DIM], X_stress[s_mask, :PRIMARY_DIM]])
        y_tr_B = np.hstack([y[tr_idx], y_stress[s_mask]])

        y_tr_o = y[tr_idx]
        m_o = (y_tr_o == 0) | (y_tr_o == 1)
        m_m = (y_mild[m_mask] == 0) | (y_mild[m_mask] == 1)
        m_s = (y_stress[s_mask] == 0) | (y_stress[s_mask] == 1)

        X_tr_C = np.vstack([
            X[tr_idx][m_o, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
            X_mild[m_mask][m_m, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
            X_stress[s_mask][m_s, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
        ])
        y_tr_C = np.hstack([y_tr_o[m_o], y_mild[m_mask][m_m], y_stress[s_mask][m_s]])

        bA = make_primary_specialist(svm_weight=2, lr_weight=1).fit(X_tr_A, y_tr_A)
        bB = make_primary_specialist(svm_weight=1, lr_weight=1).fit(X_tr_B, y_tr_B)
        bC = make_speed_specialist().fit(X_tr_C, y_tr_C)

        model = Model3DualSpecialistPipeline(
            branch_digit=bA,
            branch_weather=bB,
            branch_speed01=bC,
            weights_digit=np.array([0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32),
            speed_alpha=0.60,
            speed_thresh=0.38,
        )
        y_pred = model.predict(X[val_idx])
        y_val = y[val_idx]

        acc = accuracy_score(y_val, y_pred)
        wf1 = f1_score(y_val, y_pred, average="weighted")
        mf1 = f1_score(y_val, y_pred, average="macro")
        c0_rec = np.mean(y_pred[y_val == 0] == 0)

        fold_accs.append(acc)
        fold_wf1s.append(wf1)
        fold_mf1s.append(mf1)
        fold_c0s.append(c0_rec)
        y_true_all.extend(y_val)
        y_pred_all.extend(y_pred)
        print(f"  Fold {fold}/5: Acc={acc*100:5.2f}% | WeightedF1={wf1:.4f} | MacroF1={mf1:.4f} | C0_rec={c0_rec*100:5.1f}%", flush=True)

    print("\n" + "=" * 85)
    print(f"Mean Accuracy:    {np.mean(fold_accs)*100:5.2f}% +/- {np.std(fold_accs)*100:4.2f}%")
    print(f"Mean Weighted F1: {np.mean(fold_wf1s):.4f} +/- {np.std(fold_wf1s):.4f}")
    print(f"Mean Macro F1:    {np.mean(fold_mf1s):.4f} +/- {np.std(fold_mf1s):.4f}")
    print(f"Mean C0 Recall:   {np.mean(fold_c0s)*100:5.1f}% +/- {np.std(fold_c0s)*100:4.1f}%")
    print(f"Total CV Runtime: {time.time() - t0:.1f}s")
    print("=" * 85)
    print(classification_report(y_true_all, y_pred_all, target_names=[CLASS_NAMES[i] for i in range(5)], digits=4))
    print("CONFUSION MATRIX:\n", confusion_matrix(y_true_all, y_pred_all))


if __name__ == "__main__":
    run_cv_evaluation()

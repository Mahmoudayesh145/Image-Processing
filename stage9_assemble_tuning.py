"""
Stage 9 Tuning: Assemble, Branch Group Weights & PCA Compression
================================================================
Optimizes:
1. Branch group weights w_A, w_A2, w_C, w_D in [0.25, 4.0] to balance
   the high-dimensional HOG features with compact color and geometry cues.
2. PCA variance retention: Off vs 99% vs 95% (fit inside each fold).
3. Branch E (Quality Vector, 5 dims) is appended uncompressed.

Evaluated across the 5 frozen folds using SVC(C=10, gamma='scale').
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")


def evaluate_weights_and_pca(
    branches: Dict[str, np.ndarray],
    weights: Dict[str, float],
    pca_variance: float | None,
    df: pd.DataFrame,
    cv_df: pd.DataFrame,
    is_train_cv: np.ndarray,
    y_cv: np.ndarray,
) -> dict:
    branch_keys = ["A", "A2", "C", "D"]
    fold_scores = []
    oof_preds = np.zeros(len(cv_df), dtype=int)
    t0 = time.time()
    n_components_used = []

    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask

        # 1. Standardize and weight each main branch
        train_parts = []
        val_parts = []
        for k in branch_keys:
            raw_k = branches[k][is_train_cv]
            scaler = StandardScaler()
            s_train = scaler.fit_transform(raw_k[train_mask]) * weights[k]
            s_val = scaler.transform(raw_k[val_mask]) * weights[k]
            train_parts.append(s_train)
            val_parts.append(s_val)

        X_main_train = np.hstack(train_parts)
        X_main_val = np.hstack(val_parts)

        # 2. Optional PCA compression
        if pca_variance is not None:
            pca = PCA(n_components=pca_variance, random_state=42)
            X_main_train = pca.fit_transform(X_main_train)
            X_main_val = pca.transform(X_main_val)
            n_components_used.append(X_main_train.shape[1])
        else:
            n_components_used.append(X_main_train.shape[1])

        # 3. Append Branch E (Quality Vector, never compressed)
        raw_e = branches["E"][is_train_cv]
        X_train = np.hstack([X_main_train, raw_e[train_mask]])
        X_val = np.hstack([X_main_val, raw_e[val_mask]])

        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        clf.fit(X_train, y_cv[train_mask])
        preds = clf.predict(X_val)
        oof_preds[val_mask] = preds

        f1_wt = f1_score(y_cv[val_mask], preds, average="weighted")
        fold_scores.append(f1_wt)

    elapsed = time.time() - t0
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    oof_weighted = float(f1_score(y_cv, oof_preds, average="weighted"))
    oof_macro = float(f1_score(y_cv, oof_preds, average="macro"))

    report = classification_report(y_cv, oof_preds, output_dict=True)
    c0_f1 = report["0"]["f1-score"] * 100.0
    c1_f1 = report["1"]["f1-score"] * 100.0
    c4_f1 = report["4"]["f1-score"] * 100.0

    return {
        "weights": weights,
        "pca_variance": pca_variance,
        "final_dim": int(np.mean(n_components_used)) + 5,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "class_0_f1": round(c0_f1, 2),
        "class_1_f1": round(c1_f1, 2),
        "class_4_f1": round(c4_f1, 2),
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    raw_branches_file = OUTPUT_DIR / "stage8_all_raw_branches.joblib"
    branches = joblib.load(raw_branches_file)

    is_train_cv = df["split"].str.startswith("fold_").values
    cv_df = df[is_train_cv].reset_index(drop=True)
    y_cv = cv_df["class"].values

    # Candidate weight schemes
    candidate_schemes = [
        ("W_all_ones", {"A": 1.0, "A2": 1.0, "C": 1.0, "D": 1.0}),
        ("W_boost_inner_hog", {"A": 1.0, "A2": 1.5, "C": 1.0, "D": 1.0}),
        ("W_boost_color_geo", {"A": 1.0, "A2": 1.0, "C": 2.0, "D": 1.5}),
        ("W_balanced_hybrid_1", {"A": 1.0, "A2": 1.5, "C": 1.5, "D": 1.2}),
        ("W_balanced_hybrid_2", {"A": 0.8, "A2": 1.6, "C": 1.8, "D": 1.2}),
        ("W_heavy_inner_roi", {"A": 0.7, "A2": 2.0, "C": 1.5, "D": 1.0}),
    ]

    # Evaluate weight schemes with PCA=None
    results = []
    print("\n--- Evaluating Branch Group Weight Configurations (PCA=Off) ---")
    for name, w in candidate_schemes:
        print(f"\nRunning {name}: weights={w} ...")
        res = evaluate_weights_and_pca(branches, w, None, df, cv_df, is_train_cv, y_cv)
        res["name"] = name
        results.append(res)
        print(f"  Mean Weighted F1: {res['mean_weighted_f1']:.2f}% ± {res['std_weighted_f1']:.2f}% | Macro F1: {res['oof_macro_f1']:.2f}% | Class 0: {res['class_0_f1']:.2f}%")

    # Pick best weight scheme
    best_weight_res = max(results, key=lambda x: x["mean_weighted_f1"])
    best_w = best_weight_res["weights"]
    print(f"\nBest weight scheme: {best_weight_res['name']} with {best_weight_res['mean_weighted_f1']:.2f}%")

    # Evaluate PCA compression on best weights: 99%, 95%, 90%
    print("\n--- Evaluating PCA Compression on Winning Weights ---")
    pca_candidates = [
        ("PCA_99_var", 0.99),
        ("PCA_95_var", 0.95),
        ("PCA_90_var", 0.90),
    ]
    for p_name, p_val in pca_candidates:
        print(f"\nRunning {p_name} ({p_val * 100:.0f}% variance) ...")
        res = evaluate_weights_and_pca(branches, best_w, p_val, df, cv_df, is_train_cv, y_cv)
        res["name"] = f"{best_weight_res['name']}_{p_name}"
        results.append(res)
        print(f"  Dim: {res['final_dim']} | Mean Weighted F1: {res['mean_weighted_f1']:.2f}% ± {res['std_weighted_f1']:.2f}% | Macro F1: {res['oof_macro_f1']:.2f}% | Runtime: {res['runtime_s']}s")

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("STAGE 9 ASSEMBLE, WEIGHTS & PCA COMPARISON SUMMARY")
    print("=" * 90)
    print(results_df[["name", "final_dim", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "class_0_f1", "class_4_f1", "runtime_s"]])

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_9_Assemble",
            "description": f"Assemble: {res['name']}, Dim={res['final_dim']}, PCA={res['pca_variance']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 9 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

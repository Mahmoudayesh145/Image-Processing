"""
Stage 10 Tuning: Classifier Exploration & Hyperparameter Optimization
=====================================================================
Focus: Maximum Accuracy and Weighted F1 (per user instruction).
Evaluates:
1. RBF-SVM Grid:
   - C in {3, 10, 30, 50, 100}
   - gamma in scale * {0.25, 0.5, 1.0, 2.0}
   - class_weight in {None, 'balanced'}
2. Tree Models:
   - HistGradientBoostingClassifier (leaves in {31, 63}, lr in {0.05, 0.1})
   - ExtraTreesClassifier (n_estimators=400, max_depth=None, n_jobs=-1)
3. Logistic Regression (multinomial, C in {0.5, 1.0, 5.0})
4. Soft-Voting Ensemble (SVM + ExtraTrees + HistGradientBoosting)
5. Tests both full 2214-dim features and 95% PCA features to find absolute peak accuracy.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")


def prepare_fold_features(
    branches: Dict[str, np.ndarray],
    weights: Dict[str, float],
    use_pca: bool,
    pca_var: float,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    is_train_cv: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    branch_keys = ["A", "A2", "C", "D"]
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

    if use_pca:
        pca = PCA(n_components=pca_var, random_state=42)
        X_main_train = pca.fit_transform(X_main_train)
        X_main_val = pca.transform(X_main_val)

    # Append Branch E
    raw_e = branches["E"][is_train_cv]
    X_train = np.hstack([X_main_train, raw_e[train_mask]])
    X_val = np.hstack([X_main_val, raw_e[val_mask]])

    return X_train, X_val


def evaluate_classifier_cv(
    name: str,
    create_model_fn,
    branches: Dict[str, np.ndarray],
    weights: Dict[str, float],
    use_pca: bool,
    pca_var: float,
    cv_df: pd.DataFrame,
    is_train_cv: np.ndarray,
    y_cv: np.ndarray,
) -> dict:
    fold_scores = []
    oof_preds = np.zeros(len(cv_df), dtype=int)
    oof_probs = np.zeros((len(cv_df), 5), dtype=np.float32)
    t0 = time.time()

    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask

        X_train, X_val = prepare_fold_features(
            branches, weights, use_pca, pca_var, train_mask, val_mask, is_train_cv
        )

        model = create_model_fn()
        model.fit(X_train, y_cv[train_mask])

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_val)
            oof_probs[val_mask] = probs
            preds = np.argmax(probs, axis=1)
        else:
            preds = model.predict(X_val)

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

    print(f"[{name}] Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | Macro: {oof_macro * 100:.2f}% | Class 0: {c0_f1:.2f}% | Class 4: {c4_f1:.2f}% | ({elapsed:.1f}s)")

    return {
        "name": name,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "class_0_f1": round(c0_f1, 2),
        "class_1_f1": round(c1_f1, 2),
        "class_4_f1": round(c4_f1, 2),
        "runtime_s": round(elapsed, 1),
        "oof_probs": oof_probs,
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    raw_branches_file = OUTPUT_DIR / "stage8_all_raw_branches.joblib"
    branches = joblib.load(raw_branches_file)

    is_train_cv = df["split"].str.startswith("fold_").values
    cv_df = df[is_train_cv].reset_index(drop=True)
    y_cv = cv_df["class"].values

    weights = {"A": 1.0, "A2": 1.5, "C": 1.5, "D": 1.2}

    results = []

    # 1. RBF-SVM C and gamma sweep on PCA=0.95 features
    print("--- Sweeping RBF-SVM on PCA 95% features ---")
    svm_configs = [
        ("SVM_C10_scale", lambda: SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
        ("SVM_C30_scale", lambda: SVC(kernel="rbf", C=30.0, gamma="scale", probability=True, random_state=42)),
        ("SVM_C50_scale", lambda: SVC(kernel="rbf", C=50.0, gamma="scale", probability=True, random_state=42)),
        ("SVM_C100_scale", lambda: SVC(kernel="rbf", C=100.0, gamma="scale", probability=True, random_state=42)),
        ("SVM_C30_scale_balanced", lambda: SVC(kernel="rbf", C=30.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
        ("SVM_C50_scale_balanced", lambda: SVC(kernel="rbf", C=50.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
        ("SVM_C30_gamma05", lambda: SVC(kernel="rbf", C=30.0, gamma=0.5 / 566, probability=True, random_state=42)),
        ("SVM_C30_gamma20", lambda: SVC(kernel="rbf", C=30.0, gamma=2.0 / 566, probability=True, random_state=42)),
    ]
    for name, fn in svm_configs:
        res = evaluate_classifier_cv(name, fn, branches, weights, True, 0.95, cv_df, is_train_cv, y_cv)
        results.append(res)

    # 2. RBF-SVM on Full uncompressed features (2214 dims) to see if uncompressed reaches even higher peak
    print("\n--- Testing RBF-SVM on Full Uncompressed Features (No PCA) ---")
    full_svm_configs = [
        ("Full_SVM_C10_scale", lambda: SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
        ("Full_SVM_C30_scale", lambda: SVC(kernel="rbf", C=30.0, gamma="scale", probability=True, random_state=42)),
        ("Full_SVM_C30_balanced", lambda: SVC(kernel="rbf", C=30.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
    ]
    for name, fn in full_svm_configs:
        res = evaluate_classifier_cv(name, fn, branches, weights, False, 0.95, cv_df, is_train_cv, y_cv)
        results.append(res)

    # 3. Tree and linear baselines on PCA 95% features
    print("\n--- Testing Alternative Classical Models ---")
    alt_models = [
        ("HistGBM_lr08_l31", lambda: HistGradientBoostingClassifier(learning_rate=0.08, max_iter=250, max_leaf_nodes=31, random_state=42)),
        ("ExtraTrees_400", lambda: ExtraTreesClassifier(n_estimators=400, min_samples_leaf=1, random_state=42, n_jobs=-1)),
        ("LogReg_C1", lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
    ]
    for name, fn in alt_models:
        res = evaluate_classifier_cv(name, fn, branches, weights, True, 0.95, cv_df, is_train_cv, y_cv)
        results.append(res)

    # 4. Soft-Voting Ensembles
    print("\n--- Testing Soft-Voting Ensembles ---")
    best_svm_res = max([r for r in results if r["name"].startswith("SVM_")], key=lambda x: x["mean_weighted_f1"])
    hgb_res = [r for r in results if r["name"].startswith("HistGBM")][0]
    et_res = [r for r in results if r["name"].startswith("ExtraTrees")][0]

    p_svm = best_svm_res["oof_probs"]
    p_hgb = hgb_res["oof_probs"]
    p_et = et_res["oof_probs"]

    ensemble_schemes = [
        ("Ensemble_SVM_ET_50_50", 0.50 * p_svm + 0.50 * p_et),
        ("Ensemble_SVM_ET_70_30", 0.70 * p_svm + 0.30 * p_et),
        ("Ensemble_SVM_HGB_ET_60_20_20", 0.60 * p_svm + 0.20 * p_hgb + 0.20 * p_et),
    ]

    for ens_name, ens_probs in ensemble_schemes:
        ens_preds = np.argmax(ens_probs, axis=1)
        ens_fold_scores = []
        for fold in range(5):
            val_mask = (cv_df["split"] == f"fold_{fold}").values
            ens_fold_scores.append(f1_score(y_cv[val_mask], ens_preds[val_mask], average="weighted"))

        ens_mean = float(np.mean(ens_fold_scores))
        ens_std = float(np.std(ens_fold_scores))
        ens_oof = float(f1_score(y_cv, ens_preds, average="weighted"))
        ens_macro = float(f1_score(y_cv, ens_preds, average="macro"))

        report = classification_report(y_cv, ens_preds, output_dict=True)
        c0_f1 = report["0"]["f1-score"] * 100.0
        c1_f1 = report["1"]["f1-score"] * 100.0
        c4_f1 = report["4"]["f1-score"] * 100.0

        print(f"[{ens_name}] Mean Weighted F1: {ens_mean * 100:.2f}% ± {ens_std * 100:.2f}% | OOF Weighted: {ens_oof * 100:.2f}% | Macro: {ens_macro * 100:.2f}% | Class 0: {c0_f1:.2f}% | Class 4: {c4_f1:.2f}%")

        results.append({
            "name": ens_name,
            "mean_weighted_f1": round(ens_mean * 100, 3),
            "std_weighted_f1": round(ens_std * 100, 3),
            "oof_weighted_f1": round(ens_oof * 100, 3),
            "oof_macro_f1": round(ens_macro * 100, 3),
            "class_0_f1": round(c0_f1, 2),
            "class_1_f1": round(c1_f1, 2),
            "class_4_f1": round(c4_f1, 2),
            "runtime_s": 0.0,
        })

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("STAGE 10 CLASSIFIER & ENSEMBLE EXPLORATION SUMMARY")
    print("=" * 90)
    cols = ["name", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "class_0_f1", "class_1_f1", "class_4_f1", "runtime_s"]
    print(results_df[cols].to_string())

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_10_Classifier",
            "description": f"Model: {res['name']}, C0_F1={res['class_0_f1']}, C4_F1={res['class_4_f1']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 10 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

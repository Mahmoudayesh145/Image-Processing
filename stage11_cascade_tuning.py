"""
Stage 11 Tuning: 20-vs-30 Cascade Specialist Evaluation
=======================================================
Evaluates the 2-stage cascaded decision pipeline across the 5 frozen folds:
Stage A: 5-class Full RBF-SVM
Stage B: Binary Specialist trained exclusively on Classes 0 and 1 using Branch F features

Sweeps:
- Specialist C in {1.0, 10.0, 30.0}
- Routing condition: top class in {0, 1} vs P(0)+P(1) >= theta {0.5, 0.6, 0.7}
- Blend weight alpha in {0.5, 0.75, 1.0}
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from pipeline.specialist import extract_branch_f
from stage10_classifier_tuning import prepare_fold_features
from stage5_illumination_tuning import process_luminance
from stage6_color_tuning import apply_c1_balance

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")

BEST_S5_CONFIG = {
    "use_lab": True,
    "stretch_pct": (2, 98),
    "use_gamma": True,
    "gamma_target": 0.45,
    "gamma_gate_delta": 40.0,
    "use_flat_field": False,
    "use_clahe": True,
    "clahe_clip": 3.0,
    "clahe_grid": 4,
    "clahe_spread_thresh": 109.3,
}
BEST_S6_COLOR = {"s_max": 89, "v_min": 128, "alpha": 0.5}
PRIMARY_WEIGHTS = {"A": 1.0, "A2": 1.5, "C": 1.5, "D": 1.2}


def get_or_extract_branch_f(df: pd.DataFrame) -> np.ndarray:
    cache_path = OUTPUT_DIR / "branch_f_features.joblib"
    if cache_path.is_file():
        print(f"Loading cached Branch F features from {cache_path}...")
        return joblib.load(cache_path)

    feats = []
    print("Extracting Branch F (20-vs-30 specialist) features for the entire dataset...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Branch F Extraction"):
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        balanced = apply_c1_balance(img, BEST_S6_COLOR["s_max"], BEST_S6_COLOR["v_min"], BEST_S6_COLOR["alpha"])
        lum = process_luminance(
            img_bgr=balanced,
            target_size=64,
            use_lab=BEST_S5_CONFIG["use_lab"],
            stretch_pct=BEST_S5_CONFIG["stretch_pct"],
            use_gamma=BEST_S5_CONFIG["use_gamma"],
            gamma_target=BEST_S5_CONFIG["gamma_target"],
            gamma_gate_delta=BEST_S5_CONFIG["gamma_gate_delta"],
            use_flat_field=BEST_S5_CONFIG["use_flat_field"],
            flat_field_sigma=16.0,
            use_clahe=BEST_S5_CONFIG["use_clahe"],
            clahe_clip=BEST_S5_CONFIG["clahe_clip"],
            clahe_grid=BEST_S5_CONFIG["clahe_grid"],
            clahe_spread_thresh=BEST_S5_CONFIG["clahe_spread_thresh"],
            contrast_spread=row["contrast_spread"],
        )
        f_feat = extract_branch_f(lum)
        feats.append(f_feat)

    features = np.array(feats, dtype=np.float32)
    joblib.dump(features, cache_path)
    print(f"Cached Branch F features: {features.shape} ({features.nbytes / 1e6:.1f} MB)")
    return features


def evaluate_cascade(
    name: str,
    theta: float | str,
    alpha: float,
    c_spec: float,
    primary_oof_probs: np.ndarray,
    primary_models: list,
    branches: dict,
    branch_f: np.ndarray,
    df: pd.DataFrame,
    cv_df: pd.DataFrame,
    is_train_cv: np.ndarray,
    y_cv: np.ndarray,
) -> dict:
    t0 = time.time()
    oof_preds = np.zeros(len(cv_df), dtype=int)
    fold_scores = []

    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask

        # 1. Train specialist on Classes 0 and 1 only
        train_01_mask = train_mask & ((y_cv == 0) | (y_cv == 1))
        f_train = branch_f[is_train_cv][train_01_mask]
        y_train_01 = y_cv[train_01_mask]  # labels 0 and 1

        scaler_f = StandardScaler()
        f_train_scaled = scaler_f.fit_transform(f_train)
        f_val_scaled = scaler_f.transform(branch_f[is_train_cv][val_mask])

        specialist = SVC(
            kernel="rbf",
            C=c_spec,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )
        specialist.fit(f_train_scaled, y_train_01)

        # 2. Get specialist probabilities for validation samples
        # specialist.classes_ is [0, 1]
        spec_probs_val = specialist.predict_proba(f_val_scaled)
        prob_spec_0 = spec_probs_val[:, 0]

        # 3. Route and blend with primary model probabilities
        probs_A_val = primary_oof_probs[val_mask]
        val_preds = np.argmax(probs_A_val, axis=1)

        for i in range(len(probs_A_val)):
            p0 = probs_A_val[i, 0]
            p1 = probs_A_val[i, 1]
            sum_01 = p0 + p1
            top_class = val_preds[i]

            should_route = False
            if theta == "top_0_or_1":
                should_route = (top_class in (0, 1))
            else:
                should_route = (sum_01 >= float(theta)) or (top_class in (0, 1))

            if should_route:
                p_A_0_given_01 = (p0 / max(sum_01, 1e-6))
                p_spec_0 = prob_spec_0[i]
                p_blended_0 = alpha * p_spec_0 + (1.0 - alpha) * p_A_0_given_01

                if p_blended_0 >= 0.50:
                    val_preds[i] = 0
                else:
                    val_preds[i] = 1

        oof_preds[val_mask] = val_preds
        f1_wt = f1_score(y_cv[val_mask], val_preds, average="weighted")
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

    cm = confusion_matrix(y_cv, oof_preds)
    total_01_errs = int(cm[0, 1] + cm[1, 0])
    total_errs = int(np.sum(cm) - np.trace(cm))

    print(f"[{name}] Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | Macro F1: {oof_macro * 100:.2f}% | Class 0: {c0_f1:.2f}% | Class 1: {c1_f1:.2f}% | 0-1 Errs: {total_01_errs} (Total: {total_errs}) | ({elapsed:.1f}s)")

    return {
        "name": name,
        "theta": str(theta),
        "alpha": alpha,
        "c_spec": c_spec,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "class_0_f1": round(c0_f1, 2),
        "class_1_f1": round(c1_f1, 2),
        "class_4_f1": round(c4_f1, 2),
        "total_01_errs": total_01_errs,
        "total_errs": total_errs,
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    raw_branches_file = OUTPUT_DIR / "stage8_all_raw_branches.joblib"
    branches = joblib.load(raw_branches_file)
    branch_f = get_or_extract_branch_f(df)

    is_train_cv = df["split"].str.startswith("fold_").values
    cv_df = df[is_train_cv].reset_index(drop=True)
    y_cv = cv_df["class"].values

    # 1. Fit primary 5-class model to get out-of-fold probability distributions
    print("\nExtracting out-of-fold probability distributions from primary 5-class SVM...")
    primary_probs_file = OUTPUT_DIR / "primary_svm_oof_probs.joblib"
    if primary_probs_file.is_file():
        primary_oof_probs = joblib.load(primary_probs_file)
    else:
        primary_oof_probs = np.zeros((len(cv_df), 5), dtype=np.float32)
        for fold in range(5):
            val_mask = (cv_df["split"] == f"fold_{fold}").values
            train_mask = ~val_mask
            X_train, X_val = prepare_fold_features(
                branches, PRIMARY_WEIGHTS, False, 0.95, train_mask, val_mask, is_train_cv
            )
            clf = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
            clf.fit(X_train, y_cv[train_mask])
            primary_oof_probs[val_mask] = clf.predict_proba(X_val)
        joblib.dump(primary_oof_probs, primary_probs_file)

    # Baseline without cascade (Stage 10 winner)
    p_baseline_preds = np.argmax(primary_oof_probs, axis=1)
    base_cm = confusion_matrix(y_cv, p_baseline_preds)
    base_01_errs = int(base_cm[0, 1] + base_cm[1, 0])
    base_f1 = float(f1_score(y_cv, p_baseline_preds, average="weighted"))
    print(f"Primary 5-Class Baseline: Weighted F1 = {base_f1 * 100:.2f}%, 0-1 Errors = {base_01_errs} (Total Errors = {np.sum(base_cm) - np.trace(base_cm)})")

    # 2. Grid Sweep on Cascade parameters
    print("\n--- Sweeping Cascade Parameters (Specialist C, Routing Theta, Blend Alpha) ---")
    configs = [
        ("Cascade_C10_top01_a10", "top_0_or_1", 1.0, 10.0),
        ("Cascade_C10_top01_a75", "top_0_or_1", 0.75, 10.0),
        ("Cascade_C10_top01_a50", "top_0_or_1", 0.50, 10.0),
        ("Cascade_C30_top01_a75", "top_0_or_1", 0.75, 30.0),
        ("Cascade_C10_theta60_a75", 0.60, 0.75, 10.0),
        ("Cascade_C10_theta50_a75", 0.50, 0.75, 10.0),
        ("Cascade_C30_theta60_a75", 0.60, 0.75, 30.0),
        ("Cascade_C1_top01_a75", "top_0_or_1", 0.75, 1.0),
    ]

    results = []
    for name, theta, alpha, c_spec in configs:
        res = evaluate_cascade(
            name, theta, alpha, c_spec, primary_oof_probs, None, branches, branch_f, df, cv_df, is_train_cv, y_cv
        )
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("STAGE 11 20-VS-30 CASCADE SPECIALIST COMPARISON SUMMARY")
    print("=" * 90)
    cols = ["name", "theta", "alpha", "c_spec", "mean_weighted_f1", "oof_macro_f1", "class_0_f1", "total_01_errs", "total_errs"]
    print(results_df[cols].to_string())

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_11_Cascade",
            "description": f"Cascade: {res['name']}, C0_F1={res['class_0_f1']}, 01_Errs={res['total_01_errs']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 11 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

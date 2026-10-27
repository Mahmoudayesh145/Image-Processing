"""
Stage 8 Tuning: Multi-Branch Feature Extraction & Staged Fusion
==============================================================
Systematic evaluation of feature branches:
Branch A:  Global HOG (1764)
Branch A2: Inner-ROI HOG (324)
Branch B:  Spatial LBP (160)
Branch C:  Soft Color Grid (108)
Branch D:  Concentric Geometry (13)
Branch E:  Quality Vector (5)

Follows the Stage 8 protocol:
1. Add branches sequentially (A -> A+A2 -> A+A2+B -> A+A2+B+C -> A+A2+B+C+D -> All+E).
2. Apply per-branch standardization within each fold so no branch dominates the RBF kernel.
3. Perform drop-one ablations on the winning set to rank branch importance.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from pipeline.features import FeatureBranchExtractor
from stage5_illumination_tuning import process_luminance
from stage6_color_tuning import apply_c1_balance

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
AUDIT_FILE = Path("evaluation_harness/data_audit.csv")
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


def extract_all_raw_branches(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    cache_path = OUTPUT_DIR / "stage8_all_raw_branches.joblib"
    if cache_path.is_file():
        print(f"Loading cached raw feature branches from {cache_path}...")
        return joblib.load(cache_path)

    extractor = FeatureBranchExtractor()
    branch_A = []
    branch_A2 = []
    branch_B = []
    branch_C = []
    branch_D = []
    branch_E = []

    print("Extracting all 6 feature branches for the entire dataset...")
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Feature Branches"):
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img_raw = cv2.imdecode(data, cv2.IMREAD_COLOR)

        # Stage 2 raw quality vector
        q_raw = np.array([
            row["mean_v"], row["mean_s"], row["contrast_spread"],
            row["log_laplacian_var"], row["log_size"]
        ], dtype=np.float32)
        feat_e = extractor.extract_branch_e(q_raw)

        # Stage 6 color balance
        balanced = apply_c1_balance(img_raw, BEST_S6_COLOR["s_max"], BEST_S6_COLOR["v_min"], BEST_S6_COLOR["alpha"])
        resized_64 = cv2.resize(balanced, (64, 64), interpolation=cv2.INTER_AREA)

        # Stage 5 illumination processed luminance
        lum_64 = process_luminance(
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

        feat_a = extractor.extract_branch_a(lum_64)
        feat_a2 = extractor.extract_branch_a2(lum_64)
        feat_b = extractor.extract_branch_b(lum_64)
        feat_c = extractor.extract_branch_c(resized_64)
        feat_d = extractor.extract_branch_d(resized_64)

        branch_A.append(feat_a)
        branch_A2.append(feat_a2)
        branch_B.append(feat_b)
        branch_C.append(feat_c)
        branch_D.append(feat_d)
        branch_E.append(feat_e)

    branches = {
        "A": np.array(branch_A, dtype=np.float32),
        "A2": np.array(branch_A2, dtype=np.float32),
        "B": np.array(branch_B, dtype=np.float32),
        "C": np.array(branch_C, dtype=np.float32),
        "D": np.array(branch_D, dtype=np.float32),
        "E": np.array(branch_E, dtype=np.float32),
    }

    joblib.dump(branches, cache_path)
    print("All feature branches cached successfully:")
    for k, v in branches.items():
        print(f"  Branch {k}: shape {v.shape} ({v.nbytes / 1e6:.1f} MB)")
    return branches


def evaluate_branch_combination(name: str, branch_keys: List[str], branches: Dict[str, np.ndarray], df: pd.DataFrame):
    print(f"\n--- Evaluating Combination: {name} (Branches: {branch_keys}) ---")
    
    is_train_cv = df["split"].str.startswith("fold_")
    cv_df = df[is_train_cv].reset_index(drop=True)
    y_cv = cv_df["class"].values

    total_dim = sum(branches[k].shape[1] for k in branch_keys)
    fold_scores = []
    oof_preds = np.zeros(len(cv_df), dtype=int)
    t0 = time.time()

    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask

        # Standardize each branch independently inside the fold
        train_blocks = []
        val_blocks = []
        for k in branch_keys:
            raw_k = branches[k][is_train_cv.values]
            if k == "E":
                # Branch E is already standardized by calibrated scaler
                train_blocks.append(raw_k[train_mask])
                val_blocks.append(raw_k[val_mask])
            else:
                scaler = StandardScaler()
                train_blocks.append(scaler.fit_transform(raw_k[train_mask]))
                val_blocks.append(scaler.transform(raw_k[val_mask]))

        X_train = np.hstack(train_blocks)
        X_val = np.hstack(val_blocks)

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

    print(f"  Total Feature Dim: {total_dim}")
    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Class 0 (Speed 20): {c0_f1:.2f}% | Class 1 (Speed 30): {c1_f1:.2f}% | Class 4 (Straight): {c4_f1:.2f}%")

    return {
        "name": name,
        "branches": "+".join(branch_keys),
        "feature_dim": total_dim,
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

    branches = extract_all_raw_branches(df)

    # 1. Forward Addition Ladder
    ladders = [
        ("Ladder_1_A", ["A"]),
        ("Ladder_2_A_A2", ["A", "A2"]),
        ("Ladder_3_A_A2_B", ["A", "A2", "B"]),
        ("Ladder_4_A_A2_B_C", ["A", "A2", "B", "C"]),
        ("Ladder_5_A_A2_B_C_D", ["A", "A2", "B", "C", "D"]),
        ("Ladder_6_ALL_with_E", ["A", "A2", "B", "C", "D", "E"]),
    ]

    results = []
    for name, b_keys in ladders:
        res = evaluate_branch_combination(name, b_keys, branches, df)
        results.append(res)

    # 2. Drop-one Ablations from the full feature set
    drop_ones = [
        ("Drop_A2", ["A", "B", "C", "D", "E"]),
        ("Drop_B", ["A", "A2", "C", "D", "E"]),
        ("Drop_C", ["A", "A2", "B", "D", "E"]),
        ("Drop_D", ["A", "A2", "B", "C", "E"]),
        ("Drop_E", ["A", "A2", "B", "C", "D"]),
    ]
    for name, b_keys in drop_ones:
        res = evaluate_branch_combination(name, b_keys, branches, df)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("STAGE 8 MULTI-BRANCH FEATURE EXTRACTION & ABLATION SUMMARY")
    print("=" * 90)
    print(results_df[["name", "feature_dim", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "class_0_f1", "class_4_f1", "runtime_s"]])

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_8_Features",
            "description": f"Combo: {res['name']}, Dim={res['feature_dim']}, C0_F1={res['class_0_f1']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 8 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

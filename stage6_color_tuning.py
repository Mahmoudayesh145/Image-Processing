"""
Stage 6 Tuning: Color Handling & Cast Correction
================================================
Compares:
- C0: No pixel-level color balancing (pure pass-through, preserving native chromaticities).
- C1: Selective neutral-pixel white balancing (only on pixels with low saturation and high value, gated by cast detection).
  Sweeps:
  * Saturation limit S_max in {0.15, 0.25, 0.35} * 255 (38, 64, 89)
  * Correction strength alpha in {0.5, 1.0}
  * White-point brightness minimum V_min in {0.5, 0.65} * 255 (128, 166)
- Evaluates:
  * Overall Mean Weighted F1
  * Class 4 F1 (Blue sign guard: MUST NOT drop!)
  * Per-class F1 for all classes
"""

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import classification_report, f1_score
from sklearn.svm import SVC
from tqdm import tqdm

from stage5_illumination_tuning import process_luminance

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")

# Frozen best configuration from Stage 5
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


def apply_c1_balance(img_bgr: np.ndarray, s_max: float, v_min: float, alpha: float) -> np.ndarray:
    """
    Selective white balancing on near-neutral pixels.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    # Neutral mask: low saturation, high brightness
    neutral_mask = (s <= s_max) & (v >= v_min)
    if np.count_nonzero(neutral_mask) < 20:
        return img_bgr  # Not enough neutral pixels to estimate white point safely

    # Compute mean B, G, R of neutral pixels
    b_mean = np.mean(img_bgr[:, :, 0][neutral_mask])
    g_mean = np.mean(img_bgr[:, :, 1][neutral_mask])
    r_mean = np.mean(img_bgr[:, :, 2][neutral_mask])

    gray_target = (b_mean + g_mean + r_mean) / 3.0
    if gray_target < 10.0:
        return img_bgr

    # Check for cast: if any channel deviates from gray target by > 10%
    max_dev = max(abs(b_mean - gray_target), abs(g_mean - gray_target), abs(r_mean - gray_target)) / gray_target
    if max_dev < 0.10:
        return img_bgr  # No significant cast detected

    # Gains
    gain_b = 1.0 + alpha * ((gray_target / max(b_mean, 1.0)) - 1.0)
    gain_g = 1.0 + alpha * ((gray_target / max(g_mean, 1.0)) - 1.0)
    gain_r = 1.0 + alpha * ((gray_target / max(r_mean, 1.0)) - 1.0)

    # Clip gains to safe range [0.7, 1.4] so we never over-correct or bleach
    gain_b = float(np.clip(gain_b, 0.7, 1.4))
    gain_g = float(np.clip(gain_g, 0.7, 1.4))
    gain_r = float(np.clip(gain_r, 0.7, 1.4))

    out = img_bgr.astype(np.float32).copy()
    out[:, :, 0] *= gain_b
    out[:, :, 1] *= gain_g
    out[:, :, 2] *= gain_r

    return np.clip(out, 0, 255).astype(np.uint8)


def extract_features(df: pd.DataFrame, method: str, params: dict, cache_name: str) -> np.ndarray:
    cache_file = OUTPUT_DIR / f"features_{cache_name}.joblib"
    if cache_name == "C0_none" and (OUTPUT_DIR / "features_R4_clahe_clip30_grid4.joblib").is_file():
        print("Reusing Stage 5 best features for C0_none...")
        return joblib.load(OUTPUT_DIR / "features_R4_clahe_clip30_grid4.joblib")
    if cache_file.is_file():
        print(f"Loading cached {cache_name} from {cache_file}...")
        return joblib.load(cache_file)

    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {cache_name}", leave=False):
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)

        if method == "C1":
            img = apply_c1_balance(img, params["s_max"], params["v_min"], params["alpha"])

        # Stage 5 best illumination processing
        proc = process_luminance(
            img_bgr=img,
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

        feat = hog(
            proc,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            transform_sqrt=False,
            feature_vector=True,
        )
        feats.append(feat.astype(np.float32))

    features = np.array(feats, dtype=np.float32)
    joblib.dump(features, cache_file)
    return features


def evaluate_config(name: str, method: str, params: dict, df: pd.DataFrame):
    print(f"\n--- Testing Stage 6 Color Config: {name} ---")
    features = extract_features(df, method, params, name)

    is_train_cv = df["split"].str.startswith("fold_")
    cv_df = df[is_train_cv].reset_index(drop=True)
    X_cv = features[is_train_cv.values]
    y_cv = cv_df["class"].values

    fold_scores = []
    oof_preds = np.zeros(len(cv_df), dtype=int)
    t0 = time.time()

    for fold in range(5):
        val_mask = (cv_df["split"] == f"fold_{fold}").values
        train_mask = ~val_mask

        clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)
        clf.fit(X_cv[train_mask], y_cv[train_mask])
        preds = clf.predict(X_cv[val_mask])
        oof_preds[val_mask] = preds

        f1_wt = f1_score(y_cv[val_mask], preds, average="weighted")
        fold_scores.append(f1_wt)

    elapsed = time.time() - t0
    mean_f1 = float(np.mean(fold_scores))
    std_f1 = float(np.std(fold_scores))
    oof_weighted = float(f1_score(y_cv, oof_preds, average="weighted"))
    oof_macro = float(f1_score(y_cv, oof_preds, average="macro"))

    # Per-class scores, specifically checking Class 4
    report = classification_report(y_cv, oof_preds, output_dict=True)
    c4_f1 = report["4"]["f1-score"] * 100.0
    c0_f1 = report["0"]["f1-score"] * 100.0
    c1_f1 = report["1"]["f1-score"] * 100.0

    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Class 4 (Blue Sign) F1: {c4_f1:.2f}% | Class 0 F1: {c0_f1:.2f}% | Class 1 F1: {c1_f1:.2f}%")

    return {
        "name": name,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "class_4_f1": round(c4_f1, 2),
        "class_0_f1": round(c0_f1, 2),
        "class_1_f1": round(c1_f1, 2),
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    configs = [
        ("C0_none", "C0", {}),
        ("C1_s25_v60_a10", "C1", {"s_max": 64, "v_min": 153, "alpha": 1.0}),
        ("C1_s25_v60_a05", "C1", {"s_max": 64, "v_min": 153, "alpha": 0.5}),
        ("C1_s15_v65_a10", "C1", {"s_max": 38, "v_min": 166, "alpha": 1.0}),
        ("C1_s35_v50_a05", "C1", {"s_max": 89, "v_min": 128, "alpha": 0.5}),
    ]

    results = []
    for name, method, params in configs:
        res = evaluate_config(name, method, params, df)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("STAGE 6 COLOR HANDLING COMPARISON SUMMARY")
    print("=" * 80)
    print(results_df[["name", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "class_4_f1", "class_0_f1", "runtime_s"]])

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_6_Color",
            "description": f"Color: {res['name']}, C4_F1={res['class_4_f1']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 6 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

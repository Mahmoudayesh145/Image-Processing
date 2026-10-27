"""
Stage 5 Tuning: Illumination & Contrast Normalization on Luminance (Lab L channel)
==================================================================================
Builds an ablation ladder on the frozen 5 folds:
Rung 0: Baseline S=64 (Percentile stretch [2, 98] on Grayscale) -> 95.72%
Rung 1: Luminance channel extraction (Lab L) vs Grayscale, percentile sweep (low {1, 2, 5}, high {95, 98, 99})
Rung 2: Adaptive gamma correction toward target mean (0.45, 0.50, 0.55), gated by |mean_v - 128| > 40
Rung 3: Flat-field illumination gradient removal (sigma in {S/8, S/4, S/2} = {8, 16, 32})
Rung 4: Quality-gated CLAHE on low-contrast subset (clipLimit in {1.5, 2.0, 3.0}, tiles in {2x2, 3x3, 4x4, 8x8})

All evaluated across the 5 frozen folds using HOG (64x64, 8x8 cell, 2x2 block, L2-Hys) + SVC(C=10, scale).
"""

import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from tqdm import tqdm

SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
RESULTS_FILE = Path("results.csv")
OUTPUT_DIR = Path("evaluation_harness")


def process_luminance(
    img_bgr: np.ndarray,
    target_size: int,
    use_lab: bool,
    stretch_pct: tuple,  # (p_low, p_high)
    use_gamma: bool,
    gamma_target: float,
    gamma_gate_delta: float,
    use_flat_field: bool,
    flat_field_sigma: float,
    use_clahe: bool,
    clahe_clip: float,
    clahe_grid: int,
    clahe_spread_thresh: float,
    contrast_spread: float,
) -> np.ndarray:
    # 1. Resize to target_size
    h, w = img_bgr.shape[:2]
    interp = cv2.INTER_AREA if (h >= target_size and w >= target_size) else cv2.INTER_LINEAR
    resized = cv2.resize(img_bgr, (target_size, target_size), interpolation=interp)

    # 2. Extract luminance channel
    if use_lab:
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        lum = lab[:, :, 0].astype(np.float32)  # 0..255
    else:
        lum = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 3. Flat-field division
    if use_flat_field:
        k_size = int(flat_field_sigma * 4) | 1  # ensure odd
        bg = cv2.GaussianBlur(lum, (k_size, k_size), flat_field_sigma)
        mean_lum = np.mean(lum)
        lum = np.clip((lum / np.maximum(bg, 1.0)) * mean_lum, 0, 255)

    # 4. Percentile stretch
    p_low, p_high = stretch_pct
    v_min, v_max = np.percentile(lum, [p_low, p_high])
    if v_max > v_min:
        lum = np.clip((lum - v_min) * (255.0 / (v_max - v_min)), 0, 255)

    # 5. Adaptive gamma
    if use_gamma:
        cur_mean = float(np.mean(lum))
        if abs(cur_mean - 128.0) > gamma_gate_delta and cur_mean > 5.0 and cur_mean < 250.0:
            # target = gamma_target * 255
            # gamma = ln(target_val / 255) / ln(cur_mean / 255)
            # gamma = ln(gamma_target) / ln(cur_mean / 255)
            gamma = float(np.log(gamma_target) / np.log(cur_mean / 255.0))
            gamma = float(np.clip(gamma, 0.5, 2.0))
            # apply gamma: (I / 255)^gamma * 255
            lum = np.clip(255.0 * np.power(lum / 255.0, gamma), 0, 255)

    lum_uint8 = lum.astype(np.uint8)

    # 6. Quality-gated CLAHE
    if use_clahe and (contrast_spread < clahe_spread_thresh):
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
        lum_uint8 = clahe.apply(lum_uint8)

    return lum_uint8


def extract_features_pipeline(df: pd.DataFrame, cfg: dict, cache_name: str) -> np.ndarray:
    cache_file = OUTPUT_DIR / f"features_{cache_name}.joblib"
    if cache_name == "R0_gray_stretch2_98" and (OUTPUT_DIR / "features_S64_linear.joblib").is_file():
        print(f"Reusing Stage 3 features for {cache_name}...")
        return joblib.load(OUTPUT_DIR / "features_S64_linear.joblib")
    if cache_file.is_file():
        print(f"Loading cached {cache_name} from {cache_file}...")
        return joblib.load(cache_file)

    feats = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {cache_name}", leave=False):
        data = np.fromfile(row["file_path"], dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        proc = process_luminance(
            img_bgr=img,
            target_size=64,
            use_lab=cfg["use_lab"],
            stretch_pct=cfg["stretch_pct"],
            use_gamma=cfg["use_gamma"],
            gamma_target=cfg.get("gamma_target", 0.5),
            gamma_gate_delta=cfg.get("gamma_gate_delta", 40.0),
            use_flat_field=cfg.get("use_flat_field", False),
            flat_field_sigma=cfg.get("flat_field_sigma", 16.0),
            use_clahe=cfg.get("use_clahe", False),
            clahe_clip=cfg.get("clahe_clip", 2.0),
            clahe_grid=cfg.get("clahe_grid", 4),
            clahe_spread_thresh=cfg.get("clahe_spread_thresh", 109.3),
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


def evaluate_config(name: str, cfg: dict, df: pd.DataFrame):
    print(f"\n--- Testing Stage 5 Config: {name} ---")
    features = extract_features_pipeline(df, cfg, name)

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

    cv_df["pred"] = oof_preds
    cv_df["correct"] = (cv_df["class"] == cv_df["pred"])
    defect_f1s = {}
    for defect, grp in cv_df.groupby("defect"):
        wf1 = f1_score(grp["class"], grp["pred"], average="weighted", zero_division=0)
        defect_f1s[defect] = round(wf1 * 100, 2)

    print(f"  Folds Weighted F1: {[round(s * 100, 2) for s in fold_scores]}")
    print(f"  Mean Weighted F1: {mean_f1 * 100:.2f}% ± {std_f1 * 100:.2f}% | OOF Weighted: {oof_weighted * 100:.2f}% | OOF Macro: {oof_macro * 100:.2f}%")
    print(f"  Defect F1s: {defect_f1s}")

    return {
        "name": name,
        "mean_weighted_f1": round(mean_f1 * 100, 3),
        "std_weighted_f1": round(std_f1 * 100, 3),
        "oof_weighted_f1": round(oof_weighted * 100, 3),
        "oof_macro_f1": round(oof_macro * 100, 3),
        "fold_scores": [round(s * 100, 3) for s in fold_scores],
        "defect_f1s": defect_f1s,
        "runtime_s": round(elapsed, 1),
    }


def main():
    df = pd.read_csv(SPLITS_FILE)
    noise_floor = 0.73

    # Define the ablation ladder
    experiments = [
        # Rung 0: Baseline S=64
        ("R0_gray_stretch2_98", {
            "use_lab": False, "stretch_pct": (2, 98), "use_gamma": False, "use_flat_field": False, "use_clahe": False
        }),
        # Rung 1: Lab L channel vs Grayscale, and stretch bounds
        ("R1_lab_stretch2_98", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": False, "use_flat_field": False, "use_clahe": False
        }),
        ("R1_lab_stretch1_99", {
            "use_lab": True, "stretch_pct": (1, 99), "use_gamma": False, "use_flat_field": False, "use_clahe": False
        }),
        ("R1_lab_stretch5_95", {
            "use_lab": True, "stretch_pct": (5, 95), "use_gamma": False, "use_flat_field": False, "use_clahe": False
        }),
        # Rung 2: Adaptive Gamma (with Lab L and best stretch)
        ("R2_gamma_tgt50_gate40", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": False
        }),
        ("R2_gamma_tgt45_gate40", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.45, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": False
        }),
        ("R2_gamma_tgt55_gate40", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.55, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": False
        }),
        # Rung 3: Flat-field illumination gradient removal
        ("R3_flatfield_s16", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": True, "flat_field_sigma": 16.0, "use_clahe": False
        }),
        ("R3_flatfield_s8", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": True, "flat_field_sigma": 8.0, "use_clahe": False
        }),
        # Rung 4: Quality-gated CLAHE (grid and clip limits)
        ("R4_clahe_clip15_grid4", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": True, "clahe_clip": 1.5, "clahe_grid": 4, "clahe_spread_thresh": 109.3
        }),
        ("R4_clahe_clip20_grid4", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": True, "clahe_clip": 2.0, "clahe_grid": 4, "clahe_spread_thresh": 109.3
        }),
        ("R4_clahe_clip20_grid2", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": True, "clahe_clip": 2.0, "clahe_grid": 2, "clahe_spread_thresh": 109.3
        }),
        ("R4_clahe_clip30_grid4", {
            "use_lab": True, "stretch_pct": (2, 98), "use_gamma": True, "gamma_target": 0.50, "gamma_gate_delta": 40.0,
            "use_flat_field": False, "use_clahe": True, "clahe_clip": 3.0, "clahe_grid": 4, "clahe_spread_thresh": 109.3
        }),
    ]

    results = []
    for name, cfg in experiments:
        res = evaluate_config(name, cfg, df)
        results.append(res)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 80)
    print("STAGE 5 ILLUMINATION & CONTRAST ABLATION SUMMARY")
    print("=" * 80)
    print(results_df[["name", "mean_weighted_f1", "std_weighted_f1", "oof_macro_f1", "runtime_s"]])

    for res in results:
        entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "Stage_5_Illumination",
            "description": f"Illumination: {res['name']}",
            "mean_weighted_f1": res["mean_weighted_f1"],
            "std_weighted_f1": res["std_weighted_f1"],
            "overall_oof_weighted_f1": res["oof_weighted_f1"],
            "overall_oof_macro_f1": res["oof_macro_f1"],
            "noise_floor": noise_floor,
            "runtime_s": res["runtime_s"],
        }
        pd.DataFrame([entry]).to_csv(RESULTS_FILE, mode="a", header=False, index=False)

    print(f"\nAll Stage 5 results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()

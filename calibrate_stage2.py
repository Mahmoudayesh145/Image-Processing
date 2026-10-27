"""
Calibrate Stage 2 Quality Thresholds on Frozen Training Folds
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

AUDIT_FILE = Path("evaluation_harness/data_audit.csv")
SPLITS_FILE = Path("evaluation_harness/dataset_splits.csv")
OUTPUT_THRESHOLDS = Path("evaluation_harness/quality_thresholds.json")


def calibrate():
    audit_df = pd.read_csv(AUDIT_FILE)
    splits_df = pd.read_csv(SPLITS_FILE)
    
    merged = pd.merge(audit_df, splits_df[["file_path", "split"]], on="file_path")
    # Strictly training folds only
    train_df = merged[merged["split"].str.startswith("fold_")].copy()
    print(f"Calibrating on {len(train_df)} training images across 5 folds...")

    spread_vals = train_df["contrast_spread"].values
    sharpness_vals = train_df["log_laplacian_var"].values
    mean_v_vals = train_df["mean_v"].values
    mean_s_vals = train_df["mean_s"].values
    size_vals = train_df["log_size"].values

    spread_40th = float(np.percentile(spread_vals, 40))
    sharpness_20th = float(np.percentile(sharpness_vals, 20))
    mean_v_median = float(np.median(mean_v_vals))
    
    # Adaptive gamma gate: triggers when mean_v deviates by > 40 from 128 (i.e. < 88 or > 168)
    mean_v_dark = 128.0 - 40.0
    mean_v_overexposed = 128.0 + 40.0

    raw_matrix = np.column_stack([
        mean_v_vals,
        mean_s_vals,
        spread_vals,
        sharpness_vals,
        size_vals
    ])
    scaler = StandardScaler().fit(raw_matrix)

    thresholds = {
        "spread_40th": spread_40th,
        "sharpness_20th": sharpness_20th,
        "mean_v_median": mean_v_median,
        "mean_v_dark": mean_v_dark,
        "mean_v_overexposed": mean_v_overexposed,
        "scaler_mean": [float(x) for x in scaler.mean_],
        "scaler_scale": [float(x) for x in scaler.scale_],
    }

    with open(OUTPUT_THRESHOLDS, "w") as f:
        json.dump(thresholds, f, indent=2)

    print("Calibrated Quality Thresholds:")
    print(f"  Contrast Spread 40th percentile (CLAHE gate): {spread_40th:.2f}")
    print(f"  Log Laplacian Sharpness 20th percentile (Denoise skip gate): {sharpness_20th:.2f}")
    print(f"  Mean V Dark threshold: < {mean_v_dark:.1f}")
    print(f"  Mean V Overexposed threshold: > {mean_v_overexposed:.1f}")
    print(f"  StandardScaler means: {[round(x, 2) for x in thresholds['scaler_mean']]}")
    print(f"  StandardScaler scales: {[round(x, 2) for x in thresholds['scaler_scale']]}")
    print(f"Saved thresholds to {OUTPUT_THRESHOLDS}")


if __name__ == "__main__":
    calibrate()

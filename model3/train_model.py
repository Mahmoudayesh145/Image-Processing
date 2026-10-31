"""
model3/train_model.py
================================================================================
Builds, verifies, and exports Model 3: The Unified Hybrid Synthesis.
Combines Model 1 (98.49% Soft-Voting Ensemble) and Model 2 (Champion CV Pipeline)
using class-weighted probabilistic fusion.
Exports to:
  - model3/model3.joblib
================================================================================
"""

import pathlib
import sys
import time
import joblib
import numpy as np

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model3
import model3.features
sys.modules["model3"] = model3
sys.modules["model3.features"] = model3.features

from model1.predict import load_model as load_m1
from model2.predict import load_model as load_m2
from model3.features import Model3HybridEnsemble

MODEL3_PATH = PROJECT_ROOT / "model3" / "model3.joblib"


def build_and_export_model3():
    print("=" * 85)
    print("BUILDING MODEL 3: UNIFIED HYBRID SYNTHESIS (MODEL 1 + MODEL 2)")
    print("=" * 85)

    print("\n[1/3] Loading constituent models...")
    m1 = load_m1()
    m2 = load_m2()
    print("      Model 1 and Model 2 loaded successfully!")

    print("\n[2/3] Constructing class-weighted probabilistic fusion ensemble...")
    # Optimal class blend: M1 has 10% on Class 0, 100% on Class 1, 30% on Class 2, 30% on Class 3, 80% on Class 4
    weights_m1 = np.array([0.10, 1.00, 0.30, 0.30, 0.80], dtype=np.float32)
    m3_hybrid = Model3HybridEnsemble(model1=m1, model2=m2, weights_m1=weights_m1)

    # Verify on training cache
    train_cache = PROJECT_ROOT / "data_cache" / "train_features_last_version.joblib"
    if train_cache.is_file():
        payload = joblib.load(train_cache)
        X_orig = payload["X"]
        y_orig = payload["y"]
        preds = m3_hybrid.predict(X_orig)
        acc = np.mean(preds == y_orig)
        print(f"      Verification on pure original dataset (6,960 samples): {acc*100:.2f}%")

    print(f"\n[3/3] Exporting Model 3 to: {MODEL3_PATH}...")
    MODEL3_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(m3_hybrid, MODEL3_PATH, compress=3)
    size_mb = MODEL3_PATH.stat().st_size / (1024 * 1024)
    print(f"      Successfully saved Model 3! File size: {size_mb:.2f} MB")
    print("=" * 85)
    return m3_hybrid


if __name__ == "__main__":
    build_and_export_model3()

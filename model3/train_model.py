"""
model3/train_model.py
================================================================================
Trains and Exports Model 3: Pure-OpenCV Multi-Branch Specialist Ensemble (7,876 Dimensions).
Completely self-contained: Zero imports from model1 or model2, zero skimage.

Architecture:
  - Branch A (Digit/Scale/ColorCast 5-Class Specialist): RBF-SVM + LR on Orig + Mild
  - Branch B (Heavy Weather/Occlusion/Stress 5-Class Specialist): RBF-SVM + LR on Orig + 16-Mode Stress
  - Branch T (Semantic + PCA Occlusion Tree Specialist): HistGB + ExtraTrees on Orig + Stress
  - Branch C (Stage-2 Binary '20 vs 30' Equalized RBF+LR Specialist): Local high-pass + fine 4x4 HOG
  - Branch CT (Stage-2 Binary '20 vs 30' HistGB Specialist): Tree expert on stroke asymmetries

Exports lossless float16-packed & LZMA-compressed bundle to model3/model3.joblib (< 90 MB).
================================================================================
"""

import gc
import os
import pathlib
import shutil
import sys
import tempfile
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure joblib memmap temp files write onto project drive (F:) rather than low-space system temp
_TMP_DIR = PROJECT_ROOT / "data_cache" / "_train_tmp"
_TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(_TMP_DIR))
tempfile.tempdir = str(_TMP_DIR)

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import model3
import model3.features
sys.modules["model3"] = model3
sys.modules["model3.features"] = model3.features

from model3.augment_dataset import build_and_cache_augmented_dataset
from model3.cache_dataset import load_cached_dataset
from model3.features import (
    DIGIT_DIM,
    DIGIT_GROUP_DIMS,
    PRIMARY_DIM,
    PRIMARY_GROUP_DIMS,
    GroupScaleTransformer,
    Model3DualSpecialistPipeline,
    SpeedTreeBranch,
    TreeSemanticBranch,
    cast_sv_precision,
)

MODEL3_PATH = PROJECT_ROOT / "model3" / "model3.joblib"


def _make_calibrated_rbf(c_val: float = 10.0) -> CalibratedClassifierCV:
    # n_jobs=1 avoids multi-worker 276MB+ float64 duplication on memory-constrained Windows hosts
    return CalibratedClassifierCV(
        SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=350, random_state=42),
        cv=3,
        ensemble=False,
        n_jobs=1,
    )


def make_primary_specialist(svm_c: float = 10.0, svm_weight: int = 1, lr_weight: int = 1, soft_clip: float = 6.0) -> Pipeline:
    """5-class calibrated soft-voting ensemble over 13 equalized feature groups."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer(group_dims=PRIMARY_GROUP_DIMS, soft_clip=soft_clip)),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", _make_calibrated_rbf(c_val=svm_c)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)),
            ],
            voting="soft",
            weights=[svm_weight, lr_weight],
        )),
    ])


def make_speed_specialist(svm_c: float = 8.0) -> Pipeline:
    """Stage-2 Binary '20 vs 30' equalized specialist boosting local high-pass glare-immune digits."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer(
            group_dims=DIGIT_GROUP_DIMS,
            group_boosts=[0.8, 0.9, 1.0, 1.0, 1.3, 1.3],
            soft_clip=0.0,
        )),
        ("clf", VotingClassifier(
            estimators=[
                ("rbf", _make_calibrated_rbf(c_val=svm_c)),
                ("lr", LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000, random_state=42)),
            ],
            voting="soft",
            weights=[3, 1],
        )),
    ])


def make_tree_primary_specialist(n_pca: int = 96) -> TreeSemanticBranch:
    return TreeSemanticBranch(n_pca=n_pca)


def make_tree_speed_specialist(n_pca: int = 80) -> SpeedTreeBranch:
    return SpeedTreeBranch(n_pca=n_pca)


def train_model3(clean_checkpoints: bool = True):
    ckpt_dir = PROJECT_ROOT / "data_cache" / "_branch_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    try:
        print("=" * 85)
        print("TRAINING MODEL 3: PURE-OPENCV 5-BRANCH SPECIALIST ENSEMBLE (7,876 DIMS)")
        print("=" * 85)

        print("\n[1/4] Verifying/caching Model 3 training & 16-mode augmentation matrices...", flush=True)
        load_cached_dataset()
        build_and_cache_augmented_dataset(force=False)
        gc.collect()

        ckpt_a = ckpt_dir / "bA.joblib"
        ckpt_b = ckpt_dir / "bB.joblib"
        ckpt_t = ckpt_dir / "bT.joblib"
        ckpt_c = ckpt_dir / "bC.joblib"
        ckpt_ct = ckpt_dir / "bCT.joblib"

        # 1. Branch A (memory-lean load)
        if not ckpt_a.is_file():
            print("\n[2/4] Fitting Branch A (Clean/Scale/Tilt 5-Class Specialist)...", flush=True)
            X_orig, y_orig, _ = load_cached_dataset()
            aug = build_and_cache_augmented_dataset(force=False)
            X_A = np.vstack([X_orig[:, :PRIMARY_DIM], aug["X_mild"][:, :PRIMARY_DIM]])
            y_A = np.hstack([y_orig, aug["y_mild"]])
            del X_orig, y_orig, aug
            gc.collect()
            t0 = time.time()
            branch_digit = make_primary_specialist(svm_c=10.0, svm_weight=2, lr_weight=1, soft_clip=6.0)
            branch_digit.fit(X_A, y_A)
            print(f"      Branch A ({len(y_A)} samples) fitted in {time.time() - t0:.1f}s.", flush=True)
            cast_sv_precision(branch_digit, np.float16)
            joblib.dump(branch_digit, ckpt_a, compress=1)
            del X_A, y_A, branch_digit
            gc.collect()

        # 2. Branch B & Branch T
        if not (ckpt_b.is_file() and ckpt_t.is_file()):
            print("\n[3/4] Fitting Branch B (Stress/Occlusion SVM) & Branch T (Semantic+PCA Tree)...", flush=True)
            X_orig, y_orig, _ = load_cached_dataset()
            aug = build_and_cache_augmented_dataset(force=False)
            X_B = np.vstack([X_orig[:, :PRIMARY_DIM], aug["X_aug"][:, :PRIMARY_DIM]])
            y_B = np.hstack([y_orig, aug["y_aug"]])
            del X_orig, y_orig, aug
            gc.collect()

            if not ckpt_b.is_file():
                t0 = time.time()
                branch_weather = make_primary_specialist(svm_c=10.0, svm_weight=1, lr_weight=1, soft_clip=6.0)
                branch_weather.fit(X_B, y_B)
                print(f"      Branch B ({len(y_B)} samples) fitted in {time.time() - t0:.1f}s.", flush=True)
                cast_sv_precision(branch_weather, np.float16)
                joblib.dump(branch_weather, ckpt_b, compress=1)
                del branch_weather
                gc.collect()

            if not ckpt_t.is_file():
                t0 = time.time()
                branch_tree = make_tree_primary_specialist(n_pca=96)
                branch_tree.fit(X_B, y_B)
                print(f"      Branch T (HGB+ET) fitted in {time.time() - t0:.1f}s.", flush=True)
                joblib.dump(branch_tree, ckpt_t, compress=1)
                del branch_tree
                gc.collect()

            del X_B, y_B
            gc.collect()

        # 3. Branch C & Branch CT
        if not (ckpt_c.is_file() and ckpt_ct.is_file()):
            print("\n[3.5/4] Fitting Stage-2 Binary '20 vs 30' Specialists (Branch C + Branch CT)...", flush=True)
            X_orig, y_orig, _ = load_cached_dataset()
            aug = build_and_cache_augmented_dataset(force=False)
            m_o = (y_orig == 0) | (y_orig == 1)
            m_m = (aug["y_mild"] == 0) | (aug["y_mild"] == 1)
            m_s = (aug["y_aug"] == 0) | (aug["y_aug"] == 1)
            X_C = np.vstack([
                X_orig[m_o, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
                aug["X_mild"][m_m, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
                aug["X_aug"][m_s, PRIMARY_DIM:PRIMARY_DIM + DIGIT_DIM],
            ])
            y_C = np.hstack([y_orig[m_o], aug["y_mild"][m_m], aug["y_aug"][m_s]])
            del X_orig, y_orig, aug
            gc.collect()

            if not ckpt_c.is_file():
                t0 = time.time()
                branch_speed01 = make_speed_specialist(svm_c=8.0)
                branch_speed01.fit(X_C, y_C)
                print(f"      Branch C ({len(y_C)} samples, C0={np.sum(y_C==0)}, C1={np.sum(y_C==1)}) fitted in {time.time() - t0:.1f}s.", flush=True)
                cast_sv_precision(branch_speed01, np.float16)
                joblib.dump(branch_speed01, ckpt_c, compress=1)
                del branch_speed01
                gc.collect()

            if not ckpt_ct.is_file():
                t0 = time.time()
                branch_speed_tree = make_tree_speed_specialist(n_pca=80)
                branch_speed_tree.fit(X_C, y_C)
                print(f"      Branch CT (HistGB) fitted in {time.time() - t0:.1f}s.", flush=True)
                joblib.dump(branch_speed_tree, ckpt_ct, compress=1)
                del branch_speed_tree
                gc.collect()

            del X_C, y_C
            gc.collect()

        # 4. Assemble packed checkpoints and export final LZMA bundle
        print("\n[4/4] Packaging Model3DualSpecialistPipeline & compressing (< 100 MB Git limit)...", flush=True)
        branch_digit = joblib.load(ckpt_a)
        branch_weather = joblib.load(ckpt_b)
        branch_tree = joblib.load(ckpt_t)
        branch_speed01 = joblib.load(ckpt_c)
        branch_speed_tree = joblib.load(ckpt_ct)

        weights_digit = np.array([0.21428572] * 5, dtype=np.float32)
        ensemble = Model3DualSpecialistPipeline(
            branch_digit=branch_digit,
            branch_weather=branch_weather,
            branch_tree=branch_tree,
            branch_speed01=branch_speed01,
            branch_speed_tree=branch_speed_tree,
            weights_digit=weights_digit,
            weight_tree=0.30,
            speed_tree_weight=0.15,
            speed_alpha=0.65,
            speed_thresh=0.42,
            primary_dim=PRIMARY_DIM,
        )

        # Ensure SV storage is float16 before final LZMA-6 dump
        for b in (ensemble.branch_digit, ensemble.branch_weather, ensemble.branch_speed01):
            cast_sv_precision(b, np.float16)

        MODEL3_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(ensemble, MODEL3_PATH, compress=("lzma", 6))
        size_mb = MODEL3_PATH.stat().st_size / (1024 * 1024)
        print(f"      Saved Model 3 to: {MODEL3_PATH} ({size_mb:.2f} MB)", flush=True)
        assert size_mb < 99.0, f"Model bundle exceeded GitHub 100 MB limit: {size_mb:.2f} MB!"

        for b in (ensemble.branch_digit, ensemble.branch_weather, ensemble.branch_speed01):
            cast_sv_precision(b, np.float64)

        if clean_checkpoints:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        print("=" * 85)
        return ensemble
    finally:
        shutil.rmtree(_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    train_model3()

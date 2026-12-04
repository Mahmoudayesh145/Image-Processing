"""
model3/train_model.py
================================================================================
Trains and Exports Upgraded Model 3: Pure-OpenCV 7-Branch Specialist Ensemble (11,922 Dims).
Completely self-contained: Zero imports from model1 or model2, zero skimage.

Architecture:
  - Branch A   (Clean/Mild/Blur 5-Class RBF+LR Specialist)
  - Branch B   (Heavy Weather/Occlusion/Stress 5-Class RBF+LR Specialist)
  - Branch T   (HistGB + ExtraTrees Semantic/LDA/Prototype + PCA Occlusion Specialist)
  - Branch M   (Hellinger-L2 MLP + Balanced LR 5-Class Specialist)
  - Branch C   (Stage-2 Binary '20 vs 30' Equalized RBF+LR Specialist w/ Adaptive+Loop Cues)
  - Branch CT  (Stage-2 Binary '20 vs 30' HistGB + MLP Specialist)
  - Branch S12 (Stage-2 Binary '30 vs No Trucks' Inner Lab a* + Red-Excess Specialist)

Exports float16-packed & LZMA-compressed bundle to model3.joblib (root) & model3/model3.joblib (< 99 MB).
================================================================================
"""

import gc
import os
import pathlib
import shutil
import sys
import tempfile
import time
import types

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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

import features
import preprocessing
import model3
model3.features = features
model3.preprocessing = preprocessing
sys.modules["model3.features"] = features
sys.modules["model3.preprocessing"] = preprocessing

from model3.augment_dataset import build_and_cache_augmented_dataset
from model3.cache_dataset import load_cached_dataset
from features import (
    DIGIT_EXT_DIMS,
    PRIMARY_DIM,
    PRIMARY_GROUP_DIMS,
    GroupScaleTransformer,
    HellingerMLPBranch,
    Model3DualSpecialistPipeline,
    Speed12Branch,
    SpeedTreeBranch,
    TreeSemanticBranch,
    build_digit01_matrix,
    cast_sv_precision,
)

MODEL3_PATH = PROJECT_ROOT / "model3" / "model3.joblib"
ROOT_MODEL_PATH = PROJECT_ROOT / "model3.joblib"


def _make_calibrated_rbf(c_val: float = 10.0) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", cache_size=400, random_state=42),
        cv=3,
        ensemble=False,
        n_jobs=1,
    )


def make_primary_specialist(svm_c: float = 10.0, svm_weight: int = 1, lr_weight: int = 1, soft_clip: float = 6.0) -> Pipeline:
    """5-class calibrated soft-voting ensemble over 17 equalized feature groups."""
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
    """Stage-2 Binary '20 vs 30' equalized specialist boosting local high-pass, adaptive & loop digit cues."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("group_scaler", GroupScaleTransformer(
            group_dims=DIGIT_EXT_DIMS,
            group_boosts=[0.8, 0.9, 1.0, 1.0, 1.3, 1.3, 1.3, 1.2, 1.2, 0.9],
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


def make_mlp_primary_specialist() -> HellingerMLPBranch:
    return HellingerMLPBranch()


def make_tree_speed_specialist(n_pca: int = 80) -> SpeedTreeBranch:
    return SpeedTreeBranch(n_pca=n_pca)


def make_speed12_specialist() -> Speed12Branch:
    return Speed12Branch()


def train_model3(clean_checkpoints: bool = False):
    ckpt_dir = PROJECT_ROOT / "data_cache" / "_branch_ckpts_v4"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    try:
        print("=" * 85)
        print("TRAINING MODEL 3 v4: PURE-OPENCV 7-BRANCH SPECIALIST ENSEMBLE (11,922 DIMS)")
        print("=" * 85)

        print("\n[1/5] Verifying/caching Model 3 v4 training & augmentation matrices...", flush=True)
        load_cached_dataset()
        build_and_cache_augmented_dataset(force=False)
        gc.collect()

        ckpt_b = ckpt_dir / "bB.joblib"
        ckpt_t = ckpt_dir / "bT.joblib"
        ckpt_m = ckpt_dir / "bM.joblib"
        ckpt_c = ckpt_dir / "bC.joblib"
        ckpt_ct = ckpt_dir / "bCT.joblib"
        ckpt_12 = ckpt_dir / "b12.joblib"

        # 1. Branch B (Orig + Stress) & Branch T & Branch M (Orig + Mild + Stress)
        # Note: Branch A is omitted from final deployment because Branch B + T + M achieves higher
        # accuracy across all benchmarks while shrinking bundle size by ~24 MB and accelerating inference.
        if not (ckpt_b.is_file() and ckpt_t.is_file() and ckpt_m.is_file()):
            print("\n[3/5] Fitting Branch B (Stress SVM), Branch T (Semantic+LDA+Tree), Branch M (Hellinger-MLP)...", flush=True)
            X_orig, y_orig, _ = load_cached_dataset()
            aug = build_and_cache_augmented_dataset(force=False)

            if not ckpt_b.is_file():
                X_B = np.vstack([X_orig[:, :PRIMARY_DIM], aug["X_aug"][:, :PRIMARY_DIM]])
                y_B = np.hstack([y_orig, aug["y_aug"]])
                t0 = time.time()
                branch_weather = make_primary_specialist(svm_c=10.0, svm_weight=1, lr_weight=1, soft_clip=6.0)
                branch_weather.fit(X_B, y_B)
                print(f"      Branch B ({len(y_B)} samples) fitted in {time.time() - t0:.1f}s.", flush=True)
                cast_sv_precision(branch_weather, np.float16)
                joblib.dump(branch_weather, ckpt_b, compress=1)
                del X_B, y_B, branch_weather
                gc.collect()

            X_all_p = np.vstack([X_orig[:, :PRIMARY_DIM], aug["X_mild"][:, :PRIMARY_DIM], aug["X_aug"][:, :PRIMARY_DIM]])
            y_all = np.hstack([y_orig, aug["y_mild"], aug["y_aug"]])
            del X_orig, y_orig, aug
            gc.collect()

            if not ckpt_t.is_file():
                t0 = time.time()
                branch_tree = make_tree_primary_specialist(n_pca=96)
                branch_tree.fit(X_all_p, y_all)
                print(f"      Branch T (HGB+ET+LDA+Proto on {len(y_all)} samples) fitted in {time.time() - t0:.1f}s.", flush=True)
                joblib.dump(branch_tree, ckpt_t, compress=1)
                del branch_tree
                gc.collect()

            if not ckpt_m.is_file():
                t0 = time.time()
                branch_mlp = make_mlp_primary_specialist()
                branch_mlp.fit(X_all_p, y_all)
                print(f"      Branch M (Hellinger-MLP+LR on {len(y_all)} samples) fitted in {time.time() - t0:.1f}s.", flush=True)
                joblib.dump(branch_mlp, ckpt_m, compress=1)
                del branch_mlp
                gc.collect()

            del X_all_p, y_all
            gc.collect()

        # 3. Stage-2 Specialists: Branch C + CT (0 vs 1) & Branch S12 (1 vs 2)
        if not (ckpt_c.is_file() and ckpt_ct.is_file() and ckpt_12.is_file()):
            print("\n[4/5] Fitting Stage-2 Specialists (0-vs-1 C+CT & 1-vs-2 S12)...", flush=True)
            X_orig, y_orig, _ = load_cached_dataset()
            aug = build_and_cache_augmented_dataset(force=False)

            if not (ckpt_c.is_file() and ckpt_ct.is_file()):
                m_o = (y_orig == 0) | (y_orig == 1)
                m_m = (aug["y_mild"] == 0) | (aug["y_mild"] == 1)
                m_s = (aug["y_aug"] == 0) | (aug["y_aug"] == 1)
                X_C = np.vstack([
                    build_digit01_matrix(X_orig[m_o]),
                    build_digit01_matrix(aug["X_mild"][m_m]),
                    build_digit01_matrix(aug["X_aug"][m_s]),
                ])
                y_C = np.hstack([y_orig[m_o], aug["y_mild"][m_m], aug["y_aug"][m_s]])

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
                    print(f"      Branch CT (HistGB+MLP) fitted in {time.time() - t0:.1f}s.", flush=True)
                    joblib.dump(branch_speed_tree, ckpt_ct, compress=1)
                    del branch_speed_tree
                    gc.collect()

                del X_C, y_C
                gc.collect()

            if not ckpt_12.is_file():
                m_o12 = (y_orig == 1) | (y_orig == 2)
                m_m12 = (aug["y_mild"] == 1) | (aug["y_mild"] == 2)
                m_s12 = (aug["y_aug"] == 1) | (aug["y_aug"] == 2)
                X_12 = np.vstack([X_orig[m_o12], aug["X_mild"][m_m12], aug["X_aug"][m_s12]])
                y_12 = np.hstack([y_orig[m_o12], aug["y_mild"][m_m12], aug["y_aug"][m_s12]])
                t0 = time.time()
                branch_speed12 = make_speed12_specialist().fit(X_12, y_12)
                print(f"      Branch S12 ({len(y_12)} samples, C1={np.sum(y_12==1)}, C2={np.sum(y_12==2)}) fitted in {time.time() - t0:.1f}s.", flush=True)
                joblib.dump(branch_speed12, ckpt_12, compress=1)
                del X_12, y_12, branch_speed12
                gc.collect()

            del X_orig, y_orig, aug
            gc.collect()

        # 4. Assemble packed checkpoints and export final LZMA bundle
        print("\n[5/5] Packaging Model3DualSpecialistPipeline & compressing (< 100 MB Git limit)...", flush=True)
        branch_weather = joblib.load(ckpt_b)
        branch_tree = joblib.load(ckpt_t)
        branch_mlp = joblib.load(ckpt_m)
        branch_speed01 = joblib.load(ckpt_c)
        branch_speed_tree = joblib.load(ckpt_ct)
        branch_speed12 = joblib.load(ckpt_12)

        weights_digit = np.array([0.0] * 5, dtype=np.float32)
        ensemble = Model3DualSpecialistPipeline(
            branch_digit=None,
            branch_weather=branch_weather,
            branch_tree=branch_tree,
            branch_mlp=branch_mlp,
            branch_speed01=branch_speed01,
            branch_speed_tree=branch_speed_tree,
            branch_speed12=branch_speed12,
            weights_digit=weights_digit,
            weight_tree=0.28,
            weight_mlp=0.24,
            speed_tree_weight=0.45,
            speed_alpha=0.85,
            speed_thresh=0.48,
            speed_gate_sum=0.55,
            speed12_beta=0.55,
            primary_dim=PRIMARY_DIM,
        )

        for b in (
            ensemble.branch_weather,
            ensemble.branch_tree,
            ensemble.branch_mlp,
            ensemble.branch_speed01,
            ensemble.branch_speed_tree,
            ensemble.branch_speed12,
        ):
            cast_sv_precision(b, np.float16)

        MODEL3_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(ensemble, MODEL3_PATH, compress=("lzma", 6))
        shutil.copy2(MODEL3_PATH, ROOT_MODEL_PATH)
        size_mb = MODEL3_PATH.stat().st_size / (1024 * 1024)
        print(f"      Saved Model 3 to: {MODEL3_PATH} & {ROOT_MODEL_PATH} ({size_mb:.2f} MB)", flush=True)
        assert size_mb < 99.0, f"Model bundle exceeded GitHub 100 MB limit: {size_mb:.2f} MB!"

        for b in (ensemble.branch_weather, ensemble.branch_speed01):
            cast_sv_precision(b, np.float64)

        if clean_checkpoints:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
        print("=" * 85)
        return ensemble
    finally:
        shutil.rmtree(_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    train_model3()

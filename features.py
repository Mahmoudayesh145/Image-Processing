"""
features.py — Model 3 Multi-View Feature Pipeline & Ensemble (Root Entry Point).
================================================================================
Re-exports all feature extractors and pipeline classes from model3.features:
  - 19 feature groups across 7,876 dimensions (View A 1,400 + View B 2,598 + Stage-2 Digit 3,878)
  - GroupScaleTransformer: group_boost / sqrt(D_g) variance equalizer & outlier clipper
  - TreeSemanticBranch & SpeedTreeBranch: HistGB/ExtraTrees occlusion & digit specialists
  - Model3DualSpecialistPipeline: 5-branch soft-voting specialist ensemble
================================================================================
"""

import sys
import pathlib

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model3.features import *
from model3.features import (
    TOTAL_DIM,
    PRIMARY_DIM,
    DIGIT_DIM,
    PRIMARY_GROUP_DIMS,
    DIGIT_GROUP_DIMS,
    extract_features_10groups,
    extract_features_model3,
    GroupScaleTransformer,
    TreeSemanticBranch,
    SpeedTreeBranch,
    Model3DualSpecialistPipeline,
    Model3HybridEnsemble,
    cast_sv_precision,
)

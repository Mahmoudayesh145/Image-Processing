"""
features.py — Model 3 Multi-View Feature Pipeline & Ensemble (Root Entry Point).
================================================================================
Re-exports all feature extractors and pipeline classes from model3.features:
  - 16 feature groups across 6,267 dimensions (View A, View B, View C)
  - GroupScaleTransformer: 1 / sqrt(D_g) group variance equalizer
  - Model3DualSpecialistPipeline: 3-branch soft-voting specialist ensemble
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
    extract_features_10groups,
    extract_features_model3,
    GroupScaleTransformer,
    Model3DualSpecialistPipeline,
    Model3HybridEnsemble,
)

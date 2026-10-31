"""
model3/features.py
================================================================================
Model 3 Feature Pipeline & Hybrid Synthesis Architecture (2,262 Dimensions).
Combines the complementary strengths of:
  - Model 1 (98.49% Soft-Voting Ensemble: 100% on Class 1, 70% on Class 4)
  - Model 2 (Champion CV: 90% on Class 0, 90% on Class 2, 90% on Class 3)
Using a class-weighted probabilistic fusion ensemble:
  W_M1 = [0.10, 1.00, 0.30, 0.30, 0.80]
  P_blend = W_M1 * P_model1 + (1 - W_M1) * P_model2
================================================================================
"""

from typing import Dict, List, Optional
import cv2
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin

from model2.features import (
    extract_hog_global,
    extract_hog_roi,
    extract_digit_left,
    extract_digit_full,
    extract_color_hist,
    extract_color_ratio,
    extract_shape_mask,
    extract_edge_density,
    extract_features_10groups,
    GroupScaleTransformer,
    GROUP_DIMS
)

# Canonical 2,262-dimensional feature extractor
extract_features_model3 = extract_features_10groups
GroupScaleTransformerM3 = GroupScaleTransformer
GROUP_DIMS_M3 = GROUP_DIMS


# ==============================================================================
# MODEL 3 HYBRID ENSEMBLE CLASSIFIER (PROBABILISTIC CLASS-WEIGHTED SYNTHESIS)
# ==============================================================================
class Model3HybridEnsemble(BaseEstimator, ClassifierMixin):
    """
    Fuses Model 1 (98.49% Soft Voting Ensemble) and Model 2 (Champion CV Pipeline)
    using class-aware probability weighting:
      - Class 0 (Speed 20): Weight 0.10 M1 / 0.90 M2 (retains Model 2's 90% recall under adverse weather)
      - Class 1 (Speed 30): Weight 1.00 M1 / 0.00 M2 (retains Model 1's flawless 100% recall)
      - Class 2 (No Trucks): Weight 0.30 M1 / 0.70 M2 (retains 100% precision and 90% recall)
      - Class 3 (Priority Triangle): Weight 0.30 M1 / 0.70 M2 (retains 90% recall)
      - Class 4 (Go Straight): Weight 0.80 M1 / 0.20 M2 (retains Model 1's non-linear 70% recall)
    """
    def __init__(self, model1=None, model2=None, weights_m1=None):
        self.model1 = model1
        self.model2 = model2
        self.weights_m1 = np.array([0.10, 1.00, 0.30, 0.30, 0.80], dtype=np.float32) if weights_m1 is None else np.array(weights_m1, dtype=np.float32)
        self.classes_ = np.array([0, 1, 2, 3, 4])

    def fit(self, X, y=None):
        return self

    def predict_proba(self, X):
        p1 = self.model1.predict_proba(X)
        p2 = self.model2.predict_proba(X)
        blended = self.weights_m1 * p1 + (1.0 - self.weights_m1) * p2
        return blended / np.sum(blended, axis=1, keepdims=True)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

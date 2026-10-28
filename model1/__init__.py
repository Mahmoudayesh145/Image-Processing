"""
Student 10-Groups Pipeline (Version 3).
"""

from .preprocessing import preprocess_image
from .features import extract_features_10groups

__all__ = ["preprocess_image", "extract_features_10groups"]

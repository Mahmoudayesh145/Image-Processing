"""
utils.py — Utility functions for data loading, safe image I/O, and evaluation.
"""

import os
import pathlib
import cv2
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def read_image_safe(file_path: str | pathlib.Path) -> np.ndarray | None:
    """
    Safely reads an image using numpy buffer and cv2.imdecode.
    Prevents path encoding failures on non-ASCII paths.
    """
    path_str = str(file_path)
    if not os.path.isfile(path_str):
        return None
    try:
        data = np.fromfile(path_str, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def calculate_metrics(y_true, y_pred):
    """
    Calculates project evaluation metrics matching the brief.
    Competition ranking uses Weighted F1-score.
    """
    acc = accuracy_score(y_true, y_pred)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    return {
        "accuracy": acc,
        "weighted_f1": weighted_f1,
        "confusion_matrix": cm,
        "report": report
    }

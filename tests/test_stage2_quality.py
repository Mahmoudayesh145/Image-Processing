"""
Unit tests for Stage 2: Quality Extraction & Gating
"""

import numpy as np
import pytest
from pipeline.quality import QualityExtractor


def test_quality_extraction():
    extractor = QualityExtractor("evaluation_harness/quality_thresholds.json")

    # Dark image
    dark_img = np.zeros((48, 48, 3), dtype=np.uint8)
    q_dark = extractor.compute_raw_quality(dark_img)
    assert len(q_dark) == 5
    assert extractor.is_dark(q_dark[0])
    assert not extractor.is_overexposed(q_dark[0])

    # Overexposed image
    bright_img = np.full((48, 48, 3), 240, dtype=np.uint8)
    q_bright = extractor.compute_raw_quality(bright_img)
    assert extractor.is_overexposed(q_bright[0])
    assert not extractor.is_dark(q_bright[0])

    # Check standardization output shape and finiteness
    std_vec = extractor.standardize_quality(q_bright)
    assert std_vec.shape == (5,)
    assert np.all(np.isfinite(std_vec))


if __name__ == "__main__":
    test_quality_extraction()
    print("Stage 2 Unit Tests Passed Successfully!")

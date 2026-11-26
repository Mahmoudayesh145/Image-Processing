"""
Unit & End-to-End Verification Tests for Placebo v2 Pipeline
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from src.augment import apply_physical_defect
from src.config import PipelineConfig
from src.features import extract_all_branches
from src.preprocess import strict_clean_occlusions
from src.quality import compute_raw_quality
from src.sanitize import list_png_files, load_and_sanitize_image

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_stage1_sanitization():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        cv2.imwrite(str(d / "01_bgr.png"), np.full((32, 32, 3), 120, dtype=np.uint8))
        cv2.imwrite(str(d / "02_gray.png"), np.full((28, 28), 200, dtype=np.uint8))
        cv2.imwrite(str(d / "03_rgba.png"), np.full((40, 40, 4), 255, dtype=np.uint8))
        cv2.imwrite(str(d / "04_16bit.png"), np.full((30, 30), 32000, dtype=np.uint16))
        (d / "notes.txt").write_text("ignore me")
        (d / "00_empty.png").touch()
        (d / "99_corrupt.png").write_bytes(b"\x89PNG\r\n\x1a\ncorrupt")

        names = [p.name for p in list_png_files(d)]
        assert names == ["00_empty.png", "01_bgr.png", "02_gray.png", "03_rgba.png", "04_16bit.png", "99_corrupt.png"]
        assert load_and_sanitize_image(d / "01_bgr.png").shape == (32, 32, 3)
        assert load_and_sanitize_image(d / "02_gray.png").shape == (28, 28, 3)
        assert load_and_sanitize_image(d / "03_rgba.png").shape == (40, 40, 3)
        assert load_and_sanitize_image(d / "04_16bit.png").shape == (30, 30, 3)
        assert load_and_sanitize_image(d / "00_empty.png") is None
        assert load_and_sanitize_image(d / "99_corrupt.png") is None


def test_feature_shapes_and_telea():
    cfg = PipelineConfig()
    img = np.random.default_rng(42).integers(0, 255, size=(44, 44, 3), dtype=np.uint8)
    q = compute_raw_quality(img)
    assert q.shape == (5,)
    branches = extract_all_branches(img, spread_thresh=109.3, cfg=cfg)
    expected = {
        "A": 1764, "A2": 324, "C": 108, "D": 13, "E": 5, "G": 31, "H": 648,
        "F2": 4974, "F12": 4284, "M_ce": 153, "M_dt": 144,
    }
    for k, dim in expected.items():
        assert branches[k].shape == (dim,), f"{k}: got {branches[k].shape}"
        assert np.all(np.isfinite(branches[k]))

    # Verify strict Telea cleans synthetic green foliage without altering plain white signs
    white_sign = np.full((48, 48, 3), 240, dtype=np.uint8)
    assert np.array_equal(strict_clean_occlusions(white_sign, cfg), white_sign)
    foliage_sign = apply_physical_defect(white_sign, "foliage", np.random.default_rng(0), idx=1)
    cleaned = strict_clean_occlusions(foliage_sign, cfg)
    assert np.mean(cleaned) > np.mean(foliage_sign)


def test_predict_cli_contract_and_determinism():
    if not (REPO_ROOT / "models/pipeline_config.joblib").is_file():
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "imgs"
        in_dir.mkdir()

        rng = np.random.default_rng(7)
        cv2.imwrite(str(in_dir / "a_img.png"), rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8))
        cv2.imwrite(str(in_dir / "b_gray.png"), rng.integers(0, 255, size=(32, 32), dtype=np.uint8))
        cv2.imwrite(str(in_dir / "c_rgba.png"), rng.integers(0, 255, size=(48, 48, 4), dtype=np.uint8))
        (in_dir / "d_corrupt.png").write_bytes(b"\x89PNG\r\n\x1a\nbad")
        (in_dir / "readme.txt").write_text("non-png")
        (in_dir / ".DS_Store").write_bytes(b"junk")

        out1 = tmp_path / "pred1.csv"
        out2 = tmp_path / "pred2.csv"
        for out_p in (out1, out2):
            subprocess.run(
                [sys.executable, str(REPO_ROOT / "predict.py"), "--input-dir", str(in_dir), "--output-csv", str(out_p)],
                check=True,
            )

        txt1 = out1.read_text(encoding="utf-8")
        txt2 = out2.read_text(encoding="utf-8")
        assert txt1 == txt2, "Predictions are not deterministic!"

        rows = list(csv.reader(out1.open(encoding="utf-8")))
        assert rows[0] == ["file_name", "class"]
        assert [r[0] for r in rows[1:]] == ["a_img.png", "b_gray.png", "c_rgba.png", "d_corrupt.png"]
        for _, cls_str in rows[1:]:
            assert cls_str in {"0", "1", "2", "3", "4"}

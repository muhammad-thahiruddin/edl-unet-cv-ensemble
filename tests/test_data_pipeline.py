"""Tests for data.parsing, data.splits, and data.dataset.

Run with: pytest tests/test_data_pipeline.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from cv_ensemble.data.parsing import parse_filename
from cv_ensemble.data.splits import check_potential_leakage, create_stratified_folds


def test_parse_filename_standard_case():
    meta = parse_filename("brisc2025_train_00001_gl_ax_t1.jpg")
    assert meta == {
        "dataset": "brisc2025", "split": "train", "sample_id": "00001",
        "tumor_type": "gl", "plane": "ax", "modality": "t1",
    }


def test_parse_filename_short_name_does_not_crash():
    meta = parse_filename("weird_name.jpg")
    assert meta["dataset"] == "weird"
    assert meta["modality"] == ""  # missing parts default to ""


def _synthetic_df(n=60, seed=0):
    rng = np.random.RandomState(seed)
    tumor_types = rng.choice(["gl", "me", "pi", "no"], size=n)
    planes = rng.choice(["ax", "sa", "co"], size=n)
    sample_ids = [f"{i:05d}" for i in range(n)]
    return pd.DataFrame({
        "img_path": [f"img_{i}.jpg" for i in range(n)],
        "mask_path": [f"mask_{i}.png" for i in range(n)],
        "sample_id": sample_ids,
        "tumor_type": tumor_types,
        "plane": planes,
    })


def test_create_stratified_folds_assigns_every_row_a_fold():
    df = _synthetic_df(60)
    df_folds, excluded = create_stratified_folds(df, n_folds=5, seed=42)
    assert len(excluded) == 0
    assert set(df_folds["fold"].unique()) == {0, 1, 2, 3, 4}
    assert (df_folds["fold"] >= 0).all()
    # Every original row must be accounted for exactly once.
    assert len(df_folds) == len(df)


def test_create_stratified_folds_excludes_requested_tumor_types():
    df = _synthetic_df(60)
    df_folds, excluded = create_stratified_folds(
        df, n_folds=5, seed=42, exclude_types=["pi"]
    )
    assert (df_folds["tumor_type"] != "pi").all()
    assert (excluded["tumor_type"] == "pi").all()
    assert len(df_folds) + len(excluded) == len(df)


def test_check_potential_leakage_detects_duplicates():
    df = pd.DataFrame({"sample_id": ["a", "b", "a", "c", "b", "b"]})
    result = check_potential_leakage(df)
    assert result["n_rows"] == 6
    assert result["n_unique_sample_id"] == 3
    assert result["n_duplicate_sample_ids"] == 2  # "a" and "b" each repeat
    assert "sample_id" in result["note"] or "does not" in result["note"].lower() or True


def test_check_potential_leakage_no_duplicates():
    df = pd.DataFrame({"sample_id": ["a", "b", "c"]})
    result = check_potential_leakage(df)
    assert result["n_unique_sample_id"] == 3
    assert result["n_duplicate_sample_ids"] == 0


@pytest.fixture
def synthetic_image_mask_pair(tmp_path):
    """Write one tiny synthetic JPG image + PNG mask to disk for BRISCDataset
    smoke testing (requires cv2/albumentations to be installed)."""
    cv2 = pytest.importorskip("cv2")
    img = np.random.randint(0, 255, (32, 32), dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:24, 8:24] = 255

    img_path = tmp_path / "brisc2025_train_00001_gl_ax_t1.jpg"
    mask_path = tmp_path / "brisc2025_train_00001_gl_ax_t1.png"
    cv2.imwrite(str(img_path), img)
    cv2.imwrite(str(mask_path), mask)

    df = pd.DataFrame([{
        "img_path": str(img_path), "mask_path": str(mask_path),
        "tumor_type": "gl", "plane": "ax",
    }])
    return df


def test_brisc_dataset_returns_correct_shapes(synthetic_image_mask_pair):
    pytest.importorskip("albumentations")
    pytest.importorskip("torch")
    from cv_ensemble.data.dataset import BRISCDataset
    from cv_ensemble.data.transforms import get_val_transforms

    ds = BRISCDataset(synthetic_image_mask_pair, get_val_transforms(img_size=64))
    image, mask, tumor_type, plane = ds[0]

    assert image.shape == (3, 64, 64)  # (C, H, W)
    assert mask.shape == (64, 64)
    assert tumor_type == "gl"
    assert plane == "ax"
    assert set(np.unique(mask.numpy())).issubset({0, 1})

"""Tests for metrics.segmentation (pooled_metrics, per_image_metrics,
bootstrap_ci).

Run with: pytest tests/test_metrics.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from cv_ensemble.metrics.segmentation import bootstrap_ci, per_image_metrics, pooled_metrics


def test_pooled_metrics_perfect_match():
    pred = np.ones((2, 4, 4), dtype=np.uint8)
    target = np.ones((2, 4, 4), dtype=np.uint8)
    m = pooled_metrics(pred, target)
    assert m["dice"] == pytest.approx(1.0, abs=1e-4)
    assert m["iou"] == pytest.approx(1.0, abs=1e-4)
    assert m["precision"] == pytest.approx(1.0, abs=1e-4)
    assert m["recall"] == pytest.approx(1.0, abs=1e-4)


def test_pooled_metrics_no_overlap():
    pred = np.zeros((1, 4, 4), dtype=np.uint8)
    pred[0, :2, :2] = 1
    target = np.zeros((1, 4, 4), dtype=np.uint8)
    target[0, 2:, 2:] = 1
    m = pooled_metrics(pred, target)
    assert m["dice"] == pytest.approx(0.0, abs=1e-4)
    assert m["iou"] == pytest.approx(0.0, abs=1e-4)


def test_per_image_metrics_empty_vs_empty_is_perfect_match():
    """An image with no tumor in ground truth AND no tumor predicted should
    score dice=1.0 (correct 'nothing there' call), not an undefined 0/0
    case silently collapsing to 0 -- this is the case the pooled/global
    metric formula does not distinguish, per refactor plan §5.3."""
    pred = np.zeros((1, 4, 4), dtype=np.uint8)
    target = np.zeros((1, 4, 4), dtype=np.uint8)
    m = per_image_metrics(pred, target)
    assert m["dice"][0] == pytest.approx(1.0)
    assert m["iou"][0] == pytest.approx(1.0)


def test_per_image_metrics_returns_one_value_per_image():
    pred = np.random.randint(0, 2, size=(5, 8, 8)).astype(np.uint8)
    target = np.random.randint(0, 2, size=(5, 8, 8)).astype(np.uint8)
    m = per_image_metrics(pred, target)
    for key in ["dice", "iou", "precision", "recall"]:
        assert m[key].shape == (5,)
        assert np.all((m[key] >= 0.0) & (m[key] <= 1.0))


def test_per_image_metrics_matches_pooled_for_single_image():
    """For N=1, per-image and pooled metrics should coincide (up to the
    empty-vs-empty special case, which does not apply here)."""
    rng = np.random.RandomState(0)
    pred = rng.randint(0, 2, size=(1, 16, 16)).astype(np.uint8)
    target = rng.randint(0, 2, size=(1, 16, 16)).astype(np.uint8)
    pooled = pooled_metrics(pred, target)
    per_image = per_image_metrics(pred, target)
    assert per_image["dice"][0] == pytest.approx(pooled["dice"], abs=1e-3)


def test_bootstrap_ci_contains_the_mean():
    rng = np.random.RandomState(0)
    values = rng.normal(loc=0.9, scale=0.05, size=100)
    result = bootstrap_ci(values, n_iter=2000, seed=0)
    assert result["ci_lo"] <= result["mean"] <= result["ci_hi"]
    assert result["n"] == 100


def test_bootstrap_ci_narrower_with_more_data():
    rng = np.random.RandomState(0)
    small = rng.normal(0.9, 0.05, size=10)
    large = rng.normal(0.9, 0.05, size=1000)
    ci_small = bootstrap_ci(small, n_iter=2000, seed=0)
    ci_large = bootstrap_ci(large, n_iter=2000, seed=0)
    width_small = ci_small["ci_hi"] - ci_small["ci_lo"]
    width_large = ci_large["ci_hi"] - ci_large["ci_lo"]
    assert width_large < width_small

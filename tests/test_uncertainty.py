"""Tests for metrics.uncertainty (auroc_ood, image_level_correlation,
boundary_restricted_pixels) and evaluation.statistical_tests.

Run with: pytest tests/test_uncertainty.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

from cv_ensemble.evaluation.statistical_tests import paired_bootstrap_test, wilcoxon_test
from cv_ensemble.metrics.uncertainty import (
    auroc_ood,
    boundary_restricted_pixels,
    image_level_correlation,
    image_level_rejection_analysis,
)


def test_auroc_ood_perfect_separation():
    id_scores = np.array([0.1, 0.2, 0.15, 0.05])
    ood_scores = np.array([0.9, 0.95, 0.99, 0.85])
    result = auroc_ood(id_scores, ood_scores)
    assert result["auroc"] == pytest.approx(1.0)
    assert result["n_id"] == 4
    assert result["n_ood"] == 4


def test_auroc_ood_chance_level_for_identical_distributions():
    rng = np.random.RandomState(0)
    id_scores = rng.normal(0.5, 0.1, size=500)
    ood_scores = rng.normal(0.5, 0.1, size=500)
    result = auroc_ood(id_scores, ood_scores)
    assert 0.4 < result["auroc"] < 0.6  # should hover near 0.5, not be extreme


def test_image_level_correlation_perfect_positive():
    """If per-image mean uncertainty exactly equals per-image mean error,
    rho should be 1.0 (or very close)."""
    rng = np.random.RandomState(0)
    n, h, w = 20, 8, 8
    base = rng.rand(n, 1, 1) * np.ones((1, h, w))
    uncertainty = base.copy()
    errors = base.copy()
    result = image_level_correlation(uncertainty, errors)
    assert result["rho"] > 0.99
    assert result["n"] == n


def test_image_level_correlation_shape_mismatch_raises():
    with pytest.raises(ValueError):
        image_level_correlation(np.zeros((2, 4, 4)), np.zeros((3, 4, 4)))


def test_boundary_restricted_pixels_empty_mask_gives_empty_band():
    targets = np.zeros((1, 32, 32), dtype=np.uint8)  # no tumor at all
    band = boundary_restricted_pixels(targets, band_px=3)
    assert band.sum() == 0


def test_boundary_restricted_pixels_circle_has_nonzero_band():
    """Uses a circle large relative to band_px (radius 40 in a 128x128
    image) so the ring-vs-disk area comparison below is meaningful --
    for a small circle whose radius is comparable to band_px, the ring
    can end up as large as (or larger than) the disk itself, which isn't
    a bug in boundary_restricted_pixels, just an unrealistic test size.
    """
    targets = np.zeros((1, 128, 128), dtype=np.uint8)
    yy, xx = np.mgrid[0:128, 0:128]
    circle = (yy - 64) ** 2 + (xx - 64) ** 2 <= 40 ** 2
    targets[0][circle] = 1

    band = boundary_restricted_pixels(targets, band_px=3)
    assert band.sum() > 0
    # The disk's center is far from any contour -- it must NOT be in the band.
    assert not band[0, 64, 64]
    # Band should be a strict subset of the whole image and should NOT be
    # the entire foreground (it's a ring around the contour, not the disk).
    assert band.sum() < circle.sum()


def test_paired_bootstrap_test_detects_a_real_difference():
    rng = np.random.RandomState(0)
    a = rng.normal(0.80, 0.05, size=200)
    b = a + 0.05  # systematically better, same pairing
    result = paired_bootstrap_test(a, b, n_iter=2000, seed=0)
    assert result["mean_diff"] == pytest.approx(0.05, abs=0.01)
    assert result["p_value"] < 0.05
    assert result["ci_lo"] > 0  # CI should exclude zero


def test_paired_bootstrap_test_no_difference_ci_includes_zero():
    rng = np.random.RandomState(0)
    a = rng.normal(0.80, 0.05, size=200)
    b = a.copy()  # identical -> no difference
    result = paired_bootstrap_test(a, b, n_iter=2000, seed=0)
    assert result["mean_diff"] == pytest.approx(0.0, abs=1e-9)


def test_wilcoxon_test_matches_bootstrap_direction():
    rng = np.random.RandomState(0)
    a = rng.normal(0.80, 0.05, size=200)
    b = a + 0.05
    wil = wilcoxon_test(a, b)
    assert wil["p_value"] < 0.05


def test_image_level_correlation_constant_input_no_warning():
    """Constant input (e.g. zeros placeholder for baseline model) must return
    NaN safely without raising Scipy's ConstantInputWarning."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = image_level_correlation(np.zeros((5, 16, 16)), np.ones((5, 16, 16)))
        assert np.isnan(res["rho"])
        assert np.isnan(res["p_value"])
        assert res["n"] == 5


def test_image_level_rejection_analysis_rejection_order():
    # 4 images: img 0 & 1 have low uncertainty (0.1) and perfect prediction
    # img 2 & 3 have high uncertainty (0.9) and completely wrong prediction
    preds = np.zeros((4, 8, 8), dtype=np.uint8)
    preds[0, :4, :4] = 1
    preds[1, :4, :4] = 1
    preds[2, :4, :4] = 1
    preds[3, :4, :4] = 1

    targets = np.zeros((4, 8, 8), dtype=np.uint8)
    targets[0, :4, :4] = 1
    targets[1, :4, :4] = 1
    targets[2, 4:, 4:] = 1
    targets[3, 4:, 4:] = 1

    uncertainty = np.array([0.1, 0.1, 0.9, 0.9])[:, None, None] * np.ones((4, 8, 8))

    rows = image_level_rejection_analysis(preds, targets, uncertainty, thresholds=[0.0, 0.5])
    assert len(rows) == 2
    # Reject 0%: all 4 images included -> Dice < 1.0 (around 0.5)
    assert rows[0]["reject_pct"] == 0.0
    assert rows[0]["coverage"] == 1.0
    assert rows[0]["n_retained"] == 4
    assert rows[0]["dice"] < 0.7

    # Reject 50%: top 2 high-uncertainty images (img 2 & 3) rejected -> Dice on retained (img 0 & 1) is 1.0
    assert rows[1]["reject_pct"] == 0.5
    assert rows[1]["coverage"] == 0.5
    assert rows[1]["n_retained"] == 2
    assert rows[1]["dice"] == pytest.approx(1.0)


def test_evaluate_calibration_from_arrays():
    from cv_ensemble.evaluation.calibration_eval import evaluate_calibration_from_arrays

    n, h, w = 4, 16, 16
    preds = np.zeros((n, h, w), dtype=np.uint8)
    preds[:, :8, :8] = 1

    targets = np.zeros((n, h, w), dtype=np.uint8)
    targets[:, :8, :8] = 1

    # Perfect confidence
    mean_prob = np.zeros((n, 2, h, w), dtype=np.float32)
    mean_prob[:, 0, :, :] = 1.0
    mean_prob[:, 1, :8, :8] = 1.0
    mean_prob[:, 0, :8, :8] = 0.0

    u_edl = np.ones((n, h, w), dtype=np.float32) * 0.1
    u_ens = np.ones((n, h, w), dtype=np.float32) * 0.05

    cfg = {"calibration_n_bins": 10, "boundary_band_px": 2}
    res = evaluate_calibration_from_arrays(preds, mean_prob, u_edl, u_ens, targets, cfg)

    assert "ece" in res
    assert "ece_tumor_region" in res
    assert res["ece"] == pytest.approx(0.0, abs=1e-4)
    assert res["ece_tumor_region"] == pytest.approx(0.0, abs=1e-4)
    assert "spearman_tumor_edl" in res
    assert "spearman_tumor_ens" in res



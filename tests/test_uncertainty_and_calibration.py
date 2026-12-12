"""Gate 2 tests: H == H_bar + MI identity, U_Ens ddof=0, confidence cap, fixed M_ROI,
10-bin [0.5, 1.0] calibration, OOF-only Temperature Scaling guard, and C(5, M) subsets.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from brain_uq.inference.signals import (
    aggregate_image_scores,
    compute_pixel_signals,
    enumerate_ensemble_size_subsets,
)
from brain_uq.inference.temperature_scaling import fit_temperature_oof
from brain_uq.metrics.calibration import (
    aggregate_ece_from_image_bins,
    compute_calibration_per_image_stats,
    make_fixed_roi_mask,
)
from brain_uq.utils.io import PredictionArchive


def test_shannon_decomposition_and_u_ens_ddof0_and_confidence_cap():
    rng = np.random.default_rng(123)
    # 5 members, 4 images, 32x32
    alpha = rng.uniform(1.0, 25.0, size=(5, 4, 2, 32, 32)).astype(np.float32)
    strength = alpha.sum(axis=2)          # (5, 4, 32, 32)
    probs_fg = alpha[:, :, 1] / strength  # (5, 4, 32, 32)

    sigs = compute_pixel_signals(probs_fg, member_strength=strength)
    # Exact Shannon decomposition: H(p_bar) == H_bar + MI
    assert np.allclose(sigs["H_total"], sigs["H_expected"] + sigs["MI"], atol=1e-5)
    assert (sigs["MI"] >= 0.0).all()

    # Exact U_Ens with ddof=0 (1/M)
    expected_var = np.var(probs_fg, axis=0, ddof=0)
    assert np.allclose(sigs["U_Ens"], expected_var, atol=1e-6)

    # Structural Dirichlet confidence cap: for every pixel of every member, max(p, 1-p) <= 1 - u/2
    for m in range(5):
        u_m = 2.0 / strength[m]
        conf_m = np.maximum(probs_fg[m], 1.0 - probs_fg[m])
        assert (conf_m <= 1.0 - 0.5 * u_m + 1e-5).all()


def test_fixed_roi_and_10_bin_calibration():
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[24:40, 24:40] = 1
    roi_a = make_fixed_roi_mask(gt, radius_px=10)
    roi_b = make_fixed_roi_mask(gt, radius_px=10)
    assert np.array_equal(roi_a, roi_b)
    assert roi_a.sum() > gt.sum()

    # Overconfident probability map -> non-zero ECE; verify 10 bins on [0.5, 1.0] cover 100% pixels
    p = np.full((64, 64), 0.15, dtype=np.float32)
    p[24:40, 24:40] = 0.90
    u_edl = np.full((64, 64), 0.10, dtype=np.float32)
    stats = compute_calibration_per_image_stats(p, gt, u_edl=u_edl, roi_radius=10)
    ece_g, tbl_g = aggregate_ece_from_image_bins(stats["g_counts"], stats["g_sum_conf"], stats["g_sum_acc"])
    ece_r, tbl_r = aggregate_ece_from_image_bins(stats["r_counts"], stats["r_sum_conf"], stats["r_sum_acc"])

    assert len(tbl_g["bin_counts"]) == 10
    assert tbl_g["n_pixels_total"] == 64 * 64
    assert tbl_r["n_pixels_total"] == int(roi_a.sum())
    assert 0.0 <= ece_g <= 1.0 and 0.0 <= ece_r <= 1.0
    assert stats["bg_vacuity_median"] == pytest.approx(0.10, abs=1e-5)


def test_temperature_scaling_oof_only_and_reduces_nll(tmp_path: Path):
    rng = np.random.default_rng(7)
    n, h, w = 8, 32, 32
    targets = np.zeros((n, h, w), dtype=np.uint8)
    targets[:, 8:24, 8:24] = 1

    # Construct strongly overconfident logits (scale=6.0) with ~15% pixel label noise
    true_sign = np.where(targets > 0, 1.0, -1.0)
    flip = rng.random((n, h, w)) < 0.15
    obs_sign = np.where(flip, -true_sign, true_sign)
    logits = np.zeros((1, n, 2, h, w), dtype=np.float32)
    logits[0, :, 1] = 4.0 * obs_sign
    logits[0, :, 0] = -4.0 * obs_sign
    probs = 1.0 / (1.0 + np.exp(-(logits[:, :, 1] - logits[:, :, 0])))

    oof_npz = tmp_path / "oof.npz"
    test_npz = tmp_path / "test.npz"
    uids = [f"u_{i}" for i in range(n)]
    PredictionArchive.save(oof_npz, uids, targets, probs, {"split": "oof", "variant": "sm"}, member_logits=logits)
    PredictionArchive.save(test_npz, uids, targets, probs, {"split": "test", "variant": "sm"}, member_logits=logits)

    res = fit_temperature_oof(oof_npz, roi_dilation_px=4)
    assert res["T_global"] > 1.5
    assert res["oof_nll_ts_g"] < res["oof_nll_raw_g"]
    assert res["oof_nll_ts_roi"] < res["oof_nll_raw_roi"]

    # Hard guard: test archive MUST be rejected
    with pytest.raises(ValueError, match="split=='oof'"):
        fit_temperature_oof(test_npz)


def test_predreg_fallback_and_ensemble_size_subsets():
    sig = np.ones((2, 16, 16), dtype=np.float32) * 0.25
    sig[0, 4:8, 4:8] = 0.80
    pred = np.zeros((2, 16, 16), dtype=np.uint8)
    pred[0, 4:8, 4:8] = 1
    # Image 1 has empty prediction -> MUST fall back to whole
    scores, fb = aggregate_image_scores(sig, pred, mode="predreg", dilation_px=2)
    assert fb[0] == False and fb[1] == True
    assert scores[0] > scores[1]
    assert scores[1] == pytest.approx(0.25, abs=1e-6)

    subsets = enumerate_ensemble_size_subsets(5)
    assert [len(subsets[m]) for m in range(1, 6)] == [5, 10, 10, 5, 1]

    # Guard against O(2^M) blowup for MC Dropout T=20
    subsets_20 = enumerate_ensemble_size_subsets(20)
    assert sum(len(v) for v in subsets_20.values()) <= 10
    assert 1 in subsets_20 and 20 in subsets_20

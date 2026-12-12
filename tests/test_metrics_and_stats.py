"""Gate 2 tests: segmentation/HD95/ASSD, BRISC weighted IoU, streaming 100%-pixel AUROC/AUPRC,
sUEO/UEO, QU-BraTS, AURC bounds, TOST, cluster-bootstrap, Holm-Bonferroni, and exact DeLong.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from brain_uq.metrics.error_detection import (
    accumulate_pixel_hist_for_image,
    compute_sueo_and_ueo,
    histogram_roc_pr_from_counts,
    partial_spearman,
)
from brain_uq.metrics.segmentation import (
    compute_boundary_metrics_px,
    compute_brisc_weighted_iou,
    compute_per_image_metrics,
)
from brain_uq.metrics.selective_prediction import (
    compute_pixel_rejection_audit,
    compute_qubrats_score,
    compute_slice_risk_coverage,
)
from brain_uq.metrics.stats import (
    cluster_bootstrap_ci,
    delong_roc_test,
    holm_bonferroni,
    tost_paired,
)


def test_hd95_assd_analytic_and_empty_pred():
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[20:40, 20:40] = 1
    # Shift right by exactly 3 pixels
    pred = np.zeros((64, 64), dtype=np.uint8)
    pred[20:40, 23:43] = 1

    hd95, assd = compute_boundary_metrics_px(pred, gt)
    assert 2.0 <= hd95 <= 3.1
    assert 1.0 <= assd <= 3.0

    # Empty prediction -> NaN + is_empty_pred True
    empty = np.zeros((64, 64), dtype=np.uint8)
    m = compute_per_image_metrics(empty, gt)
    assert m["is_empty_pred"] is True
    assert m["dice"] == 0.0
    assert np.isnan(m["hd95_px"]) and np.isnan(m["assd_px"])


def test_brisc_weighted_iou_exact():
    df = pd.DataFrame(
        {
            "tumor_type": ["gl", "gl", "me", "pi", "pi", "pi"],
            "iou": [0.70, 0.80, 0.90, 0.80, 0.85, 0.90],
            "dice": [0.82, 0.89, 0.95, 0.89, 0.92, 0.95],
        }
    )
    res = compute_brisc_weighted_iou(df)
    assert res["sample_weighted_mean_iou"] == pytest.approx(df["iou"].mean(), abs=1e-6)
    assert res["per_class"]["gl"]["mean_iou"] == pytest.approx(0.75, abs=1e-6)


def test_streaming_100pct_pixel_auc_matches_sklearn():
    rng = np.random.default_rng(42)
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[16:48, 16:48] = 1
    err = rng.random((64, 64)) < 0.08
    u = np.clip(0.3 + 0.4 * err.astype(np.float64) + rng.normal(0, 0.15, (64, 64)), 0.0, 1.0)

    h = accumulate_pixel_hist_for_image(u, err, gt, n_bins=4096)
    m = histogram_roc_pr_from_counts(*h["global"])
    ref_roc = roc_auc_score(err.ravel(), u.ravel())
    ref_pr = average_precision_score(err.ravel(), u.ravel())

    assert abs(m["auroc"] - ref_roc) < 1e-3
    assert abs(m["auprc"] - ref_pr) < 2e-3
    assert m["base_error_rate"] == pytest.approx(err.mean(), abs=1e-6)


def test_sueo_qubrats_and_aurc_bounds():
    gt = np.zeros((48, 48), dtype=np.uint8)
    gt[12:36, 12:36] = 1
    pred = np.zeros((48, 48), dtype=np.uint8)
    pred[14:38, 14:38] = 1
    err = (pred != gt).astype(np.float64)

    # Perfect uncertainty == error -> sUEO == 1.0 and QU-BraTS higher than inverted uncertainty
    ov_perf = compute_sueo_and_ueo(err, err)
    assert ov_perf["sueo"] == pytest.approx(1.0, abs=1e-5)
    assert ov_perf["ueo"] == pytest.approx(1.0, abs=1e-5)

    qb_good = compute_qubrats_score(pred, gt, err)
    qb_bad = compute_qubrats_score(pred, gt, 1.0 - err)
    assert qb_good["qu_brats_score"] > qb_bad["qu_brats_score"]

    # Pixel rejection audit reports discarded GT tumor %
    prej = compute_pixel_rejection_audit(pred, gt, err, coverages=(1.0, 0.9, 0.5))
    assert prej["1.00"]["pct_gt_tumor_discarded"] == pytest.approx(0.0, abs=1e-5)
    assert prej["0.50"]["pct_gt_tumor_discarded"] >= 0.0

    # Slice-level risk-coverage: oracle <= actual <= random (when score positively tracks risk)
    rng = np.random.default_rng(11)
    dices = np.clip(rng.beta(6, 1.5, size=100), 0.0, 1.0)
    scores = (1.0 - dices) + rng.normal(0, 0.05, size=100)
    rc = compute_slice_risk_coverage(dices, scores)
    assert rc["aurc_oracle"] <= rc["aurc"] <= rc["aurc_random"]
    assert rc["e_aurc"] == pytest.approx(rc["aurc"] - rc["aurc_oracle"], abs=1e-9)

    # Partial Spearman removes pure confounder
    z = rng.normal(size=200)
    x = z + rng.normal(scale=0.1, size=200)
    y = z + rng.normal(scale=0.1, size=200)
    pr, _ = partial_spearman(x, y, z)
    assert abs(pr) < 0.25


def test_tost_cluster_bootstrap_holm_and_delong():
    rng = np.random.default_rng(99)
    n = 400
    a = rng.normal(0.850, 0.05, size=n)
    b = a + rng.normal(0.002, 0.015, size=n)  # tiny 0.002 diff well within +/-0.010 margin
    res_tost = tost_paired(a, b, margin=0.010)
    assert res_tost["t_tost"]["equivalent"] is True
    assert res_tost["wilcoxon_tost"]["equivalent"] is True

    cids = np.repeat(np.arange(80), 5)
    cb = cluster_bootstrap_ci(a, cids, b, n_iter=1000, seed=42)
    assert cb["ci_low"] < cb["estimate"] < cb["ci_high"]
    assert cb["n_clusters"] == 80

    adj = holm_bonferroni({"m1": 0.001, "m2": 0.03, "m3": 0.20})
    assert adj["m1"] == pytest.approx(0.003)
    assert adj["m2"] == pytest.approx(0.06)
    assert adj["m3"] == pytest.approx(0.20)

    # Exact DeLong test: strong signal vs random signal -> p << 0.01
    y = np.array([0] * 100 + [1] * 100)
    s_strong = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(1.8, 1.0, 100)])
    s_weak = np.concatenate([rng.normal(0.0, 1.0, 100), rng.normal(0.2, 1.0, 100)])
    dl = delong_roc_test(y, s_strong, s_weak)
    assert dl["auc_a"] > dl["auc_b"] + 0.20
    assert dl["p_value"] < 1e-4


def test_cross_plane_matrix_3x3(tmp_path):
    from brain_uq.metrics.ood_and_shift import evaluate_cross_plane_matrix
    from brain_uq.utils.io import PredictionArchive

    rng = np.random.default_rng(7)
    archives = {}
    planes = ("ax", "co", "sa")
    for src in planes:
        for tgt in planes:
            n, h, w = 4, 32, 32
            gt = np.zeros((n, h, w), dtype=np.uint8)
            gt[:, 8:24, 8:24] = 1
            # Higher accuracy & lower uncertainty on in-plane (src == tgt) than off-plane
            p = np.full((3, n, h, w), 0.05 if src == tgt else 0.25, dtype=np.float32)
            p[:, :, 8:24, 8:24] = 0.90 if src == tgt else 0.55
            p = np.clip(p + rng.normal(0, 0.02, p.shape), 0.01, 0.99).astype(np.float32)
            strength = np.full((3, n, h, w), 20.0 if src == tgt else 5.0, dtype=np.float32)
            out_p = tmp_path / f"{src}_to_{tgt}.npz"
            PredictionArchive.save(
                out_p,
                [f"{tgt}_{i}" for i in range(n)],
                gt,
                p,
                {"split": f"cp_{src}_to_{tgt}", "variant": "cp", "is_edl": True},
                member_strength=strength,
            )
            archives[(src, tgt)] = out_p

    res = evaluate_cross_plane_matrix(archives, roi_radius=4, predreg_dilation_px=2)
    assert len(res["cells"]) == 9
    assert "ax->co" in res["cells"]
    assert res["cells"]["ax->co"]["drop_vs_target_inplane_pp"] <= 0.0
    assert res["cells"]["ax->co"]["off_plane_detection_auroc"]["U_EDL_whole"] > 0.8
    assert np.isfinite(res["off_diagonal_mean_per_image_dice"])

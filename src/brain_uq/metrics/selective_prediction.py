"""Clinically grounded selective prediction metrics: QU-BraTS score (Mehta 2022),
% GT tumor/boundary discarded, and slice-level risk-coverage with Oracle/Random/AURC/E-AURC (R14).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from brain_uq.metrics.error_detection import make_gt_boundary_band

DEFAULT_COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1)


def compute_qubrats_score(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    u_map: np.ndarray,
    n_thresholds: int = 100,
) -> dict[str, float]:
    """Compute QU-BraTS score (Mehta et al., MELBA 2022) on 100% pixels of a slice/volume.

    Normalizes uncertainty linearly to [0, 100], sweeps tau = 0..100 (retaining pixels with
    u_100 <= tau), integrates DSC(tau), FTP(tau), FTN(tau) via trapezoidal rule over tau/100 in [0,1]:
      QU_BraTS = (AUC_DSC + (1 - AUC_FTP) + (1 - AUC_FTN)) / 3
    Also reports all 3 sub-components explicitly.
    """
    p = np.asarray(pred_bin, dtype=bool).ravel()
    g = np.asarray(gt_bin, dtype=bool).ravel()
    u = np.asarray(u_map, dtype=np.float64).ravel()

    u_min, u_max = float(u.min()), float(u.max())
    if u_max > u_min + 1e-12:
        u100 = 100.0 * (u - u_min) / (u_max - u_min)
    else:
        u100 = np.zeros_like(u)

    # Quantize to integer bins 0..n_thresholds for O(N) cumulative sweep
    bins = np.clip(np.ceil(u100 * (n_thresholds / 100.0)).astype(np.int32), 0, n_thresholds)

    tp_mask = p & g
    fp_mask = p & (~g)
    fn_mask = (~p) & g
    tn_mask = (~p) & (~g)

    tp_c = np.cumsum(np.bincount(bins[tp_mask], minlength=n_thresholds + 1))
    fp_c = np.cumsum(np.bincount(bins[fp_mask], minlength=n_thresholds + 1))
    fn_c = np.cumsum(np.bincount(bins[fn_mask], minlength=n_thresholds + 1))
    tn_c = np.cumsum(np.bincount(bins[tn_mask], minlength=n_thresholds + 1))

    tp0 = float(tp_c[-1])
    tn0 = float(tn_c[-1])

    denom_d = 2.0 * tp_c + fp_c + fn_c
    dsc_curve = np.where(denom_d > 0, 2.0 * tp_c / np.maximum(denom_d, 1.0), 1.0)
    ftp_curve = (tp0 - tp_c) / tp0 if tp0 > 0 else np.zeros_like(tp_c, dtype=np.float64)
    ftn_curve = (tn0 - tn_c) / tn0 if tn0 > 0 else np.zeros_like(tn_c, dtype=np.float64)

    x_grid = np.linspace(0.0, 1.0, n_thresholds + 1)
    auc_dsc = float(np.trapezoid(dsc_curve, x_grid))
    auc_ftp = float(np.trapezoid(ftp_curve, x_grid))
    auc_ftn = float(np.trapezoid(ftn_curve, x_grid))
    qu_score = float((auc_dsc + (1.0 - auc_ftp) + (1.0 - auc_ftn)) / 3.0)

    return {
        "qu_brats_score": qu_score,
        "qu_brats_sum3": float(auc_dsc + (1.0 - auc_ftp) + (1.0 - auc_ftn)),
        "auc_dsc": auc_dsc,
        "one_minus_auc_ftp": float(1.0 - auc_ftp),
        "one_minus_auc_ftn": float(1.0 - auc_ftn),
    }


def compute_pixel_rejection_audit(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    u_map: np.ndarray,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
    boundary_radius: int = 5,
) -> dict[str, dict[str, float]]:
    """At each pixel coverage level, report retained Dice AND % GT tumor / GT boundary discarded (R14)."""
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_bin, dtype=bool)
    u = np.asarray(u_map, dtype=np.float64)
    bnd = make_gt_boundary_band(g, radius_px=boundary_radius)

    n_pix = u.size
    u_flat = u.ravel()
    p_flat = p.ravel()
    g_flat = g.ravel()
    b_flat = bnd.ravel()

    order = np.argsort(u_flat, kind="mergesort")  # ascending uncertainty (most certain first)
    p_ord = p_flat[order]
    g_ord = g_flat[order]
    b_ord = b_flat[order]

    total_gt = int(g_ord.sum())
    total_bnd = int(b_ord.sum())

    tp_cum = np.cumsum(p_ord & g_ord)
    fp_cum = np.cumsum(p_ord & (~g_ord))
    fn_cum = np.cumsum((~p_ord) & g_ord)
    gt_cum = np.cumsum(g_ord)
    bnd_cum = np.cumsum(b_ord)

    out: dict[str, dict[str, float]] = {}
    for cov in coverages:
        k = max(1, min(n_pix, int(round(cov * n_pix))))
        tp = float(tp_cum[k - 1])
        fp = float(fp_cum[k - 1])
        fn = float(fn_cum[k - 1])
        denom = 2.0 * tp + fp + fn
        ret_dice = float(2.0 * tp / denom) if denom > 0 else 1.0
        gt_disc = 100.0 * float(total_gt - int(gt_cum[k - 1])) / max(total_gt, 1)
        bnd_disc = 100.0 * float(total_bnd - int(bnd_cum[k - 1])) / max(total_bnd, 1)
        out[f"{cov:.2f}"] = {
            "retained_dice": ret_dice,
            "pct_gt_tumor_discarded": gt_disc,
            "pct_gt_boundary_discarded": bnd_disc,
        }
    return out


def compute_slice_risk_coverage(
    per_image_dices: np.ndarray,
    uncertainty_scores: np.ndarray,
    coverages: tuple[float, ...] = DEFAULT_COVERAGES,
) -> dict[str, Any]:
    """Slice-level selective prediction using risk r_i = 1 - per_image_dice_i (R14).

    Returns AURC, AURC_oracle, AURC_random, E-AURC, failure-detection AUROC (Dice < 0.80 / < 0.50),
    and retained Dice & risk at every coverage in `coverages`.
    """
    dices = np.asarray(per_image_dices, dtype=np.float64)
    scores = np.asarray(uncertainty_scores, dtype=np.float64)
    risks = 1.0 - dices
    n = len(risks)
    ks = np.arange(1, n + 1, dtype=np.float64)

    order = np.argsort(scores, kind="mergesort")
    r_ord = risks[order]
    risk_curve = np.cumsum(r_ord) / ks
    aurc = float(risk_curve.mean())

    r_oracle = np.sort(risks)
    oracle_curve = np.cumsum(r_oracle) / ks
    aurc_oracle = float(oracle_curve.mean())
    aurc_random = float(risks.mean())
    e_aurc = float(aurc - aurc_oracle)

    cov_table: dict[str, dict[str, float]] = {}
    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        cov_table[f"{cov:.2f}"] = {
            "n_retained": int(k),
            "retained_risk": float(risk_curve[k - 1]),
            "retained_per_image_dice": float(1.0 - risk_curve[k - 1]),
            "oracle_per_image_dice": float(1.0 - oracle_curve[k - 1]),
        }

    fail_08 = (dices < 0.80).astype(int)
    fail_05 = (dices < 0.50).astype(int)
    auroc_08 = float(roc_auc_score(fail_08, scores)) if len(np.unique(fail_08)) == 2 else float("nan")
    auroc_05 = float(roc_auc_score(fail_05, scores)) if len(np.unique(fail_05)) == 2 else float("nan")

    return {
        "n_slices": int(n),
        "aurc": aurc,
        "aurc_oracle": aurc_oracle,
        "aurc_random": aurc_random,
        "e_aurc": e_aurc,
        "failure_auroc_dice_lt_08": auroc_08,
        "failure_auroc_dice_lt_05": auroc_05,
        "by_coverage": cov_table,
    }

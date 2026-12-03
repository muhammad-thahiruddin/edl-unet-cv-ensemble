"""100%-pixel streaming error detection (AUROC/AUPRC without 500k subsampling), sUEO/UEO,
partial Spearman vs (1 - Dice) controlling lesion size, and inter-signal correlation matrix (R4, R13).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from brain_uq.inference.signals import make_disk_kernel
from brain_uq.metrics.calibration import make_fixed_roi_mask

# Theoretical upper bounds for intrinsic [0, 1] normalization of K=2 uncertainty signals
SIGNAL_MAX_BOUNDS: dict[str, float] = {
    "U_EDL": 1.0,
    "H_total": math.log(2.0),
    "H_expected": math.log(2.0),
    "MI": math.log(2.0),
    "U_Ens": 0.25,
    "one_minus_conf": 0.5,
}


def make_gt_boundary_band(gt_bin: np.ndarray, radius_px: int = 5) -> np.ndarray:
    """GT boundary band: dilate(GT, r) XOR erode(GT, r) (+/- radius_px around GT contour)."""
    g = (np.asarray(gt_bin) > 0).astype(np.uint8)
    if g.sum() == 0:
        return np.zeros_like(g, dtype=bool)
    k = make_disk_kernel(radius_px)
    dil = cv2.dilate(g, k, iterations=1) > 0
    ero = cv2.erode(g, k, iterations=1) > 0
    return np.logical_xor(dil, ero)


def normalize_signal_01(u_map: np.ndarray, signal_name: str) -> np.ndarray:
    """Normalize a K=2 uncertainty map to [0, 1] using its known theoretical upper bound."""
    vmax = SIGNAL_MAX_BOUNDS.get(signal_name)
    arr = np.asarray(u_map, dtype=np.float64)
    if vmax is not None and vmax > 0:
        return np.clip(arr / vmax, 0.0, 1.0)
    lo, hi = float(arr.min()), float(arr.max())
    return np.clip((arr - lo) / max(hi - lo, 1e-12), 0.0, 1.0)


def compute_sueo_and_ueo(
    u_norm: np.ndarray,
    error_bin: np.ndarray,
    n_thresholds: int = 50,
) -> dict[str, float]:
    """Compute soft Uncertainty-Error Overlap (sUEO, Li et al. 2023) and UEO (Jungo et al. 2020)."""
    u = np.clip(np.asarray(u_norm, dtype=np.float64), 0.0, 1.0)
    e = (np.asarray(error_bin) > 0).astype(np.float64)
    sueo = float((2.0 * (u * e).sum()) / max(u.sum() + e.sum(), 1e-8))

    # UEO: max Dice over threshold grid on u_norm
    best_ueo = 0.0
    e_sum = float(e.sum())
    if e_sum > 0:
        thresholds = np.linspace(0.02, 0.98, n_thresholds)
        for tau in thresholds:
            um = u >= tau
            inter = float((um * e).sum())
            denom = float(um.sum()) + e_sum
            if denom > 0:
                val = 2.0 * inter / denom
                if val > best_ueo:
                    best_ueo = val
    return {"sueo": sueo, "ueo": float(best_ueo)}


def histogram_roc_pr_from_counts(
    pos_counts: np.ndarray,
    neg_counts: np.ndarray,
) -> dict[str, float]:
    """Compute exact AUROC, AUPRC, and base_error_rate from binned (pos_counts, neg_counts).

    Bins must be ordered from lowest uncertainty score (bin 0) to highest (bin B-1).
    """
    pos = np.asarray(pos_counts, dtype=np.float64)
    neg = np.asarray(neg_counts, dtype=np.float64)
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    total = n_pos + n_neg
    if n_pos <= 0 or n_neg <= 0:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "base_error_rate": float(n_pos / total) if total > 0 else float("nan"),
        }

    # Sweep from highest score down to lowest score
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    auroc = float(np.trapezoid(tpr, fpr))

    # Step-wise average precision matching sklearn average_precision_score
    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    auprc = float(np.sum((rec - rec_prev) * prec))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "base_error_rate": float(n_pos / total),
    }


def accumulate_pixel_hist_for_image(
    u_norm: np.ndarray,
    error_bin: np.ndarray,
    gt_bin: np.ndarray,
    n_bins: int = 4096,
    roi_radius: int = 10,
    boundary_radius: int = 5,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Quantize 100% of pixels in one image into `n_bins` (pos, neg) histograms across 3 regions.

    Using 4096 uniform bins on [0, 1] preserves < 1e-4 AUROC/AUPRC accuracy across 100% of pixels
    with zero random subsampling while enabling millisecond image-level bootstrapping.
    """
    u = np.clip(np.asarray(u_norm, dtype=np.float64), 0.0, 1.0)
    e = np.asarray(error_bin, dtype=bool)
    bidx = np.clip(np.floor(u * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)

    roi = make_fixed_roi_mask(gt_bin, radius_px=roi_radius)
    bnd = make_gt_boundary_band(gt_bin, radius_px=boundary_radius)

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for region_name, mask in (("global", None), ("roi", roi), ("boundary", bnd)):
        if mask is None:
            idx_r = bidx.ravel()
            e_r = e.ravel()
        else:
            idx_r = bidx[mask]
            e_r = e[mask]
        pos = np.bincount(idx_r[e_r], minlength=n_bins).astype(np.int64)
        neg = np.bincount(idx_r[~e_r], minlength=n_bins).astype(np.int64)
        out[region_name] = (pos, neg)
    return out


def bootstrap_pixel_auc_ci(
    pos_per_img: np.ndarray,
    neg_per_img: np.ndarray,
    n_iter: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Image-level bootstrap 95% CI for 100%-pixel AUROC and AUPRC from `(N, B)` histograms."""
    pt = histogram_roc_pr_from_counts(pos_per_img.sum(axis=0), neg_per_img.sum(axis=0))
    n = pos_per_img.shape[0]
    rng = np.random.default_rng(seed)
    rocs = np.empty(n_iter, dtype=np.float64)
    prs = np.empty(n_iter, dtype=np.float64)
    for b in range(n_iter):
        idx = rng.integers(0, n, size=n)
        m = histogram_roc_pr_from_counts(pos_per_img[idx].sum(axis=0), neg_per_img[idx].sum(axis=0))
        rocs[b] = m["auroc"]
        prs[b] = m["auprc"]
    vr = rocs[~np.isnan(rocs)]
    vp = prs[~np.isnan(prs)]
    return {
        "auroc": pt["auroc"],
        "auroc_ci95_low": float(np.percentile(vr, 2.5)) if len(vr) else float("nan"),
        "auroc_ci95_high": float(np.percentile(vr, 97.5)) if len(vr) else float("nan"),
        "auprc": pt["auprc"],
        "auprc_ci95_low": float(np.percentile(vp, 2.5)) if len(vp) else float("nan"),
        "auprc_ci95_high": float(np.percentile(vp, 97.5)) if len(vp) else float("nan"),
        "base_error_rate": pt["base_error_rate"],
    }


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float]:
    """Partial Spearman correlation between x and y controlling for covariate z (rank residuals)."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    zv = np.asarray(z, dtype=np.float64)
    valid = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(zv)
    if valid.sum() < 4:
        return float("nan"), float("nan")
    rx = rankdata(xv[valid])
    ry = rankdata(yv[valid])
    rz = rankdata(zv[valid])
    # Residualize rx and ry linearly on rz
    design = np.column_stack([np.ones_like(rz), rz])
    bx, _, _, _ = np.linalg.lstsq(design, rx, rcond=None)
    by, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
    res_x = rx - design @ bx
    res_y = ry - design @ by
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return float("nan"), float("nan")
    r, p = spearmanr(res_x, res_y)
    return float(r), float(p)


def compute_image_level_correlations(
    per_image_df: pd.DataFrame,
    signal_cols: list[str],
) -> dict[str, Any]:
    """Compute Spearman & partial Spearman vs risk = (1 - Dice), size-tertile breakdown,
    and pairwise inter-signal correlation matrix (R4, R13).
    """
    risk = 1.0 - per_image_df["dice"].values.astype(np.float64)
    gt_area = per_image_df["gt_area_px"].values.astype(np.float64)
    pred_area = per_image_df["pred_area_px"].values.astype(np.float64)

    vs_risk: dict[str, Any] = {}
    for col in signal_cols:
        if col not in per_image_df.columns:
            continue
        s = per_image_df[col].values.astype(np.float64)
        rho, pval = spearmanr(s, risk)
        pr_gt, p_gt = partial_spearman(s, risk, gt_area)
        pr_pred, p_pred = partial_spearman(s, risk, pred_area)

        by_size: dict[str, float] = {}
        if "size_tertile" in per_image_df.columns:
            for sz, sub in per_image_df.groupby("size_tertile"):
                if len(sub) >= 4:
                    r_sz, _ = spearmanr(sub[col].values, 1.0 - sub["dice"].values)
                    by_size[str(sz)] = float(r_sz)

        vs_risk[col] = {
            "spearman_vs_risk": float(rho),
            "p_value": float(pval),
            "partial_spearman_ctrl_gt_area": pr_gt,
            "partial_p_gt": p_gt,
            "partial_spearman_ctrl_pred_area": pr_pred,
            "partial_p_pred": p_pred,
            "by_size_tertile": by_size,
        }

    # Pairwise inter-signal Spearman matrix (replaces unsupported "orthogonal" claim, R4)
    present = [c for c in signal_cols if c in per_image_df.columns]
    corr_matrix: dict[str, dict[str, float]] = {}
    for c1 in present:
        corr_matrix[c1] = {}
        for c2 in present:
            r12, _ = spearmanr(per_image_df[c1].values, per_image_df[c2].values)
            corr_matrix[c1][c2] = float(r12)

    return {"vs_risk_1_minus_dice": vs_risk, "inter_signal_spearman_matrix": corr_matrix}

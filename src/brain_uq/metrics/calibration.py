"""Calibration metrics on Global & Fixed Dilated-GT ROI (`M_ROI`), proper scoring rules
(Brier, NLL), 10-bin reliability tables on [0.5, 1.0], and background vacuity / confidence-cap
analysis (R12).
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from brain_uq.inference.signals import make_disk_kernel

BIN_EDGES_K2 = np.linspace(0.5, 1.0, 11, dtype=np.float64)


def make_fixed_roi_mask(gt_bin: np.ndarray, radius_px: int = 10) -> np.ndarray:
    """Fixed dilated ground-truth calibration ROI M_ROI = dilate(GT, r=10 px), independent of model."""
    gt_u8 = (np.asarray(gt_bin) > 0).astype(np.uint8)
    kernel = make_disk_kernel(radius_px)
    return cv2.dilate(gt_u8, kernel, iterations=1) > 0


def _bin_stats_10(conf: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate (counts, sum_conf, sum_acc) over 10 uniform bins on [0.5, 1.0]."""
    c = np.clip(conf.astype(np.float64), 0.5, 1.0)
    idx = np.floor((c - 0.5) / 0.05).astype(np.int64)
    idx = np.clip(idx, 0, 9)
    counts = np.bincount(idx, minlength=10).astype(np.int64)
    sum_conf = np.bincount(idx, weights=c, minlength=10).astype(np.float64)
    sum_acc = np.bincount(idx, weights=correct.astype(np.float64), minlength=10).astype(np.float64)
    return counts, sum_conf, sum_acc


def compute_calibration_per_image_stats(
    p_mean: np.ndarray,
    gt_bin: np.ndarray,
    u_edl: np.ndarray | None = None,
    roi_radius: int = 10,
    eps: float = 1e-7,
) -> dict[str, Any]:
    """Compute per-image bin statistics, Brier, NLL, and background confidence/vacuity diagnostics."""
    p = np.asarray(p_mean, dtype=np.float64)
    y = (np.asarray(gt_bin) > 0).astype(np.float64)
    conf = np.maximum(p, 1.0 - p)
    correct = ((p >= 0.5) == (y > 0.5)).astype(np.float64)

    pc = np.clip(p, eps, 1.0 - eps)
    brier_map = (p - y) ** 2
    nll_map = -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))

    roi_mask = make_fixed_roi_mask(gt_bin, radius_px=roi_radius)
    bg_mask = (y < 0.5) & (~roi_mask)

    g_cnt, g_sc, g_sa = _bin_stats_10(conf.ravel(), correct.ravel())
    if roi_mask.any():
        r_cnt, r_sc, r_sa = _bin_stats_10(conf[roi_mask], correct[roi_mask])
        brier_roi = float(brier_map[roi_mask].mean())
        nll_roi = float(nll_map[roi_mask].mean())
    else:
        r_cnt = np.zeros(10, dtype=np.int64)
        r_sc = np.zeros(10, dtype=np.float64)
        r_sa = np.zeros(10, dtype=np.float64)
        brier_roi = float("nan")
        nll_roi = float("nan")

    out: dict[str, Any] = {
        "g_counts": g_cnt,
        "g_sum_conf": g_sc,
        "g_sum_acc": g_sa,
        "r_counts": r_cnt,
        "r_sum_conf": r_sc,
        "r_sum_acc": r_sa,
        "brier_g": float(brier_map.mean()),
        "nll_g": float(nll_map.mean()),
        "brier_roi": brier_roi,
        "nll_roi": nll_roi,
        "max_p": float(conf.max()),
        "bg_conf_mean": float(conf[bg_mask].mean()) if bg_mask.any() else float("nan"),
        "bg_conf_median": float(np.median(conf[bg_mask])) if bg_mask.any() else float("nan"),
        "bg_conf_p05": float(np.percentile(conf[bg_mask], 5)) if bg_mask.any() else float("nan"),
    }
    if u_edl is not None:
        u = np.asarray(u_edl, dtype=np.float64)
        out["min_u_edl"] = float(u.min())
        if bg_mask.any():
            bg_u = u[bg_mask]
            out["bg_vacuity_mean"] = float(bg_u.mean())
            out["bg_vacuity_median"] = float(np.median(bg_u))
            out["bg_vacuity_iqr"] = float(np.percentile(bg_u, 75) - np.percentile(bg_u, 25))
            out["bg_vacuity_p95"] = float(np.percentile(bg_u, 95))
        if roi_mask.any():
            out["roi_vacuity_mean"] = float(u[roi_mask].mean())
            out["roi_vacuity_median"] = float(np.median(u[roi_mask]))
    return out


def aggregate_ece_from_image_bins(
    counts: np.ndarray,
    sum_conf: np.ndarray,
    sum_acc: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Aggregate exact ECE and 10-bin reliability table from per-image or summed bin arrays.

    Accepts either `(N, 10)` per-image arrays or `(10,)` summed arrays.
    """
    cnt = counts.sum(axis=0) if counts.ndim == 2 else counts
    sc = sum_conf.sum(axis=0) if sum_conf.ndim == 2 else sum_conf
    sa = sum_acc.sum(axis=0) if sum_acc.ndim == 2 else sum_acc

    total = float(cnt.sum())
    if total <= 0:
        return float("nan"), {"bin_edges": BIN_EDGES_K2.tolist(), "bin_counts": cnt.tolist()}

    mean_conf = np.where(cnt > 0, sc / np.maximum(cnt, 1), np.nan)
    mean_acc = np.where(cnt > 0, sa / np.maximum(cnt, 1), np.nan)
    gap = np.where(cnt > 0, np.abs(mean_acc - mean_conf), 0.0)
    ece = float(np.sum((cnt / total) * gap))

    table = {
        "bin_edges": BIN_EDGES_K2.tolist(),
        "bin_centers": (0.5 * (BIN_EDGES_K2[:-1] + BIN_EDGES_K2[1:])).tolist(),
        "bin_counts": [int(x) for x in cnt.tolist()],
        "bin_mean_conf": [None if np.isnan(x) else float(x) for x in mean_conf.tolist()],
        "bin_mean_acc": [None if np.isnan(x) else float(x) for x in mean_acc.tolist()],
        "bin_gap": [float(x) for x in gap.tolist()],
        "n_pixels_total": int(total),
    }
    return ece, table


def bootstrap_ece_ci(
    counts_per_img: np.ndarray,
    sum_conf_per_img: np.ndarray,
    sum_acc_per_img: np.ndarray,
    n_iter: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Image-level bootstrap 95% CI for ECE using pre-accumulated `(N, 10)` per-image bin tables."""
    point, _ = aggregate_ece_from_image_bins(counts_per_img, sum_conf_per_img, sum_acc_per_img)
    n = counts_per_img.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(n_iter, dtype=np.float64)
    for b in range(n_iter):
        idx = rng.integers(0, n, size=n)
        cnt = counts_per_img[idx].sum(axis=0)
        sc = sum_conf_per_img[idx].sum(axis=0)
        sa = sum_acc_per_img[idx].sum(axis=0)
        tot = float(cnt.sum())
        if tot <= 0:
            boot[b] = np.nan
        else:
            mc = np.where(cnt > 0, sc / np.maximum(cnt, 1), 0.0)
            ma = np.where(cnt > 0, sa / np.maximum(cnt, 1), 0.0)
            boot[b] = float(np.sum((cnt / tot) * np.abs(ma - mc)))
    valid = boot[~np.isnan(boot)]
    return {
        "estimate": float(point),
        "ci95_low": float(np.percentile(valid, 2.5)) if len(valid) else float("nan"),
        "ci95_high": float(np.percentile(valid, 97.5)) if len(valid) else float("nan"),
    }

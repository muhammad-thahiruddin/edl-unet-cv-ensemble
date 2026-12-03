"""Segmentation accuracy, boundary metrics (HD95/ASSD in px), BRISC weighted IoU [49],
and 3-way stratification (tumor_type, plane, size_tertile) (R10, R11, R17).
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)


def _extract_surface_1px(mask_bool: np.ndarray) -> np.ndarray:
    if not mask_bool.any():
        return np.zeros_like(mask_bool, dtype=bool)
    eroded = binary_erosion(mask_bool, structure=_CROSS4, border_value=0)
    surf = mask_bool ^ eroded
    return surf if surf.any() else mask_bool


def compute_boundary_metrics_px(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
) -> tuple[float, float]:
    """Compute exact 95th-percentile Hausdorff Distance (HD95) and ASSD in pixels on 256x256 grid.

    Returns (nan, nan) whenever either mask is empty (reported alongside `n_empty`, R10).
    """
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_bin, dtype=bool)
    if not p.any() or not g.any():
        return float("nan"), float("nan")

    sp = _extract_surface_1px(p)
    sg = _extract_surface_1px(g)

    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    d_pg = dt_g[sp]
    d_gp = dt_p[sg]

    all_d = np.concatenate([d_pg, d_gp])
    hd95 = float(np.percentile(all_d, 95))
    assd = float(0.5 * (float(d_pg.mean()) + float(d_gp.mean())))
    return hd95, assd


def compute_per_image_metrics(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    compute_boundary: bool = True,
) -> dict[str, Any]:
    """Compute per-image Dice, IoU, Precision, Recall, empty-pred flag, and HD95/ASSD (px)."""
    p = np.asarray(pred_bin, dtype=bool)
    g = np.asarray(gt_bin, dtype=bool)

    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    p_sum = tp + fp
    g_sum = tp + fn

    dice = float(2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 1.0
    prec = float(tp / p_sum) if p_sum > 0 else (1.0 if g_sum == 0 else 0.0)
    rec = float(tp / g_sum) if g_sum > 0 else (1.0 if p_sum == 0 else 0.0)

    hd95, assd = compute_boundary_metrics_px(p, g) if compute_boundary else (float("nan"), float("nan"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_area_px": p_sum,
        "gt_area_px": g_sum,
        "dice": dice,
        "iou": iou,
        "precision": prec,
        "recall": rec,
        "is_empty_pred": bool(p_sum == 0),
        "is_dice_lt_05": bool(dice < 0.50),
        "hd95_px": hd95,
        "assd_px": assd,
    }


def compute_pooled_metrics(tp_sum: int, fp_sum: int, fn_sum: int) -> dict[str, float]:
    """Compute dataset-level pooled (micro-averaged) segmentation metrics."""
    denom_d = 2 * tp_sum + fp_sum + fn_sum
    denom_j = tp_sum + fp_sum + fn_sum
    return {
        "pooled_dice": float(2.0 * tp_sum / denom_d) if denom_d > 0 else 1.0,
        "pooled_iou": float(tp_sum / denom_j) if denom_j > 0 else 1.0,
        "pooled_precision": float(tp_sum / (tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else 0.0,
        "pooled_recall": float(tp_sum / (tp_sum + fn_sum)) if (tp_sum + fn_sum) > 0 else 0.0,
    }


def compute_brisc_weighted_iou(per_image_df: pd.DataFrame) -> dict[str, Any]:
    """Compute per-class IoU and sample-weighted mean IoU matching Fateh et al. [49] (R17)."""
    per_class: dict[str, dict[str, float | int]] = {}
    weighted_num = 0.0
    total_n = 0
    for tt, sub in per_image_df.groupby("tumor_type"):
        n_c = int(len(sub))
        mean_iou = float(sub["iou"].mean())
        per_class[str(tt)] = {
            "n": n_c,
            "mean_iou": mean_iou,
            "sd_iou": float(sub["iou"].std(ddof=1)) if n_c > 1 else 0.0,
            "mean_dice": float(sub["dice"].mean()),
        }
        weighted_num += mean_iou * n_c
        total_n += n_c
    return {
        "per_class": per_class,
        "sample_weighted_mean_iou": float(weighted_num / max(total_n, 1)),
        "macro_mean_iou": float(np.mean([v["mean_iou"] for v in per_class.values()])) if per_class else 0.0,
    }


def _summarize_group(df: pd.DataFrame) -> dict[str, Any]:
    d = df["dice"].values.astype(np.float64)
    j = df["iou"].values.astype(np.float64)
    hd = df["hd95_px"].dropna().values.astype(np.float64)
    as_ = df["assd_px"].dropna().values.astype(np.float64)
    pooled = compute_pooled_metrics(int(df["tp"].sum()), int(df["fp"].sum()), int(df["fn"].sum()))
    n = int(len(df))
    return {
        "n": n,
        "dice_mean": float(d.mean()) if n else 0.0,
        "dice_sd": float(d.std(ddof=1)) if n > 1 else 0.0,
        "dice_median": float(np.median(d)) if n else 0.0,
        "dice_iqr": float(np.percentile(d, 75) - np.percentile(d, 25)) if n else 0.0,
        "iou_mean": float(j.mean()) if n else 0.0,
        "iou_sd": float(j.std(ddof=1)) if n > 1 else 0.0,
        "iou_median": float(np.median(j)) if n else 0.0,
        "iou_iqr": float(np.percentile(j, 75) - np.percentile(j, 25)) if n else 0.0,
        "precision_mean": float(df["precision"].mean()) if n else 0.0,
        "recall_mean": float(df["recall"].mean()) if n else 0.0,
        "n_dice_lt_05": int(df["is_dice_lt_05"].sum()),
        "pct_dice_lt_05": round(100.0 * float(df["is_dice_lt_05"].mean()), 2) if n else 0.0,
        "n_empty_pred": int(df["is_empty_pred"].sum()),
        "hd95_px_mean": float(hd.mean()) if len(hd) else float("nan"),
        "hd95_px_median": float(np.median(hd)) if len(hd) else float("nan"),
        "hd95_px_n_valid": int(len(hd)),
        "assd_px_mean": float(as_.mean()) if len(as_) else float("nan"),
        "assd_px_median": float(np.median(as_)) if len(as_) else float("nan"),
        **pooled,
    }


def summarize_stratified(per_image_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize segmentation accuracy overall and stratified by tumor_type, plane, and size_tertile."""
    out: dict[str, Any] = {"overall": _summarize_group(per_image_df)}
    for col in ("tumor_type", "plane", "size_tertile"):
        if col in per_image_df.columns:
            out[f"by_{col}"] = {
                str(k): _summarize_group(sub) for k, sub in per_image_df.groupby(col)
            }
    if "tumor_type" in per_image_df.columns:
        out["brisc_weighted_iou"] = compute_brisc_weighted_iou(per_image_df)
    return out

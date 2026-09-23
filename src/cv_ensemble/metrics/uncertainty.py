"""Uncertainty-quality metrics -- mostly NEW (refactor plan §5.4, §5.5).

The original notebook's `evaluate_calibration` (cell 34) only computed a
pixel-level Spearman correlation between uncertainty and error. Pixels
within the same image are spatially autocorrelated, which violates the
independence assumption behind the Spearman p-value -- it can look far
more "significant" than it really is. This module adds:

  - `image_level_correlation`: correlation computed on one point PER IMAGE
    (mean uncertainty vs mean error), where independence across images is
    a much more defensible assumption.
  - `boundary_restricted_pixels`: restricts the pixel-level analysis to a
    band around the ground-truth contour, which is where uncertainty is
    expected to matter most and where the pixel-level rho is expected to
    rise substantially -- directly answering the "rho too low" critique.
  - `auroc_ood`: formal AUROC for uncertainty-as-OOD-detector, requested
    in the team's own Laporan Kemajuan §G and previously left unimplemented.

The old pixel-level (unrestricted) Spearman computation is NOT removed --
keep it in `evaluation.calibration_eval` as a labelled exploratory result,
alongside these two additions, not as a replacement.
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from scipy import stats as sp_stats
from sklearn.metrics import roc_auc_score

from .segmentation import pooled_metrics


def image_level_correlation(
    uncertainty: np.ndarray, errors: np.ndarray
) -> Dict[str, float]:
    """Spearman correlation between PER-IMAGE mean uncertainty and PER-IMAGE
    mean pixel error rate.

    Parameters
    ----------
    uncertainty, errors: (N, H, W) arrays (same shape). `errors` should be
        a 0/1 array (1 = incorrect pixel), matching `1.0 - accuracy` in the
        original notebook's calibration evaluation.

    Returns
    -------
    dict with rho, p_value, n (= number of images, i.e. the actual sample
    size the p-value is valid for -- contrast with the pixel-level version
    where n is in the hundreds of thousands and the independence
    assumption does not hold).
    """
    if uncertainty.shape != errors.shape:
        raise ValueError("uncertainty and errors must have the same shape (N, H, W)")

    mean_unc = uncertainty.reshape(uncertainty.shape[0], -1).mean(axis=1)
    mean_err = errors.reshape(errors.shape[0], -1).mean(axis=1)

    # Safe guard: if either array is constant (e.g. dummy zeros for baseline non-EDL),
    # correlation is undefined; avoid triggering Scipy's ConstantInputWarning.
    if np.std(mean_unc) == 0.0 or np.std(mean_err) == 0.0:
        return {"rho": float("nan"), "p_value": float("nan"), "n": int(len(mean_unc))}

    rho, p_value = sp_stats.spearmanr(mean_unc, mean_err)
    return {"rho": float(rho), "p_value": float(p_value), "n": int(len(mean_unc))}


def image_level_rejection_analysis(
    preds: np.ndarray,
    targets: np.ndarray,
    uncertainty: np.ndarray,
    name: str = "uncertainty",
    thresholds: list | None = None,
    logger=None,
) -> list:
    """Selective prediction / clinical referral at the IMAGE level.

    Ranks test images by their mean uncertainty, rejects (refers) the fraction
    of images with the highest uncertainty, and computes pooled segmentation
    metrics on the retained subset.

    Parameters
    ----------
    preds: (N, H, W) binary predictions
    targets: (N, H, W) binary ground truth
    uncertainty: (N, H, W) pixel-level uncertainty or (N,) per-image scores
    thresholds: list of rejection fractions (default: [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])

    Returns
    -------
    list of dict with keys {"reject_pct", "coverage", "n_retained", "dice", "iou", "precision", "recall"}
    """
    from ..utils.logging import log_at

    if thresholds is None:
        thresholds = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]

    n = len(uncertainty)
    if uncertainty.ndim == 3:
        img_unc = uncertainty.reshape(n, -1).mean(axis=1)
    else:
        img_unc = uncertainty.ravel()

    log_at(logger, "info", f"    {name} image-level rejection curve:")
    rows = []
    for thresh_pct in thresholds:
        unc_thresh = np.percentile(img_unc, (1.0 - thresh_pct) * 100.0)
        keep_mask = img_unc <= unc_thresh
        n_kept = int(keep_mask.sum())
        if n_kept == 0:
            continue
        kept_preds = preds[keep_mask]
        kept_targets = targets[keep_mask]
        m = pooled_metrics(kept_preds, kept_targets)
        coverage = float(keep_mask.mean())
        row = {
            "reject_pct": float(thresh_pct),
            "coverage": coverage,
            "n_retained": n_kept,
            "dice": m["dice"],
            "iou": m["iou"],
            "precision": m["precision"],
            "recall": m["recall"],
        }
        rows.append(row)
        log_at(
            logger, "debug",
            f"      Reject {thresh_pct*100:.0f}% ({n - n_kept}/{n} imgs) -> "
            f"Coverage {coverage:.2%} | Dice {m['dice']:.4f} | IoU {m['iou']:.4f}",
        )
    return rows


def boundary_restricted_pixels(targets: np.ndarray, band_px: int = 5) -> np.ndarray:
    """Boolean mask selecting pixels within `band_px` of the ground-truth
    tumor contour (on both sides of the boundary).

    Parameters
    ----------
    targets: (N, H, W) binary {0,1} ground-truth masks.
    band_px: half-width of the boundary band, in pixels.

    Returns
    -------
    (N, H, W) boolean array, True for pixels inside the boundary band.

    Implementation: morphological dilate/erode of the mask by `band_px`;
    the boundary band is "dilated AND NOT eroded", i.e. the ring of pixels
    that changes membership within `band_px` of the true contour. For
    images with an empty mask (no tumor), the band is empty by construction
    (nothing to have a boundary around).
    """
    n = targets.shape[0]
    kernel = np.ones((2 * band_px + 1, 2 * band_px + 1), dtype=np.uint8)
    band = np.zeros_like(targets, dtype=bool)

    for i in range(n):
        m = (targets[i] > 0).astype(np.uint8)
        if m.sum() == 0:
            continue
        dilated = cv2.dilate(m, kernel, iterations=1)
        eroded = cv2.erode(m, kernel, iterations=1)
        band[i] = (dilated > 0) & (eroded == 0)

    return band


def auroc_ood(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    """AUROC for treating an uncertainty score as an OOD detector.

    Label convention: in-distribution = 0, OOD = 1. Higher uncertainty
    should predict OOD, so `id_scores`/`ood_scores` should be the
    uncertainty values (e.g. per-image mean U_EDL or U_Ens), NOT accuracy.

    Parameters
    ----------
    id_scores: 1-D array of uncertainty values on in-distribution samples.
    ood_scores: 1-D array of uncertainty values on OOD samples (e.g. one
        noise level, or the excluded-tumor-type set).

    Returns
    -------
    dict with auroc, n_id, n_ood. AUROC 0.5 = no better than chance;
    1.0 = perfect separation.

    Recommended usage (refactor plan §5.5): call this once per OOD
    condition (each noise level, or each excluded tumor type) with
    per-image mean uncertainty as the score, so each sample is one
    independent image rather than one pixel.
    """
    y_true = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    y_score = np.concatenate([id_scores, ood_scores])
    auroc = roc_auc_score(y_true, y_score)
    return {
        "auroc": float(auroc),
        "n_id": int(len(id_scores)),
        "n_ood": int(len(ood_scores)),
    }


def confidence_based_ood_scores(mean_prob: np.ndarray) -> np.ndarray:
    """Convert per-pixel softmax/expected-class-probabilities into a
    per-pixel "uncertainty" proxy (1 - max class probability).

    For use as a drop-in uncertainty signal (with `auroc_ood`, rejection
    curves, etc.) when a model has no genuine uncertainty head -- e.g.
    `BaselineUNet.predict()` returns a zero placeholder for U_EDL/U_Ens
    (see its docstring), so comparing baseline's OOD robustness needs
    SOME signal, and "how confident was the softmax" is the standard
    fallback in the literature.

    Parameters
    ----------
    mean_prob: (N, K, H, W) expected/softmax class probabilities.

    Returns
    -------
    (N, H, W) array of `1 - max_k prob_k`, in [0, 1). Higher = less
    confident = more OOD-like -- same convention as U_EDL/U_Ens elsewhere
    in this package, so it plugs directly into `auroc_ood` /
    `evaluation.ood._rejection_analysis` without any adapter code.
    """
    max_prob = mean_prob.max(axis=1)
    return 1.0 - max_prob

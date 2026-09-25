"""Calibration evaluation: ECE, reliability diagram data, and
uncertainty-error correlation.

Ported from the notebook (cell 34: `evaluate_calibration`), with:

  - **Bug fix (refactor plan §2 item #8 / §4.5).** The original ran the
    whole ensemble forward pass a SECOND time per batch just to get
    `mean_prob` for the confidence computation, even though
    `infer_ensemble_edl` already computed it internally and discarded it.
    `infer_ensemble_edl` now returns `mean_prob` directly (see
    `inference.ensemble`), so this function calls it exactly once.
  - **New analyses (refactor plan §5.4).** The pixel-level Spearman
    correlation is KEPT (labelled explicitly as exploratory, since pixels
    within an image are spatially autocorrelated and its p-value should
    not be taken at face value), and two new, better-justified analyses
    are added: `image_level_correlation` (one data point per image, a
    defensible independence assumption) and a boundary-restricted
    pixel-level correlation (only pixels within `boundary_band_px` of the
    true tumor contour, where uncertainty is expected to matter most).
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from scipy import stats as sp_stats

from ..data.dataset import BRISCDataset
from ..data.transforms import get_val_transforms
from ..inference.ensemble import infer_ensemble_edl, load_all_fold_models
from ..metrics.calibration import compute_ece
from ..metrics.uncertainty import boundary_restricted_pixels, image_level_correlation
from ..utils.dataloader import make_dataloader
from ..utils.logging import log_at


def evaluate_calibration_from_arrays(
    preds_full: np.ndarray,
    mean_prob_full: np.ndarray,
    u_edl_full: np.ndarray,
    u_ens_full: np.ndarray,
    gt_full: np.ndarray,
    cfg: dict,
    logger=None,
) -> Dict:
    """Evaluate calibration metrics from precomputed arrays (e.g. from cache)."""
    confidence_full = mean_prob_full.max(axis=1)  # (N, H, W)
    correct_full = (preds_full == gt_full).astype(np.float32)  # (N, H, W)
    errors_full = 1.0 - correct_full

    all_confidence = confidence_full.flatten()
    all_correct = correct_full.flatten()
    all_u_edl_flat = u_edl_full.flatten()
    all_u_ens_flat = u_ens_full.flatten()

    # -- 1. Global ECE --
    ece, bin_accs, bin_confs, bin_counts = compute_ece(
        all_confidence, all_correct, n_bins=cfg.get("calibration_n_bins", 15)
    )
    log_at(logger, "essential", f"\n  ECE (Global) = {ece:.4f}")

    # -- 2. Tumor Region / Union ECE (gt == 1 | preds == 1) --
    tumor_mask = (gt_full == 1) | (preds_full == 1)
    if tumor_mask.sum() > 0:
        conf_tumor = confidence_full[tumor_mask]
        corr_tumor = correct_full[tumor_mask]
        ece_tumor, bin_accs_tr, bin_confs_tr, bin_counts_tr = compute_ece(
            conf_tumor, corr_tumor, n_bins=cfg.get("calibration_n_bins", 15)
        )
        log_at(logger, "essential", f"  ECE (Tumor Region, n={int(tumor_mask.sum())}) = {ece_tumor:.4f}")
    else:
        ece_tumor = float("nan")
        n_b = cfg.get("calibration_n_bins", 15)
        bin_accs_tr = bin_confs_tr = bin_counts_tr = np.zeros(n_b)

    # -- 3. [Exploratory] Pixel-level Spearman correlation: uncertainty vs error --
    pixel_errors = 1.0 - all_correct
    n_sub = min(500_000, len(pixel_errors))
    rng = np.random.RandomState(42)
    idx = rng.choice(len(pixel_errors), n_sub, replace=False)
    if np.std(all_u_edl_flat[idx]) > 0.0 and np.std(pixel_errors[idx]) > 0.0:
        rho_edl_px, p_edl_px = sp_stats.spearmanr(all_u_edl_flat[idx], pixel_errors[idx])
    else:
        rho_edl_px, p_edl_px = float("nan"), float("nan")

    if np.std(all_u_ens_flat[idx]) > 0.0 and np.std(pixel_errors[idx]) > 0.0:
        rho_ens_px, p_ens_px = sp_stats.spearmanr(all_u_ens_flat[idx], pixel_errors[idx])
    else:
        rho_ens_px, p_ens_px = float("nan"), float("nan")

    log_at(logger, "info",
        f"  [Exploratory, pixel-level, n={n_sub}] "
        f"Spearman U_EDL vs error: rho={rho_edl_px:.4f}, p={p_edl_px:.2e}")
    log_at(logger, "info",
        f"  [Exploratory, pixel-level, n={n_sub}] "
        f"Spearman U_Ens vs error: rho={rho_ens_px:.4f}, p={p_ens_px:.2e}")

    # -- 4. [Primary] Image-level correlation (refactor plan §5.4) --
    corr_edl_img = image_level_correlation(u_edl_full, errors_full)
    corr_ens_img = image_level_correlation(u_ens_full, errors_full)
    log_at(logger, "essential",
        f"  [Image-level, n={corr_edl_img['n']}] "
        f"Spearman U_EDL vs error: rho={corr_edl_img['rho']:.4f}, p={corr_edl_img['p_value']:.2e}")
    log_at(logger, "essential",
        f"  [Image-level, n={corr_ens_img['n']}] "
        f"Spearman U_Ens vs error: rho={corr_ens_img['rho']:.4f}, p={corr_ens_img['p_value']:.2e}")

    # -- 5. [Boundary-restricted] Pixel-level correlation near the tumor contour --
    band_px = cfg.get("boundary_band_px", 5)
    band_mask = boundary_restricted_pixels(gt_full, band_px=band_px)
    if band_mask.sum() > 0:
        if np.std(u_edl_full[band_mask]) > 0.0 and np.std(errors_full[band_mask]) > 0.0:
            rho_edl_band, p_edl_band = sp_stats.spearmanr(
                u_edl_full[band_mask], errors_full[band_mask]
            )
        else:
            rho_edl_band, p_edl_band = float("nan"), float("nan")

        if np.std(u_ens_full[band_mask]) > 0.0 and np.std(errors_full[band_mask]) > 0.0:
            rho_ens_band, p_ens_band = sp_stats.spearmanr(
                u_ens_full[band_mask], errors_full[band_mask]
            )
        else:
            rho_ens_band, p_ens_band = float("nan"), float("nan")
    else:
        rho_edl_band = p_edl_band = rho_ens_band = p_ens_band = float("nan")
    log_at(logger, "essential",
        f"  [Boundary-restricted +/-{band_px}px, n={int(band_mask.sum())}] "
        f"Spearman U_EDL vs error: rho={rho_edl_band:.4f}, p={p_edl_band:.2e}")
    log_at(logger, "essential",
        f"  [Boundary-restricted +/-{band_px}px, n={int(band_mask.sum())}] "
        f"Spearman U_Ens vs error: rho={rho_ens_band:.4f}, p={p_ens_band:.2e}")

    # -- 6. [Tumor-Region] Pixel-level correlation within Tumor Union (gt==1 | pred==1) --
    if tumor_mask.sum() > 0:
        if np.std(u_edl_full[tumor_mask]) > 0.0 and np.std(errors_full[tumor_mask]) > 0.0:
            rho_edl_tr, p_edl_tr = sp_stats.spearmanr(
                u_edl_full[tumor_mask], errors_full[tumor_mask]
            )
        else:
            rho_edl_tr, p_edl_tr = float("nan"), float("nan")

        if np.std(u_ens_full[tumor_mask]) > 0.0 and np.std(errors_full[tumor_mask]) > 0.0:
            rho_ens_tr, p_ens_tr = sp_stats.spearmanr(
                u_ens_full[tumor_mask], errors_full[tumor_mask]
            )
        else:
            rho_ens_tr, p_ens_tr = float("nan"), float("nan")
    else:
        rho_edl_tr = p_edl_tr = rho_ens_tr = p_ens_tr = float("nan")
    log_at(logger, "essential",
        f"  [Tumor-region, n={int(tumor_mask.sum())}] "
        f"Spearman U_EDL vs error: rho={rho_edl_tr:.4f}, p={p_edl_tr:.2e}")
    log_at(logger, "essential",
        f"  [Tumor-region, n={int(tumor_mask.sum())}] "
        f"Spearman U_Ens vs error: rho={rho_ens_tr:.4f}, p={p_ens_tr:.2e}")

    return {
        "ece": ece,
        "ece_tumor_region": ece_tumor,
        "bin_accs": bin_accs, "bin_confs": bin_confs, "bin_counts": bin_counts,
        "bin_accs_tumor": bin_accs_tr, "bin_confs_tumor": bin_confs_tr, "bin_counts_tumor": bin_counts_tr,
        "spearman_pixel_edl": {"rho": float(rho_edl_px), "p_value": float(p_edl_px), "n": int(n_sub)},
        "spearman_pixel_ens": {"rho": float(rho_ens_px), "p_value": float(p_ens_px), "n": int(n_sub)},
        "spearman_image_edl": corr_edl_img,
        "spearman_image_ens": corr_ens_img,
        "spearman_boundary_edl": {
            "rho": float(rho_edl_band), "p_value": float(p_edl_band),
            "n": int(band_mask.sum()), "band_px": band_px,
        },
        "spearman_boundary_ens": {
            "rho": float(rho_ens_band), "p_value": float(p_ens_band),
            "n": int(band_mask.sum()), "band_px": band_px,
        },
        "spearman_tumor_edl": {
            "rho": float(rho_edl_tr), "p_value": float(p_edl_tr),
            "n": int(tumor_mask.sum()),
        },
        "spearman_tumor_ens": {
            "rho": float(rho_ens_tr), "p_value": float(p_ens_tr),
            "n": int(tumor_mask.sum()),
        },
    }


def evaluate_calibration(cfg: dict, test_df, device: torch.device, logger=None,
                          image_cache: dict | None = None) -> Dict:
    """
    Calibration evaluation with ECE, reliability diagram data, and uncertainty-error
    correlation analyses (pixel-level exploratory, image-level, boundary-restricted,
    and tumor-region union).
    """
    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  CALIBRATION EVALUATION")
    log_at(logger, "essential", "=" * 60)

    models = load_all_fold_models(cfg, device, logger)
    test_ds = BRISCDataset(test_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
    test_loader = make_dataloader(test_ds, cfg, shuffle=False)

    all_preds, all_mean_prob, all_u_edl, all_u_ens, all_gt = [], [], [], [], []

    for batch in test_loader:
        images, masks = batch[0], batch[1]
        pred_mask, u_edl, u_ens, mean_prob = infer_ensemble_edl(models, images)

        all_preds.append(pred_mask)
        all_mean_prob.append(mean_prob)
        all_u_edl.append(u_edl)
        all_u_ens.append(u_ens)
        all_gt.append(masks.numpy())

    preds_full = np.concatenate(all_preds, axis=0)
    mean_prob_full = np.concatenate(all_mean_prob, axis=0)
    u_edl_full = np.concatenate(all_u_edl, axis=0)
    u_ens_full = np.concatenate(all_u_ens, axis=0)
    gt_full = np.concatenate(all_gt, axis=0)

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return evaluate_calibration_from_arrays(
        preds_full, mean_prob_full, u_edl_full, u_ens_full, gt_full, cfg, logger=logger,
    )

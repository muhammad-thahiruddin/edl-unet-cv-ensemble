"""Out-of-Distribution (OOD) evaluation.

Ported from the notebook (cell 32: `create_noisy_ood_loader`,
`evaluate_ood`, `_print_rejection_analysis`), with two changes:

  - `NoisyDataset` was previously defined inline inside
    `create_noisy_ood_loader`; it now lives in `data.dataset.NoisyDataset`
    (importable/testable on its own).
  - `evaluate_ood` now also computes a formal AUROC for uncertainty-as-
    OOD-detector per condition (refactor plan §5.5, previously planned by
    the team in Laporan Kemajuan §G but not yet implemented), using
    PER-IMAGE mean uncertainty as the score for both U_EDL and U_Ens.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader  # only for the create_noisy_ood_loader type hint

from ..data.dataset import BRISCDataset, NoisyDataset, OODImageDataset
from ..data.transforms import get_val_transforms
from ..inference.ensemble import infer_ensemble_on_loader, load_all_fold_models
from ..metrics.segmentation import pooled_metrics
from ..metrics.uncertainty import auroc_ood, image_level_rejection_analysis
from ..utils.dataloader import make_dataloader
from ..utils.logging import log_at
from .in_distribution import _load_targets


def create_noisy_ood_loader(
    test_df: pd.DataFrame, cfg: dict, noise_levels: List[float] | None = None,
) -> Dict[str, DataLoader]:
    """Create OOD loaders by adding Gaussian noise to test images.
    Returns dict: noise_level -> DataLoader.
    """
    if noise_levels is None:
        noise_levels = cfg.get("ood_noise_levels", [0.05, 0.10, 0.20, 0.50])

    loaders = {}
    for noise_std in noise_levels:
        ds = NoisyDataset(test_df, get_val_transforms(cfg["img_size"]), noise_std)
        loader = make_dataloader(ds, cfg, shuffle=False)
        loaders[f"noise_{noise_std:.2f}"] = loader

    return loaders


def _image_mean(arr: np.ndarray) -> np.ndarray:
    """(N, H, W) -> (N,) per-image mean, for AUROC-OOD scoring."""
    return arr.reshape(arr.shape[0], -1).mean(axis=1)


def _add_auroc(ood_results: dict, condition_name: str, id_u_edl, id_u_ens,
                cond_u_edl, cond_u_ens, logger=None) -> None:
    auroc_edl = auroc_ood(_image_mean(id_u_edl), _image_mean(cond_u_edl))
    auroc_ens = auroc_ood(_image_mean(id_u_ens), _image_mean(cond_u_ens))
    ood_results[condition_name]["auroc"] = {"u_edl": auroc_edl, "u_ens": auroc_ens}
    log_at(logger, "info",
        f"    AUROC-OOD ({condition_name}): "
        f"U_EDL={auroc_edl['auroc']:.4f} | U_Ens={auroc_ens['auroc']:.4f}"
    )


def evaluate_ood(
    cfg: dict, train_df_folds: pd.DataFrame, test_df: pd.DataFrame,
    excluded_df: pd.DataFrame, device: torch.device, logger=None,
    image_cache: dict | None = None,
):
    """
    Out-of-Distribution evaluation with three fallback strategies, plus
    a formal AUROC-OOD score per condition (refactor plan §5.5).

    `image_cache`: optional dict from `data.dataset.build_image_cache`.
    Applied to the ID baseline (`test_df`) and the excluded-tumor-type OOD
    set (`excluded_df`, since it's just a filtered subset of the same
    original train_df pool the cache would normally be built from) --
    deliberately NOT applied to `NoisyDataset` (noise is added at native
    resolution, a real modelling choice) or `OODImageDataset` (external,
    one-off images not reused across runs); see data.dataset docstring.
    """
    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  OUT-OF-DISTRIBUTION (OOD) EVALUATION")
    log_at(logger, "essential", "=" * 60)

    models = load_all_fold_models(cfg, device, logger)

    # -- ID baseline (test set) --
    test_ds = BRISCDataset(test_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
    test_loader = make_dataloader(test_ds, cfg, shuffle=False)
    id_preds, id_u_edl, id_u_ens, _id_mean_prob = infer_ensemble_on_loader(models, test_loader)
    id_targets = _load_targets(test_df, cfg["img_size"])
    id_metrics = pooled_metrics(id_preds, id_targets)
    log_at(logger, "essential", f"\n  ID baseline (test set): Dice={id_metrics['dice']:.4f}")
    log_at(logger, "essential", f"    U_EDL mean={id_u_edl.mean():.4f} | U_Ens mean={id_u_ens.mean():.4f}")

    ood_results = {"id": {
        "metrics": id_metrics,
        "u_edl_mean": float(id_u_edl.mean()),
        "u_ens_mean": float(id_u_ens.mean()),
        "u_edl": id_u_edl,
        "u_ens": id_u_ens,
    }}

    # -- Strategy 1: Excluded tumor types --
    if len(excluded_df) > 0:
        log_at(logger, "info", f"\n  OOD Strategy: Excluded tumor types ({cfg['exclude_tumor_types']})")
        log_at(logger, "info", f"    {len(excluded_df)} OOD samples")

        ood_ds = BRISCDataset(excluded_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
        ood_loader = make_dataloader(ood_ds, cfg, shuffle=False)
        ood_preds, ood_u_edl, ood_u_ens, _mp = infer_ensemble_on_loader(models, ood_loader)
        ood_targets = _load_targets(excluded_df, cfg["img_size"])
        ood_metrics = pooled_metrics(ood_preds, ood_targets)

        log_at(logger, "info", f"    Dice={ood_metrics['dice']:.4f}")
        log_at(logger, "info", f"    U_EDL mean={ood_u_edl.mean():.4f} (vs ID {id_u_edl.mean():.4f})")
        log_at(logger, "info", f"    U_Ens mean={ood_u_ens.mean():.4f} (vs ID {id_u_ens.mean():.4f})")

        ood_results["excluded_types"] = {
            "metrics": ood_metrics,
            "u_edl_mean": float(ood_u_edl.mean()),
            "u_ens_mean": float(ood_u_ens.mean()),
            "u_edl": ood_u_edl,
            "u_ens": ood_u_ens,
        }
        _add_auroc(ood_results, "excluded_types", id_u_edl, id_u_ens, ood_u_edl, ood_u_ens, logger)

    # -- Strategy 2: External OOD folder --
    elif os.path.isdir(cfg["ood_data_dir"]):
        log_at(logger, "info", f"\n  OOD Strategy: External dataset ({cfg['ood_data_dir']})")
        ood_img_dir = os.path.join(cfg["ood_data_dir"], "images")
        ood_mask_dir = os.path.join(cfg["ood_data_dir"], "masks")

        if os.path.isdir(ood_img_dir):
            ood_imgs = sorted(
                glob.glob(os.path.join(ood_img_dir, "*.jpg"))
                + glob.glob(os.path.join(ood_img_dir, "*.png"))
            )
            has_masks = os.path.isdir(ood_mask_dir)
            ood_masks = []
            for img_p in ood_imgs:
                stem = Path(img_p).stem
                mask_p = None
                if has_masks:
                    for ext in [".png", ".jpg"]:
                        candidate = os.path.join(ood_mask_dir, stem + ext)
                        if os.path.exists(candidate):
                            mask_p = candidate
                            break
                ood_masks.append(mask_p)

            ood_ds = OODImageDataset(
                ood_imgs, ood_masks if has_masks else None,
                get_val_transforms(cfg["img_size"]),
            )
            ood_loader = make_dataloader(ood_ds, cfg, shuffle=False)
            ood_preds, ood_u_edl, ood_u_ens, _mp = infer_ensemble_on_loader(models, ood_loader)

            log_at(logger, "info", f"    {len(ood_imgs)} OOD samples")
            log_at(logger, "info", f"    U_EDL mean={ood_u_edl.mean():.4f} (vs ID {id_u_edl.mean():.4f})")
            log_at(logger, "info", f"    U_Ens mean={ood_u_ens.mean():.4f} (vs ID {id_u_ens.mean():.4f})")

            ood_results["external"] = {
                "u_edl_mean": float(ood_u_edl.mean()),
                "u_ens_mean": float(ood_u_ens.mean()),
                "u_edl": ood_u_edl,
                "u_ens": ood_u_ens,
            }
            _add_auroc(ood_results, "external", id_u_edl, id_u_ens, ood_u_edl, ood_u_ens, logger)

    # -- Strategy 3: Noise-based OOD --
    else:
        log_at(logger, "info", "\n  OOD Strategy: Synthetic noise (no external data or excluded types)")
        noise_loaders = create_noisy_ood_loader(test_df, cfg)

        for noise_name, noise_loader in noise_loaders.items():
            ood_preds, ood_u_edl, ood_u_ens, _mp = infer_ensemble_on_loader(models, noise_loader)
            ood_metrics = pooled_metrics(ood_preds, id_targets)

            log_at(logger, "info",
                f"    {noise_name}: Dice={ood_metrics['dice']:.4f} | "
                f"U_EDL={ood_u_edl.mean():.4f} | U_Ens={ood_u_ens.mean():.4f}"
            )

            ood_results[noise_name] = {
                "metrics": ood_metrics,
                "u_edl_mean": float(ood_u_edl.mean()),
                "u_ens_mean": float(ood_u_ens.mean()),
                "u_edl": ood_u_edl,
                "u_ens": ood_u_ens,
            }
            _add_auroc(ood_results, noise_name, id_u_edl, id_u_ens, ood_u_edl, ood_u_ens, logger)

    # -- Rejection curve --
    log_at(logger, "info", "\n  Rejection Analysis (ensemble, test set):")
    # 1. Pixel-level (exploratory / contour-selective)
    ood_results["id"]["rejection_u_edl"] = _rejection_analysis(
        id_preds, id_targets, id_u_edl, "U_EDL (pixel)", cfg.get("rejection_thresholds"), logger
    )
    ood_results["id"]["rejection_u_ens"] = _rejection_analysis(
        id_preds, id_targets, id_u_ens, "U_Ens (pixel)", cfg.get("rejection_thresholds"), logger
    )
    # 2. Image-level (clinical referral)
    ood_results["id"]["rejection_image_u_edl"] = image_level_rejection_analysis(
        id_preds, id_targets, id_u_edl, "U_EDL (image)", cfg.get("rejection_thresholds"), logger
    )
    ood_results["id"]["rejection_image_u_ens"] = image_level_rejection_analysis(
        id_preds, id_targets, id_u_ens, "U_Ens (image)", cfg.get("rejection_thresholds"), logger
    )

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return ood_results


def _rejection_analysis(preds, targets, uncertainty, name, thresholds=None, logger=None):
    """Reject high-uncertainty pixels, compute Dice on the rest. Returns a
    list of {threshold, coverage, dice} so results can be embedded in the
    run manifest, not just printed (fixes the "no persisted output"
    problem the original notebook had)."""
    if thresholds is None:
        thresholds = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]

    log_at(logger, "info", f"    {name} rejection curve:")
    rows = []
    for thresh_pct in thresholds:
        unc_thresh = np.percentile(uncertainty, (1 - thresh_pct) * 100)
        keep_mask = uncertainty <= unc_thresh
        if keep_mask.sum() == 0:
            continue
        kept_preds = preds[keep_mask]
        kept_targets = targets[keep_mask]
        coverage = float(keep_mask.mean())
        tp = ((kept_preds == 1) & (kept_targets == 1)).sum()
        fp = ((kept_preds == 1) & (kept_targets == 0)).sum()
        fn = ((kept_preds == 0) & (kept_targets == 1)).sum()
        dice = float((2 * tp) / (2 * tp + fp + fn + 1e-8))
        rows.append({"reject_pct": thresh_pct, "coverage": coverage, "dice": dice})
        log_at(logger, "debug", f"      Reject {thresh_pct*100:.0f}% -> Coverage {coverage:.2%} | Dice {dice:.4f}")
    return rows

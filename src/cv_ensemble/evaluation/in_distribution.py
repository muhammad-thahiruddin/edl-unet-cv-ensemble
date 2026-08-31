"""In-Distribution (ID) evaluation.

Ported from the notebook (cell 28: `evaluate_id`), extended with:
  - per-image Dice/IoU/Precision/Recall (mean +/- SD), not just pooled
    metrics (refactor plan §5.3)
  - a paired bootstrap test AND a Wilcoxon signed-rank test for
    "ensemble > single-best" on the SAME test images (refactor plan §5.3)
"""
from __future__ import annotations

import os
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import torch

from ..data.dataset import BRISCDataset
from ..data.transforms import get_val_transforms
from ..inference.ensemble import (
    infer_single_best,
    infer_ensemble_on_loader,
    load_all_fold_models,
    load_fold_model,
)
from ..metrics.segmentation import pooled_metrics, per_image_metrics
from ..utils.dataloader import make_dataloader
from ..utils.logging import log_at
from .statistical_tests import paired_bootstrap_test, wilcoxon_test


def _load_targets(df: pd.DataFrame, img_size: int) -> np.ndarray:
    return np.array([
        cv2.resize(
            (cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE) > 128).astype(np.uint8),
            (img_size, img_size), interpolation=cv2.INTER_NEAREST,
        )
        for _, row in df.iterrows()
    ])


def evaluate_id(cfg: dict, test_df: pd.DataFrame, device: torch.device, logger=None,
                 image_cache: dict | None = None):
    """
    In-Distribution evaluation on the provided test set.
    Compares single-best-fold inference against the CV ensemble, with both
    pooled and per-image metrics, plus a significance test on the
    ensemble-vs-single-best difference.

    `image_cache`: optional dict from `data.dataset.build_image_cache`,
    passed straight through to the internal `BRISCDataset`.
    """
    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  IN-DISTRIBUTION (ID) EVALUATION")
    log_at(logger, "essential", "=" * 60)

    test_ds = BRISCDataset(test_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
    test_loader = make_dataloader(test_ds, cfg, shuffle=False)
    targets = _load_targets(test_df, cfg["img_size"])

    results: dict = {}

    # -- Single Best Model --
    best_fold, best_dice = 0, -1.0
    for fold_idx in range(cfg["n_folds"]):
        ckpt_path = os.path.join(cfg["save_dir"], f"fold_{fold_idx}_best.pth")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            d = ckpt.get("val_metrics", {}).get("dice", 0)
            if d > best_dice:
                best_dice, best_fold = d, fold_idx

    log_at(logger, "essential", f"\n  Single Best Model: Fold {best_fold} (val dice={best_dice:.4f})")
    model = load_fold_model(cfg, best_fold, device)
    preds_single, probs_single, unc_single = infer_single_best(model, test_loader, device)
    metrics_single_pooled = pooled_metrics(preds_single, targets)
    metrics_single_per_image = per_image_metrics(preds_single, targets)
    results["single_best"] = {
        "pooled": metrics_single_pooled,
        "per_image_mean": {k: float(v.mean()) for k, v in metrics_single_per_image.items()},
        "per_image_std": {k: float(v.std()) for k, v in metrics_single_per_image.items()},
    }
    log_at(logger, "essential",
           f"  -> pooled Dice={metrics_single_pooled['dice']:.4f} | "
           f"per-image Dice={metrics_single_per_image['dice'].mean():.4f} "
           f"+/- {metrics_single_per_image['dice'].std():.4f}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -- Ensemble --
    log_at(logger, "essential", f"\n  Ensemble ({cfg['n_folds']}-fold)")
    models = load_all_fold_models(cfg, device, logger)
    preds_ens, u_edl, u_ens, mean_prob_ens = infer_ensemble_on_loader(models, test_loader)
    metrics_ens_pooled = pooled_metrics(preds_ens, targets)
    metrics_ens_per_image = per_image_metrics(preds_ens, targets)
    results["ensemble"] = {
        "pooled": metrics_ens_pooled,
        "per_image_mean": {k: float(v.mean()) for k, v in metrics_ens_per_image.items()},
        "per_image_std": {k: float(v.std()) for k, v in metrics_ens_per_image.items()},
    }
    log_at(logger, "essential",
           f"  -> pooled Dice={metrics_ens_pooled['dice']:.4f} | "
           f"per-image Dice={metrics_ens_per_image['dice'].mean():.4f} "
           f"+/- {metrics_ens_per_image['dice'].std():.4f}")

    # -- Significance test: ensemble vs single-best, on the SAME images --
    bootstrap_res = paired_bootstrap_test(
        metrics_single_per_image["dice"], metrics_ens_per_image["dice"],
        n_iter=cfg.get("bootstrap_n_iter", 10000), seed=cfg.get("bootstrap_seed", 42),
    )
    wilcoxon_res = wilcoxon_test(
        metrics_single_per_image["dice"], metrics_ens_per_image["dice"]
    )
    results["significance_ensemble_vs_single_best"] = {
        "bootstrap": bootstrap_res,
        "wilcoxon": wilcoxon_res,
    }
    log_at(logger, "essential",
        f"\n  Ensemble vs Single-Best (per-image Dice): "
        f"mean_diff={bootstrap_res['mean_diff']:.4f} "
        f"95% CI=[{bootstrap_res['ci_lo']:.4f}, {bootstrap_res['ci_hi']:.4f}] "
        f"bootstrap p={bootstrap_res['p_value']:.4g} | "
        f"Wilcoxon p={wilcoxon_res['p_value']:.4g}"
    )

    comp_df = pd.DataFrame({
        "single_best": metrics_single_pooled, "ensemble": metrics_ens_pooled,
    }).T
    comp_df.index.name = "method"
    log_at(logger, "info", f"\n{comp_df.to_string()}")

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results, preds_ens, u_edl, u_ens, targets

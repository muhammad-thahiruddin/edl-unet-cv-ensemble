"""Cross-plane generalization evaluation.

Ported from the notebook (cell 30: `evaluate_cross_plane`), with a real
fix rather than a cosmetic one (refactor plan §2 items #6 & #7):

  - The original trained a SINGLE model per source plane on an ad-hoc
    80/20 split (built through three redundant, confusing re-assignments
    of a "fold" column that happened to end up correct but was fragile).
    That gave one Dice number per source->target cell with no variance
    estimate, at a much lower rigor level than the main 5-fold ensemble
    pipeline.
  - This version reuses `data.splits.create_stratified_folds` (stratified
    by tumor_type, since plane is already fixed per source) to train an
    N-FOLD set of models per source plane (default 3, configurable via
    `cross_plane_n_folds` / function argument since each per-plane subset
    is smaller than the full training set), and reports
    mean +/- SD Dice across those folds for every source->target cell.
"""
from __future__ import annotations

import os
from typing import Dict

import numpy as np
import pandas as pd
import torch

from ..data.dataset import BRISCDataset
from ..data.splits import create_stratified_folds
from ..data.transforms import get_val_transforms
from ..inference.ensemble import infer_single_best, load_fold_model, load_model_from_path
from ..metrics.segmentation import pooled_metrics
from ..training.trainer import train_fold
from ..utils.dataloader import make_dataloader
from ..utils.logging import log_at
from .in_distribution import _load_targets


def evaluate_cross_plane(
    cfg: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    device: torch.device,
    n_folds_cross: int | None = None,
    logger=None,
    image_cache: dict | None = None,
) -> Dict[str, Dict[str, dict]]:
    """
    Cross-plane generalization evaluation.
    For each source plane: train an n_folds_cross-fold set of models on
    that plane's training data only, evaluate every fold's model on every
    target plane's full test set, and report mean +/- SD Dice per cell.

    `image_cache`: optional dict from `data.dataset.build_image_cache`
    (built from train_df + test_df combined), passed through to both the
    per-source-plane training (`train_fold`) and the per-target-plane
    `BRISCDataset` used for evaluation.
    """
    n_folds_cross = n_folds_cross or cfg.get("cross_plane_n_folds", 3)

    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  CROSS-PLANE GENERALIZATION EVALUATION")
    log_at(logger, "essential", "=" * 60)

    planes = sorted(train_df["plane"].unique())
    cross_results: Dict[str, Dict[str, dict]] = {}

    for source_plane in planes:
        log_at(logger, "info", f"\n  -- Source plane: {source_plane.upper()} --")

        df_source = train_df[train_df["plane"] == source_plane].copy()
        log_at(logger, "info", f"  Training samples: {len(df_source)} (n_folds_cross={n_folds_cross})")

        df_source_folds, _ = create_stratified_folds(
            df_source, n_folds=n_folds_cross, seed=cfg["seed"], logger=logger,
        )

        cp_cfg = {
            **cfg,
            "save_dir": os.path.join(cfg["save_dir"], f"cross_{source_plane}"),
        }
        os.makedirs(cp_cfg["save_dir"], exist_ok=True)

        per_target_dice: Dict[str, list] = {tp: [] for tp in planes}
        per_target_vacuity: Dict[str, list] = {tp: [] for tp in planes}

        for fold_idx in range(n_folds_cross):
            train_fold(fold_idx, df_source_folds, cp_cfg, device, logger, image_cache=image_cache)
            model = load_fold_model(cp_cfg, fold_idx, device)

            for target_plane in planes:
                df_test_plane = test_df[test_df["plane"] == target_plane]
                if len(df_test_plane) == 0:
                    continue

                test_ds = BRISCDataset(df_test_plane, get_val_transforms(cfg["img_size"]), cache=image_cache)
                test_loader = make_dataloader(test_ds, cfg, shuffle=False)
                preds, _probs, uncs = infer_single_best(model, test_loader, device)
                tgts = _load_targets(df_test_plane, cfg["img_size"])
                metrics = pooled_metrics(preds, tgts)

                per_target_dice[target_plane].append(metrics["dice"])
                per_target_vacuity[target_plane].append(float(uncs.mean()))

                marker = "*" if source_plane == target_plane else " "
                log_at(logger, "debug",
                    f"    {marker} fold {fold_idx} {source_plane}->{target_plane}: "
                    f"Dice={metrics['dice']:.4f}"
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cross_results[source_plane] = {}
        for target_plane in planes:
            dices = np.array(per_target_dice[target_plane])
            if len(dices) == 0:
                continue
            cross_results[source_plane][target_plane] = {
                "dice_mean": float(dices.mean()),
                "dice_std": float(dices.std()),
                "n_folds": int(len(dices)),
                "mean_vacuity": float(np.mean(per_target_vacuity[target_plane])),
            }

    log_at(logger, "essential", "\n  Cross-Plane Dice Matrix (mean +/- SD across folds):")
    matrix_data = {}
    for sp in planes:
        matrix_data[f"train_{sp}"] = {
            f"test_{tp}": (
                f"{cross_results[sp][tp]['dice_mean']:.4f}"
                f"+/-{cross_results[sp][tp]['dice_std']:.4f}"
            )
            for tp in planes if tp in cross_results.get(sp, {})
        }
    matrix_df = pd.DataFrame(matrix_data).T
    log_at(logger, "essential", matrix_df.to_string())

    return cross_results


def evaluate_cross_plane_from_checkpoints(
    cfg: dict,
    prev_run_dir: str,
    test_df: pd.DataFrame,
    device: torch.device,
    n_folds_cross: int = 3,
    logger=None,
    image_cache: dict | None = None,
) -> Dict[str, Dict[str, dict]]:
    """
    Cross-plane generalization evaluation using ALREADY-TRAINED checkpoints
    from a previous session -- inference only, no `train_fold` call.

    Mirrors `evaluate_cross_plane`'s evaluation logic exactly, but instead
    of training a fresh n_folds_cross-fold set of models per source plane,
    it loads the checkpoints a PRIOR run of `evaluate_cross_plane` already
    wrote to `<prev_run_dir>/cross_<plane>/fold_<i>_best.pth`. Use this to
    regenerate cross-plane figures/tables (e.g. with a new consistent
    plotting style) without retraining the per-plane models a second time.

    Parameters
    ----------
    prev_run_dir: path to the PREVIOUS session's run directory that
        contains `cross_ax/`, `cross_co/`, `cross_sa/` subfolders (i.e.
        what used to be `cfg["save_dir"]` when those checkpoints were
        produced -- typically an attached Kaggle dataset/input path, not
        the current session's `cfg["save_dir"]`).
    n_folds_cross: must match how many folds were actually trained per
        plane in the previous session (default 3, matching
        `evaluate_cross_plane`'s own default) -- checkpoints beyond this
        count are simply not looked for; missing ones are skipped with a
        warning rather than raising, so a partial prior run still works.
    """
    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  CROSS-PLANE GENERALIZATION (from existing checkpoints)")
    log_at(logger, "essential", "=" * 60)

    planes = sorted(test_df["plane"].unique())
    cross_results: Dict[str, Dict[str, dict]] = {}

    for source_plane in planes:
        log_at(logger, "info", f"\n  -- Source plane: {source_plane.upper()} --")

        per_target_dice: Dict[str, list] = {tp: [] for tp in planes}
        per_target_vacuity: Dict[str, list] = {tp: [] for tp in planes}

        for fold_idx in range(n_folds_cross):
            ckpt_path = os.path.join(prev_run_dir, f"cross_{source_plane}", f"fold_{fold_idx}_best.pth")
            if not os.path.exists(ckpt_path):
                log_at(logger, "essential", f"  [!] Missing checkpoint, skipping: {ckpt_path}")
                continue
            model = load_model_from_path(cfg, ckpt_path, device)

            for target_plane in planes:
                df_test_plane = test_df[test_df["plane"] == target_plane]
                if len(df_test_plane) == 0:
                    continue

                test_ds = BRISCDataset(df_test_plane, get_val_transforms(cfg["img_size"]), cache=image_cache)
                test_loader = make_dataloader(test_ds, cfg, shuffle=False)
                preds, _probs, uncs = infer_single_best(model, test_loader, device)
                tgts = _load_targets(df_test_plane, cfg["img_size"])
                metrics = pooled_metrics(preds, tgts)

                per_target_dice[target_plane].append(metrics["dice"])
                per_target_vacuity[target_plane].append(float(uncs.mean()))

                marker = "*" if source_plane == target_plane else " "
                log_at(logger, "debug",
                    f"    {marker} fold {fold_idx} {source_plane}->{target_plane}: "
                    f"Dice={metrics['dice']:.4f}"
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        cross_results[source_plane] = {}
        for target_plane in planes:
            dices = np.array(per_target_dice[target_plane])
            if len(dices) == 0:
                continue
            cross_results[source_plane][target_plane] = {
                "dice_mean": float(dices.mean()),
                "dice_std": float(dices.std()),
                "n_folds": int(len(dices)),
                "mean_vacuity": float(np.mean(per_target_vacuity[target_plane])),
            }

    log_at(logger, "essential", "\n  Cross-Plane Dice Matrix (mean +/- SD across folds, from existing checkpoints):")
    matrix_data = {}
    for sp in planes:
        matrix_data[f"train_{sp}"] = {
            f"test_{tp}": (
                f"{cross_results[sp][tp]['dice_mean']:.4f}"
                f"+/-{cross_results[sp][tp]['dice_std']:.4f}"
            )
            for tp in planes if tp in cross_results.get(sp, {})
        }
    matrix_df = pd.DataFrame(matrix_data).T
    log_at(logger, "essential", matrix_df.to_string())

    return cross_results

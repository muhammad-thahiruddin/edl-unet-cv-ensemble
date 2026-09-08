#!/usr/bin/env python
"""Run the full evaluation suite (ID, cross-plane, OOD, calibration) for a
trained run and persist everything to `outputs/runs/<run_name>/manifest.json`
+ figures.

Usage:
    python scripts/evaluate_all.py --config configs/base.yaml

    # Fast smoke test matching a --debug-subset training run (same N so
    # run_name/save_dir line up with whatever train_cv.py wrote):
    python scripts/evaluate_all.py --config configs/base.yaml --debug-subset 200 --skip-cross-plane

    # Console verbosity (file log always gets full detail regardless):
    python scripts/evaluate_all.py --config configs/base.yaml --log-level minimal

    # Cache all train+test images in RAM once, reused across ID/cross-plane/
    # OOD/calibration instead of each re-reading from disk:
    python scripts/evaluate_all.py --config configs/base.yaml --cache-in-ram

    # Run on a specific GPU + divide CPU/worker budget (multi-GPU-in-one-
    # session setups, e.g. Kaggle's dual-T4):
    python scripts/evaluate_all.py --config configs/base.yaml --gpu 1 --parallel-workers-divisor 2

This directly replaces the notebook's `run_full_pipeline` (cell 38) /
manual step-by-step cells (cell 40) -- and, critically, unlike those cells,
guarantees a JSON record of every number survives even if someone later
clears the notebook's outputs (which is exactly what happened to
original_notebook.ipynb before this refactor).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

# Allow running directly from a checkout without `pip install -e .` first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from cv_ensemble.config import load_config, cap_config_for_debug
from cv_ensemble.data.dataset import build_image_cache
from cv_ensemble.data.parsing import build_dataset_df
from cv_ensemble.data.splits import create_stratified_folds, make_debug_subset
from cv_ensemble.evaluation.calibration_eval import evaluate_calibration
from cv_ensemble.evaluation.cross_plane import evaluate_cross_plane
from cv_ensemble.evaluation.in_distribution import evaluate_id
from cv_ensemble.evaluation.ood import evaluate_ood
from cv_ensemble.utils.cpu_limits import limit_cpu_threads
from cv_ensemble.utils.dataloader import warn_cache_in_ram_with_workers
from cv_ensemble.utils.logging import get_logger
from cv_ensemble.utils.manifest import write_manifest
from cv_ensemble.utils.seeding import seed_everything
from cv_ensemble.viz.calibration_plots import plot_reliability_diagram, plot_uncertainty_distributions
from cv_ensemble.viz.predictions import visualize_predictions


def _json_safe(obj: Any) -> Any:
    """Recursively strip/summarise numpy arrays so results can go straight
    into a JSON manifest -- raw per-pixel arrays (potentially hundreds of
    MB) are replaced with {mean, std, shape}; everything else is kept.
    """
    if isinstance(obj, np.ndarray):
        return {
            "mean": float(obj.mean()) if obj.size else None,
            "std": float(obj.std()) if obj.size else None,
            "shape": list(obj.shape),
        }
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the YAML config the run was trained with.")
    parser.add_argument("--skip-cross-plane", action="store_true",
                         help="Cross-plane retrains N models per plane -- skip for a quick pass.")
    parser.add_argument(
        "--debug-subset", type=int, default=None, metavar="N",
        help="Must match the N used for the training run being evaluated (if any) -- "
             "subsamples train/test data and caps n_folds/cross_plane_n_folds the same "
             "way cap_config_for_debug does in train_cv.py, so run_name/save_dir line up.",
    )
    parser.add_argument(
        "--log-level", choices=["minimal", "normal", "full"], default="normal",
        help="Console verbosity: minimal=headline numbers only, normal=+per-condition "
             "summaries (default), full=+every rejection-curve row and cross-plane cell. "
             "The log FILE under outputs/runs/<run_name>/logs/ always records full detail.",
    )
    parser.add_argument(
        "--cache-in-ram", action="store_true",
        help="Decode+resize every train+test image once into RAM, shared across ID/"
             "cross-plane/OOD/calibration instead of each re-reading from disk.",
    )
    parser.add_argument(
        "--gpu", type=int, default=None, metavar="N",
        help="CUDA device index (e.g. 0 or 1) -- for running multiple evaluation "
             "processes on different GPUs in the same multi-GPU session.",
    )
    parser.add_argument(
        "--parallel-workers-divisor", type=int, default=1, metavar="N",
        help="Divide cfg['num_workers'] and this process's CPU thread budget by N -- "
             "see scripts/train_cv.py --parallel-workers-divisor for the full rationale.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.debug_subset:
        cfg = cap_config_for_debug(cfg)
    if args.parallel_workers_divisor > 1:
        cfg["num_workers"] = max(0, cfg["num_workers"] // args.parallel_workers_divisor)
    seed_everything(cfg["seed"])

    if args.gpu is not None:
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cpu_budget = max(1, multiprocessing.cpu_count() // args.parallel_workers_divisor)
    limit_cpu_threads(cpu_budget)

    logger = get_logger(
        f"{cfg['run_name']}_eval", log_dir=os.path.join(cfg["save_dir"], "logs"),
        filename="evaluate_all.log", verbosity=args.log_level,
    )
    logger.essential(f"Evaluating run: {cfg['run_name']} | Device: {device}")
    if args.parallel_workers_divisor > 1:
        logger.essential(
            f"PARALLEL MODE: divisor={args.parallel_workers_divisor} -> "
            f"num_workers={cfg['num_workers']}, CPU thread budget={cpu_budget}"
        )

    train_df = build_dataset_df(cfg["train_img_dir"], cfg["train_mask_dir"], logger)
    test_df = build_dataset_df(cfg["test_img_dir"], cfg["test_mask_dir"], logger)
    if args.debug_subset:
        logger.essential(f"DEBUG SUBSET MODE: ~{args.debug_subset} rows -- fast error-check only, NOT a real result.")
        train_df = make_debug_subset(
            train_df, args.debug_subset, cfg["seed"], min_per_group=cfg["n_folds"], logger=logger,
        )
        test_df = make_debug_subset(
            test_df, args.debug_subset, cfg["seed"], min_per_group=1, logger=logger,
        )
    train_df_folds, excluded_df = create_stratified_folds(
        train_df, cfg["n_folds"], cfg["seed"], cfg["exclude_tumor_types"], logger,
    )

    image_cache = None
    if args.cache_in_ram:
        combined_df = pd.concat([train_df, test_df], ignore_index=True)
        image_cache = build_image_cache(combined_df, cfg["img_size"], logger)
    warn_cache_in_ram_with_workers(args.cache_in_ram, cfg, logger)

    all_results: dict = {}

    id_results, id_preds, id_u_edl, id_u_ens, id_targets = evaluate_id(
        cfg, test_df, device, logger, image_cache=image_cache,
    )
    all_results["in_distribution"] = id_results

    if not args.skip_cross_plane:
        cross_results = evaluate_cross_plane(
            cfg, train_df_folds, test_df, device, logger=logger, image_cache=image_cache,
        )
        all_results["cross_plane"] = cross_results

    ood_results = evaluate_ood(
        cfg, train_df_folds, test_df, excluded_df, device, logger=logger, image_cache=image_cache,
    )
    all_results["ood"] = ood_results

    cal_results = evaluate_calibration(cfg, test_df, device, logger, image_cache=image_cache)
    all_results["calibration"] = cal_results

    # -- Figures --
    visualize_predictions(cfg, test_df, device, logger=logger)
    plot_uncertainty_distributions(ood_results, cfg, logger=logger)
    plot_reliability_diagram(
        cal_results["ece"], cal_results["bin_accs"], cal_results["bin_confs"],
        cal_results["bin_counts"], cfg, logger=logger,
    )

    manifest_path = write_manifest(
        run_dir=cfg["save_dir"],
        config=cfg,
        results=_json_safe(all_results),
        filename="evaluation_manifest.json",
    )
    logger.essential(f"Done. Evaluation manifest written to {manifest_path}")


if __name__ == "__main__":
    main()

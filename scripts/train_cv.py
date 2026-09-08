#!/usr/bin/env python
"""Generic CV-training entrypoint.

Usage:
    python scripts/train_cv.py --config configs/base.yaml
    python scripts/train_cv.py --config configs/baseline_softmax_unet.yaml
    python scripts/train_cv.py --config configs/ablation_dice_only.yaml

    # Fast smoke test on a data subset (n_folds/epochs/patience auto-capped,
    # run_name suffixed '_smoke' so it never collides with a full run):
    python scripts/train_cv.py --config configs/base.yaml --debug-subset 200

    # Console verbosity (file log always gets full detail regardless):
    python scripts/train_cv.py --config configs/base.yaml --log-level minimal

    # Cache all images in RAM (decode+resize once, reused across all 5
    # folds -- BRISC2025 at ~4500 images is ~1GB, easily fits in Kaggle's
    # 30GB RAM):
    python scripts/train_cv.py --config configs/base.yaml --cache-in-ram

    # Run on a specific GPU (for multi-GPU-in-one-session setups, e.g.
    # Kaggle's dual-T4 -- run two configs on cuda:0 and cuda:1 at once):
    python scripts/train_cv.py --config configs/base.yaml --gpu 1

    # Divide num_workers (and this process's CPU thread budget) by N when
    # N processes are running in parallel on shared CPU, so the combined
    # worker/thread count across all N doesn't oversubscribe the machine
    # (see scripts/run_ablation.py --gpus, which sets this automatically):
    python scripts/train_cv.py --config configs/base.yaml --gpu 0 --parallel-workers-divisor 2

Works for the full EDL model, the non-EDL baseline (§5.1), and every
ablation variant (§5.2) -- `cfg["architecture"]` and the loss weights in
the chosen YAML decide what actually gets trained; this script itself has
no branching for that.

Replaces the notebook's manual "uncomment the cell you want to run"
workflow (cell 40) with a single reproducible command per run, and writes
a run manifest (config + leakage-check + final CV summary) to
outputs/runs/<run_name>/manifest.json so nothing is lost if a notebook's
outputs get cleared later (see refactor plan §2 item #1 -- the original
problem that started this whole refactor).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path

# Allow running directly from a checkout without `pip install -e .` first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from cv_ensemble.config import load_config, cap_config_for_debug
from cv_ensemble.data.dataset import build_image_cache
from cv_ensemble.data.parsing import build_dataset_df
from cv_ensemble.data.splits import create_stratified_folds, check_potential_leakage, make_debug_subset
from cv_ensemble.training.trainer import run_cv_training
from cv_ensemble.utils.cpu_limits import limit_cpu_threads
from cv_ensemble.utils.dataloader import warn_cache_in_ram_with_workers
from cv_ensemble.utils.logging import get_logger
from cv_ensemble.utils.manifest import write_manifest
from cv_ensemble.utils.seeding import seed_everything
from cv_ensemble.viz.training_curves import plot_training_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--debug-subset", type=int, default=None, metavar="N",
        help="If set, subsample training data to ~N rows and cap n_folds/epochs/"
             "early_stop_patience for a fast smoke test (run_name gets '_smoke' "
             "appended so it never overwrites a full run's outputs).",
    )
    parser.add_argument(
        "--log-level", choices=["minimal", "normal", "full"], default="normal",
        help="Console verbosity: minimal=headline numbers only, normal=+improved-epoch "
             "lines (default), full=+every epoch and live tqdm bars. The log FILE under "
             "outputs/runs/<run_name>/logs/ always records full detail regardless.",
    )
    parser.add_argument(
        "--cache-in-ram", action="store_true",
        help="Decode+resize every training image once into RAM and share it across "
             "all 5 folds, instead of every fold's BRISCDataset re-reading from disk. "
             "BRISC2025 at ~4500 images (256x256, uint8) is ~1GB.",
    )
    parser.add_argument(
        "--gpu", type=int, default=None, metavar="N",
        help="CUDA device index (e.g. 0 or 1) -- for running multiple training "
             "processes on different GPUs in the same multi-GPU session (Kaggle's "
             "dual-T4). Defaults to cuda:0 (or CPU if unavailable) when not set.",
    )
    parser.add_argument(
        "--parallel-workers-divisor", type=int, default=1, metavar="N",
        help="Divide cfg['num_workers'] (DataLoader worker COUNT) and this process's "
             "own CPU thread budget by N. Use this when N training processes are "
             "running in parallel on shared CPU (e.g. 2 GPUs, 1 process each), so the "
             "combined worker/thread count across all N processes doesn't oversubscribe "
             "the machine's CPU cores. scripts/run_ablation.py --gpus sets this for you.",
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

    os.makedirs(cfg["save_dir"], exist_ok=True)
    logger = get_logger(
        cfg["run_name"], log_dir=os.path.join(cfg["save_dir"], "logs"), verbosity=args.log_level,
    )
    logger.essential(f"Run: {cfg['run_name']} | Device: {device} | Architecture: {cfg['architecture']}")
    if args.parallel_workers_divisor > 1:
        logger.essential(
            f"PARALLEL MODE: divisor={args.parallel_workers_divisor} -> "
            f"num_workers={cfg['num_workers']}, CPU thread budget={cpu_budget}"
        )
    if args.debug_subset:
        logger.essential(
            f"DEBUG SUBSET MODE: ~{args.debug_subset} rows, "
            f"n_folds={cfg['n_folds']} epochs={cfg['epochs']} "
            f"patience={cfg['early_stop_patience']} -- fast error-check only, NOT a real result."
        )

    logger.info("-- Training Data --")
    train_df = build_dataset_df(cfg["train_img_dir"], cfg["train_mask_dir"], logger)
    if args.debug_subset:
        train_df = make_debug_subset(
            train_df, args.debug_subset, cfg["seed"], min_per_group=cfg["n_folds"], logger=logger,
        )
    logger.info(f"  Tumor types: {dict(train_df['tumor_type'].value_counts())}")
    logger.info(f"  Planes:      {dict(train_df['plane'].value_counts())}")

    image_cache = None
    if args.cache_in_ram:
        image_cache = build_image_cache(train_df, cfg["img_size"], logger)
    warn_cache_in_ram_with_workers(args.cache_in_ram, cfg, logger)

    train_df_folds, excluded_df = create_stratified_folds(
        train_df, cfg["n_folds"], cfg["seed"], cfg["exclude_tumor_types"], logger,
    )
    leakage_check = check_potential_leakage(train_df_folds)
    logger.essential(f"  Leakage check: {leakage_check['n_unique_sample_id']} unique sample_id "
                     f"/ {leakage_check['n_rows']} rows "
                     f"({leakage_check.get('n_duplicate_sample_ids', 0)} duplicated)")

    cv_results = run_cv_training(cfg, train_df_folds, device, logger, image_cache=image_cache)
    plot_training_history(cfg, logger)

    write_manifest(
        run_dir=cfg["save_dir"],
        config=cfg,
        results={
            "cv_summary": cv_results.to_dict(orient="records"),
            "mean_dice": float(cv_results["dice"].mean()),
            "std_dice": float(cv_results["dice"].std()),
            "mean_iou": float(cv_results["iou"].mean()),
            "std_iou": float(cv_results["iou"].std()),
        },
        extra={"leakage_check": leakage_check, "n_excluded_ood_samples": len(excluded_df)},
    )
    logger.essential(f"Done. Manifest + checkpoints + history CSVs written under {cfg['save_dir']}")


if __name__ == "__main__":
    main()

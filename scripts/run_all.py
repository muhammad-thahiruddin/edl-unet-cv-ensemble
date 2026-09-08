#!/usr/bin/env python
"""Train EVERYTHING in one parallel-capable batch: full_edl (base.yaml),
the non-EDL baseline (refactor plan §5.1), and the loss-ablation grid
(§5.2) -- Dice-only and Dice+Digamma. `ablation_full_edl.yaml` is
deliberately EXCLUDED: it's the same architecture/loss as `base.yaml`, so
training it too would just be a duplicate of the full_edl run.

Usage:
    python scripts/run_all.py

    # Run all 4 configs IN PARALLEL across multiple GPUs in one session
    # (e.g. Kaggle's dual-T4) -- one config per GPU; whichever GPU frees
    # up first picks up the next queued config. num_workers/CPU thread
    # budget are auto-divided by the GPU count (see
    # train_cv.py --parallel-workers-divisor):
    python scripts/run_all.py --gpus 0,1

Omit --gpus for the previous behavior: one config at a time, sequentially,
on the default device -- same as running train_cv.py, run_baseline.py,
and run_ablation.py separately, just from a single command.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

# Allow running directly from a checkout without `pip install -e .` first.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cv_ensemble.utils.parallel_launch import run_commands_parallel

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"
ALL_CONFIGS = [
    "base.yaml",
    "baseline_softmax_unet.yaml",
    "ablation_dice_only.yaml",
    "ablation_dice_digamma.yaml",
    # ablation_full_edl.yaml deliberately excluded -- identical to base.yaml
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-subset", type=int, default=None, metavar="N",
        help="Passed straight through to train_cv.py for each config -- fast smoke test.",
    )
    parser.add_argument(
        "--log-level", choices=["minimal", "normal", "full"], default="normal",
        help="Passed straight through to train_cv.py for each config.",
    )
    parser.add_argument(
        "--cache-in-ram", action="store_true",
        help="Passed straight through to train_cv.py for each config. Each config gets "
             "its OWN cache (separate train_cv.py subprocesses) -- not shared across "
             "configs, whether sequential or parallel via --gpus.",
    )
    parser.add_argument(
        "--gpus", type=str, default=None, metavar="0,1",
        help="Comma-separated GPU indices to run ALL 4 configs on IN PARALLEL, e.g. "
             "'0,1' for a Kaggle dual-T4 session. Omit for the previous behavior: one "
             "config at a time, sequentially, on the default device.",
    )
    args = parser.parse_args()

    train_cv_py = str(Path(__file__).with_name("train_cv.py"))

    def build_cmd(config_name: str) -> List[str]:
        cmd = [sys.executable, train_cv_py, "--config", str(CONFIGS_DIR / config_name)]
        if args.debug_subset:
            cmd += ["--debug-subset", str(args.debug_subset)]
        cmd += ["--log-level", args.log_level]
        if args.cache_in_ram:
            cmd += ["--cache-in-ram"]
        return cmd

    if args.gpus:
        gpu_list = [int(g.strip()) for g in args.gpus.split(",")]
        cmds_by_config = [(name, build_cmd(name)) for name in ALL_CONFIGS]
        run_commands_parallel(cmds_by_config, gpu_list)
    else:
        for config_name in ALL_CONFIGS:
            print(f"\n{'#'*70}\n# Run: {config_name}\n{'#'*70}")
            subprocess.run(build_cmd(config_name), check=True)


if __name__ == "__main__":
    main()

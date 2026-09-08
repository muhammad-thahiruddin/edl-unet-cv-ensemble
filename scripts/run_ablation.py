#!/usr/bin/env python
"""Run the full loss-ablation grid (refactor plan §5.2): Dice-only ->
Dice+Digamma -> full EDL (Dice+Digamma+KL). Trains all three so the
resulting per-run manifests can be compared directly by
`scripts/generate_report_tables.py`.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --skip-full   # if configs/base.yaml
                                                  # was already trained

    # Run configs IN PARALLEL across multiple GPUs in one session (e.g.
    # Kaggle's dual-T4) -- one config per GPU; if there are more configs
    # than GPUs, a GPU picks up the next one as soon as it frees up.
    # num_workers/CPU thread budget are auto-divided by the GPU count:
    python scripts/run_ablation.py --skip-full --gpus 0,1

Note: to also train full_edl (base.yaml) and the baseline together with
the ablation grid in the SAME parallel batch, use scripts/run_all.py
instead -- this script only ever covers the ablation configs.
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
ABLATION_CONFIGS = [
    "ablation_dice_only.yaml",
    "ablation_dice_digamma.yaml",
    "ablation_full_edl.yaml",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-full", action="store_true",
        help="Skip ablation_full_edl.yaml (use if the main run already covers it).",
    )
    parser.add_argument(
        "--debug-subset", type=int, default=None, metavar="N",
        help="Passed straight through to train_cv.py for each ablation config -- fast smoke test.",
    )
    parser.add_argument(
        "--log-level", choices=["minimal", "normal", "full"], default="normal",
        help="Passed straight through to train_cv.py for each ablation config.",
    )
    parser.add_argument(
        "--cache-in-ram", action="store_true",
        help="Passed straight through to train_cv.py for each ablation config. Each "
             "ablation config gets its OWN cache (they're separate train_cv.py "
             "subprocesses) -- not shared across the ablation runs, whether "
             "sequential or parallel via --gpus.",
    )
    parser.add_argument(
        "--gpus", type=str, default=None, metavar="0,1",
        help="Comma-separated GPU indices to run configs on IN PARALLEL, e.g. '0,1' "
             "for a Kaggle dual-T4 session. Omit for the previous behavior: one "
             "config at a time, sequentially, on the default device.",
    )
    args = parser.parse_args()

    configs = ABLATION_CONFIGS[:-1] if args.skip_full else ABLATION_CONFIGS

    def build_cmd(config_path: Path) -> List[str]:
        cmd = [sys.executable, str(Path(__file__).with_name("train_cv.py")),
               "--config", str(config_path)]
        if args.debug_subset:
            cmd += ["--debug-subset", str(args.debug_subset)]
        cmd += ["--log-level", args.log_level]
        if args.cache_in_ram:
            cmd += ["--cache-in-ram"]
        return cmd

    if args.gpus:
        gpu_list = [int(g.strip()) for g in args.gpus.split(",")]
        cmds_by_config = [(name, build_cmd(CONFIGS_DIR / name)) for name in configs]
        run_commands_parallel(cmds_by_config, gpu_list)
    else:
        for config_name in configs:
            config_path = CONFIGS_DIR / config_name
            print(f"\n{'#'*70}\n# Ablation run: {config_name}\n{'#'*70}")
            subprocess.run(build_cmd(config_path), check=True)


if __name__ == "__main__":
    main()

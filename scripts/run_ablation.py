#!/usr/bin/env python
"""Run the full loss-ablation grid (refactor plan §5.2): Dice-only ->
Dice+Digamma -> full EDL (Dice+Digamma+KL). Trains all three sequentially
so the resulting per-run manifests can be compared directly by
`scripts/generate_report_tables.py`.

Usage:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --skip-full   # if configs/base.yaml
                                                  # was already trained
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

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
             "subprocesses) -- not shared across the three ablation runs.",
    )
    args = parser.parse_args()

    configs = ABLATION_CONFIGS[:-1] if args.skip_full else ABLATION_CONFIGS

    for config_name in configs:
        config_path = CONFIGS_DIR / config_name
        print(f"\n{'#'*70}\n# Ablation run: {config_name}\n{'#'*70}")
        cmd = [sys.executable, str(Path(__file__).with_name("train_cv.py")),
               "--config", str(config_path)]
        if args.debug_subset:
            cmd += ["--debug-subset", str(args.debug_subset)]
        cmd += ["--log-level", args.log_level]
        if args.cache_in_ram:
            cmd += ["--cache-in-ram"]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

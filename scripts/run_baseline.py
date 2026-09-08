#!/usr/bin/env python
"""Convenience wrapper: train the non-EDL baseline (refactor plan §5.1).

Equivalent to:
    python scripts/train_cv.py --config configs/baseline_softmax_unet.yaml

Exists as its own script because "train the baseline" is a distinct,
named step in the refactor plan's Definition-of-Done checklist, and a
dedicated command is easier for a co-author to run than remembering which
YAML file corresponds to "the control condition".
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "baseline_softmax_unet.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-subset", type=int, default=None, metavar="N",
        help="Passed straight through to train_cv.py for a fast smoke test.",
    )
    parser.add_argument(
        "--log-level", choices=["minimal", "normal", "full"], default="normal",
        help="Passed straight through to train_cv.py.",
    )
    parser.add_argument(
        "--cache-in-ram", action="store_true",
        help="Passed straight through to train_cv.py.",
    )
    parser.add_argument(
        "--gpu", type=int, default=None, metavar="N",
        help="Passed straight through to train_cv.py -- run the baseline on a specific "
             "GPU (e.g. to run it alongside another config on a different GPU).",
    )
    parser.add_argument(
        "--parallel-workers-divisor", type=int, default=1, metavar="N",
        help="Passed straight through to train_cv.py.",
    )
    args = parser.parse_args()

    cmd = [sys.executable, str(Path(__file__).with_name("train_cv.py")), "--config", str(CONFIG)]
    if args.debug_subset:
        cmd += ["--debug-subset", str(args.debug_subset)]
    cmd += ["--log-level", args.log_level]
    if args.cache_in_ram:
        cmd += ["--cache-in-ram"]
    if args.gpu is not None:
        cmd += ["--gpu", str(args.gpu)]
    if args.parallel_workers_divisor > 1:
        cmd += ["--parallel-workers-divisor", str(args.parallel_workers_divisor)]

    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

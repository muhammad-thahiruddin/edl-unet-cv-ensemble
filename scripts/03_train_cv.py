"""CLI 03: Train K-fold CV models with per-(seed, fold) deterministic seeding & auto-resume."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from brain_uq.config import load_config
from brain_uq.training.cv_trainer import run_cv_training
from brain_uq.utils.cpu_limits import limit_cpu_threads


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"Invalid --override '{item}'; expected key=value")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train K-fold CV model with auto-resume.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--folds", type=str, default=None, help="Comma-separated fold indices, e.g. 0,1,2,3,4")
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds, e.g. 42,123,2026")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--override", action="append", default=None, help="Dot-key override, e.g. training.max_epochs=2")
    p.add_argument("--cpu-threads", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(args.cpu_threads)
    overrides = _parse_overrides(args.override)
    if args.data_root is not None:
        overrides["data.data_root"] = args.data_root
    cfg = load_config(args.config, overrides=overrides)
    folds = [int(x) for x in args.folds.split(",")] if args.folds else None
    seeds = [int(x) for x in args.seeds.split(",")] if args.seeds else None
    run_cv_training(cfg, folds=folds, seeds=seeds)


if __name__ == "__main__":
    main()

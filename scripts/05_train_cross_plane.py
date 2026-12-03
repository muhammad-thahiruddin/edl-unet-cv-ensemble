"""CLI 05: Train 3-fold x 3-plane cross-plane models on clean train split (R16)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from brain_uq.config import load_config
from brain_uq.training.cross_plane_trainer import run_cross_plane_training
from brain_uq.utils.cpu_limits import limit_cpu_threads


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 3-fold x 3-plane cross-plane EDL models.")
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/session2_benchmark/cross_plane_edl.yaml"),
    )
    p.add_argument("--planes", type=str, default=None, help="Comma-separated subset, e.g. ax,co,sa")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--override", action="append", default=None)
    p.add_argument("--cpu-threads", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(args.cpu_threads)
    overrides = _parse_overrides(args.override)
    if args.data_root:
        overrides["data.data_root"] = args.data_root
    cfg = load_config(args.config, overrides=overrides)
    planes = [x.strip() for x in args.planes.split(",")] if args.planes else None
    run_cross_plane_training(cfg, planes=planes)


if __name__ == "__main__":
    main()

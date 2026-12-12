"""CLI 04: Train 5-seed full-train Deep Ensemble (Option A: 100% clean train, fixed CV epochs)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from brain_uq.config import load_config
from brain_uq.training.deep_ensemble_trainer import run_deep_ensemble_training
from brain_uq.utils.cpu_limits import limit_cpu_threads


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 5-seed full-train Deep Ensemble.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--fixed-epochs", type=int, default=None)
    p.add_argument(
        "--from-oof-gate",
        type=Path,
        default=None,
        help="Read recommended fixed_epochs from artifacts/oof_gate/decision.json",
    )
    p.add_argument("--members", type=str, default=None, help="Comma-separated member indices 0..4")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--override", action="append", default=None)
    p.add_argument("--cpu-threads", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(args.cpu_threads)
    overrides = _parse_overrides(args.override)
    if args.data_root is not None:
        overrides["data.data_root"] = args.data_root
    cfg = load_config(args.config, overrides=overrides)

    fixed_epochs = args.fixed_epochs
    if fixed_epochs is None and args.from_oof_gate is not None:
        dec = json.loads(args.from_oof_gate.read_text(encoding="utf-8"))
        key = (
            "recommended_deep_ensemble_epochs_softmax"
            if cfg["model"]["architecture"] == "softmax_unet"
            else "recommended_deep_ensemble_epochs_edl"
        )
        fixed_epochs = int(dec.get(key) or dec["recommended_deep_ensemble_epochs_edl"])

    members = [int(x) for x in args.members.split(",")] if args.members else None
    run_deep_ensemble_training(cfg, fixed_epochs=fixed_epochs, members=members)


if __name__ == "__main__":
    main()

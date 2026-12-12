"""CLI 07: Export per-member OOF & test PredictionArchives (including TTA 4-way & MC Dropout T=20)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from brain_uq.config import load_config
from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.inference.predictor import predict_ensemble, predict_oof_cv
from brain_uq.inference.tta import predict_tta_4way
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.logging import setup_logger


def _collect_ckpts(run_dir: Path, cfg: dict, seed: int) -> list[Path]:
    exp_group = cfg.get("experiment_group", "benchmark")
    if exp_group == "deep_ensemble":
        n_m = len(cfg["training"].get("seeds", [42, 101, 202, 303, 404]))
        return [run_dir / f"member_{m}" / f"member_{m}_final.pth" for m in range(n_m)]
    n_f = int(cfg["training"].get("n_folds", 5))
    return [run_dir / f"seed_{seed}" / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(n_f)]


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export OOF and/or test per-member predictions.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--split", choices=("oof", "test", "both"), default="both")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tta", action="store_true", help="Also run 4-way flip TTA on test split")
    p.add_argument("--mc-dropout", action="store_true", help="Run MC Dropout T stochastic passes on test")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--override", action="append", default=None)
    p.add_argument("--pred-root", type=Path, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(args.cpu_threads)
    overrides = _parse_overrides(args.override)
    if args.data_root is not None:
        overrides["data.data_root"] = args.data_root
    cfg = load_config(args.config, overrides=overrides)
    logger = setup_logger(f"pred_{cfg['run_name']}")

    run_dir = Path(cfg["paths"]["run_dir"])
    pred_root = args.pred_root or (Path(cfg["paths"].get("artifacts_root", "artifacts")) / "predictions")
    tag = cfg["run_name"] if args.seed == 42 else f"{cfg['run_name']}_seed{args.seed}"
    out_dir = pred_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.split in ("oof", "both") and cfg.get("experiment_group") != "deep_ensemble":
        oof_path = out_dir / "oof.npz"
        if oof_path.exists() and not args.force:
            logger.info("SKIP existing OOF archive: %s", oof_path)
        else:
            predict_oof_cv(run_dir, cfg, oof_path, seed=args.seed)
            logger.info("Exported OOF archive: %s", oof_path)

    if args.split in ("test", "both"):
        splits_df = pd.read_csv(cfg["data"]["splits_csv"])
        test_df = splits_df[splits_df["clean_split"] == "test"].reset_index(drop=True)
        test_ds = BRISCSegDataset(
            test_df, data_root=cfg["data"]["data_root"], img_size=int(cfg["data"]["img_size"])
        )
        ckpts = _collect_ckpts(run_dir, cfg, args.seed)
        mc_passes = (
            int(cfg["inference"].get("mc_dropout_passes", 20))
            if (args.mc_dropout or cfg["model"]["architecture"] == "mc_dropout_unet")
            else 1
        )
        test_path = out_dir / "test.npz"
        if test_path.exists() and not args.force:
            logger.info("SKIP existing test archive: %s", test_path)
        else:
            predict_ensemble(ckpts, cfg, test_ds, test_path, split_name="test", mc_passes=mc_passes)
            logger.info("Exported test archive: %s", test_path)

        if args.tta:
            tta_path = pred_root / f"{tag}_tta4" / "test.npz"
            if tta_path.exists() and not args.force:
                logger.info("SKIP existing TTA archive: %s", tta_path)
            else:
                predict_tta_4way(ckpts, cfg, test_ds, tta_path, split_name="test")
                logger.info("Exported 4-way TTA archive: %s", tta_path)


if __name__ == "__main__":
    main()

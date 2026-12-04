"""CLI 06: Prepare, train, predict, and import 5-fold 2D nnU-Net v2 on identical splits_final.json (R9, R17)."""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import pandas as pd

from brain_uq.config import load_config
from brain_uq.models.nnunet_adapter import (
    export_brisc_to_nnunet_raw,
    import_nnunet_probabilities_to_archive,
    install_custom_splits_json,
)
from brain_uq.utils.logging import setup_logger


def _run_cmd(cmd: list[str], env: dict[str, str], logger) -> None:
    logger.info("RUN: %s", " ".join(cmd))
    subprocess.run(cmd, env=env, check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Orchestrate 5-fold 2D nnU-Net v2 on BRISC clean split.")
    p.add_argument("--config", type=Path, default=Path("configs/session2_benchmark/nnunetv2_2d.yaml"))
    p.add_argument("--step", choices=("all", "prepare", "train", "predict", "import"), default="all")
    p.add_argument("--folds", type=str, default="0,1,2,3,4")
    p.add_argument("--nnunet-root", type=Path, default=Path("artifacts/nnunet"))
    p.add_argument("--splits-final-json", type=Path, default=Path("splits/splits_final.json"))
    p.add_argument("--pred-out-dir", type=Path, default=Path("artifacts/predictions/nnunetv2_2d"))
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--trainer", type=str, default=None, help="Override nnU-Net trainer (e.g. nnUNetTrainer_1epoch)")
    p.add_argument("--num-processes", type=int, default=2, help="Worker count for preprocess/predict/DA (safe for 4-core hosts)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {"data.data_root": args.data_root} if args.data_root else None
    cfg = load_config(args.config, overrides=overrides)
    logger = setup_logger("nnunetv2_2d")

    nn = cfg["nnunet"]
    ds_id = int(nn["dataset_id"])
    ds_name = str(nn["dataset_name"])
    nn_conf = str(nn.get("configuration", "2d"))
    planner = str(nn.get("planner", "nnUNetPlannerResEncM"))
    trainer = str(args.trainer or nn.get("trainer", "nnUNetTrainer"))
    plans = str(nn.get("plans", "nnUNetResEncUNetMPlans"))

    raw_dir = (args.nnunet_root / "nnUNet_raw").resolve()
    prep_dir = (args.nnunet_root / "nnUNet_preprocessed").resolve()
    res_dir = (args.nnunet_root / "nnUNet_results").resolve()
    for d in (raw_dir, prep_dir, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["nnUNet_raw"] = str(raw_dir)
    env["nnUNet_preprocessed"] = str(prep_dir)
    env["nnUNet_results"] = str(res_dir)
    env["nnUNet_n_proc_DA"] = str(max(1, int(args.num_processes)))
    folds = [int(x) for x in args.folds.split(",")]

    if args.step in ("all", "prepare"):
        export_brisc_to_nnunet_raw(
            splits_csv=cfg["data"]["splits_csv"],
            data_root=cfg["data"]["data_root"],
            nnunet_raw_dir=raw_dir,
            dataset_id=ds_id,
            dataset_name=ds_name,
            img_size=int(cfg["data"]["img_size"]),
        )
        _run_cmd(
            [
                "nnUNetv2_plan_and_preprocess",
                "-d", str(ds_id),
                "-c", nn_conf,
                "-pl", planner,
                "-np", str(max(1, int(args.num_processes))),
                "--verify_dataset_integrity",
            ],
            env,
            logger,
        )
        install_custom_splits_json(args.splits_final_json, prep_dir, ds_name)
        logger.info("Prepared %s and verified custom cluster-disjoint splits_final.json", ds_name)

    if args.step in ("all", "train"):
        for f in folds:
            done = res_dir / f"fold_{f}.done"
            if done.exists():
                logger.info("SKIP nnU-Net fold %d (done)", f)
                continue
            _run_cmd(
                ["nnUNetv2_train", str(ds_id), nn_conf, str(f), "-tr", trainer, "-p", plans, "--npz"],
                env,
                logger,
            )
            done.write_text("ok\n", encoding="utf-8")

    test_prob_dirs = [args.nnunet_root / "test_probs" / f"fold_{f}" for f in range(5)]
    if args.step in ("all", "predict"):
        images_ts = raw_dir / ds_name / "imagesTs"
        for f in folds:
            out_f = test_prob_dirs[f]
            out_f.mkdir(parents=True, exist_ok=True)
            _run_cmd(
                [
                    "nnUNetv2_predict",
                    "-i", str(images_ts),
                    "-o", str(out_f),
                    "-d", str(ds_id),
                    "-c", nn_conf,
                    "-f", str(f),
                    "-tr", trainer,
                    "-p", plans,
                    "-npp", str(max(1, int(args.num_processes))),
                    "-nps", str(max(1, int(args.num_processes))),
                    "--save_probabilities",
                ],
                env,
                logger,
            )

    if args.step in ("all", "import"):
        splits_df = pd.read_csv(cfg["data"]["splits_csv"])
        val_dirs = [
            res_dir / ds_name / f"{trainer}__{plans}__{nn_conf}" / f"fold_{f}" / "validation"
            for f in range(5)
        ]
        args.pred_out_dir.mkdir(parents=True, exist_ok=True)
        if all(d.is_dir() for d in val_dirs):
            import_nnunet_probabilities_to_archive(
                val_dirs, splits_df, cfg["data"]["data_root"], "oof", args.pred_out_dir / "oof.npz"
            )
        if all(d.is_dir() for d in test_prob_dirs):
            import_nnunet_probabilities_to_archive(
                test_prob_dirs, splits_df, cfg["data"]["data_root"], "test", args.pred_out_dir / "test.npz"
            )
        logger.info("Imported nnU-Net v2 probabilities into %s", args.pred_out_dir)


if __name__ == "__main__":
    main()

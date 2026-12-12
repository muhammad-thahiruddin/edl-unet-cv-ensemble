"""3-fold x 3-plane cross-plane trainer on cluster-disjoint clean train split (R7, R16)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from brain_uq.config import write_manifest
from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.data.transforms import get_eval_transforms, get_train_transforms
from brain_uq.losses.tbrats import build_loss
from brain_uq.models.factory import build_model
from brain_uq.training.cv_trainer import _build_loader
from brain_uq.training.engine import train_one_epoch, validate_one_epoch
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger
from brain_uq.utils.seeding import derive_seed, seed_everything


def run_cross_plane_training(
    cfg: dict[str, Any],
    planes: list[str] | None = None,
    device: torch.device | None = None,
) -> Path:
    """Train 3-fold cluster-disjoint models separately for each anatomical plane (ax, co, sa)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg["paths"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("cross_plane", log_file=run_dir / "logs" / "train_cross_plane.log")

    splits_df = pd.read_csv(cfg["data"]["splits_csv"])
    train_pool = splits_df[splits_df["clean_split"] == "train"].reset_index(drop=True)
    tr_cfg = cfg["training"]
    n_folds = int(tr_cfg.get("n_folds", 3))
    seed = int(tr_cfg.get("seeds", [42])[0])
    target_planes = planes if planes is not None else list(cfg.get("planes", ["ax", "co", "sa"]))

    cp_split_records: list[pd.DataFrame] = []
    summaries: list[dict[str, Any]] = []

    for plane in target_planes:
        p_df = train_pool[train_pool["plane"] == plane].reset_index(drop=True)
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_col = [-1] * len(p_df)
        for f_idx, (_, val_idx) in enumerate(sgkf.split(p_df, p_df["tumor_type"], groups=p_df["cluster_id"])):
            for idx in val_idx:
                fold_col[idx] = f_idx
        p_df = p_df.copy()
        p_df["cp_fold"] = fold_col
        cp_split_records.append(p_df[["sample_uid", "tumor_type", "plane", "cluster_id", "cp_fold"]])

        for fold_idx in range(n_folds):
            f_dir = run_dir / plane / f"fold_{fold_idx}"
            f_dir.mkdir(parents=True, exist_ok=True)
            done_flag = f_dir / f"fold_{fold_idx}.done"
            ckpt_path = f_dir / f"fold_{fold_idx}_best.pth"
            sum_path = f_dir / f"fold_{fold_idx}_summary.json"

            if done_flag.exists() and ckpt_path.exists() and sum_path.exists():
                logger.info("SKIP plane=%s fold=%d (already completed)", plane, fold_idx)
                summaries.append(json.loads(sum_path.read_text(encoding="utf-8")))
                continue

            f_seed = derive_seed(seed, fold_idx, salt=f"cross_plane_{plane}")
            seed_everything(f_seed)
            logger.info(
                "START cross_plane plane=%s fold=%d (derived_seed=%d, device=%s)",
                plane, fold_idx, f_seed, dev,
            )

            tr_sub = p_df[p_df["cp_fold"] != fold_idx].reset_index(drop=True)
            va_sub = p_df[p_df["cp_fold"] == fold_idx].reset_index(drop=True)

            tr_ds = BRISCSegDataset(
                tr_sub,
                data_root=cfg["data"]["data_root"],
                transforms=get_train_transforms(cfg["augmentation"]),
                cache_in_ram=bool(cfg["data"].get("cache_in_ram", False)),
                img_size=int(cfg["data"]["img_size"]),
            )
            va_ds = BRISCSegDataset(
                va_sub,
                data_root=cfg["data"]["data_root"],
                transforms=get_eval_transforms(),
                cache_in_ram=bool(cfg["data"].get("cache_in_ram", False)),
                img_size=int(cfg["data"]["img_size"]),
            )
            nw = int(cfg["data"].get("num_workers", 0))
            bs = int(tr_cfg["batch_size"])
            tr_loader = _build_loader(tr_ds, bs, True, nw, bool(cfg["data"].get("pin_memory", True)), f_seed)
            va_loader = _build_loader(va_ds, bs, False, nw, bool(cfg["data"].get("pin_memory", True)), f_seed)

            model = build_model(cfg["model"]).to(dev)
            criterion = build_loss(cfg)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=float(tr_cfg["lr"]),
                weight_decay=float(tr_cfg["weight_decay"]),
            )
            max_epochs = int(tr_cfg["max_epochs"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_epochs, 1))
            use_amp = bool(tr_cfg.get("amp", True) and dev.type == "cuda")
            scaler = torch.amp.GradScaler("cuda") if use_amp else None

            patience = int(tr_cfg.get("early_stop_patience", 10))
            min_delta = float(tr_cfg.get("early_stop_min_delta", 1e-4))
            monitor_key = str(tr_cfg.get("early_stop_metric", "val_per_image_dice"))
            best_metric = -float("inf")
            best_epoch = 0
            no_improve = 0
            history_rows: list[dict[str, Any]] = []
            max_batches = tr_cfg.get("debug_max_batches")
            t0 = time.perf_counter()

            for epoch in range(max_epochs):
                tr_m = train_one_epoch(
                    model, tr_loader, criterion, optimizer, scaler, dev, epoch, amp=use_amp, max_batches=max_batches
                )
                va_m = validate_one_epoch(
                    model, va_loader, criterion, dev, epoch, amp=use_amp, max_batches=max_batches
                )
                scheduler.step()
                history_rows.append({"epoch": epoch, **tr_m, **va_m})
                cur = float(va_m[monitor_key])
                if cur > best_metric + min_delta:
                    best_metric = cur
                    best_epoch = epoch
                    no_improve = 0
                    tmp = ckpt_path.with_name(f"{ckpt_path.stem}.{os.getpid()}.tmp.pth")
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "plane": plane,
                            "fold_idx": fold_idx,
                            "epoch": epoch,
                            "best_metric": best_metric,
                            "model_cfg": cfg["model"],
                        },
                        tmp,
                    )
                    tmp.replace(ckpt_path)
                else:
                    no_improve += 1
                logger.info(
                    "plane=%s fold=%d ep=%02d/%02d | tr_loss=%.4f | val_pi_dice=%.4f | best=%.4f@%02d",
                    plane, fold_idx, epoch, max_epochs - 1, tr_m["train_loss"], cur, best_metric, best_epoch,
                )
                if no_improve >= patience:
                    break

            wall_sec = round(time.perf_counter() - t0, 2)
            atomic_write_csv(pd.DataFrame(history_rows), f_dir / f"fold_{fold_idx}_history.csv")
            summary = {
                "plane": plane,
                "fold_idx": int(fold_idx),
                "derived_seed": int(f_seed),
                "n_train": int(len(tr_sub)),
                "n_val": int(len(va_sub)),
                "actual_epochs": int(len(history_rows)),
                "best_epoch": int(best_epoch),
                "best_val_per_image_dice": float(best_metric),
                "train_wall_sec": wall_sec,
            }
            atomic_write_json(summary, sum_path)
            done_flag.write_text(f"ok plane={plane} fold={fold_idx}\n", encoding="utf-8")
            summaries.append(summary)

    if cp_split_records:
        atomic_write_csv(pd.concat(cp_split_records, ignore_index=True), run_dir / "cross_plane_splits.csv")
    write_manifest(cfg, run_dir, extra={"cross_plane_summaries": summaries})
    return run_dir

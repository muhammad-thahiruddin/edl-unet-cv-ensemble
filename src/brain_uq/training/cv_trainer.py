"""5-fold CV trainer with per-(seed, fold) deterministic seeding and auto-resume (R6, R10, R19)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

from brain_uq.config import write_manifest
from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.data.transforms import get_eval_transforms, get_train_transforms
from brain_uq.losses.tbrats import build_loss
from brain_uq.models.factory import build_model, describe_architecture
from brain_uq.training.engine import train_one_epoch, validate_one_epoch
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger
from brain_uq.utils.seeding import derive_seed, make_worker_init_fn, seed_everything


def _build_loader(
    dataset: BRISCSegDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=False,
        worker_init_fn=make_worker_init_fn(seed) if num_workers > 0 else None,
        generator=g if shuffle else None,
    )


def run_cv_training(
    cfg: dict[str, Any],
    folds: list[int] | None = None,
    seeds: list[int] | None = None,
    device: torch.device | None = None,
) -> Path:
    """Train K-fold CV across requested seeds and folds with automatic `.done` resume."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg["paths"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"cv_{cfg['run_name']}", log_file=run_dir / "logs" / "train_cv.log")

    splits_df = pd.read_csv(cfg["data"]["splits_csv"])
    train_pool = splits_df[splits_df["clean_split"] == "train"].reset_index(drop=True)

    tr_cfg = cfg["training"]
    n_folds = int(tr_cfg["n_folds"])
    target_folds = folds if folds is not None else list(range(n_folds))
    target_seeds = seeds if seeds is not None else [int(s) for s in tr_cfg.get("seeds", [42])]

    all_summaries: list[dict[str, Any]] = []
    arch_info: dict[str, Any] | None = None

    for run_seed in target_seeds:
        for fold_idx in target_folds:
            fold_dir = run_dir / f"seed_{run_seed}" / f"fold_{fold_idx}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            done_flag = fold_dir / f"fold_{fold_idx}.done"
            ckpt_path = fold_dir / f"fold_{fold_idx}_best.pth"
            summary_path = fold_dir / f"fold_{fold_idx}_summary.json"

            if done_flag.exists() and ckpt_path.exists() and summary_path.exists():
                logger.info(
                    "SKIP seed=%d fold=%d (already completed: %s)", run_seed, fold_idx, done_flag
                )
                import json

                all_summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
                continue

            fold_seed = derive_seed(run_seed, fold_idx, salt="cv_fold")
            seed_everything(fold_seed)
            logger.info(
                "START run=%s seed=%d fold=%d (derived_seed=%d, device=%s)",
                cfg["run_name"],
                run_seed,
                fold_idx,
                fold_seed,
                dev,
            )

            tr_df = train_pool[train_pool["fold"] != fold_idx].reset_index(drop=True)
            va_df = train_pool[train_pool["fold"] == fold_idx].reset_index(drop=True)

            tr_ds = BRISCSegDataset(
                tr_df,
                data_root=cfg["data"]["data_root"],
                transforms=get_train_transforms(cfg["augmentation"]),
                cache_in_ram=bool(cfg["data"].get("cache_in_ram", False)),
                img_size=int(cfg["data"]["img_size"]),
            )
            va_ds = BRISCSegDataset(
                va_df,
                data_root=cfg["data"]["data_root"],
                transforms=get_eval_transforms(),
                cache_in_ram=bool(cfg["data"].get("cache_in_ram", False)),
                img_size=int(cfg["data"]["img_size"]),
            )

            nw = int(cfg["data"].get("num_workers", 0))
            bs = int(tr_cfg["batch_size"])
            tr_loader = _build_loader(tr_ds, bs, True, nw, bool(cfg["data"].get("pin_memory", True)), fold_seed)
            va_loader = _build_loader(va_ds, bs, False, nw, bool(cfg["data"].get("pin_memory", True)), fold_seed)

            model = build_model(cfg["model"]).to(dev)
            if arch_info is None:
                arch_info = describe_architecture(model)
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
            best_val_snapshot: dict[str, float] = {}
            no_improve = 0
            history_rows: list[dict[str, Any]] = []
            t0 = time.perf_counter()

            debug_max_batches = tr_cfg.get("debug_max_batches", None)
            for epoch in range(max_epochs):
                ep_t0 = time.perf_counter()
                tr_m = train_one_epoch(
                    model,
                    tr_loader,
                    criterion,
                    optimizer,
                    scaler,
                    dev,
                    epoch=epoch,
                    amp=use_amp,
                    log_grad_norm=bool(tr_cfg.get("log_grad_norm", True)),
                    max_batches=debug_max_batches,
                )
                va_m = validate_one_epoch(
                    model,
                    va_loader,
                    criterion,
                    dev,
                    epoch=epoch,
                    amp=use_amp,
                    max_batches=debug_max_batches,
                )
                scheduler.step()

                row = {
                    "epoch": epoch,
                    "epoch_sec": round(time.perf_counter() - ep_t0, 2),
                    **tr_m,
                    **va_m,
                }
                history_rows.append(row)

                cur_val = float(va_m[monitor_key])
                if cur_val > best_metric + min_delta:
                    best_metric = cur_val
                    best_epoch = epoch
                    best_val_snapshot = {k: float(v) for k, v in va_m.items()}
                    no_improve = 0
                    tmp_ckpt = ckpt_path.with_suffix(".pth.tmp")
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "epoch": epoch,
                            "run_seed": run_seed,
                            "fold_idx": fold_idx,
                            "fold_seed": fold_seed,
                            "best_metric": best_metric,
                            "monitor_key": monitor_key,
                            "model_cfg": cfg["model"],
                        },
                        tmp_ckpt,
                    )
                    tmp_ckpt.replace(ckpt_path)
                else:
                    no_improve += 1

                logger.info(
                    "seed=%d fold=%d ep=%02d/%02d | tr_loss=%.4f | val_pi_dice=%.4f val_pool_dice=%.4f | best=%.4f@%02d",
                    run_seed,
                    fold_idx,
                    epoch,
                    max_epochs - 1,
                    tr_m["train_loss"],
                    va_m["val_per_image_dice"],
                    va_m["val_pooled_dice"],
                    best_metric,
                    best_epoch,
                )

                if no_improve >= patience:
                    logger.info("Early stopping triggered at epoch %d (patience=%d)", epoch, patience)
                    break

            wall_sec = round(time.perf_counter() - t0, 2)
            atomic_write_csv(pd.DataFrame(history_rows), fold_dir / f"fold_{fold_idx}_history.csv")
            summary = {
                "run_name": cfg["run_name"],
                "run_seed": int(run_seed),
                "fold_idx": int(fold_idx),
                "fold_1idx": int(fold_idx + 1),
                "derived_seed": int(fold_seed),
                "n_train": int(len(tr_df)),
                "n_val": int(len(va_df)),
                "actual_epochs": int(len(history_rows)),
                "best_epoch": int(best_epoch),
                "best_val_per_image_dice": best_val_snapshot.get("val_per_image_dice", best_metric),
                "best_val_per_image_iou": best_val_snapshot.get("val_per_image_iou", 0.0),
                "best_val_pooled_dice": best_val_snapshot.get("val_pooled_dice", 0.0),
                "best_val_pooled_iou": best_val_snapshot.get("val_pooled_iou", 0.0),
                "train_wall_sec": wall_sec,
            }
            atomic_write_json(summary, summary_path)
            done_flag.write_text(f"ok seed={run_seed} fold={fold_idx}\n", encoding="utf-8")
            all_summaries.append(summary)

    write_manifest(
        cfg,
        run_dir,
        extra={"architecture_info": arch_info, "fold_summaries": all_summaries},
    )
    return run_dir

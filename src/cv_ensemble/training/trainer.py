"""Fold-level and full-CV training orchestration.

Ported from the notebook (cells 20 & 24: `train_fold`, `run_cv_training`)
with two changes:

1. **Bug fix (refactor plan §2 item #9 / §4.3).** The original history
   dict was built as
       {**{f"val_{k}": v for k,v in val_losses.items()},
        **{f"val_{k}": v for k,v in val_metrics.items()}}
   Both `val_losses` and `val_metrics` have a "dice" key (one is the Dice
   *loss*, the other the Dice *metric*) -- the second spread silently
   overwrote the first under the shared "val_dice" column name. It happened
   to overwrite with the value that was actually used for
   plotting/reporting, so historical numbers already reported are NOT
   affected, but the design was fragile (any future metric/loss name
   collision would silently corrupt a column). Columns are now explicitly
   prefixed `train_loss_*` / `val_loss_*` / `val_metric_*`.

2. **Model/loss selection (refactor plan §5.1).** `cfg["architecture"]`
   picks EDLUNet+EDLLoss or BaselineUNet+DiceBCELoss, so the same
   `train_fold`/`run_cv_training` drives the ablation grid and the
   baseline run, not just the full EDL model.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import pandas as pd
import torch
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from ..data.dataset import BRISCDataset
from ..data.transforms import get_train_transforms, get_val_transforms
from ..losses.edl_loss import EDLLoss
from ..losses.dice_bce_loss import DiceBCELoss
from ..models.edl_unet import EDLUNet
from ..models.baseline_unet import BaselineUNet
from .engine import EarlyStopping, train_one_epoch, validate_one_epoch


def build_model_and_criterion(cfg: dict, device: torch.device):
    """Instantiate the (model, criterion) pair for cfg["architecture"].

    "edl_unet" (default)  -> EDLUNet + EDLLoss
    "baseline_unet"        -> BaselineUNet + DiceBCELoss   (refactor plan §5.1)
    """
    architecture = cfg.get("architecture", "edl_unet")
    if architecture == "edl_unet":
        model = EDLUNet(cfg).to(device)
        criterion = EDLLoss(cfg)
    elif architecture == "baseline_unet":
        model = BaselineUNet(cfg).to(device)
        criterion = DiceBCELoss(cfg)
    else:
        raise ValueError(f"Unknown cfg['architecture']: {architecture!r}")
    return model, criterion


def train_fold(
    fold_idx: int,
    train_df: pd.DataFrame,
    cfg: dict,
    device: torch.device,
    logger=None,
) -> Tuple[str, Dict[str, float]]:
    """
    Train a single fold. Returns (checkpoint_path, best_val_metrics).
    """
    log = logger.info if logger is not None else print

    log(f"\n{'='*60}")
    log(f"  FOLD {fold_idx}")
    log(f"{'='*60}")

    df_train = train_df[train_df["fold"] != fold_idx].reset_index(drop=True)
    df_val = train_df[train_df["fold"] == fold_idx].reset_index(drop=True)
    log(f"  Train: {len(df_train)} | Val: {len(df_val)}")

    train_ds = BRISCDataset(df_train, get_train_transforms(cfg["img_size"]))
    val_ds = BRISCDataset(df_val, get_val_transforms(cfg["img_size"]))
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
    )

    model, criterion = build_model_and_criterion(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg["epochs"], eta_min=1e-6
    )
    scaler = GradScaler(enabled=(device.type == "cuda"))
    early_stop = EarlyStopping(
        patience=cfg["early_stop_patience"],
        min_delta=cfg.get("early_stop_min_delta", 1e-4),
    )

    os.makedirs(cfg["save_dir"], exist_ok=True)
    ckpt_path = os.path.join(cfg["save_dir"], f"fold_{fold_idx}_best.pth")
    best_metrics: Dict[str, float] = {}
    history = []

    for epoch in range(cfg["epochs"]):
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch, device
        )
        val_losses, val_metrics = validate_one_epoch(
            model, val_loader, criterion, epoch, device
        )
        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        # Explicit prefixes -- see module docstring, fixes refactor plan #9.
        history.append({
            "epoch": epoch, "lr": lr_now,
            **{f"train_loss_{k}": v for k, v in train_losses.items()},
            **{f"val_loss_{k}": v for k, v in val_losses.items()},
            **{f"val_metric_{k}": v for k, v in val_metrics.items()},
        })

        improved = early_stop.step(val_metrics["dice"])
        status = "*" if improved else " "
        log(
            f"  Ep {epoch:02d} {status} | "
            f"TrLoss {train_losses['total']:.4f} | "
            f"VlLoss {val_losses['total']:.4f} | "
            f"Dice {val_metrics['dice']:.4f} | "
            f"IoU {val_metrics['iou']:.4f} | "
            f"LR {lr_now:.2e} | "
            f"KL_an {train_losses.get('kl_anneal', 0):.2f}"
        )

        if improved:
            torch.save({
                "model_state_dict": model.state_dict(),
                "fold": fold_idx,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "cfg": cfg,
            }, ckpt_path)
            best_metrics = val_metrics.copy()

        if early_stop.should_stop:
            log(f"  Early stopping at epoch {epoch}")
            break

    log(f"  Best val metrics: {best_metrics}")

    del model, criterion, optimizer, scheduler, scaler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(
        os.path.join(cfg["save_dir"], f"fold_{fold_idx}_history.csv"), index=False
    )

    return ckpt_path, best_metrics


def run_cv_training(
    cfg: dict, train_df: pd.DataFrame, device: torch.device, logger=None,
) -> pd.DataFrame:
    """Train all folds and return summary DataFrame."""
    log = logger.info if logger is not None else print

    results = []
    for fold_idx in range(cfg["n_folds"]):
        ckpt_path, best_metrics = train_fold(fold_idx, train_df, cfg, device, logger)
        results.append({"fold": fold_idx, "ckpt": ckpt_path, **best_metrics})

    results_df = pd.DataFrame(results)
    log("\n" + "=" * 60)
    log("  CV TRAINING SUMMARY")
    log("=" * 60)
    log(results_df.to_string(index=False))
    log(f"\n  Mean Dice: {results_df['dice'].mean():.4f} +/- {results_df['dice'].std():.4f}")
    log(f"  Mean IoU:  {results_df['iou'].mean():.4f} +/- {results_df['iou'].std():.4f}")
    return results_df

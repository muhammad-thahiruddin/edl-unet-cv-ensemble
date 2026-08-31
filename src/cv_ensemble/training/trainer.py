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

3. **3-tier console verbosity (minimal/normal/full).** Log lines are now
   split by importance via `log_at(logger, level, msg)`: fold/CV headline
   numbers are "essential" (always shown), improved-epoch lines are
   "info" (normal+full), and non-improving epoch lines are "debug"
   (full only). The actual tier is read from `logger.verbosity` (set by
   `utils.logging.get_logger`) and also used to disable tqdm progress
   bars in "minimal" mode (tqdm bypasses the logging module entirely, so
   it can't be filtered by log level).

4. **Optional in-RAM image cache.** `train_fold`/`run_cv_training` accept
   `image_cache=None` (a dict from `data.dataset.build_image_cache`).
   When provided, it's passed straight through to `BRISCDataset` for both
   the train and val split -- the caller is expected to build ONE cache
   from the full `train_df` before the 5-fold loop starts (see
   `scripts/train_cv.py`), so all 5 folds' `BRISCDataset` instances share
   it instead of each re-decoding the same images from disk.

5. **Centralized DataLoader construction.** Both loaders now go through
   `utils.dataloader.make_dataloader` instead of a hand-written
   `DataLoader(...)` call, so `cfg["num_workers"]` (and the seeding/
   persistence that come with `num_workers > 0`) is controlled from one
   place -- see `utils/dataloader.py` for what changes at `num_workers>0`.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from torch.amp import GradScaler

from ..data.dataset import BRISCDataset
from ..data.transforms import get_train_transforms, get_val_transforms
from ..losses.edl_loss import EDLLoss
from ..losses.dice_bce_loss import DiceBCELoss
from ..models.edl_unet import EDLUNet
from ..models.baseline_unet import BaselineUNet
from ..utils.dataloader import make_dataloader
from ..utils.logging import log_at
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
    image_cache: Optional[dict] = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Train a single fold. Returns (checkpoint_path, best_val_metrics).
    """
    verbosity = getattr(logger, "verbosity", "full") if logger is not None else "full"
    disable_pbar = verbosity == "minimal"

    log_at(logger, "essential", f"\n{'='*60}")
    log_at(logger, "essential", f"  FOLD {fold_idx}")
    log_at(logger, "essential", f"{'='*60}")

    df_train = train_df[train_df["fold"] != fold_idx].reset_index(drop=True)
    df_val = train_df[train_df["fold"] == fold_idx].reset_index(drop=True)
    log_at(logger, "essential", f"  Train: {len(df_train)} | Val: {len(df_val)}")

    train_ds = BRISCDataset(df_train, get_train_transforms(cfg["img_size"]), cache=image_cache)
    val_ds = BRISCDataset(df_val, get_val_transforms(cfg["img_size"]), cache=image_cache)
    train_loader = make_dataloader(train_ds, cfg, shuffle=True, drop_last=True)
    val_loader = make_dataloader(val_ds, cfg, shuffle=False)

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
            model, train_loader, criterion, optimizer, scaler, epoch, device,
            disable_pbar=disable_pbar,
        )
        val_losses, val_metrics = validate_one_epoch(
            model, val_loader, criterion, epoch, device, disable_pbar=disable_pbar,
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
        epoch_line = (
            f"  Ep {epoch:02d} {status} | "
            f"TrLoss {train_losses['total']:.4f} | "
            f"VlLoss {val_losses['total']:.4f} | "
            f"Dice {val_metrics['dice']:.4f} | "
            f"IoU {val_metrics['iou']:.4f} | "
            f"LR {lr_now:.2e} | "
            f"KL_an {train_losses.get('kl_anneal', 0):.2f}"
        )
        # Improved epochs are useful progress signal at the default
        # ("normal") tier; non-improving epochs are noise there and only
        # show at "full" verbosity.
        log_at(logger, "info" if improved else "debug", epoch_line)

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
            log_at(logger, "essential", f"  Early stopping at epoch {epoch}")
            break

    log_at(logger, "essential", f"  Best val metrics: {best_metrics}")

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
    image_cache: Optional[dict] = None,
) -> pd.DataFrame:
    """Train all folds and return summary DataFrame."""
    results = []
    for fold_idx in range(cfg["n_folds"]):
        ckpt_path, best_metrics = train_fold(
            fold_idx, train_df, cfg, device, logger, image_cache=image_cache,
        )
        results.append({"fold": fold_idx, "ckpt": ckpt_path, **best_metrics})

    results_df = pd.DataFrame(results)
    log_at(logger, "essential", "\n" + "=" * 60)
    log_at(logger, "essential", "  CV TRAINING SUMMARY")
    log_at(logger, "essential", "=" * 60)
    log_at(logger, "essential", results_df.to_string(index=False))
    log_at(logger, "essential",
           f"\n  Mean Dice: {results_df['dice'].mean():.4f} +/- {results_df['dice'].std():.4f}")
    log_at(logger, "essential",
           f"  Mean IoU:  {results_df['iou'].mean():.4f} +/- {results_df['iou'].std():.4f}")
    return results_df

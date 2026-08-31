"""Per-epoch train/validate loops + early stopping.

Ported from the notebook (cell 20). `EarlyStopping` unchanged. `output`
(previously named `alpha`) is now a generic name so the exact same loop
drives both EDLUNet+EDLLoss and BaselineUNet+DiceBCELoss (refactor plan
§5.1) without branching -- both models' `forward()` return a tensor that
their matching loss's `forward(output, targets, epoch)` knows how to
consume, and both losses return `(total_loss, components_dict)` with at
least a "total" key.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..metrics.segmentation import pooled_metrics


class EarlyStopping:
    """Early stopping based on validation metric (higher is better)."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = -float("inf")
        self.should_stop = False

    def step(self, score: float) -> bool:
        """Returns True if improved (should save), False otherwise."""
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return True  # improved
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False  # not improved


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    epoch: int,
    device: torch.device,
    disable_pbar: bool = False,
) -> Dict[str, float]:
    """Train for one epoch, return average loss components.

    `disable_pbar`: True in "minimal" verbosity (see utils.logging) --
    tqdm writes directly to the terminal, bypassing the logging module
    entirely, so it needs to be silenced explicitly rather than through a
    logger level.
    """
    model.train()
    running_losses: Dict[str, float] = {}
    n_batches = 0

    pbar = tqdm(loader, desc=f"  Train Ep {epoch}", leave=False, disable=disable_pbar)
    for images, masks, _, _ in pbar:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            output = model(images)
            loss, components = criterion(output, masks, epoch=epoch)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        for k, v in components.items():
            running_losses[k] = running_losses.get(k, 0.0) + v
        n_batches += 1

        pbar.set_postfix(loss=f"{components['total']:.4f}")

    return {k: v / n_batches for k, v in running_losses.items()}


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    epoch: int,
    device: torch.device,
    disable_pbar: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Validate for one epoch, return (loss_components, segmentation_metrics)
    as two SEPARATE dicts. Kept separate deliberately -- see
    training.trainer.train_fold for why merging them with a shared "dice"
    key used to silently clobber the loss value (refactor plan §2 item #9).
    """
    model.eval()
    running_losses: Dict[str, float] = {}
    n_batches = 0

    all_preds = []
    all_targets = []

    for images, masks, _, _ in tqdm(loader, desc=f"  Val   Ep {epoch}", leave=False, disable=disable_pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            output = model(images)
            loss, components = criterion(output, masks, epoch=epoch)

        for k, v in components.items():
            running_losses[k] = running_losses.get(k, 0.0) + v
        n_batches += 1

        # Predictions: argmax of `output` directly -- NOT alpha/S. This is
        # deliberately NOT dividing by the cross-class sum: for EDLUNet,
        # output=alpha is always > 0, so argmax(alpha) == argmax(alpha/S).
        # For BaselineUNet, output=logits can be negative, so dividing by
        # sum(logits) is NOT a safe monotonic transform (a negative sum
        # would silently flip the argmax order). argmax(logits) ==
        # argmax(softmax(logits)) always holds, so plain argmax(output) is
        # correct and safe for both model types.
        pred = output.argmax(dim=1).cpu().numpy()
        all_preds.append(pred)
        all_targets.append(masks.cpu().numpy())

    avg_losses = {k: v / n_batches for k, v in running_losses.items()}
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    metrics = pooled_metrics(all_preds, all_targets)

    return avg_losses, metrics

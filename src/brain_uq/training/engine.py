"""Single-epoch training and validation engine with AMP, gradient-norm logging (R8),
and synchronized per-image + pooled validation metrics (R10).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _grad_l2_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach()
            if not torch.isfinite(g).all():
                return float("nan")
            total_sq += float(g.float().norm(2).item() ** 2)
    return math.sqrt(total_sq)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    epoch: int,
    amp: bool = True,
    log_grad_norm: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train one 0-indexed epoch and return mean losses + gradient-norm diagnostics."""
    model.train()
    use_amp = bool(amp and device.type == "cuda")

    comp_sums: dict[str, float] = {}
    n_batches = 0
    grad_norms: list[float] = []
    grad_nan_steps = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            loss, comps = criterion(outputs, masks, epoch=epoch)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if log_grad_norm:
                scaler.unscale_(optimizer)
                gn = _grad_l2_norm(model)
                if math.isnan(gn):
                    grad_nan_steps += 1
                else:
                    grad_norms.append(gn)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if log_grad_norm:
                gn = _grad_l2_norm(model)
                if math.isnan(gn):
                    grad_nan_steps += 1
                else:
                    grad_norms.append(gn)
            optimizer.step()

        for k, v in comps.items():
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v)
        n_batches += 1
        if max_batches is not None and n_batches >= int(max_batches):
            break

    denom = max(n_batches, 1)
    metrics = {f"train_{k}": v / denom for k, v in comp_sums.items()}
    metrics["train_loss"] = metrics.get("train_total", 0.0)
    metrics["grad_norm_mean"] = float(np.mean(grad_norms)) if grad_norms else 0.0
    metrics["grad_norm_max"] = float(np.max(grad_norms)) if grad_norms else 0.0
    metrics["grad_nan_steps"] = float(grad_nan_steps)
    metrics["lr"] = float(optimizer.param_groups[0]["lr"])
    return metrics


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    amp: bool = True,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Validate one epoch reporting BOTH per-image (primary, R10) and pooled Dice/IoU."""
    model.eval()
    use_amp = bool(amp and device.type == "cuda")

    comp_sums: dict[str, float] = {}
    n_batches = 0
    per_img_dices: list[float] = []
    per_img_ious: list[float] = []
    vac_vals: list[float] = []
    tp_total = 0.0
    fp_total = 0.0
    fn_total = 0.0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            outputs = model(images)
            _, comps = criterion(outputs, masks, epoch=epoch)

        for k, v in comps.items():
            comp_sums[k] = comp_sums.get(k, 0.0) + float(v)
        n_batches += 1

        preds = (outputs["probs"][:, 1] >= 0.5)
        gt = masks > 0

        tp = (preds & gt).sum(dim=(1, 2)).float()
        fp = (preds & (~gt)).sum(dim=(1, 2)).float()
        fn = ((~preds) & gt).sum(dim=(1, 2)).float()

        tp_total += float(tp.sum().item())
        fp_total += float(fp.sum().item())
        fn_total += float(fn.sum().item())

        denom_d = 2.0 * tp + fp + fn
        dice_i = torch.where(denom_d > 0, 2.0 * tp / denom_d, torch.ones_like(denom_d))
        denom_j = tp + fp + fn
        iou_i = torch.where(denom_j > 0, tp / denom_j, torch.ones_like(denom_j))
        per_img_dices.extend(dice_i.cpu().tolist())
        per_img_ious.extend(iou_i.cpu().tolist())

        if "vacuity" in outputs:
            vac_vals.extend(outputs["vacuity"].mean(dim=(1, 2, 3)).cpu().tolist())
        if max_batches is not None and n_batches >= int(max_batches):
            break

    denom = max(n_batches, 1)
    metrics: dict[str, Any] = {f"val_{k}": v / denom for k, v in comp_sums.items()}
    metrics["val_loss"] = metrics.get("val_total", 0.0)
    metrics["val_per_image_dice"] = float(np.mean(per_img_dices)) if per_img_dices else 0.0
    metrics["val_per_image_iou"] = float(np.mean(per_img_ious)) if per_img_ious else 0.0
    metrics["val_pooled_dice"] = (
        float(2.0 * tp_total / (2.0 * tp_total + fp_total + fn_total))
        if (2.0 * tp_total + fp_total + fn_total) > 0
        else 1.0
    )
    metrics["val_pooled_iou"] = (
        float(tp_total / (tp_total + fp_total + fn_total))
        if (tp_total + fp_total + fn_total) > 0
        else 1.0
    )
    if vac_vals:
        metrics["val_mean_vacuity"] = float(np.mean(vac_vals))
    return metrics

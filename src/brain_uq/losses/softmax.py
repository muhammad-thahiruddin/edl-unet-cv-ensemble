"""Baseline non-evidential loss: macro 2-class soft Dice + Cross-Entropy (R2, R9)."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_uq.losses.edl import batch_macro_soft_dice_loss


class DiceCrossEntropyLoss(nn.Module):
    """Standard 2-class Softmax + Dice + Cross-Entropy loss (not sigmoid/BCE)."""

    def __init__(self, loss_cfg: dict[str, Any], num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dice_weight = float(loss_cfg.get("dice_weight", 1.0))
        self.dice_smooth = float(loss_cfg.get("dice_smooth", 1.0))
        self.ce_weight = float(loss_cfg.get("ce_weight", 1.0))

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        _ = epoch
        logits = outputs["logits"]
        probs = outputs["probs"]
        targets_oh = F.one_hot(targets.long(), self.num_classes).permute(0, 3, 1, 2).float()

        l_dice = batch_macro_soft_dice_loss(probs, targets_oh, smooth=self.dice_smooth)
        l_ce = F.cross_entropy(logits, targets.long())
        total = self.dice_weight * l_dice + self.ce_weight * l_ce
        return total, {
            "dice": float(l_dice.detach().item()),
            "ce": float(l_ce.detach().item()),
            "total": float(total.detach().item()),
        }

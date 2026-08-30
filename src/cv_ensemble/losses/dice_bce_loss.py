"""Standard Dice+BCE loss for the non-EDL baseline model -- NEW (§5.1).

Kept API-compatible with EDLLoss (`forward(output, targets, epoch=...) ->
(total_loss, components_dict)`, `components` always has a "total" key,
same dict-of-floats shape) so `training.engine.train_one_epoch` /
`validate_one_epoch` can drive either loss without branching.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.num_classes = cfg["num_classes"]
        self.dice_weight = cfg["dice_weight"]
        self.bce_weight = cfg["bce_weight"]

    def _one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        return F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()

    def dice_loss(self, prob: torch.Tensor, targets_onehot: torch.Tensor,
                  smooth: float = 1.0) -> torch.Tensor:
        dims = (0, 2, 3)
        intersection = (prob * targets_onehot).sum(dim=dims)
        cardinality = (prob + targets_onehot).sum(dim=dims)
        dice_per_class = (2.0 * intersection + smooth) / (cardinality + smooth)
        return 1.0 - dice_per_class.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                epoch: int = 0) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            logits:  (B, K, H, W) raw logits from BaselineUNet
            targets: (B, H, W) class index labels
            epoch:   unused, kept for signature parity with EDLLoss
        """
        targets_onehot = self._one_hot(targets)
        prob = F.softmax(logits, dim=1)

        l_dice = self.dice_loss(prob, targets_onehot)
        l_bce = F.cross_entropy(logits, targets)

        total = self.dice_weight * l_dice + self.bce_weight * l_bce

        components = {
            "dice": l_dice.item(),
            "bce": l_bce.item(),
            "total": total.item(),
        }
        return total, components

"""EDL loss -- ported as-is from the notebook (cell 16). The Dice/Digamma/KL
formulation was already verified correct against Sensoy et al. (2018)
during review.

Ablation switching (refactor plan §5.2) is done purely through
`cfg["digamma_weight"]` / `cfg["kl_weight"]` = 0.0 in the ablation configs
(configs/ablation_*.yaml) -- all three component losses are still computed
every step (cheap relative to the forward pass) so they remain visible in
the training history CSV even for ablated runs, which is useful for the
ablation write-up (e.g. "digamma loss trended the same way whether or not
it contributed to the gradient").
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EDLLoss(nn.Module):
    """
    Combined loss for Evidential Deep Learning segmentation.

    Components:
        1. Dice Loss -- on expected probabilities p = alpha / S
        2. Digamma Loss -- Type-II Maximum Likelihood under Dirichlet
        3. KL Divergence -- regularizer to shrink wrong-class evidence
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.num_classes = cfg["num_classes"]
        self.dice_weight = cfg["dice_weight"]
        self.digamma_weight = cfg["digamma_weight"]
        self.kl_weight = cfg["kl_weight"]
        self.kl_anneal_epochs = cfg["kl_anneal_epochs"]

    def _one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        """Convert class indices to one-hot. targets: (B, H, W) -> (B, K, H, W)"""
        return F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()

    def dice_loss(self, alpha: torch.Tensor, targets_onehot: torch.Tensor,
                  smooth: float = 1.0) -> torch.Tensor:
        """Dice loss computed on expected probabilities."""
        S = alpha.sum(dim=1, keepdim=True)  # (B, 1, H, W)
        prob = alpha / S                     # (B, K, H, W)

        dims = (0, 2, 3)  # batch, H, W
        intersection = (prob * targets_onehot).sum(dim=dims)
        cardinality = (prob + targets_onehot).sum(dim=dims)
        dice_per_class = (2.0 * intersection + smooth) / (cardinality + smooth)
        return 1.0 - dice_per_class.mean()

    def digamma_loss(self, alpha: torch.Tensor,
                     targets_onehot: torch.Tensor) -> torch.Tensor:
        """
        Type-II Maximum Likelihood loss (Digamma formulation).
        L = sum_k y_k * (digamma(S) - digamma(alpha_k))
        """
        S = alpha.sum(dim=1, keepdim=True)  # (B, 1, H, W)
        loss = (targets_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)
        return loss.mean()

    def kl_divergence(self, alpha: torch.Tensor,
                      targets_onehot: torch.Tensor) -> torch.Tensor:
        """
        KL(Dir(alpha_tilde) || Dir(1,...,1))
        where alpha_tilde removes evidence for the correct class.
        """
        K = torch.tensor(self.num_classes, dtype=alpha.dtype, device=alpha.device)

        alpha_tilde = targets_onehot + (1.0 - targets_onehot) * alpha
        S_tilde = alpha_tilde.sum(dim=1, keepdim=True)  # (B, 1, H, W)

        kl = (
            torch.lgamma(S_tilde) - torch.lgamma(K)
            - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
            + ((alpha_tilde - 1.0)
               * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))
               ).sum(dim=1, keepdim=True)
        )
        return kl.mean()

    def forward(self, alpha: torch.Tensor, targets: torch.Tensor,
                epoch: int = 0) -> Tuple[torch.Tensor, dict]:
        """
        Compute total EDL loss.

        Args:
            alpha:   (B, K, H, W) -- Dirichlet parameters from EDLUNet
            targets: (B, H, W)    -- class index labels
            epoch:   current epoch (for KL annealing)

        Returns:
            total_loss, dict of individual loss components
        """
        targets_onehot = self._one_hot(targets)  # (B, K, H, W)

        l_dice = self.dice_loss(alpha, targets_onehot)
        l_digamma = self.digamma_loss(alpha, targets_onehot)
        l_kl = self.kl_divergence(alpha, targets_onehot)

        # KL annealing: linearly increase from 0 to 1 over kl_anneal_epochs.
        anneal_coef = min(1.0, epoch / max(self.kl_anneal_epochs, 1))

        total = (
            self.dice_weight * l_dice
            + self.digamma_weight * l_digamma
            + anneal_coef * self.kl_weight * l_kl
        )

        components = {
            "dice": l_dice.item(),
            "digamma": l_digamma.item(),
            "kl": l_kl.item(),
            "kl_anneal": anneal_coef,
            "total": total.item(),
        }
        return total, components

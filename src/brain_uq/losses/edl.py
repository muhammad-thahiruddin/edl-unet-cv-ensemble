"""Evidential Deep Learning segmentation loss synchronized 100% with revised manuscript (R8, R12).

Exact formulation:
  1. Batch-pooled macro 2-class soft Dice loss on expected probabilities p = alpha / S
     with `smooth = 1.0`.
  2. Expected Bayes risk of cross-entropy under Dirichlet(alpha):
     L_digamma = mean_{b,h,w} [ sum_k y_k * (digamma(S) - digamma(alpha_k)) ]  (Sensoy et al. [34]).
  3. Target-censored KL divergence KL(Dir(alpha_tilde) || Dir(1)), where
     alpha_tilde = y + (1 - y) * alpha shrinks non-target evidence toward zero (alpha_k -> 1).
  4. 0-based epoch annealing schedule lambda_t = min(1.0, epoch / max(anneal_epochs, 1))
     credited to Sensoy et al. [34], or constant lambda_t = 1.0 when `kl_anneal_mode == "none"`.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_macro_soft_dice_loss(
    probs: torch.Tensor,
    targets_onehot: torch.Tensor,
    smooth: float = 1.0,
) -> torch.Tensor:
    """Batch-pooled macro-average K-class soft Dice loss over (B, H, W)."""
    dims = (0, 2, 3)
    inter = (probs * targets_onehot).sum(dim=dims)
    card = (probs + targets_onehot).sum(dim=dims)
    dice_per_class = (2.0 * inter + smooth) / (card + smooth)
    return 1.0 - dice_per_class.mean()


def dirichlet_bayes_risk_ce(alpha: torch.Tensor, targets_onehot: torch.Tensor) -> torch.Tensor:
    """Expected Bayes risk of cross-entropy under Dir(alpha): mean_{b,h,w} sum_k y_k (psi(S)-psi(alpha_k))."""
    strength = alpha.sum(dim=1, keepdim=True)
    loss_map = (targets_onehot * (torch.digamma(strength) - torch.digamma(alpha))).sum(dim=1)
    return loss_map.mean()


def dirichlet_target_censored_kl(
    alpha: torch.Tensor,
    targets_onehot: torch.Tensor,
) -> torch.Tensor:
    """Global pixel-mean KL(Dir(alpha_tilde) || Dir(1,...,1)) where alpha_tilde = y + (1 - y) * alpha."""
    k = torch.tensor(alpha.shape[1], dtype=alpha.dtype, device=alpha.device)
    alpha_tilde = targets_onehot + (1.0 - targets_onehot) * alpha
    s_tilde = alpha_tilde.sum(dim=1, keepdim=True)
    kl = (
        torch.lgamma(s_tilde)
        - torch.lgamma(k)
        - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(s_tilde))).sum(
            dim=1, keepdim=True
        )
    )
    return kl.mean()


class EDLLoss(nn.Module):
    """Combined Dice + Bayes-risk Digamma + annealed target-censored KL loss."""

    def __init__(self, loss_cfg: dict[str, Any], num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dice_weight = float(loss_cfg.get("dice_weight", 1.0))
        self.dice_smooth = float(loss_cfg.get("dice_smooth", 1.0))
        self.digamma_weight = float(loss_cfg.get("digamma_weight", 1.0))
        self.kl_weight = float(loss_cfg.get("kl_weight", 1.0))
        self.kl_anneal_epochs = int(loss_cfg.get("kl_anneal_epochs", 10))
        self.kl_anneal_mode = str(loss_cfg.get("kl_anneal_mode", "linear"))

    def anneal_coef(self, epoch: int) -> float:
        if self.kl_anneal_mode == "none":
            return 1.0
        return float(min(1.0, float(epoch) / float(max(self.kl_anneal_epochs, 1))))

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        alpha = outputs["alpha"]
        probs = outputs["probs"]
        targets_oh = F.one_hot(targets.long(), self.num_classes).permute(0, 3, 1, 2).float()

        l_dice = batch_macro_soft_dice_loss(probs, targets_oh, smooth=self.dice_smooth)
        l_digamma = dirichlet_bayes_risk_ce(alpha, targets_oh)
        l_kl = dirichlet_target_censored_kl(alpha, targets_oh)
        lam_t = self.anneal_coef(epoch)

        total = (
            self.dice_weight * l_dice
            + self.digamma_weight * l_digamma
            + lam_t * self.kl_weight * l_kl
        )
        return total, {
            "dice": float(l_dice.detach().item()),
            "digamma": float(l_digamma.detach().item()),
            "kl": float(l_kl.detach().item()),
            "kl_anneal": lam_t,
            "total": float(total.detach().item()),
        }

"""Controlled 2D ports of upstream TBraTS (MICCAI 2022) and DEviS+CUP (IEEE TCYB 2025) losses (R3, R8, R9).

Verified directly against upstream source code:
  - https://github.com/Cocofeat/TBraTS/blob/main/models/criterions.py (`dce_eviloss`, `DiceLoss`)
  - https://github.com/Cocofeat/DEviS/blob/main/models/criterions.py (`dce_evidence_u_loss`, `L_AU`)
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_uq.losses.edl import (
    EDLLoss,
    dirichlet_bayes_risk_ce,
    dirichlet_target_censored_kl,
)
from brain_uq.losses.softmax import DiceCrossEntropyLoss


def _tbrats_adaptive_dice_loss(
    probs: torch.Tensor,
    targets_oh: torch.Tensor,
    smooth: float = 1e-5,
) -> torch.Tensor:
    """Adaptive FP/FN-weighted soft Dice ported verbatim from Cocofeat/TBraTS `DiceLoss`."""
    dims = (0, 2, 3)
    tp = (probs * targets_oh).sum(dim=dims)
    fp = (probs * (1.0 - targets_oh)).sum(dim=dims)
    fn = ((1.0 - probs) * targets_oh).sum(dim=dims)
    alpha_w = torch.clamp(fp / (fp + fn + smooth), min=0.2, max=0.8)
    beta_w = 1.0 - alpha_w
    dice = tp / (tp + alpha_w * fp + beta_w * fn + smooth)
    return (1.0 - dice).mean()


class TBraTS2DLoss(nn.Module):
    """Controlled 2D port of TBraTS (Zou et al., MICCAI 2022).

    Combines adaptive soft Dice on expected Dirichlet probabilities `alpha / S`,
    Bayes-risk cross-entropy digamma loss (`L_ace`), and linearly annealed
    target-censored KL divergence weighted by `kl_weight` (default 0.20).
    """

    def __init__(self, loss_cfg: dict[str, Any], num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.dice_weight = float(loss_cfg.get("dice_weight", 1.0))
        self.digamma_weight = float(loss_cfg.get("digamma_weight", 1.0))
        self.kl_weight = float(loss_cfg.get("kl_weight", 0.20))
        self.kl_anneal_epochs = int(loss_cfg.get("kl_anneal_epochs", 10))
        self.kl_anneal_mode = str(loss_cfg.get("kl_anneal_mode", "linear"))

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        alpha = outputs["alpha"]
        probs = outputs["probs"]
        targets_oh = F.one_hot(targets.long(), self.num_classes).permute(0, 3, 1, 2).float()

        l_dice = _tbrats_adaptive_dice_loss(probs, targets_oh)
        l_ace = dirichlet_bayes_risk_ce(alpha, targets_oh)
        l_kl = dirichlet_target_censored_kl(alpha, targets_oh)
        lam_t = (
            1.0
            if self.kl_anneal_mode == "none"
            else float(min(1.0, float(epoch) / float(max(self.kl_anneal_epochs, 1))))
        )

        total = self.dice_weight * l_dice + self.digamma_weight * l_ace + lam_t * self.kl_weight * l_kl
        return total, {
            "dice": float(l_dice.detach().item()),
            "digamma": float(l_ace.detach().item()),
            "kl": float(l_kl.detach().item()),
            "kl_anneal": lam_t,
            "total": float(total.detach().item()),
        }


class DEviS2DCUPLoss(nn.Module):
    """Controlled 2D port of DEviS with Calibrated Uncertainty Penalty (CUP / L_AU)
    and exponential `annealing_AU` schedule from Cocofeat/DEviS (Zou et al., IEEE TCYB 2025).

    Total = L_ace + lam_t * kl_weight * L_KL + (1 - annealing_AU) * L_dice + cup_weight * L_AU.
    """

    def __init__(
        self,
        loss_cfg: dict[str, Any],
        num_classes: int = 2,
        total_epochs: int = 50,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.total_epochs = max(1, int(total_epochs))
        self.kl_weight = float(loss_cfg.get("kl_weight", 0.02))
        self.kl_anneal_epochs = int(loss_cfg.get("kl_anneal_epochs", 10))
        self.cup_weight = float(loss_cfg.get("cup_weight", 1.0))
        self.anneal_start = float(loss_cfg.get("cup_anneal_start", 0.01))
        self.eps = 1e-7

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        alpha = outputs["alpha"]
        probs = outputs["probs"]
        vacuity = outputs["vacuity"]  # (B, 1, H, W) = K / S
        targets_oh = F.one_hot(targets.long(), self.num_classes).permute(0, 3, 1, 2).float()

        l_dice = _tbrats_adaptive_dice_loss(probs, targets_oh)
        l_ace = dirichlet_bayes_risk_ce(alpha, targets_oh)
        l_kl = dirichlet_target_censored_kl(alpha, targets_oh)
        lam_t = float(min(1.0, float(epoch) / float(max(self.kl_anneal_epochs, 1))))

        # Exponential schedule from Cocofeat/DEviS line 403: 0.01 -> 1.0 over total_epochs
        frac = min(1.0, float(epoch) / float(self.total_epochs))
        annealing_au = self.anneal_start * math.exp(-math.log(self.anneal_start) * frac)

        # CUP / L_AU term (Cocofeat/DEviS lines 407-417)
        pred_scores, pred_cls = probs.max(dim=1, keepdim=True)
        acc_match = (pred_cls.squeeze(1) == targets.long()).float().unsqueeze(1)
        u = torch.clamp(vacuity, min=self.eps, max=1.0 - self.eps)
        acc_uncertain = -pred_scores * torch.log(1.0 - u + self.eps)
        inacc_certain = -(1.0 - pred_scores) * torch.log(u + self.eps)
        l_au = (
            annealing_au * acc_match * acc_uncertain
            + (1.0 - annealing_au) * (1.0 - acc_match) * inacc_certain
        ).mean()

        total = l_ace + lam_t * self.kl_weight * l_kl + (1.0 - annealing_au) * l_dice + self.cup_weight * l_au
        return total, {
            "dice": float(l_dice.detach().item()),
            "digamma": float(l_ace.detach().item()),
            "kl": float(l_kl.detach().item()),
            "kl_anneal": lam_t,
            "cup": float(l_au.detach().item()),
            "annealing_au": float(annealing_au),
            "total": float(total.detach().item()),
        }


def build_loss(cfg: dict[str, Any]) -> nn.Module:
    """Loss factory dispatching from cfg['loss']['name']."""
    loss_cfg = cfg["loss"]
    name = str(loss_cfg["name"])
    num_classes = int(cfg["model"].get("num_classes", 2))
    total_epochs = int(cfg["training"].get("fixed_epochs") or cfg["training"].get("max_epochs", 50))

    if name == "edl":
        return EDLLoss(loss_cfg, num_classes=num_classes)
    if name == "tbrats":
        return TBraTS2DLoss(loss_cfg, num_classes=num_classes)
    if name == "devis_cup":
        return DEviS2DCUPLoss(loss_cfg, num_classes=num_classes, total_epochs=total_epochs)
    if name == "dice_ce":
        return DiceCrossEntropyLoss(loss_cfg, num_classes=num_classes)
    raise ValueError(f"Unknown loss name: {name}")

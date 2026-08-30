"""EDL U-Net -- ported as-is from the notebook (cell 14). Architecture and
Dirichlet-parameterisation logic were already correct (evidence =
softplus(logits)+1 -> alpha >= 1, verified against Sensoy et al. 2018's
formulation during review).
"""
from __future__ import annotations

from typing import Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class EDLUNet(nn.Module):
    """
    U-Net with Evidential Deep Learning head.

    Architecture:
        SMP Unet (encoder: timm backbone, decoder: auto-adapted)
        -> logits (B, K, H, W)
        -> evidence = softplus(logits) + 1    (alpha >= 1)
        -> Dirichlet params -> expected probability & vacuity

    Backbone is swappable via cfg['encoder_name'].
    SMP automatically adapts the decoder to any encoder's channel dimensions.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.num_classes = cfg["num_classes"]

        self.base_model = smp.Unet(
            encoder_name=cfg["encoder_name"],
            encoder_weights=cfg["encoder_weights"],
            in_channels=cfg["in_channels"],
            classes=cfg["num_classes"],  # output channels = K
        )

    @property
    def encoder(self):
        return self.base_model.encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass -> returns Dirichlet alpha parameters.
        Returns:
            alpha: (B, K, H, W), alpha_k >= 1
        """
        logits = self.base_model(x)  # (B, K, H, W)
        alpha = F.softplus(logits) + 1.0
        return alpha

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Inference: compute expected probability and vacuity (epistemic uncertainty).
        Returns:
            prob:    (B, K, H, W) -- expected class probabilities p_k = alpha_k / S
            vacuity: (B, 1, H, W) -- vacuity = K / S (epistemic uncertainty)
        """
        alpha = self.forward(x)
        S = alpha.sum(dim=1, keepdim=True)  # (B, 1, H, W) Dirichlet strength
        prob = alpha / S                     # (B, K, H, W)
        vacuity = self.num_classes / S       # (B, 1, H, W)
        return prob, vacuity

"""Baseline non-EDL model -- NEW (refactor plan §5.1).

The original notebook only ever trained the EDL model, so "EDL improves
things" had no control condition. This is a plain softmax U-Net with the
same backbone/training protocol, used with `losses.dice_bce_loss.DiceBCELoss`
so it can go through the *same* training/inference/evaluation code paths as
EDLUNet (same `forward` -> criterion signature, same `predict` -> (prob,
uncertainty) signature) with minimal special-casing elsewhere.
"""
from __future__ import annotations

from typing import Tuple

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineUNet(nn.Module):
    """Plain softmax U-Net (no evidential head) -- baseline for §5.1 ablation.

    Same encoder/decoder as EDLUNet via segmentation_models_pytorch, so any
    accuracy difference between the two is attributable to the evidential
    formulation + loss, not to architecture differences.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.num_classes = cfg["num_classes"]
        self.base_model = smp.Unet(
            encoder_name=cfg["encoder_name"],
            encoder_weights=cfg["encoder_weights"],
            in_channels=cfg["in_channels"],
            classes=cfg["num_classes"],
        )

    @property
    def encoder(self):
        return self.base_model.encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits (B, K, H, W) -- consumed by DiceBCELoss."""
        return self.base_model(x)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            prob: (B, K, H, W) softmax probabilities
            uncertainty_placeholder: (B, 1, H, W) zeros

        The zero placeholder exists ONLY so this model can flow through the
        same infer_single_best / infer_ensemble_edl code as EDLUNet for the
        accuracy comparison in §5.1. It is NOT a real uncertainty estimate --
        do not report it as one. If you need an uncertainty baseline for the
        non-EDL model, use MC Dropout (refactor plan §5.6, optional) instead.
        """
        logits = self.forward(x)
        prob = F.softmax(logits, dim=1)
        placeholder = torch.zeros_like(prob[:, :1, :, :])
        return prob, placeholder

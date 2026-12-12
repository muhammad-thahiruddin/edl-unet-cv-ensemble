"""Unified segmentation model factory for PVTv2-B2 / ResNet-34 x EDL / Softmax / MC Dropout (R7, R9)."""
from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from brain_uq.models.heads import alpha_to_probs_and_vacuity, logits_to_alpha
from brain_uq.models.mc_dropout import inject_decoder_dropout2d


class SegmentationModelWrapper(nn.Module):
    """Standardized wrapper returning a consistent dictionary for EDL and Softmax/MC models."""

    def __init__(
        self,
        backbone: nn.Module,
        architecture: str,
        edl_activation: str = "softplus",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.architecture = architecture
        self.edl_activation = edl_activation
        self.is_edl = architecture == "edl_unet"

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.backbone(x)
        if self.is_edl:
            alpha = logits_to_alpha(logits, activation=self.edl_activation)
            probs, strength, vacuity = alpha_to_probs_and_vacuity(alpha)
            return {
                "logits": logits,
                "alpha": alpha,
                "probs": probs,
                "strength": strength,
                "vacuity": vacuity,
            }
        probs = F.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs}


def build_model(model_cfg: dict[str, Any]) -> SegmentationModelWrapper:
    """Build a standardized segmentation model from config['model']."""
    arch = str(model_cfg["architecture"])
    encoder_name = str(model_cfg["encoder_name"])
    encoder_weights = model_cfg.get("encoder_weights", "imagenet")
    # SMP >= 0.5 expects bool/None for timm universal ('tu-') encoders instead of 'imagenet'
    if encoder_name.startswith("tu-") and isinstance(encoder_weights, str):
        encoder_weights = None if encoder_weights.strip().lower() in ("none", "false", "") else True
    in_channels = int(model_cfg.get("in_channels", 3))
    num_classes = int(model_cfg.get("num_classes", 2))
    edl_activation = str(model_cfg.get("edl_activation", "softplus"))

    backbone = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
    )

    if arch == "mc_dropout_unet":
        inject_decoder_dropout2d(backbone, p=float(model_cfg.get("mc_dropout_p", 0.1)))
    elif arch not in ("edl_unet", "softmax_unet"):
        raise ValueError(f"Unsupported architecture: {arch}")

    return SegmentationModelWrapper(
        backbone=backbone,
        architecture=arch,
        edl_activation=edl_activation,
    )


def describe_architecture(model: SegmentationModelWrapper) -> dict[str, Any]:
    """Inspect parameter counts, encoder/decoder channel structure, and dropout layers (R7, R19)."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    encoder_channels = list(getattr(model.backbone.encoder, "out_channels", []))
    n_dropout2d = sum(1 for m in model.modules() if isinstance(m, nn.Dropout2d))
    return {
        "architecture": model.architecture,
        "is_edl": model.is_edl,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "encoder_out_channels": [int(c) for c in encoder_channels],
        "n_decoder_dropout2d": int(n_dropout2d),
    }

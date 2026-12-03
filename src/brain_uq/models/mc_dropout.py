"""MC Dropout injection into SMP 0.5.0 UnetDecoderBlock while keeping BatchNorm in eval mode (R9)."""
from __future__ import annotations

import torch.nn as nn


def inject_decoder_dropout2d(backbone: nn.Module, p: float = 0.1) -> int:
    """Insert `nn.Dropout2d(p)` after `conv2` inside every SMP `UnetDecoderBlock`.

    Returns the number of injected Dropout2d layers (raises if < 4).
    """
    if not (0.0 < float(p) < 1.0):
        raise ValueError(f"mc_dropout_p must be in (0, 1), got {p}")
    decoder = getattr(backbone, "decoder", None)
    blocks = getattr(decoder, "blocks", None)
    if blocks is None:
        raise RuntimeError("Backbone does not expose `decoder.blocks` (expected smp.Unet)")

    n_injected = 0
    for block in blocks:
        if hasattr(block, "conv2"):
            block.conv2 = nn.Sequential(block.conv2, nn.Dropout2d(p=float(p)))
            n_injected += 1

    if n_injected < 4:
        raise RuntimeError(f"Expected >= 4 UnetDecoderBlock injections, got {n_injected}")
    return n_injected


def set_mc_dropout_eval_mode(model: nn.Module) -> int:
    """Enable stochastic Dropout/Dropout2d layers while keeping BatchNorm/LayerNorm strictly in eval().

    Returns the count of active dropout modules enabled.
    """
    model.eval()
    n_enabled = 0
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()
            n_enabled += 1
    if n_enabled == 0:
        raise RuntimeError("No Dropout/Dropout2d layers found to enable for MC Dropout inference")
    return n_enabled

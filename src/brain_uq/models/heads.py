"""Evidential Dirichlet and Softmax output-head transformations (R8)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def logits_to_alpha(logits: torch.Tensor, activation: str = "softplus") -> torch.Tensor:
    """Map raw network logits (B, K, H, W) to Dirichlet concentration parameters alpha >= 1.

    Note (R8): alpha_k >= 1 prevents U-shaped densities (alpha_k < 1) and yields a
    log-concave Dirichlet distribution (unimodal when at least one alpha_k > 1, uniform
    when all alpha_k == 1).
    """
    if activation == "softplus":
        evidence = F.softplus(logits)
    elif activation == "relu":
        evidence = F.relu(logits)
    elif activation == "exp":
        evidence = torch.exp(torch.clamp(logits, min=-10.0, max=10.0))
    else:
        raise ValueError(f"Unknown EDL activation: {activation}")
    return evidence + 1.0


def alpha_to_probs_and_vacuity(
    alpha: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute expected probabilities p = alpha / S, strength S = sum(alpha), and vacuity K / S."""
    k = float(alpha.shape[1])
    strength = alpha.sum(dim=1, keepdim=True)  # (B, 1, H, W) >= K
    probs = alpha / strength                   # (B, K, H, W)
    vacuity = k / strength                     # (B, 1, H, W) in (0, 1]
    return probs, strength, vacuity

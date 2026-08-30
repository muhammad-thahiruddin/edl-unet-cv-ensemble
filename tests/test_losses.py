"""Tests for losses.edl_loss.EDLLoss and losses.dice_bce_loss.DiceBCELoss.

Run with: pytest tests/test_losses.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from cv_ensemble.losses.dice_bce_loss import DiceBCELoss
from cv_ensemble.losses.edl_loss import EDLLoss
from cv_ensemble.models.edl_unet import EDLUNet


BASE_CFG = {
    "num_classes": 2,
    "dice_weight": 1.0,
    "digamma_weight": 1.0,
    "kl_weight": 1.0,
    "kl_anneal_epochs": 10,
    "bce_weight": 1.0,
}


def test_alpha_is_always_at_least_one():
    """softplus(logits) + 1 must be >= 1 for every element, any input."""
    logits = torch.randn(2, 2, 8, 8) * 100  # include extreme values
    alpha = torch.nn.functional.softplus(logits) + 1.0
    assert torch.all(alpha >= 1.0)


def test_edl_dice_loss_perfect_prediction_near_zero():
    """If alpha strongly favors the correct class everywhere, dice loss -> 0."""
    loss_fn = EDLLoss(BASE_CFG)
    targets = torch.zeros(1, 4, 4, dtype=torch.long)
    targets[0, :2, :2] = 1  # class 1 in a quadrant

    # Construct alpha that's confidently correct: large evidence for the
    # true class, evidence=1 (no evidence) for the wrong class.
    targets_onehot = torch.nn.functional.one_hot(targets, 2).permute(0, 3, 1, 2).float()
    alpha = 1.0 + targets_onehot * 1000.0 + (1 - targets_onehot) * 1e-6

    dice_loss = loss_fn.dice_loss(alpha, targets_onehot)
    assert dice_loss.item() < 0.01


def test_edl_kl_divergence_is_non_negative():
    """KL divergence is mathematically always >= 0."""
    loss_fn = EDLLoss(BASE_CFG)
    torch.manual_seed(0)
    alpha = torch.rand(2, 2, 4, 4) * 5 + 1.0  # alpha in [1, 6]
    targets = torch.randint(0, 2, (2, 4, 4))
    targets_onehot = torch.nn.functional.one_hot(targets, 2).permute(0, 3, 1, 2).float()

    kl = loss_fn.kl_divergence(alpha, targets_onehot)
    assert kl.item() >= -1e-5  # allow tiny float error


def test_edl_kl_annealing_schedule():
    """anneal_coef must be 0 at epoch 0, ramp linearly, and cap at 1.0."""
    cfg = {**BASE_CFG, "kl_anneal_epochs": 10}
    loss_fn = EDLLoss(cfg)
    torch.manual_seed(0)
    alpha = torch.rand(1, 2, 4, 4) + 1.0
    targets = torch.zeros(1, 4, 4, dtype=torch.long)

    _, components_ep0 = loss_fn(alpha, targets, epoch=0)
    _, components_ep5 = loss_fn(alpha, targets, epoch=5)
    _, components_ep20 = loss_fn(alpha, targets, epoch=20)  # past kl_anneal_epochs

    assert components_ep0["kl_anneal"] == pytest.approx(0.0)
    assert components_ep5["kl_anneal"] == pytest.approx(0.5)
    assert components_ep20["kl_anneal"] == pytest.approx(1.0)


def test_edl_ablation_weights_zero_out_gradient_contribution():
    """digamma_weight=0, kl_weight=0 (the 'Dice-only' ablation config) must
    make total == dice_weight * dice_loss exactly."""
    cfg = {**BASE_CFG, "digamma_weight": 0.0, "kl_weight": 0.0}
    loss_fn = EDLLoss(cfg)
    torch.manual_seed(0)
    alpha = torch.rand(1, 2, 4, 4) + 1.0
    targets = torch.randint(0, 2, (1, 4, 4))

    total, components = loss_fn(alpha, targets, epoch=20)
    assert total.item() == pytest.approx(components["dice"], abs=1e-6)


def test_dice_bce_loss_runs_and_has_total_key():
    """DiceBCELoss must have the same (loss, components-with-'total') shape
    as EDLLoss so training.engine can drive either without branching."""
    loss_fn = DiceBCELoss(BASE_CFG)
    logits = torch.randn(2, 2, 8, 8)
    targets = torch.randint(0, 2, (2, 8, 8))

    total, components = loss_fn(logits, targets, epoch=0)
    assert "total" in components
    assert total.item() == pytest.approx(components["total"], abs=1e-6)


def test_edl_unet_forward_produces_valid_alpha_shape():
    """Smoke test: EDLUNet forward pass returns correctly-shaped alpha >= 1.
    Uses encoder_weights=None to avoid a network download in CI/offline runs.
    """
    cfg = {
        "encoder_name": "resnet18", "encoder_weights": None,
        "in_channels": 3, "num_classes": 2,
    }
    model = EDLUNet(cfg)
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    alpha = model(x)
    assert alpha.shape == (1, 2, 64, 64)
    assert torch.all(alpha >= 1.0)

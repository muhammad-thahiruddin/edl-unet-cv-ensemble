"""Gate 2 tests: model architectures, MC Dropout BN-eval invariant, losses, and per-fold seeding."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from brain_uq.losses.edl import EDLLoss
from brain_uq.losses.softmax import DiceCrossEntropyLoss
from brain_uq.losses.tbrats import DEviS2DCUPLoss, TBraTS2DLoss
from brain_uq.models.factory import build_model, describe_architecture
from brain_uq.models.mc_dropout import set_mc_dropout_eval_mode
from brain_uq.utils.seeding import derive_seed


@pytest.mark.parametrize(
    "arch,encoder",
    [
        ("edl_unet", "tu-pvt_v2_b2"),
        ("softmax_unet", "tu-pvt_v2_b2"),
        ("mc_dropout_unet", "tu-pvt_v2_b2"),
        ("edl_unet", "resnet34"),
        ("softmax_unet", "resnet34"),
    ],
)
def test_model_factory_forward_and_ranges(arch: str, encoder: str):
    model = build_model(
        {
            "architecture": arch,
            "encoder_name": encoder,
            "encoder_weights": None,
            "in_channels": 3,
            "num_classes": 2,
            "edl_activation": "softplus",
            "mc_dropout_p": 0.15,
        }
    )
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out["logits"].shape == (1, 2, 64, 64)
    assert out["probs"].shape == (1, 2, 64, 64)
    assert torch.allclose(out["probs"].sum(dim=1), torch.ones(1, 64, 64), atol=1e-5)

    info = describe_architecture(model)
    assert info["total_params"] > 1_000_000

    if arch == "edl_unet":
        assert (out["alpha"] >= 1.0).all()
        assert (out["strength"] >= 2.0).all()
        assert ((out["vacuity"] > 0.0) & (out["vacuity"] <= 1.0)).all()
    if arch == "mc_dropout_unet":
        assert info["n_decoder_dropout2d"] >= 4


def test_mc_dropout_keeps_batchnorm_in_eval_and_is_stochastic():
    model = build_model(
        {
            "architecture": "mc_dropout_unet",
            "encoder_name": "resnet34",
            "encoder_weights": None,
            "in_channels": 3,
            "num_classes": 2,
            "mc_dropout_p": 0.3,
        }
    )
    n_enabled = set_mc_dropout_eval_mode(model)
    assert n_enabled >= 4
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
            assert m.training is False, "BatchNorm/LayerNorm MUST remain in eval() during MC Dropout!"
        if isinstance(m, nn.Dropout2d):
            assert m.training is True

    x = torch.randn(1, 3, 64, 64)
    torch.manual_seed(1)
    p1 = model(x)["probs"].detach()
    torch.manual_seed(2)
    p2 = model(x)["probs"].detach()
    assert not torch.allclose(p1, p2), "Two MC Dropout stochastic passes must differ"


def test_edl_tbrats_devis_softmax_losses_exact_and_finite():
    logits = torch.randn(2, 2, 32, 32, requires_grad=True)
    targets = torch.randint(0, 2, (2, 32, 32))

    # EDLLoss annealing checks: 0-based linear vs none
    edl_lin = EDLLoss({"dice_weight": 1.0, "digamma_weight": 1.0, "kl_weight": 1.0, "kl_anneal_epochs": 10, "kl_anneal_mode": "linear"})
    edl_none = EDLLoss({"dice_weight": 1.0, "digamma_weight": 1.0, "kl_weight": 1.0, "kl_anneal_epochs": 1, "kl_anneal_mode": "none"})
    assert edl_lin.anneal_coef(0) == 0.0
    assert edl_lin.anneal_coef(5) == pytest.approx(0.5)
    assert edl_lin.anneal_coef(10) == 1.0
    assert edl_none.anneal_coef(0) == 1.0

    alpha = torch.nn.functional.softplus(logits) + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    out_edl = {"logits": logits, "alpha": alpha, "probs": alpha / S, "strength": S, "vacuity": 2.0 / S}

    for loss_fn in (
        edl_lin,
        edl_none,
        TBraTS2DLoss({"kl_weight": 0.20, "kl_anneal_epochs": 10}),
        DEviS2DCUPLoss({"kl_weight": 0.02, "kl_anneal_epochs": 10}, total_epochs=50),
    ):
        loss, comps = loss_fn(out_edl, targets, epoch=3)
        assert torch.isfinite(loss) and loss.item() > 0.0
        assert "total" in comps
        loss.backward(retain_graph=True)
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        logits.grad.zero_()

    # Softmax Dice + CE loss
    out_sm = {"logits": logits, "probs": torch.softmax(logits, dim=1)}
    ce_loss = DiceCrossEntropyLoss({"dice_weight": 1.0, "ce_weight": 1.0})
    loss_s, comps_s = ce_loss(out_sm, targets, epoch=0)
    assert torch.isfinite(loss_s) and "ce" in comps_s
    loss_s.backward()
    assert torch.isfinite(logits.grad).all()


def test_per_fold_seed_derivation_deterministic_and_distinct():
    s0_a = derive_seed(42, 0)
    s0_b = derive_seed(42, 0)
    s1 = derive_seed(42, 1)
    s0_other = derive_seed(123, 0)
    assert s0_a == s0_b
    assert len({s0_a, s1, s0_other}) == 3

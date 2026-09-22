"""Ensemble / single-model inference.

Ported from the notebook (cell 26), with `infer_ensemble_edl` extended to
also return the mean softmax/expected-probability tensor it already
computes internally (refactor plan §2 item #8 / §4.5): the original
`evaluate_calibration` ran the whole ensemble forward pass a SECOND time
just to get this value for the confidence computation. Exposing it here
means callers never need to.

`load_fold_model` now picks the model class via
`training.trainer.build_model_and_criterion` (using only the model half)
so it works for both EDLUNet and BaselineUNet checkpoints without
duplicating the architecture-selection logic.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..training.trainer import build_model_and_criterion


def load_model_from_path(cfg: dict, ckpt_path: str, device: torch.device) -> nn.Module:
    """Load a trained model from an EXPLICIT checkpoint path -- as opposed
    to `load_fold_model`, which derives the path from `cfg["save_dir"]` +
    fold index (i.e. assumes the checkpoint belongs to the CURRENT run).

    Used when loading checkpoints from a DIFFERENT run's output directory
    than the one implied by the current `cfg` -- e.g.
    `evaluation.cross_plane.evaluate_cross_plane_from_checkpoints`, which
    re-evaluates a PREVIOUS session's cross-plane checkpoints (inference
    only, no retraining) for regenerating figures/tables.
    """
    model, _ = build_model_and_criterion(cfg, device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def load_fold_model(cfg: dict, fold_idx: int, device: torch.device) -> nn.Module:
    """Load a trained fold model from checkpoint (within the CURRENT run's
    `cfg["save_dir"]`). See `load_model_from_path` for loading a
    checkpoint from an arbitrary path instead."""
    import os
    ckpt_path = os.path.join(cfg["save_dir"], f"fold_{fold_idx}_best.pth")
    return load_model_from_path(cfg, ckpt_path, device)


def load_all_fold_models(cfg: dict, device: torch.device, logger=None) -> List[nn.Module]:
    """Load all fold models for ensemble."""
    log = logger.info if logger is not None else print
    models = []
    for fold_idx in range(cfg["n_folds"]):
        model = load_fold_model(cfg, fold_idx, device)
        models.append(model)
    log(f"  Loaded {len(models)} fold models for ensemble")
    return models


@torch.no_grad()
def infer_single_best(
    model: nn.Module, loader: DataLoader, device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single best model inference.
    Returns: (pred_masks, probabilities, uncertainty)
    """
    model.eval()
    all_preds, all_probs, all_uncs = [], [], []

    for images, *_ in tqdm(loader, desc="  Infer (single)", leave=False):
        images = images.to(device, non_blocking=True)
        prob, unc = model.predict(images)  # (B,K,H,W), (B,1,H,W)

        pred = prob.argmax(dim=1).cpu().numpy()      # (B, H, W)
        all_preds.append(pred)
        all_probs.append(prob.cpu().numpy())           # (B, K, H, W)
        all_uncs.append(unc.squeeze(1).cpu().numpy())  # (B, H, W)

    return (
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_uncs, axis=0),
    )


@torch.no_grad()
def infer_ensemble_edl(
    models: List[nn.Module], imgs: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    CV ensemble inference producing Dual Uncertainty (EDL + Ensemble).

    Returns:
        pred_mask: (B, H, W)     -- argmax of mean probability
        u_edl:     (B, H, W)     -- mean vacuity (K/S) across folds
        u_ens:     (B, H, W)     -- mean variance of probabilities across folds
        mean_prob: (B, K, H, W)  -- mean expected probability across folds
                                     (NEW return value -- reuse this for
                                     confidence instead of a second forward
                                     pass; see evaluation.calibration_eval)
    """
    device = next(models[0].parameters()).device
    imgs = imgs.to(device)

    fold_probs = []   # expected probability (p_k) per fold
    fold_uncs = []    # per-model uncertainty head (vacuity for EDL; zeros
                       # placeholder for BaselineUNet) per fold

    for model in models:
        prob, unc = model.predict(imgs)
        fold_probs.append(prob.cpu().numpy())    # (B, C, H, W)
        fold_uncs.append(unc.cpu().numpy())      # (B, 1, H, W)

    fold_probs = np.stack(fold_probs, axis=0)    # (M, B, C, H, W)
    fold_uncs = np.stack(fold_uncs, axis=0)      # (M, B, 1, H, W)

    # 1. Prediction: mean probability -> argmax
    #    p_bar_k = (1/M) * sum(p_k_m)
    mean_prob = fold_probs.mean(axis=0)                     # (B, C, H, W)
    pred_mask = mean_prob.argmax(axis=1).astype(np.uint8)   # (B, H, W)

    # 2. U_EDL: mean vacuity across folds
    #    U_EDL = (1/M) * sum(K / S_m)
    u_edl = fold_uncs.mean(axis=0).squeeze(axis=1)          # (B, H, W)

    # 3. U_Ens: mean inter-fold variance of class probabilities
    #    U_Ens = (1/K) * sum_k Var_m(p_k_m)
    var_probs = fold_probs.var(axis=0)                       # (B, C, H, W)
    u_ens = var_probs.mean(axis=1)                           # (B, H, W)

    return pred_mask, u_edl, u_ens, mean_prob


@torch.no_grad()
def infer_ensemble_on_loader(
    models: List[nn.Module], loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run ensemble inference on entire DataLoader.

    Returns (preds, u_edl, u_ens, mean_prob) concatenated across all
    batches. `mean_prob` is new (see `infer_ensemble_edl`) -- callers that
    don't need it (most of evaluation.in_distribution / .ood /
    .cross_plane) can simply ignore the fourth return value.
    """
    all_preds, all_u_edl, all_u_ens, all_mean_prob = [], [], [], []

    for batch in tqdm(loader, desc="  Infer (ensemble)", leave=False):
        images = batch[0]  # works for both Dataset types
        pred, u_edl, u_ens, mean_prob = infer_ensemble_edl(models, images)
        all_preds.append(pred)
        all_u_edl.append(u_edl)
        all_u_ens.append(u_ens)
        all_mean_prob.append(mean_prob)

    return (
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_u_edl, axis=0),
        np.concatenate(all_u_ens, axis=0),
        np.concatenate(all_mean_prob, axis=0),
    )

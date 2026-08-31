"""Prediction visualisation grid. Ported from the notebook (cell 36:
`visualize_predictions`), updated for `infer_ensemble_edl`'s new 4-tuple
return (pred_mask, u_edl, u_ens, mean_prob) -- the extra `mean_prob` is
simply unused here.
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.dataset import BRISCDataset
from ..data.transforms import get_val_transforms
from ..inference.ensemble import infer_ensemble_edl, load_all_fold_models
from ..metrics.segmentation import pooled_metrics
from ..utils.dataloader import make_dataloader


def visualize_predictions(
    cfg: dict, test_df, device: torch.device,
    n_samples: int = 6, save_name: str = "predictions_grid", logger=None,
):
    """Visualize: Image | Ground Truth | Prediction | U_EDL | U_Ens"""
    log = logger.info if logger is not None else print
    log("\n-- Generating prediction visualizations --")

    models = load_all_fold_models(cfg, device, logger)

    sample_df = (
        test_df.groupby(["tumor_type", "plane"])
        .sample(n=1, random_state=cfg["seed"])
        .reset_index(drop=True)
        .head(n_samples)
    )

    test_ds = BRISCDataset(sample_df, get_val_transforms(cfg["img_size"]))
    test_loader = make_dataloader(test_ds, cfg, shuffle=False, batch_size=n_samples)

    images_batch, masks_batch, types_batch, planes_batch = next(iter(test_loader))
    preds, u_edl, u_ens, _mean_prob = infer_ensemble_edl(models, images_batch)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(n_samples, 5, figsize=(22, 4 * n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Input Image", "Ground Truth", "Prediction", "U_EDL (Vacuity)", "U_Ens (Variance)"]

    for i in range(n_samples):
        img = images_batch[i].numpy().transpose(1, 2, 0)  # (H, W, 3)
        img = (img * std + mean).clip(0, 1)
        gt = masks_batch[i].numpy()
        pred = preds[i]
        edl = u_edl[i]
        ens = u_ens[i]

        t_type = types_batch[i]
        plane = planes_batch[i]

        axes[i, 0].imshow(img[:, :, 0], cmap="gray")
        axes[i, 0].set_ylabel(f"{t_type}/{plane}", fontsize=11, fontweight="bold")

        axes[i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[i, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)

        im_edl = axes[i, 3].imshow(edl, cmap="hot", vmin=0)
        plt.colorbar(im_edl, ax=axes[i, 3], fraction=0.046, pad=0.04)

        im_ens = axes[i, 4].imshow(ens, cmap="hot", vmin=0)
        plt.colorbar(im_ens, ax=axes[i, 4], fraction=0.046, pad=0.04)

        sample_dice = pooled_metrics(pred[np.newaxis], gt[np.newaxis])["dice"]
        axes[i, 2].set_title(f"Dice={sample_dice:.3f}", fontsize=10)

        for j in range(5):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=12, fontweight="bold", pad=10)

    plt.suptitle(
        f"EDL + Ensemble Predictions with Dual Uncertainty -- {cfg.get('run_name', '')}",
        fontsize=15, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path = os.path.join(cfg["save_dir"], f"{save_name}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  Saved: {out_path}")

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return out_path

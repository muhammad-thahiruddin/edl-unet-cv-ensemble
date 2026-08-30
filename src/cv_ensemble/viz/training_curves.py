"""Training-history plots. Ported from the notebook (cell 36:
`plot_training_history`), updated for the renamed CSV columns
(`val_metric_dice` / `val_metric_iou` instead of `val_dice` / `val_iou`,
`train_loss_total` / `val_loss_total` instead of `train_total` /
`val_total` -- see training.trainer module docstring for why).
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_history(cfg: dict, logger=None):
    """Plot training curves for all folds."""
    log = logger.info if logger is not None else print
    log("\n-- Generating training history plots --")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = plt.cm.tab10(np.linspace(0, 0.5, cfg["n_folds"]))

    for fold_idx in range(cfg["n_folds"]):
        hist_path = os.path.join(cfg["save_dir"], f"fold_{fold_idx}_history.csv")
        if not os.path.exists(hist_path):
            continue
        hist = pd.read_csv(hist_path)

        axes[0, 0].plot(hist["epoch"], hist["train_loss_total"], color=colors[fold_idx],
                        alpha=0.7, label=f"Fold {fold_idx}")
        axes[0, 1].plot(hist["epoch"], hist["val_loss_total"], color=colors[fold_idx],
                        alpha=0.7, label=f"Fold {fold_idx}")
        axes[1, 0].plot(hist["epoch"], hist["val_metric_dice"], color=colors[fold_idx],
                        alpha=0.7, label=f"Fold {fold_idx}")
        axes[1, 1].plot(hist["epoch"], hist["val_metric_iou"], color=colors[fold_idx],
                        alpha=0.7, label=f"Fold {fold_idx}")

    titles = ["Train Loss", "Val Loss", "Val Dice", "Val IoU"]
    for ax, title in zip(axes.flat, titles):
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    plt.suptitle(f"Training History ({cfg['n_folds']}-Fold CV) -- {cfg.get('run_name', '')}",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(cfg["save_dir"], "training_history.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  Saved: {out_path}")
    return out_path

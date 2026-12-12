"""Fig. 2: Survival-bias-free training curves across all 5 folds with actual epoch annotations (R2, R10)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brain_uq.viz.style import OKABE_ITO, apply_ijist_style, display_method


def plot_training_curves(
    variant_histories: dict[str, list[pd.DataFrame]],
    out_prefix: Path | str,
    min_active_folds_for_mean: int = 3,
) -> list[Path]:
    """Plot per-fold thin trajectories + solid mean ONLY where >= `min_active_folds_for_mean` folds remain.

    Eliminates the v1 early-stopping survival-bias artifact (Isu 6 / R10).
    """
    apply_ijist_style()
    fig, (ax_loss, ax_dice) = plt.subplots(1, 2, figsize=(7.2, 3.15), dpi=300)

    min_dice_seen = 1.0
    for v_idx, (variant, dfs) in enumerate(variant_histories.items()):
        if not dfs:
            continue
        color = OKABE_ITO[v_idx % len(OKABE_ITO)]
        label = display_method(variant)
        max_ep = max(int(df["epoch"].max()) for df in dfs) + 1
        loss_mat = np.full((len(dfs), max_ep), np.nan, dtype=np.float64)
        dice_mat = np.full((len(dfs), max_ep), np.nan, dtype=np.float64)

        ep_counts = []
        for f_i, df in enumerate(dfs):
            eps = df["epoch"].astype(int).values
            ep_counts.append(len(eps))
            tr_l = df["train_loss"].values.astype(np.float64)
            va_d = (
                df["val_per_image_dice"].values.astype(np.float64)
                if "val_per_image_dice" in df.columns
                else df["val_pooled_dice"].values.astype(np.float64)
            )
            loss_mat[f_i, eps] = tr_l
            dice_mat[f_i, eps] = va_d
            if len(va_d) > 0:
                min_dice_seen = min(min_dice_seen, float(np.nanmin(va_d)))
            # Thin per-fold lines show individual stopping epochs transparently (1-indexed)
            ax_loss.plot(eps + 1, tr_l, color=color, alpha=0.22, linewidth=0.8)
            ax_dice.plot(eps + 1, va_d, color=color, alpha=0.22, linewidth=0.8)

        active = np.sum(~np.isnan(dice_mat), axis=0)
        valid_ep = np.where(active >= min(min_active_folds_for_mean, len(dfs)))[0]
        if len(valid_ep) > 0:
            l_mean = np.nanmean(loss_mat[:, valid_ep], axis=0)
            d_mean = np.nanmean(dice_mat[:, valid_ep], axis=0)
            d_sd = np.nanstd(dice_mat[:, valid_ep], axis=0)
            ep_tag = f"{label} ({min(ep_counts)}\u2013{max(ep_counts)} ep)"
            ax_loss.plot(valid_ep + 1, l_mean, color=color, linewidth=1.7, label=ep_tag)
            ax_dice.plot(valid_ep + 1, d_mean, color=color, linewidth=1.7, label=label)
            ax_dice.fill_between(valid_ep + 1, d_mean - d_sd, d_mean + d_sd, color=color, alpha=0.14)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Training Loss")
    ax_loss.set_title("(a) Training Loss (thin = individual folds)")
    ax_loss.legend(frameon=False, loc="upper right", fontsize=7.2)

    ax_dice.set_xlabel("Epoch")
    ax_dice.set_ylabel("Validation Per-Image Dice")
    ax_dice.set_title(r"(b) Validation Dice (mean $\pm$ SD, $\geq 3$ active folds)")
    ymin = max(0.0, np.floor(min_dice_seen * 20.0) / 20.0 - 0.05)
    ax_dice.set_ylim(ymin, 0.90)
    ax_dice.legend(frameon=False, loc="lower right", fontsize=7.2)

    fig.tight_layout()
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved

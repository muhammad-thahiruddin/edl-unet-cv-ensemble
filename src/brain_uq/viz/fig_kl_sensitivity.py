"""KL weight & annealing sensitivity figure (R8, R12)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from brain_uq.viz.style import OKABE_ITO, apply_ijist_style, display_method


def plot_kl_sensitivity(
    kl_sweep_rows: list[dict[str, Any]],
    out_prefix: Path | str,
) -> list[Path]:
    """Plot Dice, ECE_G, ECE_ROI, Brier_ROI, and median background vacuity across KL sweep configs."""
    apply_ijist_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), dpi=300)

    order = ["s1_edl_kl_002", "s1_edl_kl_010", "s1_edl_tbrats_kl_020", "s1_edl_kl_100", "s1_edl_anneal_1", "s1_edl_anneal_25"]
    rank_map = {k: i for i, k in enumerate(order)}
    kl_sweep_rows = sorted(kl_sweep_rows, key=lambda r: rank_map.get(str(r.get("variant")), 99))
    labels = [display_method(str(r["variant"])) for r in kl_sweep_rows]
    x = np.arange(len(labels))

    dices = [float(r.get("oof_per_image_dice", np.nan)) for r in kl_sweep_rows]
    ece_g = [float(r.get("ece_global", np.nan)) for r in kl_sweep_rows]
    ece_r = [float(r.get("ece_roi", np.nan)) for r in kl_sweep_rows]
    bg_u = [float(r.get("bg_vacuity_median", np.nan)) for r in kl_sweep_rows]

    axes[0].bar(x, dices, color=OKABE_ITO[0], alpha=0.88)
    axes[0].set_ylabel("OOF Per-Image Dice")
    axes[0].set_title("(a) Segmentation Accuracy")
    axes[0].set_ylim(0.80, 0.828)

    w = 0.36
    axes[1].bar(x - w / 2, ece_g, width=w, color=OKABE_ITO[1], label=r"$\mathrm{ECE}_G$ (Global)")
    axes[1].bar(x + w / 2, ece_r, width=w, color=OKABE_ITO[2], label=r"$\mathrm{ECE}_{\mathrm{ROI}}$ (Fixed)")
    axes[1].set_ylabel("Expected Calibration Error")
    axes[1].set_title("(b) Calibration Trade-Off")
    axes[1].set_ylim(0.0, 0.095)
    axes[1].legend(frameon=False, fontsize=7.0, loc="upper right")

    axes[2].bar(x, bg_u, color=OKABE_ITO[3], alpha=0.88)
    axes[2].set_ylabel("Median Background Vacuity")
    axes[2].set_title("(c) Background Confidence Cap")
    axes[2].set_ylim(0.0, 0.16)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7.0)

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

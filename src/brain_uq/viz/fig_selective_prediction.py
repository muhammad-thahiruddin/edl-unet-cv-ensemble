"""Fig. 5: Two-panel selective prediction figure (a) slice-level risk-coverage with Oracle/Random
and (b) pixel-level rejection + % GT tumor & boundary discarded (R2, R14).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from brain_uq.viz.style import OKABE_ITO, apply_ijist_style, display_method, display_signal


def plot_selective_prediction(
    slice_curves: dict[str, dict[str, Any]],
    pixel_audit: dict[str, dict[str, dict[str, float]]],
    out_prefix: Path | str,
) -> list[Path]:
    """Render 2-panel Fig. 5 combining slice-level risk-coverage and pixel-level rejection audit."""
    apply_ijist_style()
    fig, (ax_s, ax_p) = plt.subplots(1, 2, figsize=(7.4, 4.15), dpi=300)

    # Panel (a): Slice-level Risk-Coverage (100% -> 10% descending per style sheet)
    oracle_plotted = False
    for idx, (key, res) in enumerate(slice_curves.items()):
        by_cov = res["by_coverage"]
        covs = sorted([float(k) for k in by_cov.keys()], reverse=True)
        risks = [float(by_cov[f"{c:.2f}"]["retained_risk"]) for c in covs]
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        parts = key.split("::")
        lbl_base = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax_s.plot(
            [100 * c for c in covs],
            risks,
            marker="o",
            markersize=3.2,
            linewidth=1.45,
            color=color,
            label=f"{lbl_base} [{res['aurc']:.4f}]",
        )
        if not oracle_plotted:
            oracle_r = [1.0 - float(by_cov[f"{c:.2f}"]["oracle_per_image_dice"]) for c in covs]
            ax_s.plot([100 * c for c in covs], oracle_r, "k--", linewidth=1.15, label=f"Oracle [{res['aurc_oracle']:.4f}]")
            ax_s.axhline(res["aurc_random"], color="gray", linestyle=":", linewidth=1.1, label=f"Random [{res['aurc_random']:.4f}]")
            oracle_plotted = True

    ax_s.set_xlabel("Coverage (% Retained Slices, 100% to 10%)")
    ax_s.set_ylabel("Selective Risk (1 - Per-Image Dice)")
    ax_s.set_title("(a) Slice-Level Risk-Coverage (predreg)")
    ax_s.set_xlim(103, 7)
    ax_s.set_ylim(0.045, 0.195)
    ax_s.legend(
        frameon=False,
        fontsize=6.4,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.20),
        ncol=1,
    )

    # Panel (b): Pixel-level retained Dice & % GT tumor discarded (100% -> 10% descending)
    ax_p2 = ax_p.twinx()
    ax_p2.spines["top"].set_visible(False)
    for idx, (key, cov_map) in enumerate(pixel_audit.items()):
        covs = sorted([float(k) for k in cov_map.keys()], reverse=True)
        ret_d = [float(cov_map[f"{c:.2f}"]["retained_dice"]) for c in covs]
        gt_disc = [float(cov_map[f"{c:.2f}"]["pct_gt_tumor_discarded"]) for c in covs]
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        parts = key.split("::")
        lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax_p.plot([100 * c for c in covs], ret_d, marker="s", markersize=3.0, linewidth=1.45, color=color, label=lbl)
        ax_p2.plot([100 * c for c in covs], gt_disc, linestyle="--", linewidth=1.15, color=color, alpha=0.75)

    ax_p.set_xlabel("Coverage (% Retained Pixels, 100% to 10%)")
    ax_p.set_ylabel("Retained Per-Image Dice (solid)")
    ax_p2.set_ylabel("% GT Tumor Discarded (dashed)", color="#444444")
    ax_p.set_title("(b) Pixel Rejection vs. GT Tumor Loss")
    ax_p.set_xlim(103, 7)
    ax_p.set_ylim(0.80, 1.005)
    ax_p2.set_ylim(0.0, 105.0)
    ax_p.legend(
        frameon=False,
        fontsize=6.6,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.20),
        ncol=1,
    )

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.36, wspace=0.34)
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved

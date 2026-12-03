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
    fig, (ax_s, ax_p) = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=300)

    # Panel (a): Slice-level Risk-Coverage (risk = 1 - per-image Dice)
    oracle_plotted = False
    for idx, (key, res) in enumerate(slice_curves.items()):
        by_cov = res["by_coverage"]
        covs = sorted([float(k) for k in by_cov.keys()])
        risks = [float(by_cov[f"{c:.2f}"]["retained_risk"]) for c in covs]
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        parts = key.split("::")
        lbl_base = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax_s.plot(
            [100 * c for c in covs],
            risks,
            marker="o",
            markersize=3.5,
            linewidth=1.5,
            color=color,
            label=f"{lbl_base} [AURC={res['aurc']:.3f}]",
        )
        if not oracle_plotted:
            oracle_r = [1.0 - float(by_cov[f"{c:.2f}"]["oracle_per_image_dice"]) for c in covs]
            ax_s.plot([100 * c for c in covs], oracle_r, "k--", linewidth=1.2, label=f"Oracle [{res['aurc_oracle']:.3f}]")
            ax_s.axhline(res["aurc_random"], color="gray", linestyle=":", linewidth=1.1, label=f"Random [{res['aurc_random']:.3f}]")
            oracle_plotted = True

    ax_s.set_xlabel("Coverage (% Retained Slices)")
    ax_s.set_ylabel("Selective Risk (1 - Per-Image Dice)")
    ax_s.set_title("(a) Slice-Level Risk-Coverage")
    ax_s.set_xlim(8, 102)
    ax_s.legend(frameon=False, fontsize=7.0, loc="upper left")

    # Panel (b): Pixel-level retained Dice & % GT tumor/boundary discarded
    ax_p2 = ax_p.twinx()
    ax_p2.spines["top"].set_visible(False)
    for idx, (key, cov_map) in enumerate(pixel_audit.items()):
        covs = sorted([float(k) for k in cov_map.keys()])
        ret_d = [float(cov_map[f"{c:.2f}"]["retained_dice"]) for c in covs]
        gt_disc = [float(cov_map[f"{c:.2f}"]["pct_gt_tumor_discarded"]) for c in covs]
        color = OKABE_ITO[idx % len(OKABE_ITO)]
        parts = key.split("::")
        lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax_p.plot([100 * c for c in covs], ret_d, marker="s", markersize=3.2, linewidth=1.5, color=color, label=lbl)
        ax_p2.plot([100 * c for c in covs], gt_disc, linestyle="--", linewidth=1.1, color=color, alpha=0.65)

    ax_p.set_xlabel("Coverage (% Retained Pixels)")
    ax_p.set_ylabel("Retained Pooled Dice (solid)")
    ax_p2.set_ylabel("% GT Tumor Discarded (dashed)", color="#555555")
    ax_p.set_title("(b) Pixel Rejection vs GT Tumor Loss")
    ax_p.set_xlim(8, 102)
    ax_p.legend(frameon=False, fontsize=7.0, loc="lower left")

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

"""Consistent visual style for every figure produced by
`scripts/generate_paper_artifacts.py`.

The point: figures generated in one batch should look like they belong
to the same paper -- same color per model variant everywhere it appears,
same font sizes, same DPI -- rather than each figure having its own ad
hoc styling the way the original per-run `viz/` figures did (each run's
`training_history.png` etc. was fine on its own, but was never designed
to be compared side-by-side against three other runs in one document).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt

# Fixed color per model variant -- referenced by every plotting function
# in paper_figures.py, so e.g. "baseline_softmax_unet" is always the same
# color whether it appears in the training-curve figure, the accuracy bar
# chart, or the AUROC figure.
VARIANT_COLORS: Dict[str, str] = {
    "full_edl": "#4C72B0",
    "baseline_softmax_unet": "#DD8452",
    "ablation_dice_only": "#55A868",
    "ablation_dice_digamma": "#C44E52",
}

# Short, paper-ready labels for legends/axis ticks.
VARIANT_LABELS: Dict[str, str] = {
    "full_edl": "Full EDL (Dice+Digamma+KL)",
    "baseline_softmax_unet": "Baseline (non-EDL)",
    "ablation_dice_only": "Ablation: Dice only",
    "ablation_dice_digamma": "Ablation: Dice+Digamma",
}

# Canonical plotting order -- ablation grid first (weakest to strongest
# EDL variant), baseline last as the non-EDL reference point. Used
# wherever a plotting function needs to decide the order of bars/lines.
VARIANT_ORDER = [
    "ablation_dice_only",
    "ablation_dice_digamma",
    "full_edl",
    "baseline_softmax_unet",
]

FONT_SIZE_TITLE = 13
FONT_SIZE_LABEL = 11
FONT_SIZE_TICK = 9
DPI = 200


def apply_style() -> None:
    """Call once at the top of generate_paper_artifacts.py, before any
    figure is created."""
    plt.rcParams.update({
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": FONT_SIZE_TICK,
        "axes.titlesize": FONT_SIZE_TITLE,
        "axes.labelsize": FONT_SIZE_LABEL,
        "xtick.labelsize": FONT_SIZE_TICK,
        "ytick.labelsize": FONT_SIZE_TICK,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "legend.fontsize": FONT_SIZE_TICK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_figure(fig, out_dir: str | Path, name: str, logger=None) -> Path:
    """Save `fig` as `<out_dir>/<name>.png` and close it. Returns the path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    msg = f"  [figure] Saved: {path}"
    if logger is not None:
        logger.info(msg)
    else:
        print(msg)
    return path


def variant_color(variant: str) -> str:
    """Color for a variant, with a safe fallback for anything unlisted."""
    return VARIANT_COLORS.get(variant, "#888888")


def variant_label(variant: str) -> str:
    return VARIANT_LABELS.get(variant, variant)

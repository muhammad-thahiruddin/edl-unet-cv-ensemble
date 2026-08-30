"""Calibration & uncertainty-distribution plots.

`plot_reliability_diagram` is the plotting half of the notebook's original
`evaluate_calibration` (cell 34) -- pulled out into `viz/` so
`evaluation.calibration_eval.evaluate_calibration` stays plot-free and
testable (it now returns plain numbers/arrays; this module turns them
into figures).

`plot_uncertainty_distributions` is ported as-is from the notebook
(cell 36).
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np


def plot_reliability_diagram(
    ece: float, bin_accs, bin_confs, bin_counts, cfg: dict,
    save_name: str = "calibration", logger=None,
):
    log = logger.info if logger is not None else print
    n_bins = len(bin_accs)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    valid_bins = bin_counts > 0
    ax.bar(
        np.arange(n_bins)[valid_bins] / n_bins + 1 / (2 * n_bins),
        bin_accs[valid_bins],
        width=1 / n_bins, alpha=0.6, label="Accuracy", color="#4C72B0", edgecolor="white",
    )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
    ax.set_xlabel("Confidence", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(f"Reliability Diagram (ECE = {ece:.4f})", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.bar(
        np.arange(n_bins) / n_bins + 1 / (2 * n_bins),
        bin_counts,
        width=1 / n_bins, alpha=0.6, color="#DD8452", edgecolor="white",
    )
    ax.set_xlabel("Confidence", fontsize=12)
    ax.set_ylabel("Pixel Count", fontsize=12)
    ax.set_title("Confidence Histogram", fontsize=13)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(cfg["save_dir"], f"{save_name}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  Saved: {out_path}")
    return out_path


def plot_uncertainty_distributions(
    ood_results: dict, cfg: dict, save_name: str = "uncertainty_dist", logger=None,
):
    """Plot uncertainty distributions for ID vs OOD."""
    log = logger.info if logger is not None else print
    log("\n-- Generating uncertainty distribution plots --")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    labels_edl, data_edl, labels_ens, data_ens = [], [], [], []
    for name, res in ood_results.items():
        if "u_edl" in res:
            labels_edl.append(name)
            data_edl.append(res["u_edl"].flatten())
            labels_ens.append(name)
            data_ens.append(res["u_ens"].flatten())

    n_sub = 100_000
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(labels_edl), 3)))

    for i, (label, vals) in enumerate(zip(labels_edl, data_edl)):
        sub = np.random.choice(vals, min(n_sub, len(vals)), replace=False)
        axes[0].hist(sub, bins=100, alpha=0.5, density=True, label=label, color=colors[i])

    axes[0].set_xlabel("U_EDL (Vacuity)", fontsize=12)
    axes[0].set_ylabel("Density", fontsize=12)
    axes[0].set_title("EDL Uncertainty: ID vs OOD", fontsize=13)
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.3)

    for i, (label, vals) in enumerate(zip(labels_ens, data_ens)):
        sub = np.random.choice(vals, min(n_sub, len(vals)), replace=False)
        axes[1].hist(sub, bins=100, alpha=0.5, density=True, label=label, color=colors[i])

    axes[1].set_xlabel("U_Ens (Variance)", fontsize=12)
    axes[1].set_ylabel("Density", fontsize=12)
    axes[1].set_title("Ensemble Uncertainty: ID vs OOD", fontsize=13)
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(cfg["save_dir"], f"{save_name}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log(f"  Saved: {out_path}")
    return out_path

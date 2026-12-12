"""Fig. 6: OOD detection under Gaussian stress-test, realistic TorchIO MRI artifacts,
and empirical Dirichlet strength/vacuity distribution test of Eq. (9) (R2, R15).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from brain_uq.viz.style import OKABE_ITO, apply_ijist_style, display_method, display_signal


def plot_ood_and_shift(
    gaussian_aurocs: dict[str, dict[str, float]],
    artifact_aurocs: dict[str, dict[str, float]],
    vacuity_regimes: dict[str, dict[str, Any]] | None,
    out_prefix: Path | str,
) -> list[Path]:
    """Plot 2-row 3-panel Fig. 6 sized for true 1:1 IJIST 2-column print legibility."""
    apply_ijist_style()
    has_vac = bool(vacuity_regimes)
    if has_vac:
        fig = plt.figure(figsize=(7.3, 5.4), dpi=300)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.40, wspace=0.28)
        ax0 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])
        ax1 = fig.add_subplot(gs[1, :])
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=300)
        ax2 = None

    # Panel (a): Gaussian noise stress-test AUROC
    for idx, (key, sig_map) in enumerate(gaussian_aurocs.items()):
        xs = sorted([float(s) for s in sig_map.keys()])
        ys = [float(sig_map[f"{x:.2f}"]) for x in xs]
        parts = key.split("::")
        lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax0.plot(xs, ys, marker="o", markersize=3.8, linewidth=1.5, color=OKABE_ITO[idx % len(OKABE_ITO)], label=lbl)
    ax0.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax0.set_xlabel(r"Gaussian Noise $\sigma$ (fraction of 255)")
    ax0.set_ylabel("OOD Detection AUROC")
    ax0.set_ylim(0.45, 1.02)
    ax0.set_title("(a) Gaussian Noise Stress-Test")
    ax0.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.4, loc="lower right")

    # Panel (b) [top-right]: Empirical vacuity shift (whole & predreg) across key regimes
    if vacuity_regimes and ax2 is not None:
        rnames = list(vacuity_regimes.keys())
        x = np.arange(len(rnames))
        w = 0.36
        w_means = [float(vacuity_regimes[r]["u_whole"]["mean"]) for r in rnames]
        w_err = [float(vacuity_regimes[r]["u_whole"].get("iqr", 0.0)) * 0.5 for r in rnames]
        p_means = [float(vacuity_regimes[r]["u_predreg"]["mean"]) for r in rnames]
        p_err = [float(vacuity_regimes[r]["u_predreg"].get("iqr", 0.0)) * 0.5 for r in rnames]
        ax2.bar(x - w / 2, w_means, yerr=w_err, width=w, capsize=2.5, color=OKABE_ITO[0], alpha=0.88, label="Whole slice")
        ax2.bar(x + w / 2, p_means, yerr=p_err, width=w, capsize=2.5, color=OKABE_ITO[1], alpha=0.88, label="Predicted region")
        for i in range(len(rnames)):
            ax2.text(x[i] - w / 2, w_means[i] + w_err[i] + 0.0025, f"{w_means[i]:.3f}", ha="center", va="bottom", fontsize=6.2)
            ax2.text(x[i] + w / 2, p_means[i] + p_err[i] + 0.0025, f"{p_means[i]:.3f}", ha="center", va="bottom", fontsize=6.2)
        ax2.set_xticks(x)
        ax2.set_xticklabels(rnames, fontsize=7.2)
        ax2.set_ylabel(r"Mean Vacuity $u = 2/S$")
        ax2.set_ylim(0.09, 0.242)
        ax2.set_title(r"(b) Empirical Vacuity Shift ($u \ll 1$)")
        ax2.legend(frameon=False, fontsize=6.9, loc="upper left")
        ax2.text(
            0.98,
            0.97,
            "Theoretical OOD limit\n$u \\to 1.0$ not reached",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=6.3,
            color="#444444",
            bbox={"facecolor": "#F5F5F5", "edgecolor": "#CCCCCC", "pad": 2.0},
        )

    # Panel (c) [bottom full-width]: Realistic MRI artifacts, Resolution, & BraTS 2021
    if artifact_aurocs:
        shift_names = list(next(iter(artifact_aurocs.values())).keys())
        x_pos = np.arange(len(shift_names))
        n_m = len(artifact_aurocs)
        width = 0.78 / max(n_m, 1)
        nice_labels = {
            "mri_bias_field_severe": "Bias\n(Sev.)",
            "mri_motion_mild": "Motion\n(Mild)",
            "mri_motion_moderate": "Motion\n(Mod.)",
            "mri_ghosting_severe": "Ghosting\n(Sev.)",
            "mri_spike_severe": "Spike\n(Sev.)",
            "resolution_down_4x": "Res.\n4x Down",
            "brats_flair": "BraTS\nFLAIR",
            "brats_t2": "BraTS\nT2",
        }
        for idx, (key, val_map) in enumerate(artifact_aurocs.items()):
            vals = [float(val_map.get(sn, np.nan)) for sn in shift_names]
            parts = key.split("::")
            lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
            ax1.bar(
                x_pos + (idx - 0.5 * (n_m - 1)) * width,
                vals,
                width=width * 0.90,
                color=OKABE_ITO[idx % len(OKABE_ITO)],
                alpha=0.90,
                label=lbl,
            )
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([nice_labels.get(s, s.replace("mri_", "").replace("_", "\n")) for s in shift_names], fontsize=7.6)
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_ylabel("OOD Detection AUROC")
    ax1.set_ylim(0.35, 0.94)
    ax1.set_title("(c) Realistic MRI Artifacts (TorchIO), Downsampling, and Zero-Shot BraTS 2021 Sequence Shift")
    ax1.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", fontsize=7.1, ncol=2, loc="upper left")

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved

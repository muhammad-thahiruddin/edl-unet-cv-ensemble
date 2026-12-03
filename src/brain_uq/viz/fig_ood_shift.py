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
    strength_vacuity_summary: dict[str, Any] | None,
    out_prefix: Path | str,
) -> list[Path]:
    """Plot multi-panel Fig. 6 with clean labels (no raw code identifiers)."""
    apply_ijist_style()
    n_panels = 3 if strength_vacuity_summary else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(3.6 * n_panels, 3.2), dpi=300)

    # Panel (a): Gaussian noise stress-test AUROC
    ax0 = axes[0]
    for idx, (key, sig_map) in enumerate(gaussian_aurocs.items()):
        xs = sorted([float(s) for s in sig_map.keys()])
        ys = [float(sig_map[f"{x:.2f}"]) for x in xs]
        parts = key.split("::")
        lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
        ax0.plot(xs, ys, marker="o", linewidth=1.5, color=OKABE_ITO[idx % len(OKABE_ITO)], label=lbl)
    ax0.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax0.set_xlabel("Gaussian Noise sigma (fraction of 255)")
    ax0.set_ylabel("OOD Detection AUROC")
    ax0.set_ylim(0.45, 1.02)
    ax0.set_title("(a) Gaussian Noise Stress-Test")
    ax0.legend(frameon=False, fontsize=6.8, loc="lower right")

    # Panel (b): Realistic MRI artifacts (grouped bars across mild/moderate/severe)
    ax1 = axes[1]
    if artifact_aurocs:
        shift_names = list(next(iter(artifact_aurocs.values())).keys())
        x_pos = np.arange(len(shift_names))
        n_m = len(artifact_aurocs)
        width = 0.8 / max(n_m, 1)
        for idx, (key, val_map) in enumerate(artifact_aurocs.items()):
            vals = [float(val_map.get(sn, np.nan)) for sn in shift_names]
            parts = key.split("::")
            lbl = f"{display_method(parts[0])} ({display_signal(parts[1])})" if len(parts) == 2 else display_method(key)
            ax1.bar(x_pos + (idx - 0.5 * (n_m - 1)) * width, vals, width=width * 0.9, color=OKABE_ITO[idx % len(OKABE_ITO)], label=lbl)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([s.replace("mri_", "").replace("_", "\n") for s in shift_names], fontsize=6.5)
    ax1.axhline(0.5, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_ylabel("OOD Detection AUROC")
    ax1.set_ylim(0.45, 1.02)
    ax1.set_title("(b) Realistic MRI Artifacts")

    # Panel (c): Empirical Eq. (9) check (mean/IQR of vacuity u on clean vs shifted)
    if strength_vacuity_summary is not None and n_panels == 3:
        ax2 = axes[2]
        cats = ["Clean\n(whole)", "Shifted\n(whole)", "Clean\n(predreg)", "Shifted\n(predreg)"]
        keys = ["clean_u_whole", "shifted_u_whole", "clean_u_predreg", "shifted_u_predreg"]
        means = [float(strength_vacuity_summary.get(k, {}).get("mean", np.nan)) for k in keys]
        iqrs = [float(strength_vacuity_summary.get(k, {}).get("iqr", 0.0)) * 0.5 for k in keys]
        ax2.bar(np.arange(len(cats)), means, yerr=iqrs, capsize=3, color=[OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[0], OKABE_ITO[1]], alpha=0.85)
        ax2.set_xticks(np.arange(len(cats)))
        ax2.set_xticklabels(cats, fontsize=7.5)
        ax2.set_ylabel("Mean Vacuity u = 2 / S")
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("(c) Empirical Vacuity Shift (Eq. 9)")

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

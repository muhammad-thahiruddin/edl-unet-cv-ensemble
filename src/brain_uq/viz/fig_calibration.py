"""Fig. 4: 10-bin reliability diagram on [0.5, 1.0] over fixed M_ROI with log bin-count histogram (R2, R12)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from brain_uq.viz.style import OKABE_ITO, apply_ijist_style, display_method


def plot_calibration_reliability(
    calibration_results: dict[str, dict[str, Any]],
    out_prefix: Path | str,
    region: str = "roi",
) -> list[Path]:
    """Render reliability curves on [0.5, 1.0] (10 uniform bins, 0 empty bins) + log sample-count panel."""
    apply_ijist_style()
    fig, (ax_rel, ax_cnt) = plt.subplots(
        2,
        1,
        figsize=(6.8, 4.8),
        dpi=300,
        sharex=True,
        layout="constrained",
        gridspec_kw={"height_ratios": [2.6, 1.0]},
    )

    ax_rel.plot([0.5, 1.0], [0.5, 1.0], "k--", linewidth=1.1, label="Perfect calibration")

    variants = list(calibration_results.keys())
    n_v = max(len(variants), 1)
    bar_w = 0.042 / n_v

    for idx, variant in enumerate(variants):
        res = calibration_results[variant]
        tbl = res.get(f"bins_{region}") or res.get("bins_roi") or res.get("bins_global")
        if not tbl:
            continue
        centers = np.asarray(tbl["bin_centers"], dtype=np.float64)
        conf = np.array([np.nan if x is None else float(x) for x in tbl["bin_mean_conf"]])
        acc = np.array([np.nan if x is None else float(x) for x in tbl["bin_mean_acc"]])
        cnt = np.asarray(tbl["bin_counts"], dtype=np.float64)
        ece_val = res.get(f"ece_{region}", float("nan"))
        brier_val = res.get(f"brier_{region}", float("nan"))
        color = OKABE_ITO[idx % len(OKABE_ITO)]

        lbl = f"{display_method(variant)} (ECE={ece_val:.4f}, Brier={brier_val:.4f})"
        valid = np.isfinite(conf) & np.isfinite(acc)
        ax_rel.plot(conf[valid], acc[valid], marker="o", markersize=4.0, linewidth=1.6, color=color, label=lbl)

        offset = (idx - 0.5 * (n_v - 1)) * bar_w
        ax_cnt.bar(centers + offset, np.maximum(cnt, 1.0), width=bar_w * 0.9, color=color, alpha=0.75)

    ax_rel.set_ylabel("Empirical Accuracy")
    ax_rel.set_xlim(0.5, 1.0)
    ax_rel.set_ylim(0.45, 1.02)
    ax_rel.set_title(r"Reliability Diagram on Fixed Dilated-GT ROI ($\mathcal{M}_{\mathrm{ROI}}$, 10 bins on $[0.5, 1.0]$)")
    ax_rel.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper left", fontsize=7.1)

    ax_cnt.set_yscale("log")
    ax_cnt.set_xlabel("Predicted Confidence")
    ax_cnt.set_ylabel("Pixels / Bin (log)")
    ax_cnt.set_xticks(np.linspace(0.5, 1.0, 11))

    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in (".png", ".pdf"):
        out = prefix.with_suffix(ext)
        fig.savefig(out, bbox_inches="tight")
        saved.append(out)
    plt.close(fig)
    return saved

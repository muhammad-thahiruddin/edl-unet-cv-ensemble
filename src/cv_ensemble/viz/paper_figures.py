"""Paper-ready figures for `scripts/generate_paper_artifacts.py`.

Every function here takes already-computed results (from `evaluation.*`
called directly, not through `evaluate_all.py`'s `_json_safe` summarizer)
and produces ONE consistently-styled PNG via `viz.paper_style`. None of
these functions run a model or touch a checkpoint -- they are pure
plotting, so they can be re-run cheaply to tweak styling without redoing
any inference.

Design choice: functions that naturally have more "lines" than there are
model variants (AUROC-vs-noise, rejection curves -- a variant can
contribute TWO uncertainty signals, U_EDL and U_Ens) take a generic
`series: Dict[str, ...]` mapping a DISPLAY LABEL to its data, built by the
orchestration script -- this keeps the plotting functions themselves
variant-agnostic rather than hard-coding which variant has which signal.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .paper_style import (
    VARIANT_ORDER,
    save_figure,
    variant_color,
    variant_label,
)


def _normalize_variant_text(s: str) -> str:
    """'Full EDL (U_EDL)' -> 'full edl'; 'full_edl' -> 'full edl'.
    Strips any '(...)' suffix and normalizes underscores/case, so a raw
    variant key and its human-readable `variant_label()` form both reduce
    to the same string for comparison.
    """
    return s.lower().replace("_", " ").split("(")[0].strip()


def _series_color(label: str, fallback_index: int) -> str:
    """Color for a free-form series label like 'Full EDL (U_EDL)' or
    'baseline_softmax_unet (1-confidence)' -- matches the part of the
    label before any '(' against known variant keys/labels (exact match
    after normalization, NOT `startswith`, which previously failed to
    match e.g. 'Full EDL (U_EDL)' against variant_label('full_edl') ==
    'Full EDL (Dice+Digamma+KL)' and silently fell through to a fallback
    color that happened to collide with another variant's real color).
    Falls back to a small fixed palette, cycled by `fallback_index`, only
    for labels that don't correspond to any known variant at all.
    """
    label_norm = _normalize_variant_text(label)
    for variant in VARIANT_ORDER:
        if label_norm in (_normalize_variant_text(variant), _normalize_variant_text(variant_label(variant))):
            return variant_color(variant)
    fallback_palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"]
    return fallback_palette[fallback_index % len(fallback_palette)]


def _series_linestyle(label: str) -> str:
    """When a single variant contributes multiple lines (e.g. a variant's
    U_EDL and U_Ens signals both plotted), `_series_color` intentionally
    gives them the SAME color (they're the same model) -- so linestyle is
    what keeps them visually distinguishable. Detected from the signal
    name commonly present in parentheses at the end of the label, e.g.
    'Full EDL (U_Ens)' -> dashed. Falls back to solid for anything else
    (including single-signal variants, where this doesn't matter).
    """
    label_lower = label.lower()
    if "ens" in label_lower:
        return "--"
    if "confidence" in label_lower:
        return ":"
    return "-"


def plot_training_curves_overlay(
    histories: Dict[str, List[pd.DataFrame]], out_dir, logger=None,
) -> Path:
    """Overlay mean (+/- SD band across folds) training loss and
    validation Dice for every variant on one pair of panels.

    Parameters
    ----------
    histories: variant -> list of per-fold history DataFrames (i.e. the
        contents of each `fold_*_history.csv`, one list entry per fold).
        Folds may have different lengths (early stopping) -- handled by
        aligning on `epoch` and averaging only over folds that reached it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for i, variant in enumerate(v for v in VARIANT_ORDER if v in histories):
        fold_dfs = histories[variant]
        color = variant_color(variant)
        label = variant_label(variant)

        # Align folds on epoch -> one column per fold, NaN past that
        # fold's early-stopping point, then mean/std ignoring NaN.
        loss_wide = pd.concat(
            [df.set_index("epoch")["train_loss_total"].rename(f"fold{j}")
             for j, df in enumerate(fold_dfs)],
            axis=1,
        )
        dice_wide = pd.concat(
            [df.set_index("epoch")["val_metric_dice"].rename(f"fold{j}")
             for j, df in enumerate(fold_dfs)],
            axis=1,
        )

        axes[0].plot(loss_wide.index, loss_wide.mean(axis=1), color=color, label=label, linewidth=1.8)
        axes[1].plot(dice_wide.index, dice_wide.mean(axis=1), color=color, label=label, linewidth=1.8)
        dice_std = dice_wide.std(axis=1)
        axes[1].fill_between(
            dice_wide.index, dice_wide.mean(axis=1) - dice_std, dice_wide.mean(axis=1) + dice_std,
            color=color, alpha=0.15,
        )

    axes[0].set_title("Training Loss (mean across folds)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total loss")
    axes[0].legend()

    axes[1].set_title("Validation Dice (mean \u00b1 SD across folds)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].legend()

    fig.suptitle("Training Convergence Across Model Variants", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_training_curves_overlay", logger)


def plot_accuracy_comparison(
    id_results: Dict[str, dict], out_dir, logger=None,
) -> Path:
    """Grouped bar chart: per-image mean Dice (+/- SD) for single-best and
    ensemble, one group per variant.

    Parameters
    ----------
    id_results: variant -> the dict returned by `evaluation.in_distribution
        .evaluate_id` (must contain "single_best" and "ensemble", each with
        "per_image_mean"/"per_image_std").
    """
    variants = [v for v in VARIANT_ORDER if v in id_results]
    x = np.arange(len(variants))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))

    sb_means = [id_results[v]["single_best"]["per_image_mean"]["dice"] for v in variants]
    sb_stds = [id_results[v]["single_best"]["per_image_std"]["dice"] for v in variants]
    ens_means = [id_results[v]["ensemble"]["per_image_mean"]["dice"] for v in variants]
    ens_stds = [id_results[v]["ensemble"]["per_image_std"]["dice"] for v in variants]

    ax.bar(x - width / 2, sb_means, width, yerr=sb_stds, capsize=4,
           label="Single-best fold", color=[variant_color(v) for v in variants], alpha=0.55)
    ax.bar(x + width / 2, ens_means, width, yerr=ens_stds, capsize=4,
           label="5-fold ensemble", color=[variant_color(v) for v in variants], alpha=1.0)

    ax.set_xticks(x)
    ax.set_xticklabels([variant_label(v) for v in variants], rotation=15, ha="right")
    ax.set_ylabel("Per-image Dice (test set)")
    ax.set_title("Test-Set Accuracy Across Model Variants", fontweight="bold")
    ax.legend()

    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_accuracy_comparison", logger)


def plot_auroc_vs_noise(
    series: Dict[str, Dict[float, float]], out_dir, logger=None,
) -> Path:
    """Line plot: AUROC (uncertainty-as-OOD-detector) vs. Gaussian noise
    level, one line per entry in `series`.

    Parameters
    ----------
    series: display label -> {noise_level: auroc}, e.g.
        {"Full EDL (U_EDL)": {0.05: 0.53, 0.10: 0.59, ...}, ...}
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for i, (label, points) in enumerate(series.items()):
        levels = sorted(points.keys())
        values = [points[lv] for lv in levels]
        ax.plot(levels, values, marker="o", color=_series_color(label, i),
                 linestyle=_series_linestyle(label), label=label, linewidth=1.8)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (AUROC=0.5)")
    ax.set_xlabel("Gaussian noise level (std, fraction of 255)")
    ax.set_ylabel("AUROC (ID vs. OOD)")
    ax.set_title("Out-of-Distribution Detection vs. Corruption Severity", fontweight="bold")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=8)

    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_auroc_vs_noise", logger)


def plot_rejection_curves(
    series: Dict[str, List[dict]], out_dir, logger=None,
) -> Path:
    """Line plot: Dice vs. coverage as increasingly-uncertain pixels are
    rejected, one line per entry in `series`.

    Parameters
    ----------
    series: display label -> list of {"reject_pct", "coverage", "dice"}
        dicts (i.e. exactly what `evaluation.ood._rejection_analysis`
        returns -- e.g. `ood_results["id"]["rejection_u_edl"]`).
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for i, (label, rows) in enumerate(series.items()):
        coverage = [r["coverage"] for r in rows]
        dice = [r["dice"] for r in rows]
        ax.plot(coverage, dice, marker="o", color=_series_color(label, i),
                 linestyle=_series_linestyle(label), label=label, linewidth=1.8)

    ax.set_xlabel("Coverage (fraction retained)")
    ax.set_ylabel("Dice (retained subset)")
    ax.set_title("Uncertainty-Guided Rejection", fontweight="bold")
    ax.legend(fontsize=8)
    ax.invert_xaxis()  # coverage decreases left-to-right as more gets rejected, reads naturally

    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_rejection_curves", logger)


def plot_reliability_diagrams(
    cal_results: Dict[str, dict], out_dir, logger=None,
) -> Path:
    """Small-multiples reliability diagram, one panel per variant.

    Parameters
    ----------
    cal_results: variant -> the dict returned by
        `evaluation.calibration_eval.evaluate_calibration` (must contain
        "ece", "bin_accs", "bin_confs", "bin_counts" as full arrays --
        i.e. call it directly, NOT through `evaluate_all.py`, which
        summarizes those arrays away before writing the JSON manifest).
    """
    variants = [v for v in VARIANT_ORDER if v in cal_results]
    n = len(variants)
    # Extra height (5.2 vs 4.5) and a reserved top margin (rect=) so the
    # 2-line per-panel titles (variant name + ECE) never collide with
    # fig.suptitle() -- tight_layout() alone does not account for
    # suptitle space, which is what caused the overlap seen in testing.
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5.2), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, variant in zip(axes, variants):
        cal = cal_results[variant]
        bin_accs = np.asarray(cal["bin_accs"])
        bin_confs = np.asarray(cal["bin_confs"])
        bin_counts = np.asarray(cal["bin_counts"])
        n_bins = len(bin_accs)
        valid = bin_counts > 0

        ax.bar(
            np.arange(n_bins)[valid] / n_bins + 1 / (2 * n_bins), bin_accs[valid],
            width=1 / n_bins, color=variant_color(variant), alpha=0.7, edgecolor="white",
        )
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1)
        ax.set_title(f"{variant_label(variant)}\nECE={cal['ece']:.4f}", fontsize=10)
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")

    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Reliability Diagrams Across Model Variants", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    return save_figure(fig, out_dir, "fig_reliability_diagrams", logger)


def plot_uncertainty_distributions(
    id_vs_ood: Dict[str, Dict[str, np.ndarray]], out_dir, signal_name: str, logger=None,
) -> Path:
    """Small-multiples histogram of ID vs. (highest-severity) OOD
    uncertainty, one panel per variant.

    Parameters
    ----------
    id_vs_ood: variant -> {"id": array, "ood": array} of per-pixel (or
        per-image) uncertainty/confidence-based-score values.
    signal_name: used in the title/filename only (e.g. "U_EDL",
        "1-confidence") -- lets this same function serve both the genuine
        EDL variants and the confidence-based baseline analysis.
    """
    variants = [v for v in VARIANT_ORDER if v in id_vs_ood]
    n = len(variants)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    n_sub = 100_000
    rng = np.random.RandomState(42)
    for ax, variant in zip(axes, variants):
        id_vals = id_vs_ood[variant]["id"].ravel()
        ood_vals = id_vs_ood[variant]["ood"].ravel()
        id_sub = rng.choice(id_vals, min(n_sub, len(id_vals)), replace=False)
        ood_sub = rng.choice(ood_vals, min(n_sub, len(ood_vals)), replace=False)

        ax.hist(id_sub, bins=80, density=True, alpha=0.6, label="ID (test set)", color="#4C72B0")
        ax.hist(ood_sub, bins=80, density=True, alpha=0.6, label="OOD (highest noise)", color="#C44E52")
        ax.set_title(variant_label(variant), fontsize=10)
        ax.set_xlabel(signal_name)
        ax.legend(fontsize=7)

    axes[0].set_ylabel("Density")
    fig.suptitle(f"{signal_name}: In-Distribution vs. Out-of-Distribution", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, out_dir, f"fig_uncertainty_distribution_{signal_name.lower().replace(' ', '_')}", logger)


def plot_cross_plane_heatmap(
    cross_results: dict, out_dir, logger=None, variant_name: str = "full_edl",
) -> Path:
    """Heatmap of the source-plane x target-plane Dice matrix.

    Parameters
    ----------
    cross_results: the dict returned by `evaluation.cross_plane
        .evaluate_cross_plane` / `evaluate_cross_plane_from_checkpoints`
        (source_plane -> target_plane -> {"dice_mean", "dice_std", ...}).
    """
    planes = sorted(cross_results.keys())
    matrix = np.array([
        [cross_results[sp][tp]["dice_mean"] for tp in planes] for sp in planes
    ])

    fig, ax = plt.subplots(figsize=(6, 5.5))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=matrix.min() - 0.02, vmax=matrix.max() + 0.01)

    for i, sp in enumerate(planes):
        for j, tp in enumerate(planes):
            cell = cross_results[sp][tp]
            ax.text(j, i, f"{cell['dice_mean']:.3f}\n\u00b1{cell['dice_std']:.3f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if matrix[i, j] < matrix.mean() else "black")

    ax.set_xticks(range(len(planes)))
    ax.set_xticklabels([p.upper() for p in planes])
    ax.set_yticks(range(len(planes)))
    ax.set_yticklabels([p.upper() for p in planes])
    ax.set_xlabel("Target plane (test)")
    ax.set_ylabel("Source plane (train)")
    ax.set_title(f"Cross-Plane Generalization -- {variant_label(variant_name)}", fontweight="bold")
    fig.colorbar(im, ax=ax, label="Dice", fraction=0.046, pad=0.04)

    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_cross_plane_heatmap", logger)


def plot_reliability_diagrams_tumor_region(
    cal_results: Dict[str, dict], out_dir, logger=None,
) -> Path:
    """Small-multiples reliability diagram restricted to the Tumor Region
    (ground-truth tumor OR predicted tumor, M_tumor = gt==1 | pred==1).
    """
    variants = [v for v in VARIANT_ORDER if v in cal_results and "bin_accs_tumor" in cal_results[v]]
    n = len(variants)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 5.2), sharey=True)
    if n == 1:
        axes = [axes]

    for ax, variant in zip(axes, variants):
        cal = cal_results[variant]
        bin_accs = np.asarray(cal["bin_accs_tumor"])
        bin_confs = np.asarray(cal["bin_confs_tumor"])
        bin_counts = np.asarray(cal["bin_counts_tumor"])
        n_bins = len(bin_accs)
        valid = bin_counts > 0

        ax.bar(
            np.arange(n_bins)[valid] / n_bins + 1 / (2 * n_bins), bin_accs[valid],
            width=1 / n_bins, color=variant_color(variant), alpha=0.7, edgecolor="white",
        )
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, linewidth=1)
        ece_tr = cal.get("ece_tumor_region", float("nan"))
        ax.set_title(f"{variant_label(variant)}\nTumor Region ECE={ece_tr:.4f}", fontsize=10)
        ax.set_xlabel("Confidence")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")

    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Reliability Diagrams in Tumor Region (Union: GT \u222a Pred)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    return save_figure(fig, out_dir, "fig_reliability_diagrams_tumor_region", logger)


def plot_ece_comparison_global_vs_tumor(
    cal_results: Dict[str, dict], out_dir, logger=None,
) -> Path:
    """Grouped bar chart comparing Global ECE vs Tumor Region ECE across variants."""
    variants = [v for v in VARIANT_ORDER if v in cal_results]
    n = len(variants)
    labels = [variant_label(v) for v in variants]
    ece_global = [float(cal_results[v].get("ece", 0.0)) for v in variants]
    ece_tumor = [float(cal_results[v].get("ece_tumor_region", 0.0)) for v in variants]

    fig, ax = plt.subplots(figsize=(max(8, 2.2 * n), 5.5))
    x = np.arange(n)
    width = 0.35

    rects1 = ax.bar(x - width/2, ece_global, width, label="Global ECE (Whole Slice)", color="#4C72B0", alpha=0.85)
    rects2 = ax.bar(x + width/2, ece_tumor, width, label="Tumor Region ECE (GT \u222a Pred)", color="#DD8452", alpha=0.85)

    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title("Expected Calibration Error: Global vs. Tumor Region", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.legend(fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.4f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.4f}",
                    xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    y_max = max(max(ece_global), max(ece_tumor)) if ece_global and ece_tumor else 0.1
    ax.set_ylim(0, max(0.01, y_max * 1.2))
    fig.tight_layout()
    return save_figure(fig, out_dir, "fig_ece_comparison_global_vs_tumor", logger)


def plot_uncertainty_distributions_tumor_region(
    id_vs_ood: Dict[str, Dict[str, np.ndarray]],
    tumor_masks: Dict[str, np.ndarray],
    out_dir, signal_name: str, logger=None,
) -> Path:
    """Small-multiples histogram of ID vs. OOD uncertainty RESTRICTED to
    the Tumor Region (gt==1 | pred==1), removing background dominance.
    """
    variants = [v for v in VARIANT_ORDER if v in id_vs_ood and v in tumor_masks]
    n = len(variants)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    n_sub = 100_000
    rng = np.random.RandomState(42)
    for ax, variant in zip(axes, variants):
        mask = tumor_masks[variant].ravel()
        id_vals = id_vs_ood[variant]["id"].ravel()
        ood_vals = id_vs_ood[variant]["ood"].ravel()

        if mask.sum() > 0:
            id_vals_tr = id_vals[mask]
            ood_vals_tr = ood_vals[mask]
        else:
            id_vals_tr = id_vals
            ood_vals_tr = ood_vals

        id_sub = rng.choice(id_vals_tr, min(n_sub, len(id_vals_tr)), replace=False)
        ood_sub = rng.choice(ood_vals_tr, min(n_sub, len(ood_vals_tr)), replace=False)

        ax.hist(id_sub, bins=80, density=True, alpha=0.6, label="ID (test set)", color="#4C72B0")
        ax.hist(ood_sub, bins=80, density=True, alpha=0.6, label="OOD (highest noise)", color="#C44E52")
        ax.set_title(f"{variant_label(variant)}\n(Tumor Region)", fontsize=10)
        ax.set_xlabel(signal_name)
        ax.legend(fontsize=7)

    axes[0].set_ylabel("Density")
    fig.suptitle(f"{signal_name} (Tumor Region): In-Distribution vs. Out-of-Distribution", fontweight="bold")
    fig.tight_layout()
    return save_figure(fig, out_dir, f"fig_uncertainty_distribution_tumor_{signal_name.lower().replace(' ', '_')}", logger)


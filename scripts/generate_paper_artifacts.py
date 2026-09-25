#!/usr/bin/env python
"""Regenerate EVERY paper table/figure from a PREVIOUS session's already-
trained checkpoints -- inference only, no retraining, no `train_fold`
call anywhere in this script.

Reads checkpoints + fold_*_history.csv for all four model variants
(full_edl, baseline_softmax_unet, ablation_dice_only, ablation_dice_digamma)
from `--prev-outputs-dir`, re-runs ID/calibration/OOD evaluation directly
against them (getting back FULL raw arrays this time, not the summarized
{mean,std,shape} that `evaluate_all.py` writes to JSON), and produces:

  - Table 1: per-fold CV Dice/IoU/Precision/Recall, all 4 variants
  - Table 2: single-best vs ensemble + significance, all 4 variants
  - Table 3: test-set accuracy parity across variants (the gap flagged in
    the outline discussion -- previously only full_edl had a test-set
    number)
  - Table 4: cross-plane generalization matrix (full_edl only, from
    EXISTING cross_ax/co/sa checkpoints via
    evaluation.cross_plane.evaluate_cross_plane_from_checkpoints)
  - Table 5: OOD Dice degradation + AUROC, all 4 variants (baseline via
    confidence-based scores, since its U_EDL/U_Ens are zero placeholders)
  - Table 6: ECE + 3-tier correlation, all 4 variants
  - Table 7: uncertainty-guided rejection curve (full_edl)
  - 7 consistently-styled figures (see viz/paper_figures.py)

Usage (Kaggle):
    python scripts/generate_paper_artifacts.py \\
        --prev-outputs-dir /kaggle/input/notebooks/muhammadthahiruddin/edl-unet-cv-ensemble/edl-unet-cv-ensemble/outputs/runs \\
        --cache-in-ram
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from cv_ensemble.config import load_config
from cv_ensemble.data.dataset import BRISCDataset, build_image_cache
from cv_ensemble.data.parsing import build_dataset_df
from cv_ensemble.data.transforms import get_val_transforms
from cv_ensemble.evaluation.calibration_eval import evaluate_calibration, evaluate_calibration_from_arrays
from cv_ensemble.evaluation.cross_plane import evaluate_cross_plane_from_checkpoints
from cv_ensemble.evaluation.in_distribution import evaluate_id
from cv_ensemble.evaluation.ood import create_noisy_ood_loader, evaluate_ood
from cv_ensemble.inference.ensemble import infer_ensemble_on_loader, load_all_fold_models
from cv_ensemble.metrics.segmentation import pooled_metrics
from cv_ensemble.metrics.uncertainty import (
    auroc_ood,
    confidence_based_ood_scores,
    image_level_rejection_analysis,
)
from cv_ensemble.utils.cpu_limits import limit_cpu_threads
from cv_ensemble.utils.dataloader import make_dataloader, warn_cache_in_ram_with_workers
from cv_ensemble.utils.logging import get_logger, log_at
from cv_ensemble.utils.seeding import seed_everything
from cv_ensemble.viz import paper_style
from cv_ensemble.viz.paper_figures import (
    plot_accuracy_comparison,
    plot_auroc_vs_noise,
    plot_cross_plane_heatmap,
    plot_reliability_diagrams,
    plot_reliability_diagrams_tumor_region,
    plot_ece_comparison_global_vs_tumor,
    plot_rejection_curves,
    plot_training_curves_overlay,
    plot_uncertainty_distributions,
    plot_uncertainty_distributions_tumor_region,
)

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

# variant -> its config file. This is the single place that maps a
# variant name to how it's trained -- everything else in this script
# loops over VARIANT_CONFIGS.keys().
VARIANT_CONFIGS = {
    "full_edl": "base.yaml",
    "baseline_softmax_unet": "baseline_softmax_unet.yaml",
    "ablation_dice_only": "ablation_dice_only.yaml",
    "ablation_dice_digamma": "ablation_dice_digamma.yaml",
}


def load_variant_cfg(variant: str, prev_outputs_dir: str) -> dict:
    """Load `variant`'s config, but point `save_dir` at the PREVIOUS
    session's checkpoint folder (`<prev_outputs_dir>/<variant>`) instead
    of wherever the current session's `configs/*.yaml` would normally
    write to -- this is what makes every `load_fold_model`/
    `load_all_fold_models` call in this script find the old checkpoints.
    """
    cfg = load_config(CONFIGS_DIR / VARIANT_CONFIGS[variant])
    cfg["save_dir"] = os.path.join(prev_outputs_dir, variant)
    return cfg


def load_fold_histories(variant: str, prev_outputs_dir: str, n_folds: int = 5) -> List[pd.DataFrame]:
    """Read all fold_*_history.csv for `variant` from the previous
    session's output directory. Pure file I/O, no model involved."""
    variant_dir = Path(prev_outputs_dir) / variant
    dfs = []
    for fold_idx in range(n_folds):
        path = variant_dir / f"fold_{fold_idx}_history.csv"
        if path.exists():
            dfs.append(pd.read_csv(path))
    return dfs


def get_or_run_test_inference(
    variant: str,
    cfg: dict,
    test_loader,
    test_df: pd.DataFrame,
    device: torch.device,
    cache_dir: Path,
    force_reinfer: bool = False,
    logger=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Get ensemble predictions, mean_prob, u_edl, u_ens, and targets for `variant`.
    Loads from compressed .npz cache if available, otherwise runs ensemble inference
    and saves to cache.
    """
    cache_path = cache_dir / f"test_inference_{variant}.npz"
    if cache_path.exists() and not force_reinfer:
        log_at(logger, "essential", f"  [Cache HIT] Loading test inference from {cache_path}")
        data = np.load(cache_path)
        preds = data["preds"].astype(np.uint8)
        mean_prob = data["mean_prob"].astype(np.float32)
        u_edl = data["u_edl"].astype(np.float32)
        u_ens = data["u_ens"].astype(np.float32)
        targets = data["targets"].astype(np.uint8)
        return preds, mean_prob, u_edl, u_ens, targets

    log_at(logger, "essential", f"  [Cache MISS] Running ensemble inference on test set for {variant}...")
    models = load_all_fold_models(cfg, device, logger)
    preds, u_edl, u_ens, mean_prob = infer_ensemble_on_loader(models, test_loader)
    from cv_ensemble.evaluation.in_distribution import _load_targets
    targets = _load_targets(test_df, cfg["img_size"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        preds=preds.astype(np.uint8),
        mean_prob=mean_prob.astype(np.float16),
        u_edl=u_edl.astype(np.float32),
        u_ens=u_ens.astype(np.float32),
        targets=targets.astype(np.uint8),
    )
    log_at(logger, "essential", f"  Saved test inference cache: {cache_path} ({cache_path.stat().st_size / (1024*1024):.1f} MB)")

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return preds, mean_prob, u_edl, u_ens, targets


def evaluate_ood_confidence_based(
    cfg: dict, test_df: pd.DataFrame, device: torch.device, image_cache=None, logger=None,
    precomputed_id: Tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict:
    """OOD analysis for a model with NO genuine uncertainty head (i.e.
    BaselineUNet, whose `.predict()` returns a zero U_EDL/U_Ens
    placeholder -- see models.baseline_unet docstring). Mirrors
    `evaluation.ood.evaluate_ood`'s noise-based strategy and rejection
    analysis, but scores images by `confidence_based_ood_scores` (1 - max
    softmax probability) instead of a real uncertainty signal.

    This is deliberately a standalone helper here rather than added to
    the core `evaluation.ood` module -- it's specific to comparing a
    non-evidential baseline's OOD robustness for this paper-artifact
    analysis, not a general-purpose evaluation primitive.
    """
    log_at(logger, "essential", "\n  [confidence-based OOD] baseline_softmax_unet")

    models = load_all_fold_models(cfg, device, logger)

    if precomputed_id is not None:
        id_preds, id_mean_prob, id_targets = precomputed_id
    else:
        test_ds = BRISCDataset(test_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
        test_loader = make_dataloader(test_ds, cfg, shuffle=False)
        id_preds, _u_edl, _u_ens, id_mean_prob = infer_ensemble_on_loader(models, test_loader)
        from cv_ensemble.evaluation.in_distribution import _load_targets
        id_targets = _load_targets(test_df, cfg["img_size"])

    id_conf_scores = confidence_based_ood_scores(id_mean_prob)  # (N, H, W)
    id_metrics = pooled_metrics(id_preds, id_targets)

    results = {"id": {"metrics": id_metrics, "confidence_score": id_conf_scores}}

    noise_loaders = create_noisy_ood_loader(test_df, cfg)
    for noise_name, noise_loader in noise_loaders.items():
        preds, _u_edl, _u_ens, mean_prob = infer_ensemble_on_loader(models, noise_loader)
        conf_scores = confidence_based_ood_scores(mean_prob)
        metrics = pooled_metrics(preds, id_targets)
        auroc = auroc_ood(
            id_conf_scores.reshape(len(id_conf_scores), -1).mean(axis=1),
            conf_scores.reshape(len(conf_scores), -1).mean(axis=1),
        )
        results[noise_name] = {"metrics": metrics, "confidence_score": conf_scores, "auroc": auroc}
        log_at(logger, "info", f"    {noise_name}: Dice={metrics['dice']:.4f} | AUROC={auroc['auroc']:.4f}")

    # Rejection curve, same thresholds convention as evaluation.ood._rejection_analysis
    thresholds = cfg.get("rejection_thresholds", [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    rows = []
    for thresh_pct in thresholds:
        unc_thresh = np.percentile(id_conf_scores, (1 - thresh_pct) * 100)
        keep_mask = id_conf_scores <= unc_thresh
        if keep_mask.sum() == 0:
            continue
        kept_preds = id_preds[keep_mask]
        kept_targets = id_targets[keep_mask]
        tp = ((kept_preds == 1) & (kept_targets == 1)).sum()
        fp = ((kept_preds == 1) & (kept_targets == 0)).sum()
        fn = ((kept_preds == 0) & (kept_targets == 1)).sum()
        dice = float((2 * tp) / (2 * tp + fp + fn + 1e-8))
        rows.append({"reject_pct": thresh_pct, "coverage": float(keep_mask.mean()), "dice": dice})
    results["id"]["rejection_confidence"] = rows
    results["id"]["rejection_image_confidence"] = image_level_rejection_analysis(
        id_preds, id_targets, id_conf_scores, "1-confidence", thresholds, logger
    )

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prev-outputs-dir", required=True,
        help="Path to the previous session's outputs/runs directory (contains "
             "full_edl/, baseline_softmax_unet/, ablation_dice_only/, "
             "ablation_dice_digamma/ subfolders with checkpoints + history CSVs).",
    )
    parser.add_argument("--out-dir", default="paper_artifacts", help="Where to write tables/figures.")
    parser.add_argument("--inference-cache-dir", default=None,
                        help="Where to read/save .npz inference caches (defaults to <out_dir>/inference_cache).")
    parser.add_argument("--force-reinfer", action="store_true",
                        help="Force re-running inference even if .npz cache exists.")
    parser.add_argument("--gpu", type=int, default=None, metavar="N")
    parser.add_argument("--cache-in-ram", action="store_true")
    parser.add_argument("--log-level", choices=["minimal", "normal", "full"], default="normal")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.inference_cache_dir) if args.inference_cache_dir else (out_dir / "inference_cache")
    logger = get_logger("paper_artifacts", log_dir=out_dir / "logs", verbosity=args.log_level)

    seed_everything(42)
    limit_cpu_threads(max(1, os.cpu_count() or 1))
    paper_style.apply_style()

    device = torch.device(f"cuda:{args.gpu}" if args.gpu is not None else
                           ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.essential(f"Device: {device} | prev_outputs_dir: {args.prev_outputs_dir} | cache_dir: {cache_dir}")

    # Test set + optional shared RAM cache (built once, reused by every
    # variant's evaluation below -- see data.dataset.build_image_cache).
    base_cfg = load_config(CONFIGS_DIR / "base.yaml")
    test_df = build_dataset_df(base_cfg["test_img_dir"], base_cfg["test_mask_dir"], logger)
    image_cache = None
    if args.cache_in_ram:
        image_cache = build_image_cache(test_df, base_cfg["img_size"], logger)
    warn_cache_in_ram_with_workers(args.cache_in_ram, base_cfg, logger)

    variants = list(VARIANT_CONFIGS.keys())
    id_results: Dict[str, dict] = {}
    cal_results: Dict[str, dict] = {}
    ood_results: Dict[str, dict] = {}
    histories: Dict[str, List[pd.DataFrame]] = {}
    tumor_masks: Dict[str, np.ndarray] = {}

    for variant in variants:
        logger.essential(f"\n{'#'*70}\n# Variant: {variant}\n{'#'*70}")
        cfg = load_variant_cfg(variant, args.prev_outputs_dir)

        histories[variant] = load_fold_histories(variant, args.prev_outputs_dir, cfg["n_folds"])

        test_ds = BRISCDataset(test_df, get_val_transforms(cfg["img_size"]), cache=image_cache)
        test_loader = make_dataloader(test_ds, cfg, shuffle=False)

        ens_preds, ens_mean_prob, ens_u_edl, ens_u_ens, ens_targets = get_or_run_test_inference(
            variant, cfg, test_loader, test_df, device, cache_dir,
            force_reinfer=args.force_reinfer, logger=logger,
        )
        tumor_masks[variant] = (ens_targets == 1) | (ens_preds == 1)

        id_res, _preds, _u_edl, _u_ens, _targets = evaluate_id(
            cfg, test_df, device, logger, image_cache=image_cache,
        )
        id_results[variant] = id_res

        cal_results[variant] = evaluate_calibration_from_arrays(
            ens_preds, ens_mean_prob, ens_u_edl, ens_u_ens, ens_targets, cfg, logger=logger,
        )

        if variant == "baseline_softmax_unet":
            ood_results[variant] = evaluate_ood_confidence_based(
                cfg, test_df, device, image_cache=image_cache, logger=logger,
                precomputed_id=(ens_preds, ens_mean_prob, ens_targets),
            )
        else:
            ood_results[variant] = evaluate_ood(
                cfg, test_df, test_df, pd.DataFrame(), device, logger=logger, image_cache=image_cache,
            )

    # Cross-plane: full_edl only, from EXISTING cross_ax/co/sa checkpoints.
    full_edl_cfg = load_variant_cfg("full_edl", args.prev_outputs_dir)
    cross_results = evaluate_cross_plane_from_checkpoints(
        full_edl_cfg, os.path.join(args.prev_outputs_dir, "full_edl"), test_df, device,
        logger=logger, image_cache=image_cache,
    )

    # -- Figures --
    logger.essential("\n" + "=" * 60)
    logger.essential("  GENERATING FIGURES")
    logger.essential("=" * 60)

    fig_dir = out_dir / "figures"
    plot_training_curves_overlay(histories, fig_dir, logger)
    plot_accuracy_comparison(id_results, fig_dir, logger)
    plot_reliability_diagrams(cal_results, fig_dir, logger)
    plot_reliability_diagrams_tumor_region(cal_results, fig_dir, logger)
    plot_ece_comparison_global_vs_tumor(cal_results, fig_dir, logger)
    plot_cross_plane_heatmap(cross_results, fig_dir, logger, variant_name="full_edl")

    auroc_series = {
        "Full EDL (U_EDL)": {
            float(k.split("_")[1]): v["auroc"]["u_edl"]["auroc"]
            for k, v in ood_results["full_edl"].items() if k.startswith("noise_")
        },
        "Full EDL (U_Ens)": {
            float(k.split("_")[1]): v["auroc"]["u_ens"]["auroc"]
            for k, v in ood_results["full_edl"].items() if k.startswith("noise_")
        },
        "baseline_softmax_unet (1-confidence)": {
            float(k.split("_")[1]): v["auroc"]["auroc"]
            for k, v in ood_results["baseline_softmax_unet"].items() if k.startswith("noise_")
        },
    }
    plot_auroc_vs_noise(auroc_series, fig_dir, logger)

    rejection_series = {
        "Full EDL (U_EDL, Image-level)": ood_results["full_edl"]["id"].get(
            "rejection_image_u_edl", ood_results["full_edl"]["id"]["rejection_u_edl"]
        ),
        "Full EDL (U_Ens, Image-level)": ood_results["full_edl"]["id"].get(
            "rejection_image_u_ens", ood_results["full_edl"]["id"]["rejection_u_ens"]
        ),
    }
    if "rejection_image_confidence" in ood_results["baseline_softmax_unet"]["id"]:
        rejection_series["baseline_softmax_unet (1-confidence, Image-level)"] = (
            ood_results["baseline_softmax_unet"]["id"]["rejection_image_confidence"]
        )
    plot_rejection_curves(rejection_series, fig_dir, logger)

    id_vs_ood_edl = {}
    for variant in ["full_edl", "ablation_dice_only", "ablation_dice_digamma"]:
        highest_noise_key = max(
            (k for k in ood_results[variant] if k.startswith("noise_")),
            key=lambda k: float(k.split("_")[1]),
        )
        id_vs_ood_edl[variant] = {
            "id": ood_results[variant]["id"]["u_edl"],
            "ood": ood_results[variant][highest_noise_key]["u_edl"],
        }
    plot_uncertainty_distributions(id_vs_ood_edl, fig_dir, signal_name="U_EDL", logger=logger)

    highest_noise_key_baseline = max(
        (k for k in ood_results["baseline_softmax_unet"] if k.startswith("noise_")),
        key=lambda k: float(k.split("_")[1]),
    )
    id_vs_ood_conf = {
        "baseline_softmax_unet": {
            "id": ood_results["baseline_softmax_unet"]["id"]["confidence_score"],
            "ood": ood_results["baseline_softmax_unet"][highest_noise_key_baseline]["confidence_score"],
        }
    }
    plot_uncertainty_distributions(id_vs_ood_conf, fig_dir, signal_name="1-confidence", logger=logger)

    # Uncertainty distributions restricted to Tumor Region
    plot_uncertainty_distributions_tumor_region(id_vs_ood_edl, tumor_masks, fig_dir, signal_name="U_EDL", logger=logger)
    plot_uncertainty_distributions_tumor_region(id_vs_ood_conf, tumor_masks, fig_dir, signal_name="1-confidence", logger=logger)

    # -- Tables (markdown) --
    logger.essential("\n" + "=" * 60)
    logger.essential("  WRITING TABLES")
    logger.essential("=" * 60)
    tables_path = out_dir / "paper_tables.md"
    _write_tables(tables_path, variants, id_results, cal_results, ood_results, cross_results, histories)
    logger.essential(f"Wrote {tables_path}")

    # -- Raw results (JSON, full arrays stripped for size) --
    _write_raw_results_json(out_dir / "raw_results_summary.json", id_results, cal_results, ood_results, cross_results)

    logger.essential(f"\nDone. All artifacts under: {out_dir}")


def format_p_value(p: float, floor: float | None = None) -> str:
    """Format p-value with appropriate empirical floor or generic threshold.
    For bootstrap test, pass floor = 1.0 / n_iter (e.g. 0.0001).
    For Wilcoxon, floor is None and generic '< 0.001' or scientific format is used."""
    if p is None or np.isnan(p):
        return "—"
    if floor is not None and p <= floor:
        return f"< {floor:.4g}"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.4g}"


def format_rho(val: float) -> str:
    if val is None or np.isnan(val):
        return "—"
    return f"{val:.4f}"


def _write_tables(path, variants, id_results, cal_results, ood_results, cross_results, histories):
    lines = ["# Paper Artifacts -- Generated Tables\n"]

    lines.append("## Table 1 -- Per-fold CV results, all variants\n")
    lines.append("| Variant | Fold | Dice | IoU |")
    lines.append("|---|---|---|---|")
    for variant in variants:
        for i, df in enumerate(histories[variant]):
            best = df.loc[df["val_metric_dice"].idxmax()]
            lines.append(f"| {variant} | {i} | {best['val_metric_dice']:.4f} | {best['val_metric_iou']:.4f} |")

    lines.append("\n## Table 2 -- Single-best vs Ensemble + significance (test set)\n")
    lines.append("| Variant | Single-best Dice | Ensemble Dice | Mean diff | Bootstrap p | Wilcoxon p |")
    lines.append("|---|---|---|---|---|---|")
    for variant in variants:
        r = id_results[variant]
        sig = r["significance_ensemble_vs_single_best"]
        boot_n_iter = sig["bootstrap"].get("n_iter", 10000)
        boot_p = format_p_value(sig["bootstrap"]["p_value"], floor=1.0 / boot_n_iter)
        wil_p = format_p_value(sig["wilcoxon"]["p_value"])
        lines.append(
            f"| {variant} | {r['single_best']['per_image_mean']['dice']:.4f} | "
            f"{r['ensemble']['per_image_mean']['dice']:.4f} | "
            f"{sig['bootstrap']['mean_diff']:.4f} | {boot_p} | "
            f"{wil_p} |"
        )

    lines.append("\n## Table 3 -- Test-set accuracy parity (ensemble, per-image mean \u00b1 SD)\n")
    lines.append("| Variant | Dice | IoU |")
    lines.append("|---|---|---|")
    for variant in variants:
        r = id_results[variant]["ensemble"]
        lines.append(
            f"| {variant} | {r['per_image_mean']['dice']:.4f}\u00b1{r['per_image_std']['dice']:.4f} | "
            f"{r['per_image_mean']['iou']:.4f}\u00b1{r['per_image_std']['iou']:.4f} |"
        )

    lines.append("\n## Table 4 -- Cross-plane generalization (full_edl)\n")
    planes = sorted(cross_results.keys())
    lines.append("| Train \\ Test | " + " | ".join(p.upper() for p in planes) + " |")
    lines.append("|---" * (len(planes) + 1) + "|")
    for sp in planes:
        row = [sp.upper()]
        for tp in planes:
            c = cross_results[sp][tp]
            row.append(f"{c['dice_mean']:.4f}\u00b1{c['dice_std']:.4f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.append("\n## Table 5 -- OOD Dice degradation + AUROC\n")
    lines.append("| Variant | Condition | Dice | AUROC |")
    lines.append("|---|---|---|---|")
    for variant in variants:
        for cond, res in ood_results[variant].items():
            if not cond.startswith("noise_"):
                continue
            dice = res["metrics"]["dice"]
            if "auroc" in res and "u_edl" in res.get("auroc", {}):
                auroc_val = res["auroc"]["u_edl"]["auroc"]
            elif "auroc" in res:
                auroc_val = res["auroc"]["auroc"]
            else:
                auroc_val = float("nan")
            lines.append(f"| {variant} | {cond} | {dice:.4f} | {auroc_val:.4f} |")

    lines.append("\n## Table 6 -- Calibration (Global vs Tumor Region ECE) + 4-tier uncertainty-error correlation\n")
    lines.append(
        "| Variant | ECE (Global) | ECE (Tumor Region) | rho_EDL (Pixel) | rho_EDL (Boundary) | rho_EDL (Tumor Region) | rho_EDL (Image) | "
        "rho_Ens (Pixel) | rho_Ens (Boundary) | rho_Ens (Tumor Region) | rho_Ens (Image) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for variant in variants:
        cal = cal_results[variant]
        ece_glob = f"{cal['ece']:.4f}" if "ece" in cal and not np.isnan(cal['ece']) else "—"
        ece_tr = f"{cal['ece_tumor_region']:.4f}" if "ece_tumor_region" in cal and not np.isnan(cal['ece_tumor_region']) else "—"

        px_edl = format_rho(cal.get("spearman_pixel_edl", {}).get("rho", float("nan")))
        bnd_edl = format_rho(cal.get("spearman_boundary_edl", {}).get("rho", float("nan")))
        tr_edl = format_rho(cal.get("spearman_tumor_edl", {}).get("rho", float("nan")))
        img_edl = format_rho(cal.get("spearman_image_edl", {}).get("rho", float("nan")))

        px_ens = format_rho(cal.get("spearman_pixel_ens", {}).get("rho", float("nan")))
        bnd_ens = format_rho(cal.get("spearman_boundary_ens", {}).get("rho", float("nan")))
        tr_ens = format_rho(cal.get("spearman_tumor_ens", {}).get("rho", float("nan")))
        img_ens = format_rho(cal.get("spearman_image_ens", {}).get("rho", float("nan")))

        lines.append(
            f"| {variant} | {ece_glob} | {ece_tr} | {px_edl} | {bnd_edl} | {tr_edl} | {img_edl} | "
            f"{px_ens} | {bnd_ens} | {tr_ens} | {img_ens} |"
        )

    lines.append("\n## Table 7 -- Uncertainty-guided rejection (full_edl, test set)\n")
    lines.append(
        "| Reject % | Coverage | Image-level Dice (U_EDL) | Image-level Dice (U_Ens) | Pixel-level Dice (U_EDL) |"
    )
    lines.append("|---|---|---|---|---|")
    img_rows_edl = ood_results["full_edl"]["id"].get("rejection_image_u_edl", [])
    img_rows_ens = ood_results["full_edl"]["id"].get("rejection_image_u_ens", [])
    px_rows_edl = ood_results["full_edl"]["id"].get("rejection_u_edl", [])

    n_rows = max(len(img_rows_edl), len(px_rows_edl))
    for i in range(n_rows):
        r_img = img_rows_edl[i] if i < len(img_rows_edl) else {}
        r_ens = img_rows_ens[i] if i < len(img_rows_ens) else {}
        r_px = px_rows_edl[i] if i < len(px_rows_edl) else {}
        reject_pct = r_img.get("reject_pct", r_px.get("reject_pct", 0.0))
        coverage = r_img.get("coverage", r_px.get("coverage", 1.0))
        dice_img_edl = f"{r_img['dice']:.4f}" if "dice" in r_img else "—"
        dice_img_ens = f"{r_ens['dice']:.4f}" if "dice" in r_ens else "—"
        dice_px_edl = f"{r_px['dice']:.4f}" if "dice" in r_px else "—"
        lines.append(
            f"| {reject_pct*100:.0f}% | {coverage:.2%} | {dice_img_edl} | {dice_img_ens} | {dice_px_edl} |"
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def _json_safe_summary(obj):
    if isinstance(obj, np.ndarray):
        return {"mean": float(obj.mean()) if obj.size else None, "shape": list(obj.shape)}
    if isinstance(obj, dict):
        return {k: _json_safe_summary(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_summary(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _write_raw_results_json(path, id_results, cal_results, ood_results, cross_results):
    payload = {
        "in_distribution": _json_safe_summary(id_results),
        "calibration": _json_safe_summary(cal_results),
        "ood": _json_safe_summary(ood_results),
        "cross_plane": _json_safe_summary(cross_results),
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()

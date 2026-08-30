#!/usr/bin/env python
"""Generate manuscript tables directly from run manifests -- the single
source of truth described in refactor plan §6.

Reads every `outputs/runs/*/manifest.json` (from `train_cv.py`) and
`outputs/runs/*/evaluation_manifest.json` (from `evaluate_all.py`) it can
find, and writes `article/generated_tables.md` with:

  - Table 2 equivalent: per-fold CV Dice/IoU for the main run
  - Baseline + ablation comparison (§5.1, §5.2)
  - Table 3 equivalent: single-best vs ensemble + significance (§5.3)
  - Cross-plane Dice matrix with SD (§5.5/§6/§4.4)
  - OOD Dice degradation + AUROC-OOD per condition (§5.5)
  - Calibration: ECE + pixel/image-level/boundary-restricted correlation (§5.4)
  - A short "Methods" paragraph whose numbers (KL-anneal epochs, patience)
    are read directly from the main run's config -- this is what
    permanently closes the drift found during review (KL-anneal stated as
    50 epochs in prose vs 10 in the actual config; patience stated as 15
    vs 10 actually used).

`article_draft.md` should copy-paste from this generated file rather than
having any number typed by hand.

Usage:
    python scripts/generate_report_tables.py
    python scripts/generate_report_tables.py --runs-dir outputs/runs --out article/generated_tables.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional


def _load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _find_runs(runs_dir: Path) -> dict[str, dict]:
    """run_name -> {"train": manifest_or_None, "eval": manifest_or_None}"""
    runs = {}
    if not runs_dir.exists():
        return runs
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        train_manifest = _load_json(run_dir / "manifest.json")
        eval_manifest = _load_json(run_dir / "evaluation_manifest.json")
        if train_manifest or eval_manifest:
            runs[run_dir.name] = {"train": train_manifest, "eval": eval_manifest}
    return runs


def _table_fold_results(main_run: dict) -> str:
    if not main_run or not main_run.get("train"):
        return "_(no training manifest found for the main run -- run `scripts/train_cv.py` first)_\n"
    cv = main_run["train"]["results"].get("cv_summary", [])
    if not cv:
        return "_(cv_summary missing from manifest)_\n"

    lines = ["| Fold | Dice | IoU | Precision | Recall |", "|---|---|---|---|---|"]
    for row in cv:
        lines.append(
            f"| {row['fold']} | {row['dice']:.4f} | {row['iou']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} |"
        )
    mean_dice = main_run["train"]["results"]["mean_dice"]
    std_dice = main_run["train"]["results"]["std_dice"]
    lines.append(f"| **Mean +/- SD** | **{mean_dice:.4f} +/- {std_dice:.4f}** | | | |")
    return "\n".join(lines) + "\n"


def _table_baseline_ablation(runs: dict) -> str:
    wanted = {
        "ablation_dice_only": "Dice only",
        "ablation_dice_digamma": "Dice + Digamma",
        "ablation_full_edl": "Dice + Digamma + KL (full EDL)",
        "full_edl": "Dice + Digamma + KL (full EDL)",
        "baseline_softmax_unet": "Baseline (non-EDL, softmax U-Net)",
        "ablation_dice_only_smoke": "Dice only [smoke]",
        "ablation_dice_digamma_smoke": "Dice + Digamma [smoke]",
        "ablation_full_edl_smoke": "Dice + Digamma + KL (full EDL) [smoke]",
        "full_edl_smoke": "Dice + Digamma + KL (full EDL) [smoke]",
        "baseline_softmax_unet_smoke": "Baseline (non-EDL, softmax U-Net) [smoke]",
    }
    lines = ["| Variant | Mean Dice +/- SD | Mean IoU +/- SD |", "|---|---|---|"]
    found_any = False
    for run_name, label in wanted.items():
        entry = runs.get(run_name)
        if not entry or not entry.get("train"):
            continue
        found_any = True
        res = entry["train"]["results"]
        lines.append(
            f"| {label} | {res['mean_dice']:.4f} +/- {res['std_dice']:.4f} | "
            f"{res['mean_iou']:.4f} +/- {res['std_iou']:.4f} |"
        )
    if not found_any:
        return ("_(no baseline/ablation runs found yet -- run `scripts/run_baseline.py` "
                "and `scripts/run_ablation.py`)_\n")
    return "\n".join(lines) + "\n"


def _table_single_vs_ensemble(main_run: dict) -> str:
    if not main_run or not main_run.get("eval"):
        return "_(no evaluation manifest found -- run `scripts/evaluate_all.py` first)_\n"
    id_res = main_run["eval"]["results"].get("in_distribution", {})
    sb = id_res.get("single_best", {})
    ens = id_res.get("ensemble", {})
    sig = id_res.get("significance_ensemble_vs_single_best", {})
    if not sb or not ens:
        return "_(in_distribution results missing)_\n"

    lines = [
        "| Method | Pooled Dice | Per-image Dice (mean +/- SD) | Pooled IoU |",
        "|---|---|---|---|",
        f"| Single-best fold | {sb['pooled']['dice']:.4f} | "
        f"{sb['per_image_mean']['dice']:.4f} +/- {sb['per_image_std']['dice']:.4f} | "
        f"{sb['pooled']['iou']:.4f} |",
        f"| {main_run['train']['config']['n_folds'] if main_run.get('train') else 'K'}-fold ensemble | "
        f"{ens['pooled']['dice']:.4f} | "
        f"{ens['per_image_mean']['dice']:.4f} +/- {ens['per_image_std']['dice']:.4f} | "
        f"{ens['pooled']['iou']:.4f} |",
    ]
    if sig:
        boot = sig["bootstrap"]
        wil = sig["wilcoxon"]
        lines.append("")
        lines.append(
            f"Ensemble vs single-best (per-image Dice), paired bootstrap "
            f"(n={boot['n']}, {boot['n_iter']} resamples): mean diff = "
            f"{boot['mean_diff']:.4f}, 95% CI [{boot['ci_lo']:.4f}, {boot['ci_hi']:.4f}], "
            f"p = {boot['p_value']:.4g}. Wilcoxon signed-rank p = {wil['p_value']:.4g}."
        )
    return "\n".join(lines) + "\n"


def _table_cross_plane(main_run: dict) -> str:
    if not main_run or not main_run.get("eval"):
        return "_(no evaluation manifest found)_\n"
    cross = main_run["eval"]["results"].get("cross_plane")
    if not cross:
        return "_(cross_plane skipped for this evaluation run -- rerun without --skip-cross-plane)_\n"

    planes = sorted(cross.keys())
    header = "| Train \\ Test | " + " | ".join(planes) + " |"
    sep = "|---" * (len(planes) + 1) + "|"
    lines = [header, sep]
    for sp in planes:
        row = [sp]
        for tp in planes:
            cell = cross.get(sp, {}).get(tp)
            row.append(f"{cell['dice_mean']:.4f}+/-{cell['dice_std']:.4f}" if cell else "--")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _table_ood(main_run: dict) -> str:
    if not main_run or not main_run.get("eval"):
        return "_(no evaluation manifest found)_\n"
    ood = main_run["eval"]["results"].get("ood", {})
    if not ood:
        return "_(ood results missing)_\n"

    lines = ["| Condition | Dice | U_EDL mean | U_Ens mean | AUROC (U_EDL) | AUROC (U_Ens) |",
             "|---|---|---|---|---|---|"]
    for name, res in ood.items():
        dice = res.get("metrics", {}).get("dice")
        u_edl = res.get("u_edl_mean")
        u_ens = res.get("u_ens_mean")
        auroc = res.get("auroc", {})
        auroc_edl = auroc.get("u_edl", {}).get("auroc")
        auroc_ens = auroc.get("u_ens", {}).get("auroc")
        lines.append(
            f"| {name} | {f'{dice:.4f}' if dice is not None else '--'} | "
            f"{f'{u_edl:.4f}' if u_edl is not None else '--'} | "
            f"{f'{u_ens:.4f}' if u_ens is not None else '--'} | "
            f"{f'{auroc_edl:.4f}' if auroc_edl is not None else '--'} | "
            f"{f'{auroc_ens:.4f}' if auroc_ens is not None else '--'} |"
        )
    return "\n".join(lines) + "\n"


def _table_calibration(main_run: dict) -> str:
    if not main_run or not main_run.get("eval"):
        return "_(no evaluation manifest found)_\n"
    cal = main_run["eval"]["results"].get("calibration", {})
    if not cal:
        return "_(calibration results missing)_\n"

    def fmt(key):
        d = cal.get(key, {})
        rho, p, n = d.get("rho"), d.get("p_value"), d.get("n")
        if rho is None:
            return "--"
        return f"rho={rho:.4f}, p={p:.2e}, n={n}"

    lines = [
        f"ECE = {cal.get('ece', float('nan')):.4f}",
        "",
        "| Correlation scope | U_EDL vs error | U_Ens vs error |",
        "|---|---|---|",
        f"| Pixel-level (exploratory) | {fmt('spearman_pixel_edl')} | {fmt('spearman_pixel_ens')} |",
        f"| Image-level (primary) | {fmt('spearman_image_edl')} | {fmt('spearman_image_ens')} |",
        f"| Boundary-restricted (+/-{cal.get('spearman_boundary_edl', {}).get('band_px', '?')}px) | "
        f"{fmt('spearman_boundary_edl')} | {fmt('spearman_boundary_ens')} |",
    ]
    return "\n".join(lines) + "\n"


def _methods_paragraph(main_run: dict) -> str:
    if not main_run or not main_run.get("train"):
        return "_(no training manifest -- cannot auto-generate methods text)_\n"
    cfg = main_run["train"]["config"]
    return (
        f"Training used {cfg['n_folds']}-fold stratified cross-validation "
        f"(stratified by tumor type x imaging plane), up to {cfg['epochs']} epochs "
        f"per fold with early stopping (patience = {cfg['early_stop_patience']} epochs, "
        f"min. delta = {cfg['early_stop_min_delta']}). The KL-divergence regularizer "
        f"weight was linearly annealed from 0 to {cfg['kl_weight']} over the first "
        f"{cfg['kl_anneal_epochs']} epochs. Backbone: {cfg['encoder_name']} "
        f"({cfg['encoder_weights']} pretrained), input size {cfg['img_size']}x{cfg['img_size']}, "
        f"batch size {cfg['batch_size']}, AdamW (lr={cfg['lr']}, weight_decay={cfg['weight_decay']}), "
        f"{cfg['scheduler']} scheduler.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="outputs/runs")
    parser.add_argument("--main-run", default=None,
                         help="Run name to treat as 'the' main model for Tables 2/3/cross-plane/OOD/"
                              "calibration. Defaults to 'full_edl' if present.")
    parser.add_argument("--out", default="article/generated_tables.md")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs = _find_runs(runs_dir)
    main_run_name = args.main_run or (
        "full_edl" if "full_edl" in runs else (
            "full_edl_smoke" if "full_edl_smoke" in runs else next(iter(runs), None)
        )
    )
    main_run = runs.get(main_run_name, {}) if main_run_name else {}

    sections = [
        f"<!-- AUTO-GENERATED by scripts/generate_report_tables.py -- do not edit by hand. -->",
        f"# Generated Tables (main run: `{main_run_name}`)\n",
        "## Methods (auto-filled from config)\n",
        _methods_paragraph(main_run),
        "## Table 2 -- Per-fold CV results (main run)\n",
        _table_fold_results(main_run),
        "## Baseline & Ablation Comparison (§5.1, §5.2)\n",
        _table_baseline_ablation(runs),
        "## Table 3 -- Single-best vs Ensemble (+ significance, §5.3)\n",
        _table_single_vs_ensemble(main_run),
        "## Table 4 -- Cross-Plane Generalization (mean +/- SD across folds, §5.5/§4.4)\n",
        _table_cross_plane(main_run),
        "## Table 5 -- OOD Detection: Dice degradation + AUROC-OOD (§5.5)\n",
        _table_ood(main_run),
        "## Table 6 -- Calibration & Uncertainty-Error Correlation (§5.4)\n",
        _table_calibration(main_run),
    ]

    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

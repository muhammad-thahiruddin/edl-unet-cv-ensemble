"""CLI 08 (OOF CV GATE): Lock ALL revision design choices strictly on OOF validation predictions.

HARD PROTOCOL GUARD (R19 / B5):
  - Accepts ONLY `--oof-dir` and `--runs-dir` (NEVER accepts test predictions or test labels).
  - Asserts `meta['split'] == 'oof'` on every PredictionArchive before reading a single pixel.
  - Outputs:
      * kl_sweep_oof.json           (accuracy, ECE_G, ECE_ROI, Brier, NLL, bg vacuity, grad-norm)
      * temperature_scaling.json    (T_global & T_tumor fitted on OOF logits only)
      * fusion_oof.json             (F_rank, F_ridge_dual vs mandatory control F_ridge_control_H)
      * decision.json               (locked winner KL config + fixed_epochs for Deep Ensemble)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from brain_uq.inference.fusion import evaluate_oof_fusion
from brain_uq.inference.signals import aggregate_image_scores, compute_pixel_signals
from brain_uq.inference.temperature_scaling import fit_temperature_oof
from brain_uq.metrics.calibration import (
    aggregate_ece_from_image_bins,
    compute_calibration_per_image_stats,
)
from brain_uq.metrics.selective_prediction import compute_slice_risk_coverage
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import PredictionArchive, atomic_write_json
from brain_uq.utils.logging import setup_logger


def _evaluate_single_oof_archive(oof_path: Path, roi_radius: int = 10) -> dict[str, Any]:
    meta = PredictionArchive.load_meta(oof_path)
    if meta.get("split") != "oof":
        raise ValueError(f"PROTOCOL VIOLATION: {oof_path} has split={meta.get('split')!r}, expected 'oof'")

    has_edl = bool(meta.get("has_strength", False))
    dices: list[float] = []
    g_cnt, g_sc, g_sa = [], [], []
    r_cnt, r_sc, r_sa = [], [], []
    brier_g, nll_g, brier_r, nll_r = [], [], [], []
    bg_vacs: list[float] = []
    max_ps: list[float] = []
    h_scores: list[float] = []

    for chunk in PredictionArchive.iter_chunks(oof_path, chunk_size=32, load_strength=has_edl):
        sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
        preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
        gt = (chunk.targets > 0).astype(np.uint8)
        hw, _ = aggregate_image_scores(sigs["H_total"], preds, mode="whole")
        h_scores.extend(hw.tolist())

        for i in range(len(gt)):
            inter = int((preds[i] & gt[i]).sum())
            denom = int(preds[i].sum()) + int(gt[i].sum())
            dices.append(2.0 * inter / denom if denom > 0 else 1.0)
            u_i = sigs["U_EDL"][i] if "U_EDL" in sigs else None
            cal = compute_calibration_per_image_stats(
                sigs["p_mean"][i], gt[i], u_i, roi_radius=roi_radius
            )
            g_cnt.append(cal["g_counts"])
            g_sc.append(cal["g_sum_conf"])
            g_sa.append(cal["g_sum_acc"])
            r_cnt.append(cal["r_counts"])
            r_sc.append(cal["r_sum_conf"])
            r_sa.append(cal["r_sum_acc"])
            brier_g.append(cal["brier_g"])
            nll_g.append(cal["nll_g"])
            brier_r.append(cal["brier_roi"])
            nll_r.append(cal["nll_roi"])
            max_ps.append(cal["max_p"])
            if "bg_vacuity_median" in cal:
                bg_vacs.append(cal["bg_vacuity_median"])

    ece_g, _ = aggregate_ece_from_image_bins(np.asarray(g_cnt), np.asarray(g_sc), np.asarray(g_sa))
    ece_r, _ = aggregate_ece_from_image_bins(np.asarray(r_cnt), np.asarray(r_sc), np.asarray(r_sa))
    d_arr = np.asarray(dices, dtype=np.float64)
    sel = compute_slice_risk_coverage(d_arr, np.asarray(h_scores, dtype=np.float64))

    return {
        "variant": str(meta.get("variant", oof_path.parent.name)),
        "n_oof": int(len(d_arr)),
        "oof_per_image_dice": float(d_arr.mean()),
        "oof_per_image_dice_sd": float(d_arr.std(ddof=1)) if len(d_arr) > 1 else 0.0,
        "ece_global": float(ece_g),
        "ece_roi": float(ece_r),
        "brier_global": float(np.nanmean(brier_g)),
        "brier_roi": float(np.nanmean(brier_r)),
        "nll_global": float(np.nanmean(nll_g)),
        "nll_roi": float(np.nanmean(nll_r)),
        "aurc_H_whole": float(sel["aurc"]),
        "max_p": float(max(max_ps)) if max_ps else float("nan"),
        "bg_vacuity_median": float(np.median(bg_vacs)) if bg_vacs else None,
        "has_logits": bool(meta.get("has_logits", False)),
        "is_edl": bool(meta.get("is_edl", False)),
    }


def _median_best_epoch_from_run(run_dir: Path, seed: int = 42) -> int | None:
    epochs: list[int] = []
    for p in sorted((run_dir / f"seed_{seed}").glob("fold_*/fold_*_summary.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        # best_epoch is 0-indexed -> add 1 for total epochs to train
        epochs.append(int(d["best_epoch"]) + 1)
    return int(round(float(np.median(epochs)))) if epochs else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OOF CV protocol selection gate (strictly OOF-only, R19).")
    p.add_argument("--oof-dir", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/oof_gate"))
    p.add_argument("--roi-radius", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("oof_gate", log_file=args.out_dir / "oof_gate.log")

    oof_files = sorted(args.oof_dir.glob("*/oof.npz"))
    if not oof_files:
        raise FileNotFoundError(f"No */oof.npz files found under {args.oof_dir}")

    kl_rows: list[dict[str, Any]] = []
    ts_results: dict[str, Any] = {}
    fusion_results: dict[str, Any] = {}

    for oof_path in oof_files:
        variant = oof_path.parent.name
        logger.info("Evaluating OOF predictions for %s", variant)
        row = _evaluate_single_oof_archive(oof_path, roi_radius=args.roi_radius)
        # Attach gradient-norm stability diagnostics from training histories if available
        rdir = args.runs_dir / variant
        if rdir.is_dir():
            row["median_best_epochs_cv"] = _median_best_epoch_from_run(rdir)
            hist_files = sorted(rdir.glob("seed_42/fold_*/fold_*_history.csv"))
            if hist_files:
                dfs = [pd.read_csv(h) for h in hist_files]
                row["grad_nan_total"] = int(sum(df.get("grad_nan_steps", pd.Series([0])).sum() for df in dfs))
                row["ep0_grad_norm_mean"] = float(
                    np.mean([df.loc[df["epoch"] == 0, "grad_norm_mean"].iloc[0] for df in dfs if "grad_norm_mean" in df.columns])
                )
        kl_rows.append(row)

        if row["has_logits"]:
            ts = fit_temperature_oof(oof_path, roi_dilation_px=args.roi_radius)
            ts_results[variant] = ts
            logger.info(
                "Fitted OOF Temperature Scaling for %s: T_global=%.3f, T_tumor=%.3f",
                variant, ts["T_global"], ts["T_tumor"],
            )

        if row["is_edl"]:
            fusion_results[variant] = evaluate_oof_fusion(oof_path)

    atomic_write_json({"oof_variants": kl_rows}, args.out_dir / "kl_sweep_oof.json")
    atomic_write_json(ts_results, args.out_dir / "temperature_scaling.json")
    atomic_write_json(fusion_results, args.out_dir / "fusion_oof.json")

    # Rank EDL candidates strictly on OOF CV: best trade-off (highest Dice within 0.01 of max, then lowest NLL_ROI)
    edl_rows = [r for r in kl_rows if r["is_edl"]]
    winner_edl = None
    if edl_rows:
        best_dice = max(r["oof_per_image_dice"] for r in edl_rows)
        near_top = [r for r in edl_rows if r["oof_per_image_dice"] >= best_dice - 0.010]
        winner_edl = min(near_top, key=lambda r: r["nll_roi"])

    softmax_rows = [r for r in kl_rows if not r["is_edl"]]
    decision = {
        "protocol_note": "Strictly OOF CV only; clean test split was NOT accessed.",
        "selected_main_edl_variant": winner_edl["variant"] if winner_edl else None,
        "selected_main_edl_oof_metrics": winner_edl,
        "recommended_deep_ensemble_epochs_edl": (
            winner_edl.get("median_best_epochs_cv") if winner_edl else None
        ),
        "recommended_deep_ensemble_epochs_softmax": (
            softmax_rows[0].get("median_best_epochs_cv") if softmax_rows else None
        ),
        "temperature_scaling_fitted": list(ts_results.keys()),
    }
    atomic_write_json(decision, args.out_dir / "decision.json")
    logger.info("OOF Gate decision written to %s/decision.json", args.out_dir)


if __name__ == "__main__":
    main()

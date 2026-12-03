"""OOD detection, Dirichlet strength/vacuity shift audit (Eq. 9), tumor-free (no_tumor) FPR/UQ,
cross-plane 3-model ensemble transfer & UQ, and BraTS 2021 zero-shot evaluation (R5, R15, R16).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from brain_uq.inference.signals import aggregate_image_scores, compute_pixel_signals
from brain_uq.metrics.calibration import aggregate_ece_from_image_bins, compute_calibration_per_image_stats
from brain_uq.metrics.selective_prediction import compute_slice_risk_coverage
from brain_uq.utils.io import PredictionArchive


def evaluate_ood_detection(
    clean_scores: np.ndarray,
    shifted_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, and FPR@95%TPR separating shifted (1) from clean (0) slices."""
    c = np.asarray(clean_scores, dtype=np.float64)
    s = np.asarray(shifted_scores, dtype=np.float64)
    y = np.concatenate([np.zeros(len(c), dtype=int), np.ones(len(s), dtype=int)])
    sc = np.concatenate([c, s])
    auroc = float(roc_auc_score(y, sc))
    auprc = float(average_precision_score(y, sc))
    fpr, tpr, _ = roc_curve(y, sc)
    idx95 = np.searchsorted(tpr, 0.95, side="left")
    fpr95 = float(fpr[min(idx95, len(fpr) - 1)])
    return {
        "auroc": auroc,
        "auprc": auprc,
        "fpr_at_95tpr": fpr95,
        "clean_mean": float(c.mean()),
        "clean_median": float(np.median(c)),
        "shifted_mean": float(s.mean()),
        "shifted_median": float(np.median(s)),
    }


def summarize_strength_vacuity_shift(
    clean_s_whole: np.ndarray,
    clean_u_whole: np.ndarray,
    shift_s_whole: np.ndarray,
    shift_u_whole: np.ndarray,
    clean_u_predreg: np.ndarray | None = None,
    shift_u_predreg: np.ndarray | None = None,
) -> dict[str, Any]:
    """Empirical test of Eq. (9): compare Dirichlet strength S and vacuity u on clean vs shifted inputs."""
    def _dist(arr: np.ndarray) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "median": float(np.median(a)),
            "iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
            "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)),
        }

    out: dict[str, Any] = {
        "clean_S_whole": _dist(clean_s_whole),
        "shifted_S_whole": _dist(shift_s_whole),
        "clean_u_whole": _dist(clean_u_whole),
        "shifted_u_whole": _dist(shift_u_whole),
    }
    if clean_u_predreg is not None and shift_u_predreg is not None:
        out["clean_u_predreg"] = _dist(clean_u_predreg)
        out["shifted_u_predreg"] = _dist(shift_u_predreg)
    return out


def evaluate_no_tumor(
    archive_path: Path | str,
    signal_names: tuple[str, ...] = ("H_total", "U_Ens", "MI", "U_EDL", "one_minus_conf"),
    chunk_size: int = 32,
) -> dict[str, Any]:
    """Evaluate false-positive rate, FP lesion area, and UQ separation (FP vs TN) on no_tumor slices (R5)."""
    path = Path(archive_path)
    meta = PredictionArchive.load_meta(path)
    has_edl = bool(meta.get("has_strength", False))

    fp_areas: list[int] = []
    img_scores: dict[str, list[float]] = {k: [] for k in signal_names}
    n_pix = int(meta["H"]) * int(meta["W"])

    for chunk in PredictionArchive.iter_chunks(path, chunk_size=chunk_size, load_strength=has_edl):
        sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
        preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
        fp_areas.extend(preds.sum(axis=(1, 2)).astype(int).tolist())
        for name in signal_names:
            if name in sigs:
                sc, _ = aggregate_image_scores(sigs[name], preds, mode="whole")
                img_scores[name].extend(sc.tolist())

    areas = np.asarray(fp_areas, dtype=np.int64)
    has_fp = (areas > 0).astype(int)
    n_fp = int(has_fp.sum())
    n_tot = len(areas)
    fp_only = areas[areas > 0]

    sig_stats: dict[str, Any] = {}
    for name, vals in img_scores.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        tn_vals = arr[has_fp == 0]
        fp_vals = arr[has_fp == 1]
        auroc = float(roc_auc_score(has_fp, arr)) if (0 < n_fp < n_tot) else float("nan")
        sig_stats[name] = {
            "all_mean": float(arr.mean()),
            "all_median": float(np.median(arr)),
            "tn_mean": float(tn_vals.mean()) if len(tn_vals) else float("nan"),
            "fp_mean": float(fp_vals.mean()) if len(fp_vals) else float("nan"),
            "auroc_fp_vs_tn": auroc,
        }

    return {
        "variant": meta.get("variant", "unknown"),
        "n_slices": int(n_tot),
        "n_fp_slices": n_fp,
        "slice_fpr": float(n_fp / max(n_tot, 1)),
        "fp_area_px_mean_given_fp": float(fp_only.mean()) if len(fp_only) else 0.0,
        "fp_area_px_median_given_fp": float(np.median(fp_only)) if len(fp_only) else 0.0,
        "fp_area_pct_slice_mean_given_fp": float(100.0 * fp_only.mean() / n_pix) if len(fp_only) else 0.0,
        "signals": sig_stats,
    }


def evaluate_cross_plane_matrix(
    archives_3x3: dict[tuple[str, str], Path | str],
    roi_radius: int = 10,
    predreg_dilation_px: int = 5,
) -> dict[str, Any]:
    """Evaluate 3x3 cross-plane transfer as 3-model ensemble with target-relative drop,
    off-diagonal mean, and off-plane UQ (AUROC, calibration, AURC) (R16).
    """
    planes = sorted({src for src, _ in archives_3x3.keys()})
    cells: dict[str, dict[str, Any]] = {}
    scores_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for (src, tgt), apath in sorted(archives_3x3.items()):
        p = Path(apath)
        meta = PredictionArchive.load_meta(p)
        has_edl = bool(meta.get("has_strength", False))
        dices: list[float] = []
        single_dices_per_m: list[list[float]] = [[] for _ in range(int(meta["M"]))]
        tp_s, fp_s, fn_s = 0, 0, 0
        r_cnts, r_sc, r_sa = [], [], []
        briers, nlls = [], []
        sig_w: dict[str, list[float]] = {}
        sig_p: dict[str, list[float]] = {}

        for chunk in PredictionArchive.iter_chunks(p, chunk_size=32, load_strength=has_edl):
            sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
            preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
            gt = (chunk.targets > 0).astype(np.uint8)
            for i in range(len(gt)):
                tp = int((preds[i] & gt[i]).sum())
                fp = int((preds[i] & (~gt[i] & 1)).sum())
                fn = int(((~preds[i] & 1) & gt[i]).sum())
                tp_s += tp
                fp_s += fp
                fn_s += fn
                denom = 2 * tp + fp + fn
                dices.append(2.0 * tp / denom if denom > 0 else 1.0)
                for m in range(chunk.member_probs.shape[0]):
                    pm = (chunk.member_probs[m, i] >= 0.5).astype(np.uint8)
                    inter = int((pm & gt[i]).sum())
                    dm = int(pm.sum()) + int(gt[i].sum())
                    single_dices_per_m[m].append(2.0 * inter / dm if dm > 0 else 1.0)

                cal = compute_calibration_per_image_stats(
                    sigs["p_mean"][i], gt[i], sigs.get("U_EDL", [None] * len(gt))[i], roi_radius=roi_radius
                )
                r_cnts.append(cal["r_counts"])
                r_sc.append(cal["r_sum_conf"])
                r_sa.append(cal["r_sum_acc"])
                briers.append(cal["brier_roi"])
                nlls.append(cal["nll_roi"])

            for sname in ("H_total", "U_Ens", "MI", "U_EDL"):
                if sname not in sigs:
                    continue
                sw, _ = aggregate_image_scores(sigs[sname], preds, "whole", predreg_dilation_px)
                sp, _ = aggregate_image_scores(sigs[sname], preds, "predreg", predreg_dilation_px)
                sig_w.setdefault(sname, []).extend(sw.tolist())
                sig_p.setdefault(sname, []).extend(sp.tolist())

        d_arr = np.asarray(dices, dtype=np.float64)
        single_means = [float(np.mean(x)) for x in single_dices_per_m]
        ece_roi, _ = aggregate_ece_from_image_bins(
            np.asarray(r_cnts), np.asarray(r_sc), np.asarray(r_sa)
        )
        scores_cache[(src, tgt)] = {
            **{f"{k}_whole": np.asarray(v) for k, v in sig_w.items()},
            **{f"{k}_predreg": np.asarray(v) for k, v in sig_p.items()},
        }
        aurc_h = (
            compute_slice_risk_coverage(d_arr, np.asarray(sig_w["H_total"]))["aurc"]
            if "H_total" in sig_w
            else float("nan")
        )
        cells[f"{src}->{tgt}"] = {
            "source_plane": src,
            "target_plane": tgt,
            "n_test": int(len(d_arr)),
            "ensemble_per_image_dice_mean": float(d_arr.mean()),
            "ensemble_per_image_dice_sd": float(d_arr.std(ddof=1)) if len(d_arr) > 1 else 0.0,
            "ensemble_per_image_dice_median": float(np.median(d_arr)),
            "ensemble_per_image_dice_iqr": float(np.percentile(d_arr, 75) - np.percentile(d_arr, 25)),
            "ensemble_pooled_dice": float(2.0 * tp_s / max(2 * tp_s + fp_s + fn_s, 1)),
            "single_model_dice_mean": float(np.mean(single_means)),
            "single_model_dice_sd": float(np.std(single_means, ddof=1)) if len(single_means) > 1 else 0.0,
            "ece_roi": ece_roi,
            "brier_roi": float(np.nanmean(briers)),
            "nll_roi": float(np.nanmean(nlls)),
            "aurc_H_whole": aurc_h,
        }

    # Compute target-relative transfer drops & off-plane detection AUROC (R16)
    off_diag_dices: list[float] = []
    off_diag_drops_pp: list[float] = []
    for (src, tgt), cell in cells.items():
        s_p, t_p = cell["source_plane"], cell["target_plane"]
        tgt_in_key = f"{t_p}->{t_p}"
        src_in_key = f"{s_p}->{s_p}"
        if tgt_in_key in cells:
            drop_tgt = 100.0 * (
                cell["ensemble_per_image_dice_mean"] - cells[tgt_in_key]["ensemble_per_image_dice_mean"]
            )
            cell["drop_vs_target_inplane_pp"] = round(drop_tgt, 2)
        if s_p != t_p:
            off_diag_dices.append(cell["ensemble_per_image_dice_mean"])
            if "drop_vs_target_inplane_pp" in cell:
                off_diag_drops_pp.append(cell["drop_vs_target_inplane_pp"])
            # Off-plane detection AUROC: model trained on `s_p` seeing `t_p` (OOD=1) vs `s_p` (ID=0)
            if (s_p, s_p) in scores_cache and (s_p, t_p) in scores_cache:
                det: dict[str, float] = {}
                for k in scores_cache[(s_p, s_p)]:
                    if k in scores_cache[(s_p, t_p)]:
                        det[k] = evaluate_ood_detection(
                            scores_cache[(s_p, s_p)][k], scores_cache[(s_p, t_p)][k]
                        )["auroc"]
                cell["off_plane_detection_auroc"] = det
        _ = src_in_key

    return {
        "planes": planes,
        "cells": cells,
        "off_diagonal_mean_per_image_dice": float(np.mean(off_diag_dices)) if off_diag_dices else float("nan"),
        "off_diagonal_mean_drop_vs_target_pp": float(np.mean(off_diag_drops_pp))
        if off_diag_drops_pp
        else float("nan"),
    }

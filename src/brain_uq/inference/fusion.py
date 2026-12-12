"""Transparent OOF-only uncertainty fusion evaluation with single-signal control (R4, Isu 2, Lampiran C).

Evaluates:
  - Single signals: U_EDL, U_Ens (when M>1), H_total (whole & predreg)
  - F_rank (image-level rank average of U_EDL and H_total / U_Ens)
  - F_ridge_dual (nested fold cross-fitted Ridge on dual signals: whole + predreg)
  - F_ridge_control_H (mandatory control: nested Ridge on SINGLE signal H_total [whole + predreg]
    to test whether any failure-AUROC gain stems from cross-signal fusion or merely combining
    whole + predreg aggregations).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from brain_uq.inference.signals import aggregate_image_scores, compute_pixel_signals
from brain_uq.utils.io import PredictionArchive


def _aurc(risks: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores, kind="mergesort")
    r_sorted = risks[order]
    cum_risk = np.cumsum(r_sorted) / np.arange(1, len(r_sorted) + 1)
    return float(cum_risk.mean())


def _safe_auroc(y_bin: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_bin)) < 2:
        return None
    return float(roc_auc_score(y_bin, scores))


def _nested_ridge_oof(X: np.ndarray, y: np.ndarray, fold_ids: np.ndarray) -> np.ndarray:
    preds = np.zeros(len(y), dtype=np.float64)
    unique_folds = sorted(np.unique(fold_ids))
    if len(unique_folds) < 2:
        scaler = StandardScaler()
        xs = scaler.fit_transform(X)
        reg = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(xs, y)
        return reg.predict(xs)
    for f in unique_folds:
        va = fold_ids == f
        tr = ~va
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(X[tr])
        x_va = scaler.transform(X[va])
        reg = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(x_tr, y[tr])
        preds[va] = reg.predict(x_va)
    return preds


def evaluate_oof_fusion(
    oof_archive_path: Path | str,
    fold_ids: np.ndarray | None = None,
    predreg_dilation_px: int = 5,
) -> dict[str, Any]:
    """Evaluate fusion strategies STRICTLY on OOF CV predictions (R4, R19)."""
    path = Path(oof_archive_path)
    meta = PredictionArchive.load_meta(path)
    if meta.get("split") != "oof":
        raise ValueError(f"evaluate_oof_fusion REQUIRES split=='oof', got {meta.get('split')!r}")

    f_ids = (
        np.asarray(fold_ids, dtype=int)
        if fold_ids is not None
        else np.asarray(meta.get("fold_ids", [0] * int(meta["N"])), dtype=int)
    )

    risks_list: list[float] = []
    feats: dict[str, list[float]] = {
        "H_whole": [],
        "H_predreg": [],
        "U_EDL_whole": [],
        "U_EDL_predreg": [],
        "U_Ens_whole": [],
        "U_Ens_predreg": [],
    }
    has_edl = bool(meta.get("has_strength", False))
    has_ens = int(meta.get("M", 1)) > 1

    for chunk in PredictionArchive.iter_chunks(path, chunk_size=32, load_logits=False, load_strength=has_edl):
        sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
        preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
        gt = (chunk.targets > 0).astype(np.uint8)

        inter = (preds & gt).sum(axis=(1, 2)).astype(np.float64)
        denom = preds.sum(axis=(1, 2)).astype(np.float64) + gt.sum(axis=(1, 2)).astype(np.float64)
        dices = np.where(denom > 0, 2.0 * inter / denom, 1.0)
        risks_list.extend((1.0 - dices).tolist())

        h_w, _ = aggregate_image_scores(sigs["H_total"], preds, "whole", predreg_dilation_px)
        h_p, _ = aggregate_image_scores(sigs["H_total"], preds, "predreg", predreg_dilation_px)
        feats["H_whole"].extend(h_w.tolist())
        feats["H_predreg"].extend(h_p.tolist())

        if has_edl and "U_EDL" in sigs:
            u_w, _ = aggregate_image_scores(sigs["U_EDL"], preds, "whole", predreg_dilation_px)
            u_p, _ = aggregate_image_scores(sigs["U_EDL"], preds, "predreg", predreg_dilation_px)
            feats["U_EDL_whole"].extend(u_w.tolist())
            feats["U_EDL_predreg"].extend(u_p.tolist())
        if has_ens:
            e_w, _ = aggregate_image_scores(sigs["U_Ens"], preds, "whole", predreg_dilation_px)
            e_p, _ = aggregate_image_scores(sigs["U_Ens"], preds, "predreg", predreg_dilation_px)
            feats["U_Ens_whole"].extend(e_w.tolist())
            feats["U_Ens_predreg"].extend(e_p.tolist())

    risks = np.asarray(risks_list, dtype=np.float64)
    fail_08 = (1.0 - risks < 0.80).astype(int)
    fail_05 = (1.0 - risks < 0.50).astype(int)
    aurc_oracle = _aurc(risks, risks)

    def _summarize(name: str, sc: np.ndarray) -> dict[str, Any]:
        a = _aurc(risks, sc)
        return {
            "name": name,
            "aurc": round(a, 6),
            "e_aurc": round(a - aurc_oracle, 6),
            "auroc_dice_lt_08": _safe_auroc(fail_08, sc),
            "auroc_dice_lt_05": _safe_auroc(fail_05, sc),
        }

    h_w_arr = np.asarray(feats["H_whole"])
    h_p_arr = np.asarray(feats["H_predreg"])
    results: dict[str, Any] = {
        "n_oof": int(len(risks)),
        "aurc_oracle": round(aurc_oracle, 6),
        "aurc_random": round(float(risks.mean()), 6),
        "signals": {},
    }
    results["signals"]["H_whole"] = _summarize("H_whole", h_w_arr)
    results["signals"]["H_predreg"] = _summarize("H_predreg", h_p_arr)

    # Mandatory control: Ridge on single signal H (whole + predreg)
    x_ctrl = np.column_stack([h_w_arr, h_p_arr])
    ctrl_pred = _nested_ridge_oof(x_ctrl, risks, f_ids)
    results["signals"]["F_ridge_control_H"] = _summarize("F_ridge_control_H", ctrl_pred)

    if has_edl and len(feats["U_EDL_whole"]) == len(risks):
        u_w_arr = np.asarray(feats["U_EDL_whole"])
        u_p_arr = np.asarray(feats["U_EDL_predreg"])
        results["signals"]["U_EDL_whole"] = _summarize("U_EDL_whole", u_w_arr)
        results["signals"]["U_EDL_predreg"] = _summarize("U_EDL_predreg", u_p_arr)

        if has_ens and len(feats["U_Ens_whole"]) == len(risks):
            e_w_arr = np.asarray(feats["U_Ens_whole"])
            e_p_arr = np.asarray(feats["U_Ens_predreg"])
            results["signals"]["U_Ens_whole"] = _summarize("U_Ens_whole", e_w_arr)
            results["signals"]["U_Ens_predreg"] = _summarize("U_Ens_predreg", e_p_arr)
            r_rank = 0.5 * (rankdata(u_w_arr) + rankdata(e_w_arr)) / len(risks)
            results["signals"]["F_rank_dual"] = _summarize("F_rank_dual", r_rank)
            x_dual = np.column_stack([u_w_arr, u_p_arr, e_w_arr, e_p_arr])
        else:
            r_rank = 0.5 * (rankdata(u_w_arr) + rankdata(h_w_arr)) / len(risks)
            results["signals"]["F_rank_edl_H"] = _summarize("F_rank_edl_H", r_rank)
            x_dual = np.column_stack([u_w_arr, u_p_arr, h_w_arr, h_p_arr])

        dual_pred = _nested_ridge_oof(x_dual, risks, f_ids)
        results["signals"]["F_ridge_dual"] = _summarize("F_ridge_dual", dual_pred)
        results["control_delta_aurc_dual_minus_Hctrl"] = round(
            results["signals"]["F_ridge_dual"]["aurc"]
            - results["signals"]["F_ridge_control_H"]["aurc"],
            6,
        )

    return results

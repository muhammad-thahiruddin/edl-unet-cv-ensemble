"""CLI 09: Single-pass final evaluation on the clean test split across all models and metrics (R4, R9-R14, R17, R19)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from brain_uq.inference.signals import (
    aggregate_image_scores,
    compute_pixel_signals,
    enumerate_ensemble_size_subsets,
)
from brain_uq.inference.temperature_scaling import export_temperature_scaled_archive
from brain_uq.metrics.calibration import (
    aggregate_ece_from_image_bins,
    bootstrap_ece_ci,
    compute_calibration_per_image_stats,
)
from brain_uq.metrics.error_detection import (
    accumulate_pixel_hist_for_image,
    bootstrap_pixel_auc_ci,
    compute_image_level_correlations,
    compute_sueo_and_ueo,
    normalize_signal_01,
)
from brain_uq.metrics.segmentation import compute_per_image_metrics, summarize_stratified
from brain_uq.metrics.selective_prediction import (
    DEFAULT_COVERAGES,
    compute_pixel_rejection_audit,
    compute_qubrats_score,
    compute_slice_risk_coverage,
)
from brain_uq.metrics.stats import (
    cluster_bootstrap_ci,
    holm_bonferroni,
    paired_bootstrap_ci,
    tost_paired,
    wilcoxon_paired,
)
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import PredictionArchive, atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger


def evaluate_variant_archive(
    archive_path: Path,
    test_meta_df: pd.DataFrame,
    roi_radius: int = 10,
    boundary_radius: int = 5,
    predreg_dilation: int = 5,
    n_bootstrap: int = 2000,
    chunk_size: int = 32,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Stream-evaluate one PredictionArchive on clean test set (< 350 MB RAM)."""
    meta = PredictionArchive.load_meta(archive_path)
    has_edl = bool(meta.get("has_strength", False))
    m_members = int(meta["M"])
    n_imgs = int(meta["N"])

    meta_by_uid = test_meta_df.set_index("sample_uid")
    sig_names = (
        ["H_total", "H_expected", "MI", "U_Ens", "U_EDL", "one_minus_conf"]
        if has_edl
        else ["H_total", "H_expected", "MI", "U_Ens", "one_minus_conf"]
    )
    if m_members == 1:
        sig_names = [s for s in sig_names if s not in ("MI", "U_Ens")]

    per_img_rows: list[dict[str, Any]] = []
    # Calibration accumulators
    g_cnt, g_sc, g_sa = [], [], []
    r_cnt, r_sc, r_sa = [], [], []
    brier_g, nll_g, brier_r, nll_r = [], [], [], []
    max_ps, min_us, bg_vacs, bg_confs = [], [], [], []

    # 100%-pixel histograms per image per signal per region (compact 4096 bins)
    n_bins = 2048
    hists: dict[str, dict[str, tuple[list[np.ndarray], list[np.ndarray]]]] = {
        s: {reg: ([], []) for reg in ("global", "roi", "boundary")} for s in sig_names
    }
    sueo_vals: dict[str, list[float]] = {s: [] for s in sig_names}
    ueo_vals: dict[str, list[float]] = {s: [] for s in sig_names}
    qu_vals: dict[str, list[dict[str, float]]] = {s: [] for s in sig_names}
    pix_rej_acc: dict[str, dict[str, list[dict[str, float]]]] = {
        s: {f"{c:.2f}": [] for c in DEFAULT_COVERAGES} for s in sig_names
    }

    # Ensemble-size ablation M = 1..M (R9) + single-model per-fold Dice (R6)
    subsets_map = enumerate_ensemble_size_subsets(m_members) if m_members > 1 else {1: [(0,)]}
    subset_dices: dict[int, list[float]] = {m: [] for m in subsets_map}
    member_per_img_dices = np.zeros((m_members, n_imgs), dtype=np.float64)

    img_cursor = 0
    for chunk in PredictionArchive.iter_chunks(
        archive_path, chunk_size=chunk_size, load_logits=False, load_strength=has_edl
    ):
        sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
        preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
        gt = (chunk.targets > 0).astype(np.uint8)
        err = (preds != gt)

        # Image-level aggregated scores (whole & predreg)
        img_w: dict[str, np.ndarray] = {}
        img_p: dict[str, np.ndarray] = {}
        for s in sig_names:
            sw, _ = aggregate_image_scores(sigs[s], preds, "whole", predreg_dilation)
            sp, _ = aggregate_image_scores(sigs[s], preds, "predreg", predreg_dilation)
            img_w[s] = sw
            img_p[s] = sp

        b_len = len(gt)
        for i in range(b_len):
            uid = str(chunk.sample_uids[i])
            seg_m = compute_per_image_metrics(preds[i], gt[i], compute_boundary=True)
            row: dict[str, Any] = {"sample_uid": uid, **seg_m}
            if uid in meta_by_uid.index:
                mrow = meta_by_uid.loc[uid]
                for col in ("tumor_type", "plane", "size_tertile", "cluster_id"):
                    if col in mrow:
                        row[col] = mrow[col]
            for s in sig_names:
                row[f"{s}_whole"] = float(img_w[s][i])
                row[f"{s}_predreg"] = float(img_p[s][i])

            # Per-member single-model Dice & M=1..5 subset ablation
            for m_idx in range(m_members):
                pm = chunk.member_probs[m_idx, i] >= 0.5
                inter = int(np.logical_and(pm, gt[i] > 0).sum())
                denom = int(pm.sum()) + int((gt[i] > 0).sum())
                member_per_img_dices[m_idx, img_cursor] = 2.0 * inter / denom if denom > 0 else 1.0
            row["single_model_mean_dice"] = float(member_per_img_dices[:, img_cursor].mean())
            per_img_rows.append(row)

            # Calibration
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
            bg_confs.append(cal["bg_conf_mean"])
            if "min_u_edl" in cal:
                min_us.append(cal["min_u_edl"])
            if "bg_vacuity_median" in cal:
                bg_vacs.append(cal["bg_vacuity_median"])

            # Error detection & QU-BraTS per signal
            for s in sig_names:
                u_norm = normalize_signal_01(sigs[s][i], s)
                reg_h = accumulate_pixel_hist_for_image(
                    u_norm, err[i], gt[i], n_bins=n_bins, roi_radius=roi_radius, boundary_radius=boundary_radius
                )
                for reg_name, (pos_h, neg_h) in reg_h.items():
                    hists[s][reg_name][0].append(pos_h)
                    hists[s][reg_name][1].append(neg_h)

                ov_u = compute_sueo_and_ueo(u_norm, err[i], n_thresholds=25)
                sueo_vals[s].append(ov_u["sueo"])
                ueo_vals[s].append(ov_u["ueo"])
                qu_vals[s].append(compute_qubrats_score(preds[i], gt[i], sigs[s][i], n_thresholds=100))

                prej = compute_pixel_rejection_audit(
                    preds[i], gt[i], sigs[s][i], coverages=DEFAULT_COVERAGES, boundary_radius=boundary_radius
                )
                for ck, cv_dict in prej.items():
                    pix_rej_acc[s][ck].append(cv_dict)

            # Ensemble size ablation M = 1..M
            if m_members > 1:
                for m_size, combos in subsets_map.items():
                    combo_dices = []
                    for comb in combos:
                        p_sub = chunk.member_probs[list(comb), i].mean(axis=0) >= 0.5
                        inter = int(np.logical_and(p_sub, gt[i] > 0).sum())
                        denom = int(p_sub.sum()) + int((gt[i] > 0).sum())
                        combo_dices.append(2.0 * inter / denom if denom > 0 else 1.0)
                    subset_dices[m_size].append(float(np.mean(combo_dices)))

            img_cursor += 1

    per_img_df = pd.DataFrame(per_img_rows)
    seg_summary = summarize_stratified(per_img_df)
    per_fold_means = [float(member_per_img_dices[m].mean()) for m in range(m_members)]
    seg_summary["single_model_reference"] = {
        "per_member_mean_dice": per_fold_means,
        "mean_across_members": float(np.mean(per_fold_means)),
        "sd_across_members": float(np.std(per_fold_means, ddof=1)) if m_members > 1 else 0.0,
        "ensemble_vs_single_mean_wilcoxon": wilcoxon_paired(
            per_img_df["dice"].values, per_img_df["single_model_mean_dice"].values
        ),
    }
    if m_members > 1:
        seg_summary["ensemble_size_ablation"] = {
            str(m_sz): float(np.mean(vals)) for m_sz, vals in subset_dices.items()
        }

    # Aggregate calibration
    g_cnt_arr, g_sc_arr, g_sa_arr = np.asarray(g_cnt), np.asarray(g_sc), np.asarray(g_sa)
    r_cnt_arr, r_sc_arr, r_sa_arr = np.asarray(r_cnt), np.asarray(r_sc), np.asarray(r_sa)
    ece_g, bins_g = aggregate_ece_from_image_bins(g_cnt_arr, g_sc_arr, g_sa_arr)
    ece_r, bins_r = aggregate_ece_from_image_bins(r_cnt_arr, r_sc_arr, r_sa_arr)
    cal_summary: dict[str, Any] = {
        "ece_global": ece_g,
        "ece_global_ci": bootstrap_ece_ci(g_cnt_arr, g_sc_arr, g_sa_arr, n_iter=min(n_bootstrap, 2000)),
        "ece_roi": ece_r,
        "ece_roi_ci": bootstrap_ece_ci(r_cnt_arr, r_sc_arr, r_sa_arr, n_iter=min(n_bootstrap, 2000)),
        "brier_global": float(np.nanmean(brier_g)),
        "brier_roi": float(np.nanmean(brier_r)),
        "nll_global": float(np.nanmean(nll_g)),
        "nll_roi": float(np.nanmean(nll_r)),
        "max_p": float(max(max_ps)),
        "min_u_edl": float(min(min_us)) if min_us else None,
        "bg_conf_mean": float(np.nanmean(bg_confs)),
        "bg_vacuity_median": float(np.median(bg_vacs)) if bg_vacs else None,
        "bins_global": bins_g,
        "bins_roi": bins_r,
    }

    # Aggregate error detection & selective prediction
    pixel_err: dict[str, dict[str, Any]] = {"pixel_global": {}, "pixel_roi": {}, "pixel_boundary": {}}
    for s in sig_names:
        for reg_name in ("global", "roi", "boundary"):
            pos_mat = np.asarray(hists[s][reg_name][0], dtype=np.int64)
            neg_mat = np.asarray(hists[s][reg_name][1], dtype=np.int64)
            pixel_err[f"pixel_{reg_name}"][s] = bootstrap_pixel_auc_ci(
                pos_mat, neg_mat, n_iter=min(n_bootstrap, 1000)
            )
    pixel_err["sueo_mean"] = {s: float(np.mean(sueo_vals[s])) for s in sig_names}
    pixel_err["ueo_mean"] = {s: float(np.mean(ueo_vals[s])) for s in sig_names}
    img_corr = compute_image_level_correlations(
        per_img_df, [f"{s}_whole" for s in sig_names] + [f"{s}_predreg" for s in sig_names]
    )
    pixel_err["image_level_correlations"] = img_corr

    sel_summary: dict[str, Any] = {
        "qu_brats": {
            s: {
                k: float(np.mean([item[k] for item in qu_vals[s]]))
                for k in ("qu_brats_score", "qu_brats_sum3", "auc_dsc", "one_minus_auc_ftp", "one_minus_auc_ftn")
            }
            for s in sig_names
        },
        "pixel_rejection_audit": {
            s: {
                ck: {
                    mk: float(np.mean([it[mk] for it in items]))
                    for mk in ("retained_dice", "pct_gt_tumor_discarded", "pct_gt_boundary_discarded")
                }
                for ck, items in cov_dict.items()
            }
            for s, cov_dict in pix_rej_acc.items()
        },
        "slice_whole": {
            s: compute_slice_risk_coverage(per_img_df["dice"].values, per_img_df[f"{s}_whole"].values)
            for s in sig_names
        },
        "slice_predreg": {
            s: compute_slice_risk_coverage(per_img_df["dice"].values, per_img_df[f"{s}_predreg"].values)
            for s in sig_names
        },
    }
    # Zero-parameter dual-signal rank fusion on clean test (R4 / Isu 2; zero test label fitting)
    if "U_EDL" in sig_names and "U_Ens" in sig_names:
        for mode in ("whole", "predreg"):
            r_dual = 0.5 * (
                rankdata(per_img_df[f"U_EDL_{mode}"].values)
                + rankdata(per_img_df[f"U_Ens_{mode}"].values)
            ) / float(len(per_img_df))
            sel_summary[f"slice_{mode}"]["F_rank_dual"] = compute_slice_risk_coverage(
                per_img_df["dice"].values, r_dual
            )

    return (
        {
            "meta": meta,
            "segmentation": seg_summary,
            "calibration": cal_summary,
            "error_detection": pixel_err,
            "selective_prediction": sel_summary,
        },
        per_img_df,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-pass clean test suite evaluation.")
    p.add_argument("--pred-dir", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--splits-csv", type=Path, default=Path("splits/splits_clean.csv"))
    p.add_argument("--ts-json", type=Path, default=Path("artifacts/oof_gate/temperature_scaling.json"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/eval"))
    p.add_argument("--tost-margin", type=float, default=0.010)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("eval_test_suite", log_file=args.out_dir / "eval_test_suite.log")

    splits_df = pd.read_csv(args.splits_csv)
    test_meta_df = splits_df[splits_df["clean_split"] == "test"].reset_index(drop=True)

    # First apply OOF-fitted Temperature Scaling to any Softmax test archive with logits
    if args.ts_json.exists():
        ts_cfg = json.loads(args.ts_json.read_text(encoding="utf-8"))
        for variant, tinfo in ts_cfg.items():
            src_test = args.pred_dir / variant / "test.npz"
            if not src_test.exists():
                continue
            for tag, tkey in (("ts_global", "T_global"), ("ts_tumor", "T_tumor")):
                dst = args.pred_dir / f"{variant}_{tag}" / "test.npz"
                if not dst.exists():
                    export_temperature_scaled_archive(src_test, float(tinfo[tkey]), dst, tag=tag)
                    logger.info("Exported temperature-scaled test archive: %s (T=%.3f)", dst, tinfo[tkey])

    test_files = sorted(args.pred_dir.glob("*/test.npz"))
    if not test_files:
        raise FileNotFoundError(f"No */test.npz archives found under {args.pred_dir}")

    all_variants: dict[str, Any] = {}
    per_img_dfs: dict[str, pd.DataFrame] = {}

    for tf in test_files:
        vname = tf.parent.name
        logger.info("Evaluating clean test archive: %s", vname)
        res, df_pi = evaluate_variant_archive(
            tf, test_meta_df, n_bootstrap=args.n_bootstrap
        )
        all_variants[vname] = res
        per_img_dfs[vname] = df_pi
        atomic_write_csv(df_pi, args.out_dir / f"per_image_{vname}.csv")

    # Formal pairwise statistical comparisons against baseline & nnU-Net (R10, R11)
    pairwise_stats: dict[str, Any] = {}
    pairs_to_test = [
        ("full_edl_main", "baseline_softmax_pvtv2"),
        ("full_edl_main", "nnunetv2_2d"),
        ("full_edl_main", "deep_ens_edl_pvtv2"),
        ("baseline_softmax_pvtv2", "deep_ens_softmax_pvtv2"),
        ("full_edl_main", "edl_resnet34"),
    ]
    raw_pvals: dict[str, float] = {}
    for va, vb in pairs_to_test:
        if va in per_img_dfs and vb in per_img_dfs:
            da = per_img_dfs[va].set_index("sample_uid")
            db = per_img_dfs[vb].set_index("sample_uid").loc[da.index]
            cids = da["cluster_id"].values if "cluster_id" in da.columns else np.arange(len(da))
            w = wilcoxon_paired(da["dice"].values, db["dice"].values)
            key = f"{va}_vs_{vb}"
            raw_pvals[key] = w["p_value"]
            pairwise_stats[key] = {
                "dice_wilcoxon": w,
                "dice_paired_bootstrap": paired_bootstrap_ci(da["dice"].values, db["dice"].values, n_iter=args.n_bootstrap),
                "dice_cluster_bootstrap": cluster_bootstrap_ci(da["dice"].values, cids, db["dice"].values, n_iter=args.n_bootstrap),
                "dice_tost": tost_paired(da["dice"].values, db["dice"].values, margin=args.tost_margin),
                "iou_wilcoxon": wilcoxon_paired(da["iou"].values, db["iou"].values),
            }
    if raw_pvals:
        adj = holm_bonferroni(raw_pvals)
        for k, pv in adj.items():
            pairwise_stats[k]["dice_wilcoxon_holm_p"] = pv

    atomic_write_json(
        {"variants": all_variants, "pairwise_comparisons": pairwise_stats},
        args.out_dir / "test_suite_summary.json",
    )
    logger.info("Saved full clean test suite summary to %s/test_suite_summary.json", args.out_dir)


if __name__ == "__main__":
    main()

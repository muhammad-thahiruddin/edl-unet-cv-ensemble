"""CLI 12: Regenerate all publication Markdown/LaTeX tables and Figs. 2-6 from evaluation JSONs (R2, R10-R15)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from brain_uq.inference.signals import compute_pixel_signals
from brain_uq.reporting.tables import generate_all_tables
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import PredictionArchive
from brain_uq.utils.logging import setup_logger
from brain_uq.viz.fig_calibration import plot_calibration_reliability
from brain_uq.viz.fig_kl_sensitivity import plot_kl_sensitivity
from brain_uq.viz.fig_ood_shift import plot_ood_and_shift
from brain_uq.viz.fig_predictions_grid import plot_predictions_grid, select_curated_six_rows
from brain_uq.viz.fig_selective_prediction import plot_selective_prediction
from brain_uq.viz.fig_training_curves import plot_training_curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all paper tables and Figs. 2-6.")
    p.add_argument("--eval-dir", type=Path, default=Path("artifacts/eval"))
    p.add_argument("--shifts-dir", type=Path, default=Path("artifacts/eval_shifts"))
    p.add_argument("--oof-gate-dir", type=Path, default=Path("artifacts/oof_gate"))
    p.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    p.add_argument("--pred-dir", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--splits-dir", type=Path, default=Path("splits"))
    p.add_argument("--data-root", type=Path, default=Path("data/brisc2025_full"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/paper"))
    p.add_argument("--main-variant", type=str, default="full_edl_main")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("generate_paper_artifacts")

    # 1. All Markdown + LaTeX tables (Main USG.cls + Supplementary Material)
    tables = generate_all_tables(args.eval_dir, args.splits_dir, args.out_dir, shifts_dir=args.shifts_dir)
    logger.info("Generated %d table files under %s", len(tables), args.out_dir)

    # 2. Fig. 2: Training curves (survival-bias free)
    histories: dict[str, list[pd.DataFrame]] = {}
    for vname in ("full_edl_main", "ablation_dice_digamma", "ablation_dice_only", "baseline_softmax_pvtv2"):
        hfiles = sorted((args.runs_dir / vname / "seed_42").glob("fold_*/fold_*_history.csv"))
        if hfiles:
            histories[vname] = [pd.read_csv(f) for f in hfiles]
    if histories:
        plot_training_curves(histories, fig_dir / "fig_2_training_curves")
        logger.info("Rendered Fig. 2 (training curves)")

    # 3. Fig. 3: Curated 6-row qualitative grid (3 typical incl. pituitary + 3 failures)
    pi_csv = args.eval_dir / f"per_image_{args.main_variant}.csv"
    main_npz = args.pred_dir / args.main_variant / "test.npz"
    if not main_npz.exists():
        main_npz = args.pred_dir / args.main_variant / "curated6_test.npz"
    splits_csv = args.splits_dir / "splits_clean.csv"
    if pi_csv.exists() and main_npz.exists() and splits_csv.exists():
        pi_df = pd.read_csv(pi_csv)
        sp_df = pd.read_csv(splits_csv)[["sample_uid", "img_rel_path"]]
        merged = pi_df.merge(sp_df, on="sample_uid", how="left")
        curated = select_curated_six_rows(merged)
        wanted = set(curated["sample_uid"].astype(str))
        found_map: dict[str, dict[str, Any]] = {}
        meta = PredictionArchive.load_meta(main_npz)
        for chunk in PredictionArchive.iter_chunks(
            main_npz, chunk_size=32, load_strength=bool(meta.get("has_strength", False))
        ):
            sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
            for i, uid in enumerate(chunk.sample_uids.tolist()):
                if uid in wanted:
                    found_map[uid] = {
                        "pred": (sigs["p_mean"][i] >= 0.5).astype("uint8"),
                        "gt": chunk.targets[i],
                        "U_EDL": sigs.get("U_EDL")[i] if "U_EDL" in sigs else None,
                        "U_Ens": sigs["U_Ens"][i] if "U_Ens" in sigs else sigs["H_total"][i],
                        "H_total": sigs["H_total"][i],
                    }
        samples_data = []
        for r in curated.itertuples(index=False):
            d = found_map[str(r.sample_uid)]
            d["dice"] = float(r.dice)
            samples_data.append(d)
        plot_predictions_grid(curated, samples_data, args.data_root, fig_dir / "fig_3_predictions_grid")
        logger.info("Rendered Fig. 3 (curated 6-row grid)")

    # 4. Fig. 4 (Calibration: 6 key representative methods) & Fig. 5 (Selective prediction 2-panel)
    ts_json = args.eval_dir / "test_suite_summary.json"
    if ts_json.exists():
        ts = json.loads(ts_json.read_text(encoding="utf-8"))
        variants = ts.get("variants", {})
        cal_order = [
            "full_edl_main",
            "deep_ens_edl_pvtv2",
            "baseline_softmax_pvtv2",
            "baseline_softmax_pvtv2_ts_tumor",
            "mc_dropout_pvtv2",
            "nnunetv2_2d",
        ]
        cal_dict = {k: variants[k]["calibration"] for k in cal_order if k in variants and "calibration" in variants[k]}
        if cal_dict:
            plot_calibration_reliability(cal_dict, fig_dir / "fig_4_calibration_roi", region="roi")
            logger.info("Rendered Fig. 4 (10-bin calibration ROI + log counts)")

        slice_specs = [
            ("full_edl_main", "U_EDL"),
            ("full_edl_main", "H_total"),
            ("mc_dropout_pvtv2", "H_total"),
            ("nnunetv2_2d", "H_total"),
            ("baseline_softmax_pvtv2", "H_total"),
            ("baseline_softmax_pvtv2_ts_tumor", "H_total"),
        ]
        pixel_specs = [
            ("full_edl_main", "H_total"),
            ("full_edl_main", "U_EDL"),
            ("full_edl_main", "U_Ens"),
            ("baseline_softmax_pvtv2", "H_total"),
        ]
        slice_curves: dict[str, Any] = {}
        for vkey, skey in slice_specs:
            sel = variants.get(vkey, {}).get("selective_prediction", {})
            if skey in sel.get("slice_predreg", {}):
                slice_curves[f"{vkey}::{skey}"] = sel["slice_predreg"][skey]
        pixel_audit: dict[str, Any] = {}
        for vkey, skey in pixel_specs:
            sel = variants.get(vkey, {}).get("selective_prediction", {})
            if skey in sel.get("pixel_rejection_audit", {}):
                pixel_audit[f"{vkey}::{skey}"] = sel["pixel_rejection_audit"][skey]
        if slice_curves:
            plot_selective_prediction(slice_curves, pixel_audit, fig_dir / "fig_5_selective_prediction")
            logger.info("Rendered Fig. 5 (2-panel selective prediction)")

    # 5. Fig. 6: OOD & Shift (curated publication panels)
    sh_json = args.shifts_dir / "shifts_and_external_summary.json"
    if sh_json.exists():
        sh = json.loads(sh_json.read_text(encoding="utf-8"))
        sbv = sh.get("shifts_by_variant", {})
        brats = sh.get("brats2021", {})

        gauss_specs = [
            ("full_edl_main", "U_EDL"),
            ("full_edl_main", "U_Ens"),
            ("deep_ens_edl_pvtv2", "U_EDL"),
            ("baseline_softmax_pvtv2", "H_total"),
            ("mc_dropout_pvtv2", "H_total"),
        ]
        gauss_map: dict[str, dict[str, float]] = {}
        for vkey, sig in gauss_specs:
            smap = sbv.get(vkey, {})
            for sig_str in ("0.05", "0.10", "0.20", "0.50"):
                sname = f"gaussian_sigma_{sig_str}"
                if sname in smap and f"{sig}_whole" in smap[sname]:
                    gauss_map.setdefault(f"{vkey}::{sig}", {})[sig_str] = smap[sname][f"{sig}_whole"]["auroc"]

        art_shifts = [
            "mri_bias_field_severe",
            "mri_motion_mild",
            "mri_motion_moderate",
            "mri_ghosting_severe",
            "mri_spike_severe",
            "resolution_down_4x",
        ]
        art_specs = [
            ("full_edl_main", "U_EDL"),
            ("full_edl_main", "H_total"),
            ("baseline_softmax_pvtv2", "H_total"),
            ("mc_dropout_pvtv2", "H_total"),
        ]
        art_map: dict[str, dict[str, float]] = {}
        for vkey, sig in art_specs:
            smap = sbv.get(vkey, {})
            row_map: dict[str, float] = {}
            for sn in art_shifts:
                if sn in smap and f"{sig}_whole" in smap[sn]:
                    row_map[sn] = smap[sn][f"{sig}_whole"]["auroc"]
            for bseq in ("flair", "t2"):
                bkey = f"ood_auroc_{sig}_whole"
                if bseq in brats.get(vkey, {}) and bkey in brats[vkey][bseq]:
                    row_map[f"brats_{bseq}"] = brats[vkey][bseq][bkey]
            if row_map:
                art_map[f"{vkey}::{sig}"] = row_map

        # Empirical vacuity regimes for Panel (b)
        fe_sh = sbv.get("full_edl_main", {})
        fe_br = brats.get("full_edl_main", {})
        vac_regimes: dict[str, dict[str, Any]] = {}
        if "gaussian_sigma_0.20" in fe_sh:
            sv0 = fe_sh["gaussian_sigma_0.20"]["strength_vacuity_shift"]
            vac_regimes["Clean"] = {"u_whole": sv0["clean_u_whole"], "u_predreg": sv0["clean_u_predreg"]}
            vac_regimes["Motion\n(Mod.)"] = {
                "u_whole": fe_sh["mri_motion_moderate"]["strength_vacuity_shift"]["shifted_u_whole"],
                "u_predreg": fe_sh["mri_motion_moderate"]["strength_vacuity_shift"]["shifted_u_predreg"],
            }
            vac_regimes["Gauss\n$\\sigma=0.20$"] = {"u_whole": sv0["shifted_u_whole"], "u_predreg": sv0["shifted_u_predreg"]}
            if "t2" in fe_br:
                svt = fe_br["t2"]["strength_vacuity_shift"]
                vac_regimes["BraTS\nT2"] = {"u_whole": svt["shifted_u_whole"], "u_predreg": svt["shifted_u_predreg"]}

        if gauss_map:
            plot_ood_and_shift(gauss_map, art_map, vac_regimes or None, fig_dir / "fig_6_ood_shift")
            logger.info("Rendered Fig. 6 (OOD & shift)")

    # 6. KL Sensitivity Figure (from OOF Gate)
    kl_json = args.oof_gate_dir / "kl_sweep_oof.json"
    if kl_json.exists():
        kl = json.loads(kl_json.read_text(encoding="utf-8"))
        edl_rows = [r for r in kl.get("oof_variants", []) if r.get("is_edl")]
        if edl_rows:
            plot_kl_sensitivity(edl_rows, fig_dir / "fig_kl_sensitivity")
            logger.info("Rendered KL sensitivity figure")


if __name__ == "__main__":
    main()

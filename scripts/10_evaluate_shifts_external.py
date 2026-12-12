"""CLI 10: Evaluate realistic OOD shifts (Gaussian + DeLong + S/u, TorchIO MRI artifacts,
contrast/resolution, BRISC no_tumor, cross-plane 3-model ensemble UQ, and zero-shot BraTS 2021)
(R5, R15, R16).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from brain_uq.config import load_config
from brain_uq.data.dataset import BRISCSegDataset, BraTS2021SliceDataset, NoTumorDataset
from brain_uq.data.shifts import build_shift_registry
from brain_uq.inference.predictor import predict_ensemble
from brain_uq.inference.signals import aggregate_image_scores, compute_pixel_signals
from brain_uq.metrics.ood_and_shift import (
    evaluate_cross_plane_matrix,
    evaluate_no_tumor,
    evaluate_ood_detection,
    summarize_strength_vacuity_shift,
)
from brain_uq.metrics.segmentation import compute_per_image_metrics
from brain_uq.metrics.stats import delong_roc_test
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import PredictionArchive, atomic_write_json
from brain_uq.utils.logging import setup_logger


def _extract_scores_from_archive(
    archive_path: Path,
    predreg_dilation: int = 5,
) -> dict[str, np.ndarray]:
    meta = PredictionArchive.load_meta(archive_path)
    has_edl = bool(meta.get("has_strength", False))
    out: dict[str, list[float]] = {"dice": []}
    for chunk in PredictionArchive.iter_chunks(archive_path, chunk_size=32, load_strength=has_edl):
        sigs = compute_pixel_signals(chunk.member_probs, chunk.member_strength)
        preds = (sigs["p_mean"] >= 0.5).astype(np.uint8)
        gt = (chunk.targets > 0).astype(np.uint8)
        for i in range(len(gt)):
            out["dice"].append(compute_per_image_metrics(preds[i], gt[i], compute_boundary=False)["dice"])
        for sname in ("H_total", "U_Ens", "MI", "U_EDL", "S_mean", "one_minus_conf"):
            if sname not in sigs:
                continue
            sw, _ = aggregate_image_scores(sigs[sname], preds, "whole", predreg_dilation)
            sp, _ = aggregate_image_scores(sigs[sname], preds, "predreg", predreg_dilation)
            out.setdefault(f"{sname}_whole", []).extend(sw.tolist())
            out.setdefault(f"{sname}_predreg", []).extend(sp.tolist())
    return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}


def _parse_overrides(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in pairs or []:
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate OOD shifts, no_tumor, cross-plane, and BraTS 2021.")
    p.add_argument("--configs", type=Path, nargs="+", required=True, help="Experiment YAML configs to evaluate")
    p.add_argument("--pred-dir", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--splits-csv", type=Path, default=Path("splits/splits_clean.csv"))
    p.add_argument("--no-tumor-csv", type=Path, default=Path("splits/no_tumor_clean.csv"))
    p.add_argument("--brats-csv", type=Path, default=Path("splits/brats2021_eval.csv"))
    p.add_argument("--brats-root", type=Path, default=None)
    p.add_argument("--cross-plane-config", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("artifacts/eval_shifts"))
    p.add_argument("--shifts", type=str, default=None, help="Optional comma-separated shift subset")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--override", action="append", default=None)
    p.add_argument("--debug-max-samples", type=int, default=None, help="Optional slice cap for fast debug validation only")
    p.add_argument("--cleanup-temp-archives", action="store_true", help="Delete per-shift/no_tumor .npz immediately after scoring to cap disk < 1 GB")
    p.add_argument("--require-torchio", action="store_true")
    return p.parse_args()


def _ckpts_for_cfg(cfg: dict[str, Any]) -> list[Path]:
    rdir = Path(cfg["paths"]["run_dir"])
    if cfg.get("experiment_group") == "deep_ensemble":
        return [rdir / f"member_{m}" / f"member_{m}_final.pth" for m in range(len(cfg["training"]["seeds"]))]
    n_f = int(cfg["training"].get("n_folds", 5))
    seed = int(cfg["training"].get("seeds", [42])[0])
    return [rdir / f"seed_{seed}" / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(n_f)]


def main() -> None:
    args = parse_args()
    limit_cpu_threads(2)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("eval_shifts", log_file=args.out_dir / "eval_shifts.log")

    overrides = _parse_overrides(args.override)
    if args.data_root is not None:
        overrides["data.data_root"] = args.data_root

    splits_df = pd.read_csv(args.splits_csv)
    test_df = splits_df[splits_df["clean_split"] == "test"].reset_index(drop=True)
    if args.debug_max_samples is not None:
        test_df = test_df.iloc[: int(args.debug_max_samples)].reset_index(drop=True)
    shift_reg = build_shift_registry(require_torchio=args.require_torchio)
    if args.shifts:
        wanted = {s.strip() for s in args.shifts.split(",")}
        shift_reg = {k: v for k, v in shift_reg.items() if k in wanted}

    all_results: dict[str, Any] = {"shifts_by_variant": {}, "no_tumor": {}, "brats2021": {}}

    for cfg_path in args.configs:
        cfg = load_config(cfg_path, overrides=overrides)
        vname = cfg["run_name"]
        ckpts = [p for p in _ckpts_for_cfg(cfg) if p.exists()]
        clean_npz = args.pred_dir / vname / "test.npz"
        if not clean_npz.exists() or not ckpts:
            logger.warning("Skipping %s (missing clean test.npz or checkpoints)", vname)
            continue

        mc_passes = (
            int(cfg["inference"].get("mc_dropout_passes", 20))
            if cfg["model"]["architecture"] == "mc_dropout_unet"
            else 1
        )
        clean_sc = _extract_scores_from_archive(clean_npz)
        if args.debug_max_samples is not None:
            clean_sc = {k: v[: len(test_df)] for k, v in clean_sc.items()}
        v_shift_res: dict[str, Any] = {}

        # 1. Synthetic Gaussian + Realistic MRI Artifacts + Contrast/Resolution
        for s_idx, (sname, sfn) in enumerate(shift_reg.items(), start=1):
            logger.info("Variant %s | shift %d/%d: %s", vname, s_idx, len(shift_reg), sname)
            shift_npz = args.out_dir / "shift_archives" / vname / f"{sname}.npz"
            if not shift_npz.exists():
                ds_shift = BRISCSegDataset(
                    test_df,
                    data_root=cfg["data"]["data_root"],
                    img_size=int(cfg["data"]["img_size"]),
                    shift_fn=sfn,
                )
                predict_ensemble(
                    ckpts, cfg, ds_shift, shift_npz, split_name=f"shift_{sname}", mc_passes=mc_passes
                )
            sh_sc = _extract_scores_from_archive(shift_npz)

            det: dict[str, Any] = {"shifted_per_image_dice_mean": float(sh_sc["dice"].mean())}
            for skey in ("U_EDL_whole", "U_Ens_whole", "H_total_whole", "MI_whole", "one_minus_conf_whole", "U_EDL_predreg", "H_total_predreg"):
                if skey in clean_sc and skey in sh_sc:
                    det[skey] = evaluate_ood_detection(clean_sc[skey], sh_sc[skey])

            # Paired DeLong tests (U_EDL vs U_Ens & U_EDL vs H_total)
            y_ood = np.concatenate([np.zeros(len(clean_sc["dice"]), dtype=int), np.ones(len(sh_sc["dice"]), dtype=int)])
            delong: dict[str, Any] = {}
            for a_k, b_k in (("U_EDL_whole", "U_Ens_whole"), ("U_EDL_whole", "H_total_whole"), ("H_total_whole", "U_Ens_whole")):
                if a_k in clean_sc and b_k in clean_sc:
                    delong[f"{a_k}_vs_{b_k}"] = delong_roc_test(
                        y_ood,
                        np.concatenate([clean_sc[a_k], sh_sc[a_k]]),
                        np.concatenate([clean_sc[b_k], sh_sc[b_k]]),
                    )
            det["delong_tests"] = delong

            # Empirical Eq. (9) S & u distribution shift check
            if "S_mean_whole" in clean_sc and "U_EDL_whole" in clean_sc:
                det["strength_vacuity_shift"] = summarize_strength_vacuity_shift(
                    clean_sc["S_mean_whole"],
                    clean_sc["U_EDL_whole"],
                    sh_sc["S_mean_whole"],
                    sh_sc["U_EDL_whole"],
                    clean_sc.get("U_EDL_predreg"),
                    sh_sc.get("U_EDL_predreg"),
                )
            v_shift_res[sname] = det
            if args.cleanup_temp_archives and shift_npz.exists():
                shift_npz.unlink()
        all_results["shifts_by_variant"][vname] = v_shift_res

        # 2. BRISC no_tumor false-positive & uncertainty audit (R5)
        if args.no_tumor_csv.exists():
            nt_df = pd.read_csv(args.no_tumor_csv)
            if args.debug_max_samples is not None:
                nt_df = nt_df[nt_df["kept"].astype(bool)].iloc[: int(args.debug_max_samples)].reset_index(drop=True)
            nt_npz = args.out_dir / "no_tumor_archives" / f"{vname}_no_tumor.npz"
            if not nt_npz.exists():
                nt_ds = NoTumorDataset(nt_df, data_root=cfg["data"]["data_root"], img_size=int(cfg["data"]["img_size"]))
                predict_ensemble(ckpts, cfg, nt_ds, nt_npz, split_name="no_tumor", mc_passes=mc_passes)
            all_results["no_tumor"][vname] = evaluate_no_tumor(nt_npz)
            if args.cleanup_temp_archives and nt_npz.exists():
                nt_npz.unlink()
        # Write incremental checkpoint after each variant so partial progress is never lost
        atomic_write_json(all_results, args.out_dir / "shifts_and_external_summary.json")

        # 3. External Zero-Shot BraTS 2021 evaluation (R15 / B6)
        if args.brats_root is not None and args.brats_csv.exists():
            bdf = pd.read_csv(args.brats_csv)
            if "max_cos_to_brisc" in bdf.columns and float(bdf["max_cos_to_brisc"].max()) >= 0.85:
                raise RuntimeError("BraTS 2021 overlap guard triggered: max_cos_to_brisc >= 0.85")
            brats_res: dict[str, Any] = {}
            for seq, sub_b in bdf.groupby("sequence"):
                if args.debug_max_samples is not None:
                    sub_b = sub_b.iloc[: int(args.debug_max_samples)].reset_index(drop=True)
                b_npz = args.out_dir / "brats_archives" / f"{vname}_{seq}.npz"
                if not b_npz.exists():
                    b_ds = BraTS2021SliceDataset(sub_b, brats_root=args.brats_root, img_size=int(cfg["data"]["img_size"]))
                    predict_ensemble(ckpts, cfg, b_ds, b_npz, split_name=f"brats2021_{seq}", mc_passes=mc_passes)
                b_sc = _extract_scores_from_archive(b_npz)
                seq_entry: dict[str, Any] = {
                    "n_slices": int(len(sub_b)),
                    "per_image_dice_mean": float(b_sc["dice"].mean()),
                    "per_image_dice_sd": float(b_sc["dice"].std(ddof=1)) if len(b_sc["dice"]) > 1 else 0.0,
                    "per_image_dice_median": float(np.median(b_sc["dice"])),
                }
                for skey in ("U_EDL_whole", "U_Ens_whole", "H_total_whole", "MI_whole", "one_minus_conf_whole", "U_EDL_predreg", "H_total_predreg"):
                    if skey in clean_sc and skey in b_sc:
                        seq_entry[f"ood_auroc_{skey}"] = evaluate_ood_detection(clean_sc[skey], b_sc[skey])["auroc"]
                if "S_mean_whole" in clean_sc and "U_EDL_whole" in clean_sc:
                    seq_entry["strength_vacuity_shift"] = summarize_strength_vacuity_shift(
                        clean_sc["S_mean_whole"],
                        clean_sc["U_EDL_whole"],
                        b_sc["S_mean_whole"],
                        b_sc["U_EDL_whole"],
                        clean_sc.get("U_EDL_predreg"),
                        b_sc.get("U_EDL_predreg"),
                    )
                brats_res[str(seq)] = seq_entry
                if args.cleanup_temp_archives and b_npz.exists():
                    b_npz.unlink()
            all_results["brats2021"][vname] = brats_res
            atomic_write_json(all_results, args.out_dir / "shifts_and_external_summary.json")

    # 4. Cross-plane 3x3 3-model ensemble evaluation (R16)
    if args.cross_plane_config is not None and args.cross_plane_config.exists():
        cp_cfg = load_config(args.cross_plane_config, overrides=overrides)
        cp_dir = Path(cp_cfg["paths"]["run_dir"])
        planes = list(cp_cfg.get("planes", ["ax", "co", "sa"]))
        archives_3x3: dict[tuple[str, str], Path] = {}
        for src in planes:
            src_ckpts = [cp_dir / src / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(int(cp_cfg["training"]["n_folds"]))]
            if not all(p.exists() for p in src_ckpts):
                continue
            for tgt in planes:
                tgt_df = test_df[test_df["plane"] == tgt].reset_index(drop=True)
                if len(tgt_df) == 0:
                    continue
                out_p = args.out_dir / "cross_plane_archives" / f"{src}_to_{tgt}.npz"
                if not out_p.exists():
                    tgt_ds = BRISCSegDataset(tgt_df, data_root=cp_cfg["data"]["data_root"], img_size=int(cp_cfg["data"]["img_size"]))
                    predict_ensemble(src_ckpts, cp_cfg, tgt_ds, out_p, split_name=f"cp_{src}_to_{tgt}")
                archives_3x3[(src, tgt)] = out_p
        if archives_3x3:
            all_results["cross_plane"] = evaluate_cross_plane_matrix(archives_3x3)

    atomic_write_json(all_results, args.out_dir / "shifts_and_external_summary.json")
    logger.info("Saved shift & external evaluation to %s/shifts_and_external_summary.json", args.out_dir)


if __name__ == "__main__":
    main()

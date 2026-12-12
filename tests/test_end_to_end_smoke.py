"""Gate 2 end-to-end CPU smoke test: runs mini 1-epoch EDL, Softmax, MC Dropout,
auto-resume verification, OOF Gate, test evaluation, shifts, no_tumor, compute benchmark,
and paper table/figure generation in < 60 seconds on CPU with low RAM.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from brain_uq.config import load_config
from brain_uq.data.dataset import BRISCSegDataset, NoTumorDataset
from brain_uq.data.shifts import build_shift_registry
from brain_uq.inference.fusion import evaluate_oof_fusion
from brain_uq.inference.predictor import predict_ensemble, predict_oof_cv
from brain_uq.inference.temperature_scaling import (
    export_temperature_scaled_archive,
    fit_temperature_oof,
)
from brain_uq.inference.tta import predict_tta_4way
from brain_uq.metrics.compute_benchmark import benchmark_model_compute
from brain_uq.metrics.ood_and_shift import evaluate_no_tumor
from brain_uq.models.factory import build_model
from brain_uq.reporting.tables import generate_all_tables
from brain_uq.training.cv_trainer import run_cv_training
from brain_uq.training.deep_ensemble_trainer import run_deep_ensemble_training
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.viz.fig_calibration import plot_calibration_reliability
from brain_uq.viz.fig_kl_sensitivity import plot_kl_sensitivity
from brain_uq.viz.fig_ood_shift import plot_ood_and_shift
from brain_uq.viz.fig_predictions_grid import plot_predictions_grid, select_curated_six_rows
from brain_uq.viz.fig_selective_prediction import plot_selective_prediction
from brain_uq.viz.fig_training_curves import plot_training_curves

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_brisc(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "data"
    (data_root / "images").mkdir(parents=True)
    (data_root / "masks").mkdir(parents=True)
    (data_root / "no_tumor").mkdir(parents=True)

    rng = np.random.default_rng(42)
    rows = []
    tumors = ["gl", "me", "pi"]
    planes = ["ax", "co", "sa"]

    # 12 train (6 per fold in 2-fold CV) + 6 test (includes non-square images)
    for i in range(18):
        h, w = (70, 84) if i % 3 == 0 else (64, 64)
        img = rng.integers(15, 110, size=(h, w), dtype=np.uint8)
        msk = np.zeros((h, w), dtype=np.uint8)
        cy, cx = h // 2, w // 2
        cv2.circle(img, (cx, cy), 10, 220, -1)
        cv2.circle(msk, (cx, cy), 10, 255, -1)
        uid = f"syn_{i:03d}"
        cv2.imwrite(str(data_root / "images" / f"{uid}.png"), img)
        cv2.imwrite(str(data_root / "masks" / f"{uid}.png"), msk)

        is_test = i >= 12
        fold = -1 if is_test else (i % 2)
        rows.append(
            {
                "sample_uid": uid,
                "img_rel_path": f"images/{uid}.png",
                "mask_rel_path": f"masks/{uid}.png",
                "tumor_type": tumors[i % 3],
                "plane": planes[(i // 3) % 3],
                "stratum": f"{tumors[i % 3]}_{planes[(i // 3) % 3]}",
                "orig_split": "test" if is_test else "train",
                "orig_h": h,
                "orig_w": w,
                "gt_area_px_256": int((msk > 0).sum()),
                "size_tertile": (["small", "medium", "large"][i % 3] if is_test else "NA_train"),
                "cluster_id": i // 2,
                "cluster_size": 2,
                "clean_split": "test" if is_test else "train",
                "fold": fold,
                "fold_1idx": "NA" if is_test else str(fold + 1),
                "nnunet_case_id": f"BRISC_{i + 1:05d}",
            }
        )

    splits_csv = tmp_path / "splits_clean.csv"
    pd.DataFrame(rows).to_csv(splits_csv, index=False)

    nt_rows = []
    for j in range(4):
        im = rng.integers(10, 100, size=(64, 64), dtype=np.uint8)
        uid = f"nt_{j:02d}"
        cv2.imwrite(str(data_root / "no_tumor" / f"{uid}.png"), im)
        nt_rows.append({"sample_uid": uid, "img_rel_path": f"no_tumor/{uid}.png", "plane": "ax", "kept": True})
    nt_csv = tmp_path / "no_tumor_clean.csv"
    pd.DataFrame(nt_rows).to_csv(nt_csv, index=False)
    return data_root, splits_csv, nt_csv


def test_end_to_end_pipeline_smoke_cpu(tmp_path: Path):
    data_root, splits_csv, nt_csv = _make_synthetic_brisc(tmp_path)
    dev = torch.device("cpu")

    common_overrides = {
        "data.data_root": str(data_root),
        "data.splits_csv": str(splits_csv),
        "data.img_size": 64,
        "data.cache_in_ram": False,
        "data.num_workers": 0,
        "model.encoder_name": "resnet18",
        "model.encoder_weights": None,
        "training.n_folds": 2,
        "training.seeds": [42],
        "training.batch_size": 4,
        "training.max_epochs": 1,
        "training.amp": False,
    }

    # 1. Train 1-epoch EDL CV + verify auto-resume skips completed fold
    edl_run_dir = tmp_path / "runs" / "full_edl_main"
    edl_cfg = load_config(
        ROOT / "configs" / "base.yaml",
        overrides={**common_overrides, "run_name": "full_edl_main", "paths.run_dir": str(edl_run_dir)},
    )
    run_cv_training(edl_cfg, device=dev)
    done0 = edl_run_dir / "seed_42" / "fold_0" / "fold_0.done"
    assert done0.exists()
    mtime_before = done0.stat().st_mtime
    # Second call MUST skip via auto-resume
    run_cv_training(edl_cfg, device=dev)
    assert done0.stat().st_mtime == mtime_before

    # 2. Train 1-epoch Softmax CV (with logits) & 1-epoch MC Dropout & 2-member Deep Ensemble
    sm_run_dir = tmp_path / "runs" / "baseline_softmax_pvtv2"
    sm_cfg = load_config(
        ROOT / "configs" / "session2_benchmark" / "baseline_softmax_pvtv2.yaml",
        overrides={**common_overrides, "run_name": "baseline_softmax_pvtv2", "paths.run_dir": str(sm_run_dir)},
    )
    run_cv_training(sm_cfg, device=dev)

    mc_run_dir = tmp_path / "runs" / "mc_dropout_pvtv2"
    mc_cfg = load_config(
        ROOT / "configs" / "session2_benchmark" / "mc_dropout_pvtv2.yaml",
        overrides={
            **common_overrides,
            "run_name": "mc_dropout_pvtv2",
            "paths.run_dir": str(mc_run_dir),
            "inference.mc_dropout_passes": 3,
        },
    )
    run_cv_training(mc_cfg, device=dev)

    de_run_dir = tmp_path / "runs" / "deep_ens_edl_pvtv2"
    de_cfg = load_config(
        ROOT / "configs" / "session2_benchmark" / "deep_ens_edl_pvtv2.yaml",
        overrides={
            **common_overrides,
            "run_name": "deep_ens_edl_pvtv2",
            "training.seeds": [42, 101],
            "paths.run_dir": str(de_run_dir),
        },
    )
    run_deep_ensemble_training(de_cfg, fixed_epochs=1, device=dev)
    assert (de_run_dir / "member_1" / "member_1_final.pth").exists()

    # 3. Export OOF & test archives (incl. 4-way TTA & MC Dropout)
    pred_dir = tmp_path / "predictions"
    edl_oof = predict_oof_cv(edl_run_dir, edl_cfg, pred_dir / "full_edl_main" / "oof.npz", device=dev)
    sm_oof = predict_oof_cv(sm_run_dir, sm_cfg, pred_dir / "baseline_softmax_pvtv2" / "oof.npz", device=dev)

    test_df = pd.read_csv(splits_csv)
    test_df = test_df[test_df["clean_split"] == "test"].reset_index(drop=True)
    test_ds = BRISCSegDataset(test_df, data_root=data_root, img_size=64)

    edl_ckpts = [edl_run_dir / "seed_42" / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(2)]
    sm_ckpts = [sm_run_dir / "seed_42" / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(2)]
    mc_ckpts = [mc_run_dir / "seed_42" / f"fold_{f}" / f"fold_{f}_best.pth" for f in range(2)]

    edl_test = predict_ensemble(edl_ckpts, edl_cfg, test_ds, pred_dir / "full_edl_main" / "test.npz", device=dev)
    sm_test = predict_ensemble(sm_ckpts, sm_cfg, test_ds, pred_dir / "baseline_softmax_pvtv2" / "test.npz", device=dev)
    _ = predict_ensemble(mc_ckpts, mc_cfg, test_ds, pred_dir / "mc_dropout_pvtv2" / "test.npz", mc_passes=3, device=dev)
    _ = predict_tta_4way(edl_ckpts, edl_cfg, test_ds, pred_dir / "full_edl_main_tta4" / "test.npz", device=dev)

    # 4. OOF Gate (Temperature Scaling + Fusion Control strictly on OOF)
    ts_res = fit_temperature_oof(sm_oof, roi_dilation_px=4)
    _ = export_temperature_scaled_archive(sm_test, ts_res["T_global"], pred_dir / "baseline_softmax_pvtv2_ts_global" / "test.npz")
    fus_res = evaluate_oof_fusion(edl_oof)
    assert "F_ridge_control_H" in fus_res["signals"]

    # 5. Evaluate test suite + shift + no_tumor + compute benchmark
    import importlib.util

    spec = importlib.util.spec_from_file_location("eval09", ROOT / "scripts" / "09_evaluate_test_suite.py")
    assert spec and spec.loader
    eval09 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval09)

    edl_eval, edl_pi_df = eval09.evaluate_variant_archive(edl_test, test_df, roi_radius=4, boundary_radius=2, n_bootstrap=50)
    sm_eval, _ = eval09.evaluate_variant_archive(sm_test, test_df, roi_radius=4, boundary_radius=2, n_bootstrap=50)

    eval_dir = tmp_path / "eval"
    atomic_write_json({"variants": {"full_edl_main": edl_eval, "baseline_softmax_pvtv2": sm_eval}}, eval_dir / "test_suite_summary.json")
    atomic_write_csv(edl_pi_df, eval_dir / "per_image_full_edl_main.csv")

    # Shift + no_tumor check
    reg = build_shift_registry(require_torchio=False)
    ds_gauss = BRISCSegDataset(test_df, data_root=data_root, img_size=64, shift_fn=reg["gaussian_sigma_0.50"])
    ds_mri = BRISCSegDataset(test_df, data_root=data_root, img_size=64, shift_fn=reg["mri_bias_field_moderate"])
    assert ds_gauss[0]["image"].shape == (3, 64, 64)
    assert ds_mri[0]["image"].shape == (3, 64, 64)

    nt_ds = NoTumorDataset(pd.read_csv(nt_csv), data_root=data_root, img_size=64)
    nt_npz = predict_ensemble(edl_ckpts, edl_cfg, nt_ds, tmp_path / "nt.npz", split_name="no_tumor", device=dev)
    nt_res = evaluate_no_tumor(nt_npz)
    assert nt_res["n_slices"] == 4

    # Compute benchmark (mini 2 warmup + 3 runs on CPU)
    bench = benchmark_model_compute(
        build_model(edl_cfg["model"]), device=dev, batch_sizes=(1,), n_warmup=1, n_runs=2, amp=False, img_size=64
    )
    atomic_write_json({"full_edl_main": bench}, eval_dir / "compute_benchmark.json")

    # 6. Tables & Figs. 2-6 rendering check
    paper_dir = tmp_path / "paper"
    tbls = generate_all_tables(eval_dir, tmp_path, paper_dir)
    assert (paper_dir / "tables.md").exists() and len(tbls) >= 4

    h_edl = [pd.read_csv(edl_run_dir / "seed_42" / f"fold_{f}" / f"fold_{f}_history.csv") for f in range(2)]
    plot_training_curves({"full_edl_main": h_edl}, paper_dir / "fig2")
    plot_calibration_reliability({"full_edl_main": edl_eval["calibration"], "baseline_softmax_pvtv2": sm_eval["calibration"]}, paper_dir / "fig4")
    plot_selective_prediction(
        {"full_edl_main::H_total": edl_eval["selective_prediction"]["slice_whole"]["H_total"]},
        {"full_edl_main::H_total": edl_eval["selective_prediction"]["pixel_rejection_audit"]["H_total"]},
        paper_dir / "fig5",
    )
    plot_ood_and_shift(
        {"full_edl_main::U_EDL": {"0.05": 0.52, "0.50": 0.85}},
        {"full_edl_main::U_EDL": {"mri_bias_field_moderate": 0.65}},
        None,
        paper_dir / "fig6",
    )
    plot_kl_sensitivity(
        [{"variant": "s1_edl_kl_002", "oof_per_image_dice": 0.80, "ece_global": 0.01, "ece_roi": 0.05, "bg_vacuity_median": 0.04}],
        paper_dir / "fig_kl",
    )

    merged = edl_pi_df.merge(test_df[["sample_uid", "img_rel_path"]], on="sample_uid")
    cur6 = select_curated_six_rows(merged)
    assert len(cur6) == 6
    samples_d = [
        {"pred": np.zeros((64, 64), dtype=np.uint8), "gt": np.zeros((64, 64), dtype=np.uint8), "U_EDL": np.zeros((64, 64)), "U_Ens": np.zeros((64, 64)), "H_total": np.zeros((64, 64)), "dice": float(r.dice)}
        for r in cur6.itertuples(index=False)
    ]
    plot_predictions_grid(cur6, samples_d, data_root, paper_dir / "fig3", img_size=64)
    for fn in ("fig2.png", "fig3.png", "fig4.png", "fig5.png", "fig6.png", "fig_kl.png"):
        assert (paper_dir / fn).exists(), f"Missing rendered figure {fn}"

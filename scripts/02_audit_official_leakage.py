"""Phase 1 CLI: Quantify official BRISC split leakage impact on v1 inference cache (R6, R17).

Reads read-only v1 test inference caches (archived under archive/v1_submission/outputs_v1/)
plus splits/duplicate_audit.csv and cached MobileNetV3 embeddings, and writes
splits/official_leakage_audit.json.

Usage:
    python scripts/02_audit_official_leakage.py
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from brain_uq.data.dedup_and_split import load_or_extract_features
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import atomic_write_json
from brain_uq.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit official BRISC split leakage using v1 cache.")
    p.add_argument(
        "--dup-audit",
        type=Path,
        default=Path("splits/duplicate_audit.csv"),
    )
    p.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("artifacts/data_audit/duplicate_screening"),
    )
    p.add_argument(
        "--v1-cache-dir",
        type=Path,
        default=Path("archive/v1_submission/outputs_v1/paper_artifacts/inference_cache"),
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=Path("splits/official_leakage_audit.json"),
    )
    return p.parse_args()


def _subset_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    u_ens: np.ndarray,
    u_edl: np.ndarray | None,
    mask_idx: np.ndarray,
) -> dict[str, Any]:
    idx = np.where(mask_idx)[0]
    p = preds[idx] > 0
    t = targets[idx] > 0
    inter = (p & t).sum(axis=(1, 2)).astype(np.float64)
    p_sum = p.sum(axis=(1, 2)).astype(np.float64)
    t_sum = t.sum(axis=(1, 2)).astype(np.float64)
    denom = p_sum + t_sum
    per_img_dice = np.where(denom > 0, 2.0 * inter / denom, 1.0)
    pooled_dice = float(2.0 * inter.sum() / max(denom.sum(), 1.0))

    u_ens_img = u_ens[idx].mean(axis=(1, 2)).astype(np.float64)
    res: dict[str, Any] = {
        "n": int(len(idx)),
        "per_image_dice_mean": round(float(per_img_dice.mean()), 4),
        "per_image_dice_sd": round(float(per_img_dice.std(ddof=1)) if len(idx) > 1 else 0.0, 4),
        "per_image_dice_median": round(float(np.median(per_img_dice)), 4),
        "per_image_dice_iqr": round(
            float(np.percentile(per_img_dice, 75) - np.percentile(per_img_dice, 25)), 4
        ),
        "pooled_dice": round(pooled_dice, 4),
        "u_ens_mean": round(float(u_ens_img.mean()), 6),
        "u_ens_median": round(float(np.median(u_ens_img)), 6),
    }
    if u_edl is not None:
        u_edl_img = u_edl[idx].mean(axis=(1, 2)).astype(np.float64)
        res["u_edl_mean"] = round(float(u_edl_img.mean()), 6)
    return res


def main() -> None:
    args = parse_args()
    limit_cpu_threads(2)
    logger = setup_logger("audit_official_leakage")

    audit_df = pd.read_csv(args.dup_audit)
    feats = load_or_extract_features(audit_df, args.feature_cache, logger=logger)

    is_train = (audit_df["orig_split"] == "train").values
    is_test = (audit_df["orig_split"] == "test").values

    tr_df = audit_df[is_train].reset_index(drop=True)
    te_df = audit_df[is_test].reset_index(drop=True)
    emb_tr = feats["emb"][is_train]
    emb_te = feats["emb"][is_test]

    # Exact & HFlip cross-split linkage via dup_group_id
    tr_groups = set(tr_df["dup_group_id"].astype(int))
    te_in_tr_group = te_df["dup_group_id"].astype(int).isin(tr_groups).values

    tr_md5 = set(tr_df["pixel_md5"].astype(str))
    te_exact_md5 = te_df["pixel_md5"].astype(str).isin(tr_md5).values

    # Max cosine similarity from each official test slice to official train set
    sim_te_tr = emb_te @ emb_tr.T  # (860, 3933) ~ 13 MB
    max_cos_te_tr = sim_te_tr.max(axis=1)

    linked_cos90 = te_in_tr_group | (max_cos_te_tr >= 0.90)
    linked_cos85 = te_in_tr_group | (max_cos_te_tr >= 0.85)
    clean_lt90 = ~linked_cos90
    clean_lt85 = ~linked_cos85

    by_tumor: dict[str, Any] = {}
    for tt in sorted(te_df["tumor_type"].unique()):
        m = (te_df["tumor_type"] == tt).values
        n_tt = int(m.sum())
        by_tumor[tt] = {
            "n_test": n_tt,
            "n_exact_md5": int((m & te_exact_md5).sum()),
            "n_exact_or_hflip": int((m & te_in_tr_group).sum()),
            "pct_exact_or_hflip": round(100.0 * float((m & te_in_tr_group).sum()) / n_tt, 1),
            "n_linked_cos90": int((m & linked_cos90).sum()),
            "pct_linked_cos90": round(100.0 * float((m & linked_cos90).sum()) / n_tt, 1),
        }

    # Evaluate empirical leakage inflation on v1 inference caches (ordered by sorted test filename)
    te_order_check = te_df["filename"].tolist() == sorted(te_df["filename"].tolist())
    if not te_order_check:
        raise RuntimeError("Official test rows in duplicate_audit.csv are not sorted by filename")

    v1_impact: dict[str, Any] = {}
    for label, fname in (
        ("v1_full_edl", "test_inference_full_edl.npz"),
        ("v1_baseline_softmax", "test_inference_baseline_softmax_unet.npz"),
    ):
        p = args.v1_cache_dir / fname
        if not p.exists():
            logger.warning("Skipping missing v1 cache: %s", p)
            continue
        with np.load(p, allow_pickle=False) as z:
            preds = z["preds"]
            targets = z["targets"]
            u_ens = z["u_ens"]
            u_edl = z["u_edl"] if "full_edl" in label else None

        all_m = _subset_metrics(preds, targets, u_ens, u_edl, np.ones(len(te_df), dtype=bool))
        leaked_m = _subset_metrics(preds, targets, u_ens, u_edl, te_in_tr_group)
        non_exact_m = _subset_metrics(preds, targets, u_ens, u_edl, ~te_in_tr_group)
        clean90_m = _subset_metrics(preds, targets, u_ens, u_edl, clean_lt90)
        clean85_m = _subset_metrics(preds, targets, u_ens, u_edl, clean_lt85)

        v1_impact[label] = {
            "all_official_test": all_m,
            "leaked_exact_or_hflip": leaked_m,
            "non_exact_copies": non_exact_m,
            "cleanest_emb_lt_090": clean90_m,
            "cleanest_emb_lt_085": clean85_m,
            "dice_drop_leaked_to_clean90_pp": round(
                100.0 * (clean90_m["per_image_dice_mean"] - leaked_m["per_image_dice_mean"]), 2
            ),
            "u_ens_ratio_clean90_vs_leaked": round(
                clean90_m["u_ens_mean"] / max(leaked_m["u_ens_mean"], 1e-12), 2
            ),
            "u_ens_ratio_clean85_vs_leaked": round(
                clean85_m["u_ens_mean"] / max(leaked_m["u_ens_mean"], 1e-12), 2
            ),
        }
        logger.info(
            "%s: leaked Dice=%.4f (n=%d) -> clean(<0.90) Dice=%.4f (n=%d, %+.2f pp), U_Ens %.2fx",
            label,
            leaked_m["per_image_dice_mean"],
            leaked_m["n"],
            clean90_m["per_image_dice_mean"],
            clean90_m["n"],
            v1_impact[label]["dice_drop_leaked_to_clean90_pp"],
            v1_impact[label]["u_ens_ratio_clean90_vs_leaked"],
        )

    out = {
        "official_counts": {
            "n_total": int(len(audit_df)),
            "n_train": int(is_train.sum()),
            "n_test": int(is_test.sum()),
            "n_unique_total": int(audit_df["kept"].sum()),
            "n_duplicates_total": int((~audit_df["kept"]).sum()),
            "pct_duplicates_total": round(100.0 * float((~audit_df["kept"]).mean()), 2),
            "test_exact_pixel_md5_in_train": int(te_exact_md5.sum()),
            "test_exact_or_hflip_in_train": int(te_in_tr_group.sum()),
            "pct_test_exact_or_hflip_in_train": round(100.0 * float(te_in_tr_group.mean()), 2),
            "test_linked_cos90_in_train": int(linked_cos90.sum()),
            "pct_test_linked_cos90_in_train": round(100.0 * float(linked_cos90.mean()), 2),
            "test_cleanest_lt90": int(clean_lt90.sum()),
            "test_cleanest_lt85": int(clean_lt85.sum()),
            "by_tumor_type": by_tumor,
        },
        "plane_conflict_groups_count": int(
            audit_df.loc[audit_df["plane_conflict"], "dup_group_id"].nunique()
        ),
        "native_size_stats": {
            "n_distinct_sizes": int(
                len(set(zip(audit_df["orig_h"].astype(int), audit_df["orig_w"].astype(int))))
            ),
            "n_512x512": int(((audit_df["orig_h"] == 512) & (audit_df["orig_w"] == 512)).sum()),
            "n_non_square": int((audit_df["orig_h"] != audit_df["orig_w"]).sum()),
        },
        "v1_leakage_impact": v1_impact,
    }
    atomic_write_json(out, args.out_json)
    logger.info("Saved official leakage audit to %s", args.out_json)


if __name__ == "__main__":
    main()

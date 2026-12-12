"""Phase 1 CLI: Build deduplicated cluster-disjoint splits & audit manifests (R5, R6, R17, R19).

Usage:
    python scripts/01_build_clean_splits.py
    python scripts/01_build_clean_splits.py --cos-threshold 0.87
"""
from __future__ import annotations

import argparse
from pathlib import Path

from brain_uq.data.dedup_and_split import (
    assert_zero_leakage,
    build_cluster_disjoint_splits,
    cluster_flip_invariant,
    deduplicate_no_tumor,
    deduplicate_with_mask_audit,
    extract_hflip_embeddings,
    load_or_extract_features,
    render_audit_contact_sheets,
)
from brain_uq.data.parsing import (
    scan_brisc_no_tumor,
    scan_brisc_segmentation,
    summarize_dataset_profile,
)
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build deduplicated cluster-disjoint BRISC splits.")
    p.add_argument("--data-root", type=Path, default=Path("data/brisc2025_full"))
    p.add_argument(
        "--feature-cache",
        type=Path,
        default=Path("artifacts/data_audit/duplicate_screening"),
    )
    p.add_argument("--cos-threshold", type=float, default=0.87)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=Path, default=Path("splits"))
    p.add_argument(
        "--audit-out-dir",
        type=Path,
        default=Path("artifacts/data_audit/phase1_splits"),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(3)
    logger = setup_logger(
        "build_clean_splits",
        log_file=args.audit_out_dir / "build_clean_splits.log",
    )

    logger.info("Scanning BRISC2025 segmentation subset at %s", args.data_root)
    seg_df = scan_brisc_segmentation(args.data_root)
    seg_profile_raw = summarize_dataset_profile(seg_df)
    logger.info(
        "Scanned %d seg slices (%d native sizes, %d non-square, intensity [%d, %d])",
        seg_profile_raw["n_samples"],
        seg_profile_raw["n_distinct_native_sizes"],
        seg_profile_raw["n_non_square"],
        seg_profile_raw["intensity_min"],
        seg_profile_raw["intensity_max"],
    )

    feats = load_or_extract_features(seg_df, args.feature_cache, logger=logger)
    audit_df, dedup_summary = deduplicate_with_mask_audit(
        seg_df, feats, data_root=args.data_root, logger=logger
    )

    kept_mask = audit_df["kept"].values
    unique_df = audit_df[kept_mask].reset_index(drop=True)
    emb_unique = feats["emb"][kept_mask]
    unique_profile = summarize_dataset_profile(unique_df)

    emb_hflip_unique = extract_hflip_embeddings(
        unique_df=unique_df,
        data_root=args.data_root,
        cache_path=args.feature_cache / "emb_hflip_unique.npz",
        logger=logger,
    )

    cluster_ids, cluster_stats, boundary_pairs = cluster_flip_invariant(
        unique_df=unique_df,
        emb=emb_unique,
        emb_hflip=emb_hflip_unique,
        threshold=args.cos_threshold,
        logger=logger,
    )

    splits_df, splits_final, split_summary = build_cluster_disjoint_splits(
        unique_df=unique_df,
        cluster_ids=cluster_ids,
        data_root=args.data_root,
        n_folds=5,
        seed=args.seed,
        logger=logger,
    )

    assert_zero_leakage(splits_df, audit_df, splits_final)
    logger.info("PASSED assert_zero_leakage (0 cluster/exact/HFlip overlap, nnU-Net JSON synced)")

    # Scan & deduplicate no_tumor subset
    nt_raw = scan_brisc_no_tumor(args.data_root)
    nt_clean_df, nt_summary = deduplicate_no_tumor(
        nt_raw, audit_df, data_root=args.data_root, logger=logger
    )

    # Write committed reproducibility manifests under splits/
    args.out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(audit_df, args.out_dir / "duplicate_audit.csv")
    atomic_write_csv(splits_df, args.out_dir / "splits_clean.csv")
    atomic_write_json(splits_final, args.out_dir / "splits_final.json")
    atomic_write_csv(nt_clean_df, args.out_dir / "no_tumor_clean.csv")

    # Write detailed Phase 1 audit report + visual contact sheets under artifacts/
    sheets = render_audit_contact_sheets(
        audit_df=audit_df,
        unique_df=unique_df,
        boundary_pairs=boundary_pairs,
        data_root=args.data_root,
        out_dir=args.audit_out_dir / "contact_sheets",
    )
    full_summary = {
        "raw_segmentation_profile": seg_profile_raw,
        "unique_segmentation_profile": unique_profile,
        "deduplication_and_mask_audit": dedup_summary,
        "clustering": cluster_stats,
        "clean_splits": split_summary,
        "no_tumor": nt_summary,
        "contact_sheets": [str(p) for p in sheets],
    }
    atomic_write_json(full_summary, args.audit_out_dir / "phase1_split_summary.json")
    logger.info("Phase 1 complete. Outputs saved to %s and %s", args.out_dir, args.audit_out_dir)


if __name__ == "__main__":
    main()

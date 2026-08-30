"""Stratified CV splitting + leakage disclosure.

`create_stratified_folds` is ported as-is from the notebook (cell 12) --
the stratification logic (tumor_type x plane) was already correct.

`check_potential_leakage` is NEW (refactor plan §2 item #12 / §4.2).
BRISC2025's official train/test split does not expose a patient/scan ID,
so we cannot *fix* patient-level leakage across folds -- but we CAN detect
and record whether `sample_id` values repeat (which would indicate
duplicate slices from the same underlying scan landing in different
folds), and attach that evidence to the run manifest instead of only
asserting the limitation in prose.
"""
from __future__ import annotations

from typing import List, Optional

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def create_stratified_folds(
    df: pd.DataFrame, n_folds: int, seed: int,
    exclude_types: Optional[List[str]] = None, logger=None,
):
    """
    Create stratified K-fold split based on composite key (tumor_type x plane).
    Optionally exclude certain tumor types from training (they become OOD).
    Returns (df_train_with_fold_column, df_excluded).
    """
    log = logger.info if logger is not None else print

    if exclude_types:
        mask_include = ~df["tumor_type"].isin(exclude_types)
        df_train = df[mask_include].copy()
        df_excluded = df[~mask_include].copy()
        log(f"  Excluded types {exclude_types}: {len(df_excluded)} samples -> OOD")
    else:
        df_train = df.copy()
        df_excluded = pd.DataFrame()

    # Stratification key: tumor_type x plane
    df_train["strat_key"] = df_train["tumor_type"] + "_" + df_train["plane"]

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df_train["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(
        skf.split(df_train, df_train["strat_key"])
    ):
        df_train.loc[df_train.index[val_idx], "fold"] = fold_idx

    log("\n  Fold distribution (tumor_type x plane):")
    for fold_idx in range(n_folds):
        fold_df = df_train[df_train["fold"] == fold_idx]
        types = dict(fold_df["tumor_type"].value_counts())
        log(f"    Fold {fold_idx}: {len(fold_df)} samples | {types}")

    return df_train, df_excluded


def make_debug_subset(
    df: pd.DataFrame, n: int, seed: int, min_per_group: int = 2, logger=None,
) -> pd.DataFrame:
    """Subsample `df` to roughly `n` rows for a fast --debug-subset smoke
    test, WITHOUT breaking downstream stratification by tumor_type x plane.

    A naive `df.sample(n)` can leave some tumor_type/plane combination with
    fewer than `min_per_group` rows, which makes `StratifiedKFold` in
    `create_stratified_folds` crash outright (not just noisy) -- so any
    group smaller than `min_per_group` in the ORIGINAL data is dropped
    entirely (and logged), and every remaining group is sampled
    proportionally to `n`, each guaranteed at least `min_per_group` rows
    (so it always survives stratification with `n_folds = min_per_group`).

    Callers should pass `min_per_group=cfg["n_folds"]` -- i.e. whatever
    `n_folds` will actually be used downstream (already capped for debug
    mode by `config.cap_config_for_debug`), not a hardcoded constant.
    """
    log_info = logger.info if logger is not None else print
    log_warn = logger.warning if logger is not None else print

    strat_key = df["tumor_type"] + "_" + df["plane"]
    group_sizes = strat_key.value_counts()

    eligible_keys = group_sizes[group_sizes >= min_per_group].index
    dropped_keys = group_sizes[group_sizes < min_per_group].index
    if len(dropped_keys) > 0:
        log_warn(
            f"  [debug-subset] dropping groups too small to stratify "
            f"(<{min_per_group} rows): {dict(group_sizes[dropped_keys])}"
        )

    eligible_mask = strat_key.isin(eligible_keys)
    eligible_df = df[eligible_mask]
    eligible_strat_key = strat_key[eligible_mask]
    total_eligible = len(eligible_df)

    parts = []
    for key in eligible_keys:
        group_df = eligible_df[eligible_strat_key == key]
        group_size = len(group_df)
        target = max(min_per_group, round(n * group_size / total_eligible))
        take = min(target, group_size)
        parts.append(group_df.sample(take, random_state=seed))

    subset = (
        pd.concat(parts, ignore_index=True) if parts else eligible_df.iloc[0:0].copy()
    )
    log_info(
        f"  [debug-subset] {len(df)} -> {len(subset)} rows "
        f"({len(eligible_keys)} groups kept, {len(dropped_keys)} dropped, requested n={n})"
    )
    return subset


def check_potential_leakage(df: pd.DataFrame) -> dict:
    """Best-effort check for slice/patient-level leakage across folds.

    BRISC2025's official split provides no patient/scan identifier, so
    this cannot definitively rule leakage in or out -- what it CAN do is
    check whether `sample_id` is unique per row (the closest available
    proxy). The result is meant to be embedded in the run manifest
    (utils.manifest.write_manifest) so the manuscript's limitation
    statement is backed by a recorded check rather than an unverified claim.

    Returns
    -------
    dict with:
        n_rows: total rows checked
        n_unique_sample_id: unique `sample_id` values
        duplicate_sample_ids: sample_ids appearing more than once (if any)
        note: human-readable caveat about what this check does NOT prove
    """
    n_rows = len(df)
    if "sample_id" not in df.columns:
        return {
            "n_rows": n_rows,
            "n_unique_sample_id": None,
            "duplicate_sample_ids": [],
            "note": "No 'sample_id' column present -- leakage check skipped.",
        }

    counts = df["sample_id"].value_counts()
    dupes = counts[counts > 1]

    return {
        "n_rows": n_rows,
        "n_unique_sample_id": int(df["sample_id"].nunique()),
        "duplicate_sample_ids": dupes.index.tolist()[:50],  # cap for manifest size
        "n_duplicate_sample_ids": int(len(dupes)),
        "note": (
            "This only checks the 'sample_id' field parsed from filenames. "
            "BRISC2025 does not publish a true patient/scan identifier, so "
            "even with 0 duplicate sample_ids, slice-level leakage across "
            "the same underlying scan cannot be fully ruled out. Report as "
            "a disclosed limitation, not as a proof of no-leakage."
        ),
    }

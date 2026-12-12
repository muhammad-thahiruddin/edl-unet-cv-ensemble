"""Gate 1 unit tests: verify zero leakage, mask consistency, nnU-Net sync, and no_tumor dedup."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from brain_uq.data.dedup_and_split import assert_zero_leakage
from brain_uq.data.preprocessing import preprocess_image_and_mask

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "splits"


def test_preprocess_aspect_ratio_and_mask_binary():
    # Non-square BRISC example: 201 x 251
    img = np.full((201, 251), 180, dtype=np.uint8)
    mask = np.zeros((201, 251), dtype=np.uint8)
    mask[80:120, 100:150] = 255

    img_out, mask_out = preprocess_image_and_mask(img, mask, size=256)
    assert img_out.shape == (256, 256)
    assert mask_out is not None and mask_out.shape == (256, 256)
    assert set(np.unique(mask_out)).issubset({0, 1})
    # Width=251 scales to 256 (no left/right padding); height=201 scales to ~205 (top/bottom zero-pad)
    assert img_out[0, 128] == 0
    assert img_out[-1, 128] == 0
    assert img_out[128, 0] > 0
    assert img_out[128, -1] > 0


@pytest.mark.skipif(
    not (SPLITS_DIR / "splits_clean.csv").exists(),
    reason="splits_clean.csv not yet generated",
)
def test_splits_zero_leakage_and_nnunet_sync():
    audit_df = pd.read_csv(SPLITS_DIR / "duplicate_audit.csv")
    splits_df = pd.read_csv(SPLITS_DIR / "splits_clean.csv")
    splits_final = json.loads((SPLITS_DIR / "splits_final.json").read_text(encoding="utf-8"))

    # Exact schema checks
    assert len(audit_df) == 4793
    assert int(audit_df["kept"].sum()) == len(splits_df)
    assert len(splits_df) > 3000

    # Zero cluster / duplicate-group / exact hash leakage + nnU-Net JSON sync
    assert_zero_leakage(splits_df, audit_df, splits_final)

    # All paths must be POSIX relative (no Windows drive letters or backslashes)
    for col in ("img_rel_path", "mask_rel_path"):
        vals = splits_df[col].astype(str)
        assert not vals.str.contains(r"\\|:").any(), f"Non-portable path in {col}"

    # Verify fold_1idx matches fold + 1 on train and NA on test
    tr = splits_df[splits_df["clean_split"] == "train"]
    te = splits_df[splits_df["clean_split"] == "test"]
    assert (tr["fold_1idx"].astype(int) == tr["fold"].astype(int) + 1).all()
    assert (te["fold"].astype(int) == -1).all()
    assert te["fold_1idx"].isna().all() or (te["fold_1idx"].astype(str) == "NA").all()

    # Verify 80/20 ratio and balanced test size tertiles
    test_frac = len(te) / len(splits_df)
    assert 0.17 <= test_frac <= 0.23
    assert set(te["size_tertile"].unique()) == {"small", "medium", "large"}
    assert (tr["size_tertile"] == "NA_train").all()

    # Mask consistency recorded for all rows
    assert audit_df["mask_dice_vs_canonical"].between(0.0, 1.0).all()
    assert int(audit_df.loc[audit_df["plane_conflict"], "dup_group_id"].nunique()) >= 10


@pytest.mark.skipif(
    not (SPLITS_DIR / "no_tumor_clean.csv").exists(),
    reason="no_tumor_clean.csv not yet generated",
)
def test_no_tumor_dedup_and_zero_seg_overlap():
    nt_df = pd.read_csv(SPLITS_DIR / "no_tumor_clean.csv")
    audit_df = pd.read_csv(SPLITS_DIR / "duplicate_audit.csv")

    assert len(nt_df) == 1207
    kept_nt = nt_df[nt_df["kept"]]
    assert len(kept_nt) > 500
    assert not kept_nt["sha256"].duplicated().any()
    assert not kept_nt["dup_group_id"].duplicated().any()
    assert not kept_nt["overlap_with_seg"].any()

    seg_sha = set(audit_df.loc[audit_df["kept"], "sha256"].astype(str))
    assert not (set(kept_nt["sha256"].astype(str)) & seg_sha)


@pytest.mark.skipif(
    not (SPLITS_DIR / "official_leakage_audit.json").exists(),
    reason="official_leakage_audit.json not yet generated",
)
def test_official_leakage_audit_json():
    data = json.loads((SPLITS_DIR / "official_leakage_audit.json").read_text(encoding="utf-8"))
    c = data["official_counts"]
    assert c["n_total"] == 4793
    assert c["n_train"] == 3933
    assert c["n_test"] == 860
    assert c["test_exact_or_hflip_in_train"] >= 450
    for model_key in ("v1_full_edl", "v1_baseline_softmax"):
        assert model_key in data["v1_leakage_impact"]
        imp = data["v1_leakage_impact"][model_key]
        assert imp["dice_drop_leaked_to_clean90_pp"] < -5.0
        assert imp["u_ens_ratio_clean90_vs_leaked"] > 2.5

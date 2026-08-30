"""BRISC2025 filename parsing and dataset-frame construction.

Ported as-is from the notebook (cell 08) -- logic was already correct.
"""
from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict

import pandas as pd


def parse_filename(fname: str) -> Dict[str, str]:
    """
    Parse BRISC filename pattern:
      brisc2025_train_00001_gl_ax_t1.jpg
      ^^^^^^^^  ^^^^^  ^^^^^  ^^  ^^  ^^
      dataset   split  id     type plane modality
    """
    stem = Path(fname).stem
    parts = stem.split("_")
    return {
        "dataset": parts[0] if len(parts) > 0 else "",
        "split": parts[1] if len(parts) > 1 else "",
        "sample_id": parts[2] if len(parts) > 2 else "",
        "tumor_type": parts[3] if len(parts) > 3 else "",
        "plane": parts[4] if len(parts) > 4 else "",
        "modality": parts[5] if len(parts) > 5 else "",
    }


def build_dataset_df(img_dir: str, mask_dir: str, logger=None) -> pd.DataFrame:
    """
    Build a DataFrame of image-mask pairs with parsed metadata.
    Only includes samples where the mask file exists.
    """
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    records = []
    missing_masks = 0
    for img_path in img_files:
        fname = os.path.basename(img_path)
        stem = Path(fname).stem
        mask_path = os.path.join(mask_dir, stem + ".png")
        meta = parse_filename(fname)
        if os.path.exists(mask_path):
            records.append({
                "img_path": img_path,
                "mask_path": mask_path,
                **meta,
            })
        else:
            missing_masks += 1
    df = pd.DataFrame(records)

    msg_missing = f"  [!] {missing_masks} images without mask (skipped)"
    msg_ok = f"  [OK] {len(df)} paired samples loaded"
    if logger is not None:
        if missing_masks > 0:
            logger.warning(msg_missing)
        logger.info(msg_ok)
    else:
        if missing_masks > 0:
            print(msg_missing)
        print(msg_ok)
    return df

"""BRISC2025 filename parsing and dataset profiling utilities (R5, R7)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def parse_brisc_filename(fname: str) -> dict[str, str]:
    """Parse BRISC2025 filename pattern:
      brisc2025_{orig_split}_{sample_id}_{tumor_type}_{plane}_{modality}.jpg
    """
    stem = Path(fname).stem
    parts = stem.split("_")
    return {
        "dataset": parts[0] if len(parts) > 0 else "",
        "orig_split": parts[1] if len(parts) > 1 else "",
        "sample_id": parts[2] if len(parts) > 2 else "",
        "tumor_type": parts[3] if len(parts) > 3 else "",
        "plane": parts[4] if len(parts) > 4 else "",
        "modality": parts[5] if len(parts) > 5 else "",
    }


def _to_posix_rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def scan_brisc_segmentation(data_root: Path | str) -> pd.DataFrame:
    """Scan BRISC2025 segmentation_task/{train,test}/{images,masks} into a unified DataFrame.

    Computes exact file SHA-256, decoded grayscale pixel MD5, native resolution, and
    intensity range for every paired image-mask slice.
    """
    root = Path(data_root).resolve()
    seg_root = root / "segmentation_task" if (root / "segmentation_task").is_dir() else root

    records: list[dict[str, Any]] = []
    for orig_split in ("train", "test"):
        img_dir = seg_root / orig_split / "images"
        mask_dir = seg_root / orig_split / "masks"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Expected image directory not found: {img_dir}")
        for img_path in sorted(img_dir.glob("*.jpg")):
            mask_path = mask_dir / (img_path.stem + ".png")
            if not mask_path.exists():
                continue
            meta = parse_brisc_filename(img_path.name)
            raw = img_path.read_bytes()
            sha256 = hashlib.sha256(raw).hexdigest()
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Failed to decode grayscale image: {img_path}")
            orig_h, orig_w = int(gray.shape[0]), int(gray.shape[1])
            pixel_md5 = hashlib.md5(gray.tobytes()).hexdigest()
            records.append(
                {
                    "sample_uid": f"{orig_split}_{img_path.stem}",
                    "orig_split": orig_split,
                    "filename": img_path.name,
                    "img_rel_path": _to_posix_rel(img_path, root),
                    "mask_rel_path": _to_posix_rel(mask_path, root),
                    "sample_id": meta["sample_id"],
                    "sample_num": int(meta["sample_id"]) if meta["sample_id"].isdigit() else -1,
                    "tumor_type": meta["tumor_type"],
                    "plane": meta["plane"],
                    "stratum": f"{meta['tumor_type']}_{meta['plane']}",
                    "orig_h": orig_h,
                    "orig_w": orig_w,
                    "min_intensity": int(gray.min()),
                    "max_intensity": int(gray.max()),
                    "sha256": sha256,
                    "pixel_md5": pixel_md5,
                }
            )
    return pd.DataFrame(records)


def scan_brisc_no_tumor(data_root: Path | str) -> pd.DataFrame:
    """Scan BRISC2025 classification_task/{train,test}/no_tumor slices."""
    root = Path(data_root).resolve()
    cls_root = root / "classification_task"
    if not cls_root.is_dir():
        raise FileNotFoundError(f"Expected classification_task directory not found: {cls_root}")

    records: list[dict[str, Any]] = []
    for orig_split in ("train", "test"):
        nt_dir = cls_root / orig_split / "no_tumor"
        if not nt_dir.is_dir():
            raise FileNotFoundError(f"Expected no_tumor directory not found: {nt_dir}")
        for img_path in sorted(nt_dir.glob("*.jpg")):
            meta = parse_brisc_filename(img_path.name)
            raw = img_path.read_bytes()
            sha256 = hashlib.sha256(raw).hexdigest()
            gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise RuntimeError(f"Failed to decode grayscale no_tumor image: {img_path}")
            records.append(
                {
                    "sample_uid": f"notumor_{orig_split}_{img_path.stem}",
                    "orig_split": orig_split,
                    "filename": img_path.name,
                    "img_rel_path": _to_posix_rel(img_path, root),
                    "plane": meta["plane"],
                    "orig_h": int(gray.shape[0]),
                    "orig_w": int(gray.shape[1]),
                    "min_intensity": int(gray.min()),
                    "max_intensity": int(gray.max()),
                    "sha256": sha256,
                    "pixel_md5": hashlib.md5(gray.tobytes()).hexdigest(),
                }
            )
    return pd.DataFrame(records)


def summarize_dataset_profile(df: pd.DataFrame) -> dict[str, Any]:
    """Compute native resolution diversity, non-square count, intensity range, and contingency table."""
    sizes = list(zip(df["orig_h"].astype(int), df["orig_w"].astype(int)))
    size_counts = pd.Series(sizes).value_counts()
    n_non_square = int((df["orig_h"] != df["orig_w"]).sum())
    n_512 = int(((df["orig_h"] == 512) & (df["orig_w"] == 512)).sum())
    n_lt_256 = int(((df["orig_h"] < 256) | (df["orig_w"] < 256)).sum())

    profile: dict[str, Any] = {
        "n_samples": int(len(df)),
        "n_distinct_native_sizes": int(len(size_counts)),
        "n_512x512": n_512,
        "pct_512x512": round(100.0 * n_512 / max(len(df), 1), 2),
        "n_non_square": n_non_square,
        "pct_non_square": round(100.0 * n_non_square / max(len(df), 1), 2),
        "n_any_dim_lt_256": n_lt_256,
        "min_height": int(df["orig_h"].min()),
        "max_height": int(df["orig_h"].max()),
        "min_width": int(df["orig_w"].min()),
        "max_width": int(df["orig_w"].max()),
        "top_10_sizes": {f"{h}x{w}": int(c) for (h, w), c in size_counts.head(10).items()},
    }
    if "min_intensity" in df.columns and "max_intensity" in df.columns:
        profile["intensity_min"] = int(df["min_intensity"].min())
        profile["intensity_max"] = int(df["max_intensity"].max())
    if "tumor_type" in df.columns and "plane" in df.columns:
        ct = pd.crosstab(df["tumor_type"], df["plane"])
        profile["contingency_tumor_x_plane"] = {
            str(r): {str(c): int(ct.loc[r, c]) for c in ct.columns} for r in ct.index
        }
    return profile

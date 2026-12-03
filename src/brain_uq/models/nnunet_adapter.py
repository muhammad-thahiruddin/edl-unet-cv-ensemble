"""Adapter bridging BRISC splits_clean.csv / splits_final.json and 2D nnU-Net v2 (R9, R17).

Exports preprocessed 256x256 grayscale PNG slices + binary masks in nnU-Net v2 raw format,
enforces 100% identical 5-fold splits via splits_final.json, and converts nnU-Net v2
per-fold `--save_probabilities` outputs into standard `PredictionArchive` (.npz) files
so nnU-Net v2 is evaluated on both accuracy and every UQ metric (H, MI, U_Ens, QU-BraTS, AURC).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pandas as pd

from brain_uq.data.preprocessing import preprocess_image_and_mask
from brain_uq.utils.io import PredictionArchive, atomic_write_json


def export_brisc_to_nnunet_raw(
    splits_csv: Path | str,
    data_root: Path | str,
    nnunet_raw_dir: Path | str,
    dataset_id: int = 501,
    dataset_name: str = "Dataset501_BRISC2D",
    img_size: int = 256,
) -> Path:
    """Export clean BRISC train/test slices into nnU-Net v2 raw directory layout (256x256 PNG)."""
    df = pd.read_csv(splits_csv)
    root = Path(data_root).resolve()
    ds_dir = Path(nnunet_raw_dir) / dataset_name

    images_tr = ds_dir / "imagesTr"
    labels_tr = ds_dir / "labelsTr"
    images_ts = ds_dir / "imagesTs"
    labels_ts = ds_dir / "labelsTs"
    for d in (images_tr, labels_tr, images_ts, labels_ts):
        d.mkdir(parents=True, exist_ok=True)

    n_tr = 0
    for r in df.itertuples(index=False):
        gray = cv2.imread(str(root / r.img_rel_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / r.mask_rel_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or mask is None:
            raise RuntimeError(f"Failed to read {r.img_rel_path} / {r.mask_rel_path}")
        im256, mk256 = preprocess_image_and_mask(gray, mask, size=img_size)
        assert mk256 is not None

        cid = str(r.nnunet_case_id)
        if str(r.clean_split) == "train":
            cv2.imwrite(str(images_tr / f"{cid}_0000.png"), im256)
            cv2.imwrite(str(labels_tr / f"{cid}.png"), mk256)
            n_tr += 1
        else:
            cv2.imwrite(str(images_ts / f"{cid}_0000.png"), im256)
            cv2.imwrite(str(labels_ts / f"{cid}.png"), mk256)

    dataset_json = {
        "channel_names": {"0": "T1ce_grayscale"},
        "labels": {"background": 0, "tumor": 1},
        "numTraining": int(n_tr),
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
        "dataset_id": int(dataset_id),
    }
    atomic_write_json(dataset_json, ds_dir / "dataset.json")
    return ds_dir


def install_custom_splits_json(
    splits_final_json: Path | str,
    nnunet_preprocessed_dir: Path | str,
    dataset_name: str = "Dataset501_BRISC2D",
) -> Path:
    """Install and verify our exact cluster-disjoint splits_final.json inside nnUNet_preprocessed."""
    src = Path(splits_final_json).resolve()
    dst_dir = Path(nnunet_preprocessed_dir) / dataset_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "splits_final.json"
    shutil.copy2(src, dst)

    expected = json.loads(src.read_text(encoding="utf-8"))
    actual = json.loads(dst.read_text(encoding="utf-8"))
    if actual != expected or len(actual) != 5:
        raise RuntimeError("Installed nnU-Net splits_final.json verification failed")
    return dst


def _extract_fg_prob_2d(npz_path: Path, img_size: int = 256) -> np.ndarray:
    """Read foreground class probability (H, W) float32 from an nnU-Net v2 `.npz` output."""
    with np.load(npz_path, allow_pickle=False) as z:
        arr = z["probabilities"]  # typically (C, 1, H, W) or (C, H, W)
    if arr.ndim == 4:
        fg = arr[1, 0]
    elif arr.ndim == 3:
        fg = arr[1]
    else:
        raise ValueError(f"Unexpected nnU-Net probabilities shape {arr.shape} in {npz_path}")
    if fg.shape != (img_size, img_size):
        fg = cv2.resize(fg.astype(np.float32), (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return np.clip(fg.astype(np.float32), 0.0, 1.0)


def import_nnunet_probabilities_to_archive(
    prob_dirs: list[Path | str],
    splits_df: pd.DataFrame,
    data_root: Path | str,
    split_name: Literal["oof", "test"],
    out_npz: Path | str,
    img_size: int = 256,
) -> Path:
    """Convert nnU-Net v2 per-fold probability `.npz` directories into a standard PredictionArchive.

    - For `split_name == "test"`: expects 5 directories (one per fold 0..4), storing M=5 member probs.
    - For `split_name == "oof"`:  expects 5 validation directories (fold 0..4), storing M=1 OOF prob per train slice.
    """
    root = Path(data_root).resolve()
    pdirs = [Path(d) for d in prob_dirs]
    sub = (
        splits_df[splits_df["clean_split"] == ("train" if split_name == "oof" else "test")]
        .reset_index(drop=True)
    )
    n = len(sub)
    uids = sub["sample_uid"].astype(str).tolist()
    targets = np.empty((n, img_size, img_size), dtype=np.uint8)
    for i, r in enumerate(sub.itertuples(index=False)):
        g = cv2.imread(str(root / r.img_rel_path), cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(str(root / r.mask_rel_path), cv2.IMREAD_GRAYSCALE)
        _, mk256 = preprocess_image_and_mask(g, m, size=img_size)
        assert mk256 is not None
        targets[i] = mk256

    if split_name == "test":
        m_count = len(pdirs)
        member_probs = np.empty((m_count, n, img_size, img_size), dtype=np.float16)
        for m_idx, pdir in enumerate(pdirs):
            for i, r in enumerate(sub.itertuples(index=False)):
                fp = pdir / f"{r.nnunet_case_id}.npz"
                if not fp.exists():
                    raise FileNotFoundError(f"Missing nnU-Net test prob file: {fp}")
                member_probs[m_idx, i] = _extract_fg_prob_2d(fp, img_size).astype(np.float16)
    else:
        member_probs = np.empty((1, n, img_size, img_size), dtype=np.float16)
        for i, r in enumerate(sub.itertuples(index=False)):
            f_idx = int(r.fold)
            fp = pdirs[f_idx] / f"{r.nnunet_case_id}.npz"
            if not fp.exists():
                raise FileNotFoundError(f"Missing nnU-Net OOF prob file: {fp}")
            member_probs[0, i] = _extract_fg_prob_2d(fp, img_size).astype(np.float16)

    meta = {
        "variant": "nnunetv2_2d",
        "split": split_name,
        "is_edl": False,
        "seed_list": [42],
        "source": "nnUNetv2_2d",
    }
    return PredictionArchive.save(
        path=out_npz,
        sample_uids=uids,
        targets=targets,
        member_probs=member_probs,
        meta=meta,
    )

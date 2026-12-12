"""PyTorch Datasets for BRISC segmentation, BRISC no_tumor, and zero-shot BraTS 2021 (R5, R7, R15)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from brain_uq.data.preprocessing import (
    grayscale_to_imagenet_tensor,
    normalize_mri_slice_to_uint8,
    preprocess_image_and_mask,
)


class BRISCSegDataset(Dataset):
    """Unified BRISC2025 segmentation Dataset with bit-identical cached and uncached paths."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path | str,
        transforms: Any = None,
        cache_in_ram: bool = False,
        img_size: int = 256,
        shift_fn: Callable[[np.ndarray, str], np.ndarray] | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root).resolve()
        self.transforms = transforms
        self.img_size = int(img_size)
        self.shift_fn = shift_fn
        self.cache_in_ram = bool(cache_in_ram)

        self._cached_images: list[np.ndarray] | None = None
        self._cached_masks: list[np.ndarray] | None = None

        if self.cache_in_ram:
            imgs: list[np.ndarray] = []
            masks: list[np.ndarray] = []
            for r in self.df.itertuples(index=False):
                im, mk = self._load_and_preprocess(r.img_rel_path, r.mask_rel_path)
                imgs.append(im)
                masks.append(mk)
            self._cached_images = imgs
            self._cached_masks = masks

    def _load_and_preprocess(self, img_rel: str, mask_rel: str) -> tuple[np.ndarray, np.ndarray]:
        img_path = self.data_root / img_rel
        mask_path = self.data_root / mask_rel
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f"Failed to read mask: {mask_path}")
        im_out, mk_out = preprocess_image_and_mask(gray, mask, size=self.img_size)
        assert mk_out is not None
        return im_out, mk_out

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        uid = str(row["sample_uid"])

        if self._cached_images is not None and self._cached_masks is not None:
            img_u8 = self._cached_images[idx].copy()
            mask_u8 = self._cached_masks[idx].copy()
        else:
            img_u8, mask_u8 = self._load_and_preprocess(
                str(row["img_rel_path"]), str(row["mask_rel_path"])
            )

        if self.shift_fn is not None:
            img_u8 = self.shift_fn(img_u8, uid)

        if self.transforms is not None:
            aug = self.transforms(image=img_u8, mask=mask_u8)
            img_u8 = aug["image"]
            mask_u8 = (aug["mask"] > 0).astype(np.uint8)

        img_tensor = grayscale_to_imagenet_tensor(img_u8)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_u8, dtype=np.int64))
        return {"image": img_tensor, "mask": mask_tensor, "sample_uid": uid}


class NoTumorDataset(Dataset):
    """Deduplicated BRISC classification no_tumor slices for false-positive & UQ evaluation (R5)."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path | str,
        img_size: int = 256,
    ) -> None:
        if "kept" in df.columns:
            df = df[df["kept"]].copy()
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root).resolve()
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        uid = str(row["sample_uid"])
        img_path = self.data_root / str(row["img_rel_path"])
        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Failed to read no_tumor image: {img_path}")
        img_u8, _ = preprocess_image_and_mask(gray, None, size=self.img_size)
        img_tensor = grayscale_to_imagenet_tensor(img_u8)
        mask_tensor = torch.zeros((self.img_size, self.img_size), dtype=torch.int64)
        return {"image": img_tensor, "mask": mask_tensor, "sample_uid": uid}


class BraTS2021SliceDataset(Dataset):
    """Zero-shot external BraTS 2021 2D slice loader (T1ce ET+NCR & FLAIR/T2 shift, R15/B6).

    Supports either pre-extracted 2D PNG/NPY slices or direct 3D NIfTI (.nii / .nii.gz)
    indexed by `slice_idx`.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        brats_root: Path | str,
        img_size: int = 256,
        tumor_core_labels: tuple[int, ...] = (1, 4),
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.brats_root = Path(brats_root).resolve()
        self.img_size = int(img_size)
        self.tumor_core_labels = tumor_core_labels

    def __len__(self) -> int:
        return len(self.df)

    def _read_2d_array(self, path: Path, slice_idx: int | None) -> np.ndarray:
        suffixes = "".join(path.suffixes).lower()
        if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
            import nibabel as nib

            vol = nib.load(str(path)).get_fdata(dtype=np.float32)
            idx = int(slice_idx) if slice_idx is not None else vol.shape[2] // 2
            return np.rot90(vol[:, :, idx])
        if suffixes.endswith(".npy"):
            return np.load(path)
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise RuntimeError(f"Failed to read BraTS slice: {path}")
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        uid = str(row["sample_uid"])
        s_idx = int(row["slice_idx"]) if "slice_idx" in row and pd.notna(row["slice_idx"]) else None

        raw_img = self._read_2d_array(self.brats_root / str(row["img_rel_path"]), s_idx)
        img_u8 = (
            raw_img.astype(np.uint8)
            if raw_img.dtype == np.uint8
            else normalize_mri_slice_to_uint8(raw_img)
        )

        raw_mask = self._read_2d_array(self.brats_root / str(row["mask_rel_path"]), s_idx)
        if raw_mask.max() <= 4 and any(int(v) in (1, 2, 4) for v in np.unique(raw_mask)):
            mask_bin = np.isin(raw_mask, self.tumor_core_labels).astype(np.uint8)
        else:
            mask_bin = (raw_mask > 0).astype(np.uint8)

        img_256, mask_256 = preprocess_image_and_mask(img_u8, mask_bin, size=self.img_size)
        assert mask_256 is not None
        return {
            "image": grayscale_to_imagenet_tensor(img_256),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_256, dtype=np.int64)),
            "sample_uid": uid,
            "sequence": str(row.get("sequence", "t1ce")),
        }

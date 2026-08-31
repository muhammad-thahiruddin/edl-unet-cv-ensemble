"""PyTorch Dataset classes.

BRISCDataset and OODImageDataset ported as-is from the notebook (cell 10).
NoisyDataset was previously defined *inline* inside
`create_noisy_ood_loader` (cell 32) -- pulled out here as a proper,
independently testable/reusable class (see tests/test_data_pipeline.py).

`build_image_cache` is a follow-up optimisation: BRISC2025 images are
512x512 on disk but trained on at 256x256, and the SAME underlying image
pool gets re-wrapped into a fresh `BRISCDataset` many times across a
run (once per fold's train/val split, again for baseline/ablation runs,
again for ID/cross-plane/calibration evaluation) -- without a cache,
every one of those re-decodes the same 512x512 JPEG/PNG from disk and
re-resizes it, repeatedly, for no reason (the resize result is always
identical). At ~4500 images x ~256KB/image (256x256x3 image + 256x256x1
mask, uint8) the whole pool is ~1.1GB in RAM -- decode+resize it ONCE and
every `BRISCDataset` sharing the same `cache` dict just does an array
lookup instead.

Deliberately NOT applied to `NoisyDataset` or `OODImageDataset`:
NoisyDataset adds Gaussian noise at ORIGINAL (512x512) resolution before
the resize happens in the transform pipeline, which is a real modelling
choice (noise statistics differ from adding it post-resize) -- caching
would require deciding whether to cache pre- or post-noise, and either
choice changes evaluation semantics silently. OODImageDataset covers
external/one-off images not reused across runs, so caching wouldn't help.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

ImageCache = Dict[str, Tuple[np.ndarray, np.ndarray]]  # img_path -> (image_hwc_u8, mask_hw_u8)


def build_image_cache(df: pd.DataFrame, img_size: int, logger=None) -> ImageCache:
    """Decode + resize every unique (img_path, mask_path) pair in `df`
    ONCE, keyed by `img_path`. Pass the result as `cache=` to as many
    `BRISCDataset` instances as share the same underlying image pool
    (e.g. build once from `train_df` before the 5-fold loop, or from
    `train_df` + `test_df` combined before running the full evaluation
    suite) -- they'll all hit the same dict instead of re-decoding.

    Image resize uses cv2.INTER_AREA (appropriate for downscaling).
    Mask resize MUST use cv2.INTER_NEAREST -- any other interpolation
    blurs the binary 0/255 mask into gray values along the tumor
    boundary, silently corrupting the label.
    """
    log_info = logger.info if logger is not None else print

    cache: ImageCache = {}
    unique_pairs = df[["img_path", "mask_path"]].drop_duplicates(subset="img_path")
    for _, row in unique_pairs.iterrows():
        image = cv2.imread(row["img_path"], cv2.IMREAD_GRAYSCALE)
        image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)
        image = np.stack([image] * 3, axis=-1)  # (H, W, 3), uint8

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 128).astype(np.uint8)  # (H, W), {0, 1}

        cache[row["img_path"]] = (image, mask)

    approx_mb = sum(img.nbytes + mask.nbytes for img, mask in cache.values()) / 1e6
    log_info(f"  [image-cache] Built cache for {len(cache)} unique images (~{approx_mb:.0f} MB in RAM)")
    return cache


class BRISCDataset(Dataset):
    """
    Brain tumor segmentation dataset.
    - Images: grayscale JPG -> replicated to 3 channels for pretrained backbone.
    - Masks: PNG -> binarized with threshold 128.

    `cache`: optional dict from `build_image_cache`, keyed by `img_path`.
    When provided and a row's `img_path` is present in it, the already
    decoded+resized array is used instead of re-reading from disk. A
    `.copy()` is taken before handing the array to `self.transforms` --
    some Albumentations ops can mutate their input array in place, and
    mutating the cached array directly would silently corrupt it for
    every subsequent access (including in other folds/runs sharing the
    same cache), which would be a very hard bug to notice.
    """

    def __init__(self, df: pd.DataFrame, transforms: Optional[A.Compose] = None,
                 cache: Optional[ImageCache] = None):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.cache = cache

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        if self.cache is not None and row["img_path"] in self.cache:
            cached_image, cached_mask = self.cache[row["img_path"]]
            image = cached_image.copy()               # (H, W, 3), uint8 -- see docstring
            mask = cached_mask.astype(np.float32)      # {0.0, 1.0}
        else:
            image = cv2.imread(row["img_path"], cv2.IMREAD_GRAYSCALE)
            image = np.stack([image] * 3, axis=-1)  # (H, W, 3)

            mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
            mask = (mask > 128).astype(np.float32)  # {0, 1}

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]      # (3, H, W) tensor
            mask = augmented["mask"]        # (H, W) tensor

        return image, mask.long(), row["tumor_type"], row["plane"]


class OODImageDataset(Dataset):
    """Dataset for OOD images (may or may not have masks)."""

    def __init__(self, img_paths: List[str], mask_paths: Optional[List[Optional[str]]],
                 transforms: Optional[A.Compose] = None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.transforms = transforms

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx: int):
        image = cv2.imread(self.img_paths[idx], cv2.IMREAD_GRAYSCALE)
        image = np.stack([image] * 3, axis=-1)

        has_mask = self.mask_paths is not None and self.mask_paths[idx] is not None
        if has_mask:
            mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
            mask = (mask > 128).astype(np.float32)
        else:
            mask = np.zeros(image.shape[:2], dtype=np.float32)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.long(), has_mask


class NoisyDataset(Dataset):
    """BRISC test images with additive Gaussian noise -- synthetic OOD.

    Extracted from the notebook's `create_noisy_ood_loader` (cell 32) into
    a standalone class so it can be unit tested and reused directly by
    `evaluation.ood.auroc_ood` without re-defining it inline each time.
    """

    def __init__(self, df: pd.DataFrame, transforms: Optional[A.Compose], noise_std: float):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms
        self.noise_std = noise_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = cv2.imread(row["img_path"], cv2.IMREAD_GRAYSCALE)
        image = np.stack([image] * 3, axis=-1).astype(np.float32)

        # Add noise BEFORE normalization (on [0, 255] scale).
        noise = np.random.randn(*image.shape).astype(np.float32) * self.noise_std * 255.0
        image = np.clip(image + noise, 0, 255).astype(np.uint8)

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask = (mask > 128).astype(np.float32)

        if self.transforms:
            aug = self.transforms(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]

        return image, mask.long()

"""PyTorch Dataset classes.

BRISCDataset and OODImageDataset ported as-is from the notebook (cell 10).
NoisyDataset was previously defined *inline* inside
`create_noisy_ood_loader` (cell 32) -- pulled out here as a proper,
independently testable/reusable class (see tests/test_data_pipeline.py).
"""
from __future__ import annotations

from typing import List, Optional

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class BRISCDataset(Dataset):
    """
    Brain tumor segmentation dataset.
    - Images: grayscale JPG -> replicated to 3 channels for pretrained backbone.
    - Masks: PNG -> binarized with threshold 128.
    """

    def __init__(self, df: pd.DataFrame, transforms: Optional[A.Compose] = None):
        self.df = df.reset_index(drop=True)
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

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

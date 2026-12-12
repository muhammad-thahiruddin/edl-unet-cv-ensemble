"""Anatomically plausible 2D MRI augmentations (R7, R16).

Operates exclusively on already-preprocessed 256x256 grayscale images and binary masks
from `brain_uq.data.preprocessing`. VerticalFlip and RandomRotate90 are permanently
forbidden.
"""
from __future__ import annotations

from typing import Any

import albumentations as A
import cv2


def get_train_transforms(aug_cfg: dict[str, Any]) -> A.Compose:
    """Build training augmentation pipeline strictly forbidding VFlip and Rotate90."""
    if float(aug_cfg.get("vertical_flip_p", 0.0)) > 0.0:
        raise ValueError("VerticalFlip is forbidden (R7)")
    if float(aug_cfg.get("rotate90_p", 0.0)) > 0.0:
        raise ValueError("RandomRotate90 is forbidden (R7)")

    scale = tuple(aug_cfg.get("affine_scale", [0.85, 1.15]))
    translate = tuple(aug_cfg.get("affine_translate_percent", [-0.10, 0.10]))
    rotate = tuple(aug_cfg.get("affine_rotate_deg", [-15.0, 15.0]))

    ops = [
        A.HorizontalFlip(p=float(aug_cfg.get("horizontal_flip_p", 0.5))),
        A.Affine(
            scale=scale,
            translate_percent={"x": translate, "y": translate},
            rotate=rotate,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            p=float(aug_cfg.get("affine_p", 0.5)),
        ),
        A.RandomBrightnessContrast(p=float(aug_cfg.get("brightness_contrast_p", 0.3))),
        A.GaussianBlur(blur_limit=(3, 5), p=float(aug_cfg.get("gaussian_blur_p", 0.2))),
    ]
    return A.Compose(ops)


def get_eval_transforms() -> None:
    """Evaluation uses deterministic preprocessing + ImageNet normalization only."""
    return None

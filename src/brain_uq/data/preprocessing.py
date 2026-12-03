"""Single source of truth for geometric and intensity preprocessing (R7).

Guarantees zero divergence between cached and uncached dataset paths and preserves
anatomical aspect ratio on non-square BRISC slices via LongestMaxSize + symmetric
zero-padding.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def preprocess_image_and_mask(
    img_gray: np.ndarray,
    mask_bin: np.ndarray | None = None,
    size: int = 256,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Aspect-ratio-preserving resize + symmetric zero-padding to (size, size).

    Args:
        img_gray: 2D grayscale image (H, W) uint8 in [0, 255].
        mask_bin: Optional 2D mask (H, W) uint8 in {0, 1} or {0, 255}.
        size:     Target square output resolution (default 256).

    Returns:
        (img_out, mask_out) where img_out is (size, size) uint8 and mask_out is
        (size, size) uint8 in {0, 1} (or None when mask_bin is None).
    """
    if img_gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img_gray.shape}")

    h, w = img_gray.shape
    scale = float(size) / float(max(h, w))
    new_h = max(1, min(size, int(round(h * scale))))
    new_w = max(1, min(size, int(round(w * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    if (new_h, new_w) != (h, w):
        img_resized = cv2.resize(img_gray, (new_w, new_h), interpolation=interp)
    else:
        img_resized = img_gray.copy()

    pad_top = (size - new_h) // 2
    pad_bottom = size - new_h - pad_top
    pad_left = (size - new_w) // 2
    pad_right = size - new_w - pad_left

    img_out = cv2.copyMakeBorder(
        img_resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    ).astype(np.uint8)

    mask_out: np.ndarray | None = None
    if mask_bin is not None:
        if mask_bin.ndim != 2:
            raise ValueError(f"Expected 2D mask, got shape {mask_bin.shape}")
        m = (mask_bin > 0).astype(np.uint8)
        if (new_h, new_w) != m.shape:
            m_resized = cv2.resize(m, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            m_resized = m
        mask_out = cv2.copyMakeBorder(
            m_resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=0,
        )
        mask_out = (mask_out > 0).astype(np.uint8)

    return img_out, mask_out


def grayscale_to_imagenet_tensor(img_256_uint8: np.ndarray) -> torch.Tensor:
    """Replicate 1-channel uint8 grayscale image to 3 channels and apply ImageNet normalization."""
    if img_256_uint8.ndim != 2:
        raise ValueError(f"Expected 2D uint8 grayscale image, got shape {img_256_uint8.shape}")
    arr = img_256_uint8.astype(np.float32) / 255.0
    rgb = np.stack([arr, arr, arr], axis=0)  # (3, H, W)
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(rgb, dtype=np.float32))


def normalize_mri_slice_to_uint8(
    slice_2d: np.ndarray,
    p_low: float = 0.5,
    p_high: float = 99.5,
) -> np.ndarray:
    """Clip non-zero MRI intensities to [p_low, p_high] percentiles and map linearly to uint8."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    nz = arr[arr > 0]
    if nz.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    lo = float(np.percentile(nz, p_low))
    hi = float(np.percentile(nz, p_high))
    if hi <= lo + 1e-8:
        hi = float(nz.max())
        lo = float(nz.min())
    if hi <= lo + 1e-8:
        return np.zeros(arr.shape, dtype=np.uint8)
    clipped = np.clip(arr, lo, hi)
    scaled = (clipped - lo) / (hi - lo) * 255.0
    scaled[arr <= 0] = 0.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)

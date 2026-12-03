"""Gate 2 tests: preprocessing aspect-ratio preservation, cached==uncached parity, and augmentation guards."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from brain_uq.config import load_config, validate_config
from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.data.preprocessing import (
    grayscale_to_imagenet_tensor,
    normalize_mri_slice_to_uint8,
    preprocess_image_and_mask,
)
from brain_uq.data.transforms import get_train_transforms

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("shape", [(201, 251), (455, 500), (512, 512), (200, 223)])
def test_preprocess_aspect_ratio_and_binary_mask(shape: tuple[int, int]):
    h, w = shape
    img = np.full((h, w), 140, dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3] = 255

    im256, mk256 = preprocess_image_and_mask(img, mask, size=256)
    assert im256.shape == (256, 256) and im256.dtype == np.uint8
    assert mk256 is not None and mk256.shape == (256, 256)
    assert set(np.unique(mk256)).issubset({0, 1})
    assert mk256.sum() > 0

    if h < w:
        assert im256[0, 128] == 0 and im256[-1, 128] == 0
        assert im256[128, 0] > 0 and im256[128, -1] > 0
    elif h > w:
        assert im256[128, 0] == 0 and im256[128, -1] == 0
        assert im256[0, 128] > 0 and im256[-1, 128] > 0


def test_dataset_cached_equals_uncached_bit_for_bit(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    msk_dir = tmp_path / "msks"
    img_dir.mkdir()
    msk_dir.mkdir()

    rows = []
    rng = np.random.default_rng(7)
    for idx, (h, w) in enumerate([(201, 251), (512, 512), (300, 240)]):
        im = rng.integers(10, 240, size=(h, w), dtype=np.uint8)
        mk = np.zeros((h, w), dtype=np.uint8)
        mk[h // 4 : h // 2, w // 4 : w // 2] = 255
        ip = img_dir / f"s_{idx}.png"
        mp = msk_dir / f"s_{idx}.png"
        cv2.imwrite(str(ip), im)
        cv2.imwrite(str(mp), mk)
        rows.append({"sample_uid": f"s_{idx}", "img_rel_path": f"imgs/s_{idx}.png", "mask_rel_path": f"msks/s_{idx}.png"})

    df = pd.DataFrame(rows)
    ds_cached = BRISCSegDataset(df, data_root=tmp_path, cache_in_ram=True, img_size=256)
    ds_uncached = BRISCSegDataset(df, data_root=tmp_path, cache_in_ram=False, img_size=256)

    for i in range(len(df)):
        a = ds_cached[i]
        b = ds_uncached[i]
        assert np.array_equal(a["image"].numpy(), b["image"].numpy())
        assert np.array_equal(a["mask"].numpy(), b["mask"].numpy())


def test_no_vflip_or_rotate90_allowed():
    cfg = load_config(ROOT / "configs" / "base.yaml")
    tfms = get_train_transforms(cfg["augmentation"])
    names = [type(t).__name__ for t in tfms.transforms]
    assert "VerticalFlip" not in names
    assert "RandomRotate90" not in names

    bad_vflip = {**cfg, "augmentation": {**cfg["augmentation"], "vertical_flip_p": 0.5}}
    with pytest.raises(ValueError, match="vertical_flip_p"):
        validate_config(bad_vflip)

    bad_rot90 = {**cfg, "augmentation": {**cfg["augmentation"], "rotate90_p": 0.5}}
    with pytest.raises(ValueError, match="rotate90_p"):
        validate_config(bad_rot90)


def test_normalize_mri_and_imagenet_tensor():
    raw = np.zeros((64, 64), dtype=np.float32)
    raw[10:50, 10:50] = np.linspace(100.0, 2000.0, 1600).reshape(40, 40)
    u8 = normalize_mri_slice_to_uint8(raw)
    assert u8.dtype == np.uint8 and u8.min() == 0 and u8.max() == 255
    ten = grayscale_to_imagenet_tensor(u8)
    assert ten.shape == (3, 64, 64)

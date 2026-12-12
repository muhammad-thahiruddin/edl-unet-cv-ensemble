"""4-way flip Test-Time Augmentation (orig, hflip, vflip, hvflip) with exact unflipping (R9)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from brain_uq.inference.predictor import _load_model_from_ckpt
from brain_uq.utils.io import PredictionArchive

TTA_MODES = ("orig", "hflip", "vflip", "hvflip")


def _apply_flip_tensor(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "orig":
        return x
    if mode == "hflip":
        return torch.flip(x, dims=[-1])
    if mode == "vflip":
        return torch.flip(x, dims=[-2])
    if mode == "hvflip":
        return torch.flip(x, dims=[-2, -1])
    raise ValueError(f"Unknown TTA mode: {mode}")


@torch.no_grad()
def predict_tta_4way(
    ckpt_paths: list[Path | str],
    cfg: dict[str, Any],
    dataset: Dataset,
    out_npz: Path | str,
    split_name: str = "test",
    device: torch.device | None = None,
) -> Path:
    """Run 4-way flip TTA across checkpoint(s), unflipping outputs before aggregation.

    Stores 4 TTA-averaged members (shape `(4, N, H, W)` where axis 0 = TTA view averaged
    across `ckpt_paths`), enabling direct computation of TTA predictive entropy, MI, and U_Ens.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [Path(p) for p in ckpt_paths]
    if not ckpts:
        raise ValueError("ckpt_paths must be non-empty")

    n = len(dataset)
    img_size = int(cfg["data"]["img_size"])
    is_edl = cfg["model"]["architecture"] == "edl_unet"
    use_amp = bool(cfg["training"].get("amp", True) and dev.type == "cuda")
    bs = int(cfg["training"].get("batch_size", 16))
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=0)

    uids: list[str] = []
    targets = np.empty((n, img_size, img_size), dtype=np.uint8)
    probs_acc = np.zeros((len(TTA_MODES), n, img_size, img_size), dtype=np.float32)
    strength_acc = (
        np.zeros((len(TTA_MODES), n, img_size, img_size), dtype=np.float32) if is_edl else None
    )

    for c_idx, ckpt in enumerate(ckpts):
        model = _load_model_from_ckpt(ckpt, cfg["model"], dev)
        cursor = 0
        for batch in loader:
            imgs = batch["image"].to(dev, non_blocking=True)
            b = imgs.shape[0]
            if c_idx == 0:
                uids.extend(list(batch["sample_uid"]))
                targets[cursor : cursor + b] = batch["mask"].numpy().astype(np.uint8)
            for m_idx, mode in enumerate(TTA_MODES):
                x_aug = _apply_flip_tensor(imgs, mode)
                with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                    out = model(x_aug)
                # Flip is an involution: applying the same flip un-flips the prediction
                p_fg = _apply_flip_tensor(out["probs"][:, 1], mode).float().cpu().numpy()
                probs_acc[m_idx, cursor : cursor + b] += p_fg
                if strength_acc is not None:
                    s_map = _apply_flip_tensor(out["strength"][:, 0], mode).float().cpu().numpy()
                    strength_acc[m_idx, cursor : cursor + b] += s_map
            cursor += b

    inv_c = 1.0 / float(len(ckpts))
    member_probs = (probs_acc * inv_c).astype(np.float16)
    member_strength = (strength_acc * inv_c).astype(np.float16) if strength_acc is not None else None

    meta = {
        "variant": f"{cfg['run_name']}_tta4",
        "split": split_name,
        "is_edl": is_edl,
        "tta_modes": list(TTA_MODES),
        "n_checkpoints": len(ckpts),
    }
    return PredictionArchive.save(
        path=out_npz,
        sample_uids=uids,
        targets=targets,
        member_probs=member_probs,
        member_strength=member_strength,
        meta=meta,
    )

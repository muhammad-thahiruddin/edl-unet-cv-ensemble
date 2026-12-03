"""Per-member OOF and test inference exporters storing float16 PredictionArchives (R4, R9, R19)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.models.factory import build_model
from brain_uq.models.mc_dropout import set_mc_dropout_eval_mode
from brain_uq.utils.io import PredictionArchive


def _load_model_from_ckpt(ckpt_path: Path, model_cfg: dict[str, Any], device: torch.device):
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Skip loading pretrained ImageNet weights since checkpoint state_dict overwrites all weights
    mcfg = {**payload.get("model_cfg", model_cfg), "encoder_weights": None}
    model = build_model(mcfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_oof_cv(
    run_dir: Path | str,
    cfg: dict[str, Any],
    out_npz: Path | str,
    seed: int = 42,
    device: torch.device | None = None,
) -> Path:
    """Export out-of-fold validation predictions (M=1 per clean train slice) for OOF Gate."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rdir = Path(run_dir)
    splits_df = pd.read_csv(cfg["data"]["splits_csv"])
    train_df = splits_df[splits_df["clean_split"] == "train"].reset_index(drop=True)

    n = len(train_df)
    img_size = int(cfg["data"]["img_size"])
    is_edl = cfg["model"]["architecture"] == "edl_unet"
    save_logits = bool(cfg["inference"].get("save_member_logits", False)) and not is_edl
    save_strength = bool(cfg["inference"].get("save_member_strength", True)) and is_edl

    uids = train_df["sample_uid"].astype(str).tolist()
    fold_ids = train_df["fold"].astype(int).values
    targets = np.empty((n, img_size, img_size), dtype=np.uint8)
    member_probs = np.empty((1, n, img_size, img_size), dtype=np.float16)
    member_logits = np.empty((1, n, 2, img_size, img_size), dtype=np.float16) if save_logits else None
    member_strength = np.empty((1, n, img_size, img_size), dtype=np.float16) if save_strength else None

    use_amp = bool(cfg["training"].get("amp", True) and dev.type == "cuda")
    bs = int(cfg["training"].get("batch_size", 16))
    n_folds = int(cfg["training"].get("n_folds", 5))

    for fold_idx in range(n_folds):
        ckpt = rdir / f"seed_{seed}" / f"fold_{fold_idx}" / f"fold_{fold_idx}_best.pth"
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing fold checkpoint for OOF prediction: {ckpt}")
        model = _load_model_from_ckpt(ckpt, cfg["model"], dev)

        local_indices = np.where(fold_ids == fold_idx)[0]
        va_df = train_df.iloc[local_indices].reset_index(drop=True)
        ds = BRISCSegDataset(va_df, data_root=cfg["data"]["data_root"], img_size=img_size)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0)

        cursor = 0
        for batch in loader:
            imgs = batch["image"].to(dev, non_blocking=True)
            masks = batch["mask"].numpy().astype(np.uint8)
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                out = model(imgs)
            b = len(masks)
            slot = local_indices[cursor : cursor + b]
            targets[slot] = masks
            member_probs[0, slot] = out["probs"][:, 1].float().cpu().numpy().astype(np.float16)
            if member_logits is not None:
                member_logits[0, slot] = out["logits"].float().cpu().numpy().astype(np.float16)
            if member_strength is not None:
                member_strength[0, slot] = out["strength"][:, 0].float().cpu().numpy().astype(np.float16)
            cursor += b

    meta = {
        "variant": cfg["run_name"],
        "split": "oof",
        "is_edl": is_edl,
        "seed_list": [int(seed)],
        "fold_ids": fold_ids.tolist(),
    }
    return PredictionArchive.save(
        path=out_npz,
        sample_uids=uids,
        targets=targets,
        member_probs=member_probs,
        member_logits=member_logits,
        member_strength=member_strength,
        meta=meta,
    )


@torch.no_grad()
def predict_ensemble(
    ckpt_paths: list[Path | str],
    cfg: dict[str, Any],
    dataset: Dataset,
    out_npz: Path | str,
    split_name: str = "test",
    mc_passes: int = 1,
    device: torch.device | None = None,
) -> Path:
    """Export per-member ensemble (or MC Dropout T-pass) predictions into a PredictionArchive."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [Path(p) for p in ckpt_paths]
    if not ckpts:
        raise ValueError("ckpt_paths must be non-empty")

    n = len(dataset)
    img_size = int(cfg["data"]["img_size"])
    is_edl = cfg["model"]["architecture"] == "edl_unet"
    save_logits = (
        bool(cfg["inference"].get("save_member_logits", False)) and not is_edl and mc_passes == 1
    )
    save_strength = bool(cfg["inference"].get("save_member_strength", True)) and is_edl
    use_amp = bool(cfg["training"].get("amp", True) and dev.type == "cuda")
    bs = int(cfg["training"].get("batch_size", 16))
    loader = DataLoader(dataset, batch_size=bs, shuffle=False, num_workers=0)

    # First pass collects sample_uids & targets
    uids: list[str] = []
    targets = np.empty((n, img_size, img_size), dtype=np.uint8)

    if mc_passes > 1:
        # MC Dropout: average across folds for each stochastic pass t = 0..T-1 -> shape (T, N, H, W)
        # (Alternatively for a single fold ckpt, exact T stochastic passes)
        m_out = int(mc_passes)
        member_probs = np.zeros((m_out, n, img_size, img_size), dtype=np.float32)
        for ckpt_idx, ckpt in enumerate(ckpts):
            model = _load_model_from_ckpt(ckpt, cfg["model"], dev)
            set_mc_dropout_eval_mode(model)
            for t in range(m_out):
                cursor = 0
                for batch in loader:
                    imgs = batch["image"].to(dev, non_blocking=True)
                    if ckpt_idx == 0 and t == 0:
                        b_uids = list(batch["sample_uid"])
                        uids.extend(b_uids)
                        targets[cursor : cursor + len(b_uids)] = batch["mask"].numpy().astype(np.uint8)
                    with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                        out = model(imgs)
                    b = imgs.shape[0]
                    member_probs[t, cursor : cursor + b] += out["probs"][:, 1].float().cpu().numpy()
                    cursor += b
        member_probs = (member_probs / float(len(ckpts))).astype(np.float16)
        member_logits = None
        member_strength = None
    else:
        m_out = len(ckpts)
        member_probs = np.empty((m_out, n, img_size, img_size), dtype=np.float16)
        member_logits = (
            np.empty((m_out, n, 2, img_size, img_size), dtype=np.float16) if save_logits else None
        )
        member_strength = (
            np.empty((m_out, n, img_size, img_size), dtype=np.float16) if save_strength else None
        )
        for m_idx, ckpt in enumerate(ckpts):
            model = _load_model_from_ckpt(ckpt, cfg["model"], dev)
            cursor = 0
            for batch in loader:
                imgs = batch["image"].to(dev, non_blocking=True)
                if m_idx == 0:
                    b_uids = list(batch["sample_uid"])
                    uids.extend(b_uids)
                    targets[cursor : cursor + len(b_uids)] = batch["mask"].numpy().astype(np.uint8)
                with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                    out = model(imgs)
                b = imgs.shape[0]
                member_probs[m_idx, cursor : cursor + b] = (
                    out["probs"][:, 1].float().cpu().numpy().astype(np.float16)
                )
                if member_logits is not None:
                    member_logits[m_idx, cursor : cursor + b] = (
                        out["logits"].float().cpu().numpy().astype(np.float16)
                    )
                if member_strength is not None:
                    member_strength[m_idx, cursor : cursor + b] = (
                        out["strength"][:, 0].float().cpu().numpy().astype(np.float16)
                    )
                cursor += b

    meta = {
        "variant": cfg["run_name"],
        "split": split_name,
        "is_edl": is_edl,
        "mc_passes": int(mc_passes),
        "n_checkpoints": len(ckpts),
    }
    return PredictionArchive.save(
        path=out_npz,
        sample_uids=uids,
        targets=targets,
        member_probs=member_probs,
        member_logits=member_logits,
        member_strength=member_strength,
        meta=meta,
    )

"""5-seed full-train Deep Ensemble trainer (Option A: 100% clean train, fixed epochs from CV, R4/R6/R9)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from brain_uq.config import write_manifest
from brain_uq.data.dataset import BRISCSegDataset
from brain_uq.data.transforms import get_train_transforms
from brain_uq.losses.tbrats import build_loss
from brain_uq.models.factory import build_model, describe_architecture
from brain_uq.training.cv_trainer import _build_loader
from brain_uq.training.engine import train_one_epoch
from brain_uq.utils.io import atomic_write_csv, atomic_write_json
from brain_uq.utils.logging import setup_logger
from brain_uq.utils.seeding import derive_seed, seed_everything


def run_deep_ensemble_training(
    cfg: dict[str, Any],
    fixed_epochs: int | None = None,
    members: list[int] | None = None,
    device: torch.device | None = None,
) -> Path:
    """Train M full-train deep ensemble members with distinct seeds on 100% clean train split."""
    n_epochs = int(fixed_epochs if fixed_epochs is not None else (cfg["training"].get("fixed_epochs") or 0))
    if n_epochs <= 0:
        raise ValueError(
            "Deep Ensemble requires explicit positive `fixed_epochs` derived from OOF 5-fold CV "
            "(Option A per Kirscher et al. 2026; never tune on test set)."
        )

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg["paths"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(f"deep_ens_{cfg['run_name']}", log_file=run_dir / "logs" / "train_deep_ens.log")

    splits_df = pd.read_csv(cfg["data"]["splits_csv"])
    train_pool = splits_df[splits_df["clean_split"] == "train"].reset_index(drop=True)

    tr_cfg = cfg["training"]
    seeds = [int(s) for s in tr_cfg.get("seeds", [42, 101, 202, 303, 404])]
    target_members = members if members is not None else list(range(len(seeds)))

    summaries: list[dict[str, Any]] = []
    arch_info: dict[str, Any] | None = None

    for m_idx in target_members:
        seed = seeds[m_idx]
        m_dir = run_dir / f"member_{m_idx}"
        m_dir.mkdir(parents=True, exist_ok=True)
        done_flag = m_dir / f"member_{m_idx}.done"
        ckpt_path = m_dir / f"member_{m_idx}_final.pth"
        summary_path = m_dir / f"member_{m_idx}_summary.json"

        if done_flag.exists() and ckpt_path.exists() and summary_path.exists():
            logger.info("SKIP member=%d seed=%d (already completed)", m_idx, seed)
            summaries.append(json.loads(summary_path.read_text(encoding="utf-8")))
            continue

        m_seed = derive_seed(seed, m_idx, salt="deep_ensemble")
        seed_everything(m_seed)
        logger.info(
            "START Deep Ensemble %s member=%d/%d seed=%d (derived=%d, epochs=%d, n_train=%d)",
            cfg["run_name"],
            m_idx + 1,
            len(seeds),
            seed,
            m_seed,
            n_epochs,
            len(train_pool),
        )

        tr_ds = BRISCSegDataset(
            train_pool,
            data_root=cfg["data"]["data_root"],
            transforms=get_train_transforms(cfg["augmentation"]),
            cache_in_ram=bool(cfg["data"].get("cache_in_ram", False)),
            img_size=int(cfg["data"]["img_size"]),
        )
        tr_loader = _build_loader(
            tr_ds,
            batch_size=int(tr_cfg["batch_size"]),
            shuffle=True,
            num_workers=int(cfg["data"].get("num_workers", 0)),
            pin_memory=bool(cfg["data"].get("pin_memory", True)),
            seed=m_seed,
        )

        model = build_model(cfg["model"]).to(dev)
        if arch_info is None:
            arch_info = describe_architecture(model)
        cfg_eff = {**cfg, "training": {**tr_cfg, "fixed_epochs": n_epochs}}
        criterion = build_loss(cfg_eff)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(tr_cfg["lr"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
        use_amp = bool(tr_cfg.get("amp", True) and dev.type == "cuda")
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        history_rows: list[dict[str, Any]] = []
        max_batches = tr_cfg.get("debug_max_batches")
        t0 = time.perf_counter()
        for epoch in range(n_epochs):
            ep_t0 = time.perf_counter()
            tr_m = train_one_epoch(
                model,
                tr_loader,
                criterion,
                optimizer,
                scaler,
                dev,
                epoch=epoch,
                amp=use_amp,
                log_grad_norm=bool(tr_cfg.get("log_grad_norm", True)),
                max_batches=max_batches,
            )
            scheduler.step()
            history_rows.append({"epoch": epoch, "epoch_sec": round(time.perf_counter() - ep_t0, 2), **tr_m})
            logger.info(
                "member=%d seed=%d ep=%02d/%02d | tr_loss=%.4f | %.1fs",
                m_idx, seed, epoch, n_epochs - 1, tr_m["train_loss"], history_rows[-1]["epoch_sec"],
            )

        wall_sec = round(time.perf_counter() - t0, 2)
        tmp_ckpt = ckpt_path.with_name(f"{ckpt_path.stem}.{os.getpid()}.tmp.pth")
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": n_epochs - 1,
                "fixed_epochs": n_epochs,
                "member_idx": m_idx,
                "member_seed": seed,
                "derived_seed": m_seed,
                "model_cfg": cfg["model"],
            },
            tmp_ckpt,
        )
        tmp_ckpt.replace(ckpt_path)

        atomic_write_csv(pd.DataFrame(history_rows), m_dir / f"member_{m_idx}_history.csv")
        summary = {
            "run_name": cfg["run_name"],
            "member_idx": int(m_idx),
            "member_seed": int(seed),
            "derived_seed": int(m_seed),
            "n_train": int(len(train_pool)),
            "fixed_epochs": int(n_epochs),
            "final_train_loss": float(history_rows[-1]["train_loss"]),
            "train_wall_sec": wall_sec,
        }
        atomic_write_json(summary, summary_path)
        done_flag.write_text(f"ok member={m_idx} seed={seed}\n", encoding="utf-8")
        summaries.append(summary)

    write_manifest(
        cfg,
        run_dir,
        extra={"fixed_epochs": n_epochs, "architecture_info": arch_info, "member_summaries": summaries},
    )
    return run_dir

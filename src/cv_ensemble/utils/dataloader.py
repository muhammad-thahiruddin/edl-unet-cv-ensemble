"""Centralized DataLoader construction -- ONE place that decides how
`num_workers`, `persistent_workers`, and worker seeding are applied,
instead of ~9 call sites across `training/trainer.py`,
`evaluation/*.py`, and `viz/predictions.py` each configuring a
`DataLoader` by hand.

The point: change `num_workers` in a YAML config, and every DataLoader in
the package picks it up automatically. Nobody has to remember to also add
`worker_init_fn`/`persistent_workers` at some call site that got missed.
"""
from __future__ import annotations

from typing import Optional

from torch.utils.data import DataLoader, Dataset

from .logging import log_at
from .seeding import seed_worker


def make_dataloader(
    dataset: Dataset,
    cfg: dict,
    shuffle: bool,
    drop_last: bool = False,
    batch_size: Optional[int] = None,
) -> DataLoader:
    """Build a DataLoader using `cfg["num_workers"]`/`cfg["batch_size"]`.

    When `num_workers > 0`:
      - `worker_init_fn=seed_worker` -- deterministic per-worker
        augmentation ordering (see `utils.seeding.seed_worker`).
      - `persistent_workers=True` -- workers aren't re-spawned every
        epoch. Matters more on Windows (spawn-based worker creation is
        comparatively expensive) than Linux/Kaggle (fork-based).

    When `num_workers == 0` (the current default everywhere), behavior is
    byte-for-byte identical to the plain `DataLoader(...)` calls this
    replaced -- nothing about the num_workers=0 path changes.
    """
    num_workers = cfg.get("num_workers", 0)
    resolved_batch_size = batch_size if batch_size is not None else cfg["batch_size"]

    kwargs = dict(
        batch_size=resolved_batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    if num_workers > 0:
        kwargs["worker_init_fn"] = seed_worker
        kwargs["persistent_workers"] = True

    return DataLoader(dataset, **kwargs)


def warn_cache_in_ram_with_workers(cache_enabled: bool, cfg: dict, logger=None) -> None:
    """Heads-up log line: in-RAM image cache + `num_workers>0` has a
    DIFFERENT memory cost depending on OS, not just "uses more RAM":

      - Linux/Kaggle (fork-based worker processes): `BRISCDataset` never
        writes into the cache dict (`.copy()` is taken before handing an
        array to Albumentations -- see data.dataset docstring), so the OS
        shares the cache across worker processes via copy-on-write.
        Total stays ~1GB regardless of `num_workers`.
      - Windows (spawn-based worker processes, e.g. a local RTX 5060
        workstation): the whole `Dataset` object -- including its cache
        dict -- gets pickled to EVERY worker process independently.
        Total becomes ~1GB x num_workers, which can OOM on a machine with
        less RAM than Kaggle's ~30GB.

    Called once, right after the cache is built, whenever both
    `--cache-in-ram` and `cfg["num_workers"] > 0` are active together.
    """
    num_workers = cfg.get("num_workers", 0)
    if cache_enabled and num_workers > 0:
        log_at(
            logger, "essential",
            f"  [!] --cache-in-ram + num_workers={num_workers}: on Linux/Kaggle (fork) "
            f"the cache is shared copy-on-write (~1GB total for BRISC2025); on Windows "
            f"(spawn) it is pickled to EACH worker separately (~1GB x {num_workers}). "
            f"Watch RAM usage on Windows machines.",
        )

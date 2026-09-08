"""Reproducibility helpers.

Ported as-is from the notebook (cell 04) -- this logic was already correct.
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch

from .cpu_limits import limit_cpu_threads


def seed_everything(seed: int = 42) -> None:
    """Set seed for full reproducibility across random, numpy, and torch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader `worker_init_fn` for deterministic augmentation ordering
    when `num_workers > 0` (see `utils.dataloader.make_dataloader`).

    Standard PyTorch pattern: PyTorch already assigns each worker process
    a unique, deterministic base seed derived from the main process's seed
    + worker id (accessible via `torch.initial_seed()` *inside* the
    worker) -- this just propagates that into `numpy`/`random` too, since
    Albumentations augmentation uses those, not `torch`'s RNG directly.
    Without this, augmentation order with `num_workers > 0` would depend
    on OS thread-scheduling nondeterminism instead of the configured seed
    -- this is what makes `num_workers > 0` a defensible choice to report
    in a manuscript rather than a reproducibility red flag.

    Also caps this worker process to 1 CPU thread for OpenCV/PyTorch (see
    `utils.cpu_limits.limit_cpu_threads`) -- worker-level parallelism
    already comes from HOW MANY worker processes there are
    (`cfg["num_workers"]`), not from each individual worker also being
    internally multithreaded. This matters most when multiple training
    processes share one machine's CPU (e.g. Kaggle's dual-T4 sessions,
    see `--parallel-workers-divisor` in `scripts/train_cv.py`).
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

    limit_cpu_threads(1)

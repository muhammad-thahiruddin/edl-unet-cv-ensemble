"""Deterministic per-(run_seed, fold_idx) seeding utilities (R6, R19)."""
from __future__ import annotations

import hashlib
import os
import random
from typing import Callable

import numpy as np
import torch

from brain_uq.utils.cpu_limits import limit_cpu_threads


def derive_seed(run_seed: int, fold_idx: int, salt: str = "fold") -> int:
    """Derive a deterministic 31-bit seed uniquely bound to (run_seed, salt, fold_idx).

    Ensures early-stopping epoch differences in one fold never shift the RNG state
    of subsequent folds.
    """
    payload = f"{int(run_seed)}:{salt}:{int(fold_idx)}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:8]
    return int(digest, 16) % (2**31 - 1)


def seed_everything(seed: int, deterministic_cudnn: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Create a deterministic DataLoader worker_init_fn that also caps worker CPU threads."""
    base = int(base_seed)

    def _init_worker(worker_id: int) -> None:
        worker_seed = derive_seed(base, worker_id, salt="worker")
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        limit_cpu_threads(1)

    return _init_worker

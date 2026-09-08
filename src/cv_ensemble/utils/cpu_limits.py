"""CPU thread-budget limiting for multi-GPU-in-one-session training.

The problem this solves: Kaggle's dual-T4 sessions give you 2 GPUs but do
NOT double the CPU (still ~4 vCPU total). If two `train_cv.py` processes
run on different GPUs at the same time, and each one's DataLoader workers
AND OpenCV's own internal multithreading are left at their defaults, the
combined thread count across both processes can wildly oversubscribe the
CPU -- both processes end up slower than running them one after another,
because they spend more time context-switching than doing useful work.

Two places apply this:
  - Each DataLoader worker process (via `utils.seeding.seed_worker`) is
    capped to 1 thread -- worker-level parallelism already comes from
    HOW MANY worker processes there are (`cfg["num_workers"]`), not from
    each individual worker also being internally multithreaded.
  - The main process (called once in `scripts/train_cv.py` /
    `evaluate_all.py`) gets a budget derived from
    `--parallel-workers-divisor` -- it does real OpenCV work too
    (`data.dataset.build_image_cache` decodes the whole image pool
    sequentially in the main process, before any DataLoader worker
    exists), so it isn't safe to just hardcode it to 1 the way workers are.
"""
from __future__ import annotations

import cv2
import torch


def limit_cpu_threads(n_threads: int) -> None:
    """Cap OpenCV's and PyTorch's internal multithreading to `n_threads`
    (minimum 1) for the CURRENT process. Call once per process/worker --
    it's a process-global setting, not something that needs re-applying.
    """
    n_threads = max(1, n_threads)
    cv2.setNumThreads(n_threads)
    torch.set_num_threads(n_threads)

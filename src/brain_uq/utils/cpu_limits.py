"""CPU thread-budget limiting for local low-RAM machines and multi-worker DataLoaders."""
from __future__ import annotations

import os

import cv2
import torch


def limit_cpu_threads(n_threads: int = 1) -> None:
    """Cap OpenCV and PyTorch internal CPU multithreading for the current process.

    Call once per process or DataLoader worker to prevent thread oversubscription
    and keep memory usage predictable on constrained CPU hosts.
    """
    n = max(1, int(n_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    cv2.setNumThreads(n)
    torch.set_num_threads(n)

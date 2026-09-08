"""Shared parallel multi-GPU-in-one-session launcher.

Round-robins a list of (name, base_cmd) pairs across `gpu_list`, keeping
at most `len(gpu_list)` subprocesses running at once -- when a GPU's
process finishes, the next queued command is launched on that SAME
now-free GPU rather than waiting for every process to finish first.

Used by both `scripts/run_ablation.py` (ablation configs only) and
`scripts/run_all.py` (every training config together), so the
scheduling/error-handling logic lives in exactly one place instead of
being copy-pasted and risking the two copies drifting apart.
"""
from __future__ import annotations

import subprocess
import time
from typing import Dict, List, Tuple


def run_commands_parallel(
    cmds_by_name: List[Tuple[str, List[str]]], gpu_list: List[int],
) -> None:
    """Launch each `(name, base_cmd)` in `cmds_by_name`, keeping at most
    `len(gpu_list)` processes running at once.

    Each launched command gets `--gpu <assigned>` and
    `--parallel-workers-divisor <len(gpu_list)>` appended -- see
    `train_cv.py --parallel-workers-divisor` for why the divisor matters
    (Kaggle-style sessions don't give you more CPU just because you have
    more GPUs). This means every command in `cmds_by_name` must point at
    a script that accepts both of those flags (currently: `train_cv.py`).

    Raises `RuntimeError` (naming which command and GPU) the moment any
    subprocess exits non-zero -- it does not wait for the rest to finish
    first, but processes already running are left to finish naturally
    rather than being killed.
    """
    n_parallel = len(gpu_list)
    queue = list(cmds_by_name)
    free_gpus = list(gpu_list)
    running: Dict[int, Tuple["subprocess.Popen[bytes]", str]] = {}

    while queue or running:
        while queue and free_gpus:
            name, base_cmd = queue.pop(0)
            gpu = free_gpus.pop(0)
            full_cmd = base_cmd + [
                "--gpu", str(gpu),
                "--parallel-workers-divisor", str(n_parallel),
            ]
            print(f"\n{'#'*70}\n# Run: {name} (GPU {gpu})\n{'#'*70}")
            proc = subprocess.Popen(full_cmd)
            running[gpu] = (proc, name)

        time.sleep(2)
        finished_gpus = []
        for gpu, (proc, name) in running.items():
            ret = proc.poll()
            if ret is None:
                continue
            if ret != 0:
                raise RuntimeError(f"Run '{name}' on GPU {gpu} failed (exit code {ret})")
            print(f"# Finished: {name} (GPU {gpu})")
            finished_gpus.append(gpu)
        for gpu in finished_gpus:
            del running[gpu]
            free_gpus.append(gpu)

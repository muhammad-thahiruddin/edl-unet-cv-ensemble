"""CLI 11: Standardized compute complexity & GPU/CPU latency benchmark (R7, R19)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from brain_uq.config import load_config
from brain_uq.metrics.compute_benchmark import benchmark_model_compute
from brain_uq.models.factory import build_model
from brain_uq.utils.cpu_limits import limit_cpu_threads
from brain_uq.utils.io import atomic_write_json
from brain_uq.utils.logging import setup_logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark params, MACs/FLOPs, and inference latency.")
    p.add_argument(
        "--configs",
        type=Path,
        nargs="+",
        default=[
            Path("configs/session2_benchmark/full_edl_main.yaml"),
            Path("configs/session2_benchmark/baseline_softmax_pvtv2.yaml"),
            Path("configs/session2_benchmark/edl_resnet34.yaml"),
        ],
    )
    p.add_argument("--out", type=Path, default=Path("artifacts/eval/compute_benchmark.json"))
    p.add_argument("--n-warmup", type=int, default=50)
    p.add_argument("--n-runs", type=int, default=200)
    p.add_argument("--batch-sizes", type=str, default="1,16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    limit_cpu_threads(4)
    logger = setup_logger("benchmark_compute")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_sizes = tuple(int(x) for x in args.batch_sizes.split(","))

    results: dict[str, Any] = {}
    for cfg_path in args.configs:
        cfg = load_config(cfg_path)
        mcfg = {**cfg["model"], "encoder_weights": None}  # structure-only speed benchmark needs no downloads
        model = build_model(mcfg)
        logger.info("Benchmarking %s on %s...", cfg["run_name"], dev)
        results[cfg["run_name"]] = benchmark_model_compute(
            model,
            device=dev,
            batch_sizes=batch_sizes,
            n_warmup=args.n_warmup,
            n_runs=args.n_runs,
            amp=(dev.type == "cuda"),
            ensemble_size=int(cfg["training"].get("n_folds", 5)),
            img_size=int(cfg["data"]["img_size"]),
        )
    atomic_write_json(results, args.out)
    logger.info("Saved compute benchmark to %s", args.out)


if __name__ == "__main__":
    main()

"""Standardized computational complexity and inference latency benchmark (R7, R19).

Measures exact parameter counts, MACs/FLOPs (fvcore / thop), model-only and end-to-end
(including preprocessing + H2D/D2H) per-slice GPU/CPU latency with explicit warm-up,
timed runs, AMP, torch.cuda.synchronize(), and patient-volume extrapolation (150-200 slices).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from brain_uq.data.preprocessing import grayscale_to_imagenet_tensor, preprocess_image_and_mask


def compute_macs_and_flops(
    model: nn.Module,
    input_size: tuple[int, int, int, int] = (1, 3, 256, 256),
) -> tuple[float | None, float | None, str]:
    """Compute forward MACs and FLOPs (= 2 * MACs) using fvcore or thop."""
    device = next(model.parameters()).device
    dummy = torch.randn(*input_size, device=device)
    model_eval = model.eval()

    # Use raw backbone when wrapped so profilers trace standard tensor output
    target = getattr(model_eval, "backbone", model_eval)

    try:
        from fvcore.nn import FlopCountAnalysis

        fca = FlopCountAnalysis(target, dummy)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        macs = float(fca.total())
        return macs, 2.0 * macs, "fvcore"
    except Exception:
        pass

    try:
        from thop import profile

        macs, _ = profile(target, inputs=(dummy,), verbose=False)
        return float(macs), 2.0 * float(macs), "thop"
    except Exception:
        return None, None, "unavailable"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def benchmark_model_compute(
    model: nn.Module,
    device: torch.device | None = None,
    batch_sizes: tuple[int, ...] = (1, 16),
    n_warmup: int = 50,
    n_runs: int = 200,
    amp: bool = True,
    ensemble_size: int = 5,
    img_size: int = 256,
) -> dict[str, Any]:
    """Run standardized latency & complexity benchmark with full protocol disclosure (R19)."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    use_amp = bool(amp and dev.type == "cuda")

    n_params = int(sum(p.numel() for p in model.parameters()))
    macs, flops, profiler = compute_macs_and_flops(model, (1, 3, img_size, img_size))

    model_only: dict[str, dict[str, float]] = {}
    for bs in batch_sizes:
        x = torch.randn(bs, 3, img_size, img_size, device=dev)
        for _ in range(n_warmup):
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                _ = model(x)
        _sync(dev)

        times_ms: list[float] = []
        for _ in range(n_runs):
            _sync(dev)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
                _ = model(x)
            _sync(dev)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.append(dt_ms / float(bs))

        arr = np.asarray(times_ms, dtype=np.float64)
        single_mean = float(arr.mean())
        ens_mean = single_mean * float(ensemble_size)
        model_only[f"bs_{bs}"] = {
            "single_ms_per_slice_mean": single_mean,
            "single_ms_per_slice_sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "single_ms_per_slice_median": float(np.median(arr)),
            "single_ms_per_slice_p95": float(np.percentile(arr, 95)),
            "ensemble_ms_per_slice_mean": ens_mean,
            "ensemble_sec_per_150_slice_vol": ens_mean * 150.0 / 1000.0,
            "ensemble_sec_per_200_slice_vol": ens_mean * 200.0 / 1000.0,
        }

    # End-to-end single-slice timing (preprocess 512x512 -> 256x256 + ImageNet + H2D + forward + D2H)
    raw_512 = np.random.default_rng(42).integers(0, 256, size=(512, 512), dtype=np.uint8)
    for _ in range(min(10, n_warmup)):
        im256, _ = preprocess_image_and_mask(raw_512, None, size=img_size)
        ten = grayscale_to_imagenet_tensor(im256).unsqueeze(0).to(dev)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            out = model(ten)
        _ = out["probs"].cpu()
    _sync(dev)

    e2e_ms: list[float] = []
    e2e_runs = min(n_runs, 100)
    for _ in range(e2e_runs):
        _sync(dev)
        t0 = time.perf_counter()
        im256, _ = preprocess_image_and_mask(raw_512, None, size=img_size)
        ten = grayscale_to_imagenet_tensor(im256).unsqueeze(0).to(dev)
        with torch.amp.autocast(device_type=dev.type, enabled=use_amp):
            for _m in range(ensemble_size):
                out = model(ten)
                _ = out["probs"].cpu()
        _sync(dev)
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    e2e_arr = np.asarray(e2e_ms, dtype=np.float64)
    return {
        "protocol": {
            "device": str(dev),
            "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda or "none",
            "amp": use_amp,
            "n_warmup": int(n_warmup),
            "n_runs": int(n_runs),
            "ensemble_size": int(ensemble_size),
            "input_size": [1, 3, img_size, img_size],
            "profiler": profiler,
        },
        "n_params": n_params,
        "n_params_millions": round(n_params / 1e6, 3),
        "macs": macs,
        "gmacs": round(macs / 1e9, 3) if macs is not None else None,
        "flops": flops,
        "gflops": round(flops / 1e9, 3) if flops is not None else None,
        "model_only": model_only,
        "end_to_end_bs1_ensemble": {
            "ms_per_slice_mean": float(e2e_arr.mean()),
            "ms_per_slice_sd": float(e2e_arr.std(ddof=1)) if len(e2e_arr) > 1 else 0.0,
            "ms_per_slice_median": float(np.median(e2e_arr)),
            "sec_per_150_slice_vol": float(e2e_arr.mean() * 150.0 / 1000.0),
            "sec_per_200_slice_vol": float(e2e_arr.mean() * 200.0 / 1000.0),
        },
    }

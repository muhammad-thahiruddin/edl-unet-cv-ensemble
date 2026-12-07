"""Exact information-theoretic and evidential uncertainty signal computations (R4, R9, Isu 2).

Key invariants:
  - Total entropy H(p_bar) == Expected data uncertainty H_bar + Epistemic MI (exact identity).
  - Inter-model variance U_Ens uses divisor 1/M (`ddof=0`) synchronized with Eq. (8) and Fig. 1.
  - `predreg` image aggregation uses `dilate(pred, 5 px)` with explicit fallback to `whole`
    whenever `pred.sum() == 0`.
"""
from __future__ import annotations

import itertools
from typing import Literal

import cv2
import numpy as np


def _binary_entropy(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return -(pc * np.log(pc) + (1.0 - pc) * np.log(1.0 - pc)).astype(np.float32)


def compute_pixel_signals(
    member_probs: np.ndarray,
    member_strength: np.ndarray | None = None,
    eps: float = 1e-7,
) -> dict[str, np.ndarray]:
    """Compute exact per-pixel prediction and uncertainty maps from `(M, B, H, W)` foreground probs."""
    probs = np.asarray(member_probs, dtype=np.float32)
    if probs.ndim != 4:
        raise ValueError(f"Expected member_probs (M, B, H, W), got {probs.shape}")

    p_mean = probs.mean(axis=0)                                    # (B, H, W)
    h_total = _binary_entropy(p_mean, eps=eps)                     # H(p_bar)
    h_expected = _binary_entropy(probs, eps=eps).mean(axis=0)      # H_bar = E[H(p^(m))]
    mi = np.maximum(0.0, h_total - h_expected).astype(np.float32)  # exact MI
    u_ens = probs.var(axis=0, ddof=0).astype(np.float32)           # 1/M variance (Eq. 8)
    one_minus_conf = (1.0 - np.maximum(p_mean, 1.0 - p_mean)).astype(np.float32)

    out: dict[str, np.ndarray] = {
        "p_mean": p_mean.astype(np.float32),
        "H_total": h_total,
        "H_expected": h_expected,
        "MI": mi,
        "U_Ens": u_ens,
        "one_minus_conf": one_minus_conf,
    }
    if member_strength is not None:
        s_arr = np.maximum(np.asarray(member_strength, dtype=np.float32), 2.0)
        out["U_EDL"] = (2.0 / s_arr).mean(axis=0).astype(np.float32)
        out["S_mean"] = s_arr.mean(axis=0).astype(np.float32)
    return out


def make_disk_kernel(radius_px: int) -> np.ndarray:
    r = int(radius_px)
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


def aggregate_image_scores(
    signal_map: np.ndarray,
    pred_mask: np.ndarray,
    mode: Literal["whole", "predreg"] = "whole",
    dilation_px: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate `(B, H, W)` pixel uncertainty maps into per-image scalar scores.

    Returns:
        scores:        (B,) float64 image-level uncertainty scores.
        used_fallback: (B,) bool indicating whether `predreg` fell back to `whole` (empty pred).
    """
    sig = np.asarray(signal_map, dtype=np.float64)
    pm = (np.asarray(pred_mask) > 0).astype(np.uint8)
    b = sig.shape[0]
    scores = np.empty(b, dtype=np.float64)
    used_fallback = np.zeros(b, dtype=bool)

    if mode == "whole":
        scores[:] = sig.mean(axis=(1, 2))
        return scores, used_fallback

    if mode != "predreg":
        raise ValueError(f"Unknown aggregation mode: {mode}")

    kernel = make_disk_kernel(dilation_px)
    for i in range(b):
        if pm[i].sum() == 0:
            scores[i] = float(sig[i].mean())
            used_fallback[i] = True
        else:
            reg = cv2.dilate(pm[i], kernel, iterations=1) > 0
            scores[i] = float(sig[i][reg].mean())
    return scores, used_fallback


def enumerate_ensemble_size_subsets(
    m_total: int = 5,
    max_exact_m: int = 6,
) -> dict[int, list[tuple[int, ...]]]:
    """Return index combinations for ensemble-size ablation m = 1..M (R9).

    For M <= 6 (e.g. 5-fold CV / 5-seed Deep Ensemble / 4-way TTA), enumerates all exact
    C(M, m) subsets. For large stochastic ensembles (e.g. MC Dropout T=20), evaluates
    deterministic prefix milestones (1, 2, 5, 10, 15, M) to avoid O(2^M) combinatorial blowup.
    """
    mt = int(m_total)
    if mt <= max_exact_m:
        return {
            m: list(itertools.combinations(range(mt), m))
            for m in range(1, mt + 1)
        }
    milestones = sorted({m for m in (1, 2, 5, 10, 15, mt) if 1 <= m <= mt})
    return {m: [tuple(range(m))] for m in milestones}

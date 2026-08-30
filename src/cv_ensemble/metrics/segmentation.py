"""Segmentation metrics.

`pooled_metrics` is the notebook's original `compute_segmentation_metrics`
(cell 18), kept byte-for-byte in logic and renamed only to make explicit
that it computes *pooled/micro-averaged* metrics (all pixels across the
whole batch/test-set combined into one TP/FP/FN) -- as opposed to the new
`per_image_metrics`, which is what refactor plan §2 item #2 / §5.3 asked
for: per-case Dice/IoU with mean +/- SD, the convention reviewers usually
expect, and the array that `evaluation.statistical_tests` needs for a
paired significance test between two methods.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


def pooled_metrics(
    preds: np.ndarray, targets: np.ndarray, eps: float = 1e-8
) -> Dict[str, float]:
    """
    Compute Dice, IoU, Precision, Recall for binary segmentation, pooling
    all pixels in `preds`/`targets` together (micro-average).
    preds, targets: (N, H, W) with values {0, 1}.
    """
    preds_flat = preds.flatten().astype(bool)
    targets_flat = targets.flatten().astype(bool)

    tp = (preds_flat & targets_flat).sum()
    fp = (preds_flat & ~targets_flat).sum()
    fn = (~preds_flat & targets_flat).sum()

    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


# Backward-compatible alias -- matches the original notebook's function name,
# in case any leftover notebook cells or scratch scripts still call it.
compute_segmentation_metrics = pooled_metrics


def per_image_metrics(
    preds: np.ndarray, targets: np.ndarray, eps: float = 1e-8
) -> Dict[str, np.ndarray]:
    """
    Compute Dice/IoU/Precision/Recall PER IMAGE (macro-average friendly).

    NEW (refactor plan §5.3): the original pipeline only ever reported
    pooled metrics, which can hide per-case variance and is dominated by
    large tumors. This returns one value per image so the caller can
    report mean +/- SD and feed the arrays into
    `evaluation.statistical_tests.paired_bootstrap_test` /
    `wilcoxon_test` for significance testing between methods.

    preds, targets: (N, H, W) with values {0, 1}.

    Returns a dict of (N,) arrays: {"dice", "iou", "precision", "recall"}.
    An image with an all-background ground truth AND an all-background
    prediction scores dice=iou=1.0 (correct empty-vs-empty match), which
    the pooled/global formula does not distinguish as a separate case.
    """
    n = preds.shape[0]
    dice = np.zeros(n, dtype=np.float64)
    iou = np.zeros(n, dtype=np.float64)
    precision = np.zeros(n, dtype=np.float64)
    recall = np.zeros(n, dtype=np.float64)

    for i in range(n):
        p = preds[i].astype(bool).ravel()
        t = targets[i].astype(bool).ravel()

        tp = (p & t).sum()
        fp = (p & ~t).sum()
        fn = (~p & t).sum()

        if tp == 0 and fp == 0 and fn == 0:
            # Both prediction and ground truth are empty -> perfect match,
            # not an undefined 0/0 case.
            dice[i] = 1.0
            iou[i] = 1.0
            precision[i] = 1.0
            recall[i] = 1.0
            continue

        dice[i] = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        iou[i] = tp / (tp + fp + fn + eps)
        precision[i] = tp / (tp + fp + eps)
        recall[i] = tp / (tp + fn + eps)

    return {"dice": dice, "iou": iou, "precision": precision, "recall": recall}


def bootstrap_ci(
    values: np.ndarray, n_iter: int = 10000, ci: float = 0.95, seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric bootstrap mean + confidence interval for a 1-D array
    of per-image metric values (e.g. per_image_metrics(...)["dice"]).

    Returns {"mean", "ci_lo", "ci_hi", "n"}.
    """
    rng = np.random.RandomState(seed)
    n = len(values)
    boot_means = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        sample = rng.choice(values, size=n, replace=True)
        boot_means[i] = sample.mean()

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": float(values.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "n": n,
    }

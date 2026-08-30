"""Statistical significance testing between two methods -- NEW (refactor
plan §5.3). The original notebook only ever reported point-estimate
differences (e.g. "ensemble Dice 0.9110 vs single-best 0.9033") with no
test of whether that difference is distinguishable from noise.

Both functions here operate on PAIRED per-image metric arrays (e.g. the
output of `metrics.segmentation.per_image_metrics`, evaluated on the SAME
images for both methods) -- i.e. `values_a[i]` and `values_b[i]` must be
the same i-th test image under method A and method B respectively.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats as sp_stats


def paired_bootstrap_test(
    values_a: np.ndarray,
    values_b: np.ndarray,
    n_iter: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap test for H0: mean(values_b - values_a) == 0.

    Resamples image INDICES (not values independently), so the pairing
    between method A and method B on the same image is preserved in every
    bootstrap replicate.

    Returns
    -------
    dict with mean_diff, ci_lo, ci_hi (of the paired difference b - a),
    and a two-sided p_value computed as the bootstrap-distribution mass on
    the opposite side of zero from the observed mean difference, doubled.
    """
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must be the same length (paired)")

    n = len(values_a)
    diffs = values_b - values_a
    observed_mean = float(diffs.mean())

    rng = np.random.RandomState(seed)
    boot_means = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        idx = rng.randint(0, n, size=n)
        boot_means[i] = diffs[idx].mean()

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])

    # Two-sided p-value: proportion of bootstrap means as extreme as (or
    # more extreme than) zero relative to the observed direction, doubled.
    if observed_mean >= 0:
        p_one_sided = float((boot_means <= 0).mean())
    else:
        p_one_sided = float((boot_means >= 0).mean())
    p_value = min(1.0, 2.0 * p_one_sided)

    return {
        "mean_diff": observed_mean,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": p_value,
        "n": n,
        "n_iter": n_iter,
    }


def wilcoxon_test(values_a: np.ndarray, values_b: np.ndarray) -> Dict[str, float]:
    """Wilcoxon signed-rank test (paired, non-parametric alternative to a
    paired t-test) for H0: median(values_b - values_a) == 0.

    Complements `paired_bootstrap_test` -- report both if space allows;
    reviewers' preferences vary and Wilcoxon is the more familiar name.
    """
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must be the same length (paired)")

    statistic, p_value = sp_stats.wilcoxon(values_b, values_a)
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "n": len(values_a),
    }

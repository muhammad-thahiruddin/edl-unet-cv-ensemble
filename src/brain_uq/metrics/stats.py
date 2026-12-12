"""Formal paired statistical tests: image-level bootstrap, cluster-bootstrap, Wilcoxon,
t-TOST & Wilcoxon-TOST (+/-0.010 Dice, 90% CI), Holm-Bonferroni, and exact DeLong test (Sun & Xu 2014)
(R6, R10, R11, R13, R14, R15).
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.stats import norm, t as student_t, wilcoxon


def paired_bootstrap_ci(
    values_a: np.ndarray,
    values_b: np.ndarray | None = None,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_iter: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Image-level paired bootstrap CI (and two-sided p-value when comparing `values_a - values_b`)."""
    a = np.asarray(values_a, dtype=np.float64)
    vals = a if values_b is None else (a - np.asarray(values_b, dtype=np.float64))
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan")}

    est = float(stat_fn(vals))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_iter, n))
    samples = vals[idx]
    if stat_fn is np.mean:
        boot = samples.mean(axis=1)
    elif stat_fn is np.median:
        boot = np.median(samples, axis=1)
    else:
        boot = np.array([stat_fn(row) for row in samples], dtype=np.float64)

    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "p_two_sided": min(1.0, p_two)}


def cluster_bootstrap_ci(
    values_a: np.ndarray,
    cluster_ids: np.ndarray,
    values_b: np.ndarray | None = None,
    n_iter: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Cluster-level bootstrap resampling unique `cluster_id` groups with replacement (R6, R11)."""
    a = np.asarray(values_a, dtype=np.float64)
    vals = a if values_b is None else (a - np.asarray(values_b, dtype=np.float64))
    cids = np.asarray(cluster_ids)
    valid = np.isfinite(vals)
    vals = vals[valid]
    cids = cids[valid]
    if len(vals) == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_two_sided": float("nan")}

    uniq, inv = np.unique(cids, return_inverse=True)
    n_c = len(uniq)
    c_sums = np.bincount(inv, weights=vals, minlength=n_c)
    c_cnts = np.bincount(inv, minlength=n_c).astype(np.float64)

    est = float(vals.mean())
    rng = np.random.default_rng(seed)
    boot = np.empty(n_iter, dtype=np.float64)
    # Chunk bootstrap matrix to stay RAM-safe
    chunk = 2000
    for start in range(0, n_iter, chunk):
        end = min(start + chunk, n_iter)
        idx = rng.integers(0, n_c, size=(end - start, n_c))
        boot[start:end] = c_sums[idx].sum(axis=1) / c_cnts[idx].sum(axis=1)

    lo = float(np.percentile(boot, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    p_two = float(2.0 * min(np.mean(boot <= 0.0), np.mean(boot >= 0.0)))
    return {"estimate": est, "ci_low": lo, "ci_high": hi, "p_two_sided": min(1.0, p_two), "n_clusters": int(n_c)}


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test on `diff = a - b`."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    if len(diff) == 0 or np.all(diff == 0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_diff": 0.0, "median_diff": 0.0, "n": int(len(diff))}
    stat, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return {
        "statistic": float(stat),
        "p_value": float(pval),
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "sd_diff": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
        "n": int(len(diff)),
    }


def tost_paired(
    a: np.ndarray,
    b: np.ndarray,
    margin: float = 0.010,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two One-Sided Tests (t-TOST and Wilcoxon-TOST) for paired equivalence within +/- `margin` (R11)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 2:
        return {"n": int(n), "margin": float(margin), "t_tost": {}, "wilcoxon_tost": {}}

    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1))
    se_d = sd_d / np.sqrt(n)
    df = n - 1

    if se_d <= 1e-15:
        p_lo = 0.0 if mean_d > -margin else 1.0
        p_hi = 0.0 if mean_d < margin else 1.0
        ci90_lo, ci90_hi = mean_d, mean_d
    else:
        t_lo = (mean_d - (-margin)) / se_d
        t_hi = (mean_d - margin) / se_d
        p_lo = float(student_t.sf(t_lo, df))   # H1: mean_d > -margin
        p_hi = float(student_t.cdf(t_hi, df))  # H1: mean_d < +margin
        t_crit = float(student_t.ppf(1.0 - alpha, df))
        ci90_lo = mean_d - t_crit * se_d
        ci90_hi = mean_d + t_crit * se_d
    p_t_tost = max(p_lo, p_hi)

    # Non-parametric Wilcoxon-TOST
    d_lo = diff + margin
    d_hi = diff - margin
    pw_lo = 0.0 if np.all(d_lo > 0) else (1.0 if np.all(d_lo == 0) else float(wilcoxon(d_lo, alternative="greater").pvalue))
    pw_hi = 0.0 if np.all(d_hi < 0) else (1.0 if np.all(d_hi == 0) else float(wilcoxon(d_hi, alternative="less").pvalue))
    p_w_tost = max(pw_lo, pw_hi)

    return {
        "n": int(n),
        "margin": float(margin),
        "alpha": float(alpha),
        "mean_diff": mean_d,
        "median_diff": float(np.median(diff)),
        "sd_diff": sd_d,
        "t_tost": {
            "p_lower": p_lo,
            "p_upper": p_hi,
            "p_tost": p_t_tost,
            "ci90_low": float(ci90_lo),
            "ci90_high": float(ci90_hi),
            "equivalent": bool(p_t_tost < alpha),
        },
        "wilcoxon_tost": {
            "p_lower": pw_lo,
            "p_upper": pw_hi,
            "p_tost": p_w_tost,
            "equivalent": bool(p_w_tost < alpha),
        },
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values preserving dictionary keys."""
    items = [(k, float(v)) for k, v in p_values.items()]
    m = len(items)
    order = sorted(range(m), key=lambda i: (np.isnan(items[i][1]), items[i][1]))
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, idx in enumerate(order):
        key, p = items[idx]
        if np.isnan(p):
            adjusted[key] = float("nan")
        else:
            val = min(1.0, p * (m - rank))
            running_max = max(running_max, val)
            adjusted[key] = float(running_max)
    return adjusted


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1.0
        i = k
    out = np.empty(n, dtype=np.float64)
    out[j] = t
    return out


def _fast_delong(preds_sorted_transposed: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast exact DeLong covariance matrix (Sun & Xu, IEEE SPL 2014)."""
    m = int(label_1_count)
    n = preds_sorted_transposed.shape[1] - m
    pos = preds_sorted_transposed[:, :m]
    neg = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.cov(v10) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired two-sided DeLong test comparing AUROC(scores_a) vs AUROC(scores_b) (R15)."""
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "diff": float("nan"), "z_stat": float("nan"), "p_value": float("nan")}

    order = np.concatenate([pos_idx, neg_idx])
    preds = np.vstack([a[order], b[order]])
    aucs, cov = _fast_delong(preds, len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "diff": diff,
            "z_stat": 0.0,
            "p_value": 1.0,
            "ci95_low": diff,
            "ci95_high": diff,
        }
    se = float(np.sqrt(var_diff))
    z = diff / se
    pval = float(2.0 * norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "diff": diff,
        "z_stat": float(z),
        "p_value": pval,
        "ci95_low": float(diff - 1.959964 * se),
        "ci95_high": float(diff + 1.959964 * se),
    }

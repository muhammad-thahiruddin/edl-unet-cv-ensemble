"""Expected Calibration Error -- ported as-is from the notebook (cell 18)."""
from __future__ import annotations

from typing import Tuple

import numpy as np


def compute_ece(
    confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 15
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Expected Calibration Error.
    Args:
        confidences: (N,) predicted confidence per pixel
        accuracies:  (N,) 1 if correct, 0 if wrong
    Returns:
        ece, bin_accuracies, bin_confidences, bin_counts
    """
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_accs = np.zeros(n_bins)
    bin_confs = np.zeros(n_bins)
    bin_counts = np.zeros(n_bins)

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        mask = (confidences > lo) & (confidences <= hi)
        count = mask.sum()
        if count > 0:
            bin_accs[i] = accuracies[mask].mean()
            bin_confs[i] = confidences[mask].mean()
            bin_counts[i] = count

    total = bin_counts.sum()
    ece = (bin_counts / (total + 1e-8) * np.abs(bin_accs - bin_confs)).sum()
    return float(ece), bin_accs, bin_confs, bin_counts
